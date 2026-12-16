#!/usr/bin/env python3
"""Recompute HIPNO exported predictions; no training or calibration occurs here.

Uses explicit run specifications. Refuses duplicate windows, invalid predictions,
changed cohorts in paired comparisons, and overwrite of previous output folders.
See README.txt for the estimands and the limits of these conditional intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

KEYS = ["subject_id", "record_id", "clean_window_order"]
SPLITS = {"train": "training", "training": "training", "validation": "validation",
          "test": "test", "testing": "test"}
BASE_METRICS = ["mae", "rmse", "pearson_r", "bias"]
LEVELS = ["window", "patient_balanced_windows", "patient_means"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_write(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n")


def resolve(value, base):
    p = Path(value).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def boolean(series, name):
    lookup = {"true": True, "false": False, "1": True, "0": False,
              "1.0": True, "0.0": False}
    values = series.astype(str).str.strip().str.lower()
    require(values.isin(lookup).all(), f"{name}: missing/invalid Boolean flags")
    return values.map(lookup).to_numpy(bool)


def numeric(frame, col):
    require(col in frame, f"Missing column: {col}")
    values = pd.to_numeric(frame[col], errors="raise").to_numpy(float)
    require(np.isfinite(values).all(), f"{col}: nonfinite data in evaluated cohort")
    return values


def read_frame(path, split):
    frame = pd.read_csv(path, dtype={k: "string" for k in KEYS})
    require(len(frame) > 0, f"Empty CSV: {path}")
    require(set(KEYS + ["split"]).issubset(frame), f"Missing keys/split: {path}")
    for key in KEYS:
        require(frame[key].notna().all(), f"Missing {key}: {path}")
        require(frame[key].str.strip().ne("").all(), f"Empty {key}: {path}")
    require(not frame.duplicated(KEYS).any(), f"Duplicate window keys: {path}")
    observed = frame["split"].map(SPLITS)
    require(observed.notna().all() and observed.eq(split).all(),
            f"CSV split does not equal requested split {split}: {path}")
    for col in ["checkpoint", "checkpoint_state", "architecture", "abp_endpoint"]:
        require(col in frame and frame[col].notna().all() and frame[col].nunique() == 1,
                f"Missing/mixed {col}: {path}")
    return frame.sort_values(KEYS).reset_index(drop=True)


def aligned(left, right, label):
    require(left[KEYS].equals(right[KEYS]), f"{label}: different window cohort/keys")


def same_reference(a, b, label):
    require(np.allclose(a, b, rtol=1e-7, atol=1e-8, equal_nan=False),
            f"{label}: different reference values")


def co_protocol(summary, frame):
    """Fingerprint the recipe, not fitted coefficients or selected hyperparameters."""
    require(summary.get("co_calibration_protocol_id") == "paper_co_abcde_v1",
            "CO requires verified paper_co_abcde_v1 exports; rebuild old calibration")
    require("hr_method_id" in frame and frame["hr_method_id"].nunique() == 1,
            "Missing/mixed CO heart-rate method")
    require(frame["hr_method_id"].iloc[0] == "ecg_abp_monotone_matched_rr_median_v1",
            "CO requires matched ECG-ABP heart-rate provenance")
    recipe = {k: summary.get(k) for k in ["co_calibration_protocol_id", "cv_folds",
               "ridge_alphas", "huber_alphas", "huber_epsilons", "device_column"]}
    require(all(v is not None for v in recipe.values()), "Incomplete CO protocol summary")
    identity = summary.get("calibrator_identity", {})
    require(bool(identity.get("fit_configuration")), "Missing CO fitting configuration")
    recipe["fit_configuration"] = identity["fit_configuration"]
    recipe["device_encoding"] = summary.get("device_encoding")
    recipe["shared_cohort_definition_and_counts"] = summary.get("shared_cohort")
    recipe["ehr_sha256"] = identity.get("input_sha256", {}).get("ehr_csv")
    require(bool(recipe["ehr_sha256"]), "Missing EHR provenance in CO summary")
    recipe["hr_method_id"] = frame["hr_method_id"].iloc[0]
    recipe["model_recipes"] = {}
    for name, spec in summary["models"].items():
        model = spec["model"]
        # Device categories may differ only if the training cohort differs; preserve
        # their actual features here so that such a change cannot pass unnoticed.
        recipe["model_recipes"][name] = {k: model.get(k) for k in
                                                ["features", "estimator", "target"]}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(), recipe


def load_run(run, base):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", run["id"]) is not None, "Unsafe run id")
    split = SPLITS[run.get("split", "test")]
    p = resolve(run["window_csv"], base)
    df = read_frame(p, split)
    endpoints = {}
    for variable in ["sbp", "dbp", "map", "pp"]:
        pred, ref = numeric(df, "pred_" + variable), numeric(df, "true_" + variable)
        endpoints[variable] = (df[KEYS], pred, ref)
    for col in ["abp_mae", "abp_rmse"]:
        require((numeric(df, col) >= 0).all(), f"Negative {col}")
    require("tau_valid_eval" in df, "Missing explicit tau_valid_eval")
    valid = boolean(df["tau_valid_eval"], "tau_valid_eval")
    require((numeric(df, "tau_pred") > 0).all(), "Invalid tau predictions, including ineligible rows")
    tau = df.loc[valid].reset_index(drop=True)
    require(len(tau) > 0, "No eligible tau windows")
    pred, ref = numeric(tau, "tau_pred"), numeric(tau, "tau_obs")
    require((pred > 0).all() and (ref > 0).all(), "Nonpositive eligible tau")
    for col, expected in [("log_tau_pred", np.log(pred)), ("tau_obs_log", np.log(ref))]:
        require(np.allclose(numeric(tau, col), expected, rtol=1e-5, atol=2e-6),
                f"{col} is not the natural logarithm of seconds")
    endpoints["tau_seconds"] = (tau[KEYS], pred, ref)
    endpoints["tau_log"] = (tau[KEYS], np.log(pred), np.log(ref))
    sources = [{"role": "window_predictions", "path": str(p), "sha256": sha256(p)}]
    audit = {"id": run["id"], "split": split, "seed": run.get("seed"),
             "seed_evidence": run.get("seed_evidence", "not provided"),
             "protocol_id": run.get("protocol_id"),
             "training_protocol_verified": run.get("training_protocol_verified", False),
             "cohort_label": run.get("cohort_label", "exported reconstruction cohort"),
             "n_exported_windows": len(df), "n_patients": int(df.subject_id.nunique()),
             "n_tau_windows": len(tau), "n_tau_patients": int(tau.subject_id.nunique()),
             "n_tau_ineligible": int((~valid).sum()),
             "lineage": {k: str(df[k].iloc[0]) for k in
                         ["checkpoint", "checkpoint_state", "architecture", "abp_endpoint"]},
             "sources": sources, "co_protocol_fingerprint": None}
    if run.get("co_csv"):
        cp = resolve(run["co_csv"], base)
        sp = resolve(run["co_summary"], base)
        co = read_frame(cp, split)
        summary = json.loads(sp.read_text())
        fingerprint, recipe = co_protocol(summary, co)
        recorded = summary["calibrated_prediction_outputs"]["train" if split == "training" else split]
        require(sha256(cp) == recorded["sha256"], "CO CSV differs from calibration summary hash")
        require(len(co) == recorded["n_rows"], "CO row count differs from calibration summary")
        for col, expected in [("co_calibration_protocol_id", summary["co_calibration_protocol_id"]),
                              ("co_calibrator_artifact_id", summary["co_calibrator_artifact_id"])]:
            require(col in co and co[col].eq(expected).all(), f"CO lineage mismatch: {col}")
        require(boolean(co["co_valid_eval"], "co_valid_eval").all(),
                "Calibrated output contains ineligible CO rows")
        for col in ["checkpoint", "checkpoint_state", "architecture", "abp_endpoint"]:
            require(co[col].iloc[0] == df[col].iloc[0], f"CO and waveform lineage differ: {col}")
        indexed = df.set_index(KEYS)
        ci = pd.MultiIndex.from_frame(co[KEYS])
        require(ci.isin(indexed.index).all(), "CO windows are not a subset of reconstruction exports")
        match = indexed.loc[ci].reset_index()
        for col in ["tau_pred", "pred_map", "pred_pp"]:
            same_reference(numeric(match, col), numeric(co, col), "CO attachment " + col)
        ref = numeric(co, "co_ref_l_min")
        require((ref > 0).all(), "Nonpositive CO reference")
        requested = run.get("co_models", ["A", "B", "C", "D", "E"])
        require(len(requested) == len(set(requested)) and requested, "Invalid CO model list")
        for model in requested:
            require(model in summary["models"], f"Unknown CO model {model}")
            pred = numeric(co, "pred_model_" + model)
            require((pred > 0).all(), "Nonpositive CO prediction")
            endpoints["co_" + model] = (co[KEYS], pred, ref)
        audit.update(co_protocol_fingerprint=fingerprint, co_recipe=recipe,
                     n_co_windows=len(co), n_co_patients=int(co.subject_id.nunique()))
        sources.extend([{"role": "co_predictions", "path": str(cp), "sha256": sha256(cp)},
                        {"role": "co_summary", "path": str(sp), "sha256": sha256(sp)}])
    else:
        audit["co_status"] = run.get("co_unavailable_reason", "No CO predictions supplied")
    return {"spec": run, "df": df, "endpoints": endpoints, "audit": audit}


def moments(pred, ref):
    d = pred - ref
    return np.column_stack([np.ones(len(d)), pred, ref, pred * pred, ref * ref,
                            pred * ref, np.abs(d), d * d, d])


def prepare(keys, pred, ref, level, log_after_mean=False):
    ids, code = np.unique(keys.subject_id.astype(str), return_inverse=True)
    totals = np.zeros((len(ids), 9))
    np.add.at(totals, code, moments(pred, ref))
    if level == "patient_balanced_windows":
        totals /= totals[:, :1]
    elif level == "patient_medians":
        grouped = pd.DataFrame({"id": keys.subject_id.to_numpy(str), "pred": pred,
                                "ref": ref}).groupby("id", sort=True)[["pred", "ref"]].median()
        require(np.array_equal(ids, grouped.index.to_numpy()), "Median patient order mismatch")
        totals = moments(grouped.pred.to_numpy(), grouped.ref.to_numpy())
    elif level == "patient_means":
        p, r = totals[:, 1] / totals[:, 0], totals[:, 2] / totals[:, 0]
        if log_after_mean:
            p, r = np.log(p), np.log(r)
        totals = moments(p, r)
    return ids, totals


def metrics(totals, agreement=False):
    t = np.atleast_2d(totals)
    n, p, r, pp, rr, pr, ae, se, de = t.T
    vp, vr = pp / n - (p / n) ** 2, rr / n - (r / n) ** 2
    cov = pr / n - (p / n) * (r / n)
    # Treat numerical roundoff around constant vectors as undefined correlation.
    ok = (vp > 1e-13 * np.maximum(1., pp / n)) & (vr > 1e-13 * np.maximum(1., rr / n))
    corr = np.full(len(n), np.nan)
    corr[ok] = np.clip(cov[ok] / np.sqrt(vp[ok] * vr[ok]), -1, 1)
    bias = de / n
    out = np.column_stack([ae / n, np.sqrt(np.maximum(se / n, 0)), corr, bias])
    names = BASE_METRICS[:]
    if agreement:
        sd = np.full(len(n), np.nan)
        ok = n > 1
        sd[ok] = np.sqrt(np.maximum((se[ok] - de[ok] ** 2 / n[ok]) / (n[ok] - 1), 0))
        pe = np.full(len(n), np.nan)
        ok_ref = (r / n) > 0
        pe[ok_ref] = 100 * 1.96 * sd[ok_ref] / (r[ok_ref] / n[ok_ref])
        out = np.column_stack([out, bias - 1.96 * sd, bias + 1.96 * sd, pe])
        names += ["loa_lower", "loa_upper", "percentage_error"]
    return names, out


def draws(ids, repetitions, seed, batch=128):
    # Matching ordered patient identities implies identical bootstrap draws across
    # runs and endpoints. Multiplicity is preserved; do not deduplicate patients.
    digest = hashlib.sha256("\n".join(ids).encode()).digest()
    rng = np.random.default_rng(np.random.SeedSequence([seed, int.from_bytes(digest[:8], "big")]))
    for start in range(0, repetitions, batch):
        yield rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)),
                              size=min(batch, repetitions - start))


def interval(values):
    finite = np.isfinite(values)
    # Do not silently condition on the subset of resamples where r exists.
    if not finite.all():
        return np.nan, np.nan, int(finite.sum())
    lower, upper = np.quantile(values, [.025, .975], method="linear")
    return float(lower), float(upper), len(values)


def estimate(endpoint, keys, pred, ref, level, repetitions, seed):
    log_after = endpoint == "tau_log_of_patient_mean_seconds"
    ids, totals = prepare(keys, pred, ref, level, log_after)
    agreement = level in ["window", "patient_means", "patient_medians"] and (endpoint == "tau_seconds" or endpoint.startswith("co_"))
    names, point = metrics(totals.sum(axis=0), agreement)
    blocks = []
    for weights in draws(ids, repetitions, seed):
        pooled = np.einsum("bp,pk->bk", weights, totals, optimize=False)
        blocks.append(metrics(pooled, agreement)[1])
    return ids, names, point[0], np.concatenate(blocks)


def evaluate_run(loaded, repetitions, seed):
    output, arrays, cache = [], {}, {}
    rid = loaded["spec"]["id"]
    endpoints = dict(loaded["endpoints"])
    endpoints["tau_log_of_patient_mean_seconds"] = endpoints["tau_seconds"]
    for endpoint, (keys, pred, ref) in endpoints.items():
        levels = ["patient_means"] if endpoint == "tau_log_of_patient_mean_seconds" else LEVELS
        if endpoint.startswith("co_"):
            levels = levels + ["patient_medians"]
        for level in levels:
            ids, names, point, boot = estimate(endpoint, keys, pred, ref, level, repetitions, seed)
            cache[(endpoint, level)] = (ids, names, point, boot, keys, pred, ref)
            for index, metric in enumerate(names):
                low, high, defined = interval(boot[:, index])
                key = f"{rid}__{endpoint}__{level}__{metric}"
                arrays[key] = boot[:, index]
                output.append(dict(run=rid, split=loaded["audit"]["split"], endpoint=endpoint,
                    level=level, metric=metric, estimate=point[index], ci_lower=low, ci_upper=high,
                    n_windows=len(keys), n_patients=len(ids), bootstrap_replicates=repetitions,
                    defined_replicates=defined, bootstrap_key=key))
    # These are means of the exported per-window errors, not a new waveform fit.
    df = loaded["df"]
    for col in ["abp_mae", "abp_rmse"]:
        for level in ["window", "patient_balanced_windows"]:
            values = numeric(df, col)
            ids, names, point, boot = estimate(col, df[KEYS], values, np.zeros(len(df)),
                                              level, repetitions, seed)
            metric = "mean_window_mae" if col == "abp_mae" else "mean_window_rmse"
            key = f"{rid}__waveform__{level}__{metric}"
            low, high, defined = interval(boot[:, 0])
            arrays[key] = boot[:, 0]
            cache[(col, level)] = (ids, [metric], point[:1], boot[:, :1], df[KEYS], values,
                                  np.zeros(len(df)))
            output.append(dict(run=rid, split=loaded["audit"]["split"], endpoint="waveform",
                level=level, metric=metric, estimate=point[0], ci_lower=low, ci_upper=high,
                n_windows=len(df), n_patients=len(ids), bootstrap_replicates=repetitions,
                defined_replicates=defined, bootstrap_key=key))
    return output, arrays, cache


def compare(c, runs, caches):
    require(bool(c.get("design_note")), "Comparison requires a design_note explaining its scope")
    left, right = runs[c["left"]], runs[c["right"]]
    require(left["audit"]["split"] == right["audit"]["split"], "Cannot compare different splits")
    results, arrays = [], {}
    pairs = c.get("endpoint_pairs")
    if pairs is None:
        names = c.get("endpoints", list(left["endpoints"]) + ["abp_mae", "abp_rmse"])
        pairs = [[n, n] for n in names]
    for le, re_ in pairs:
        require(le.startswith("co_") == re_.startswith("co_"), "Cannot compare CO with other endpoints")
        if le.startswith("co_"):
            require(left["audit"]["co_protocol_fingerprint"] == right["audit"]["co_protocol_fingerprint"],
                    "Different CO calibration protocols")
        for level in LEVELS + (["patient_medians"] if le.startswith("co_") else []):
            if (le, level) not in caches[c["left"]] or (re_, level) not in caches[c["right"]]:
                require(level == "patient_means" and le in ["abp_mae", "abp_rmse"],
                        f"Missing requested paired endpoint: {le}, {re_}, {level}")
                continue
            a, b = caches[c["left"]][le, level], caches[c["right"]][re_, level]
            aligned(a[4], b[4], c["id"] + " " + le)
            same_reference(a[6], b[6], c["id"] + " " + le)
            # Waveform error exports alone cannot verify every waveform sample;
            # verify all available scalar ABP references as an additional guard.
            if le.startswith("abp_"):
                for variable in ["sbp", "dbp", "map", "pp"]:
                    same_reference(numeric(left["df"], "true_" + variable),
                                   numeric(right["df"], "true_" + variable), c["id"])
            require(np.array_equal(a[0], b[0]) and a[1] == b[1], "Paired metric definitions differ")
            for j, name in enumerate(a[1]):
                difference = b[3][:, j] - a[3][:, j]
                lo, hi, defined = interval(difference)
                key = f"{c['id']}__{le}_to_{re_}__{level}__{name}"
                arrays[key] = difference
                results.append(dict(comparison=c["id"], left=c["left"], right=c["right"],
                    left_endpoint=le, right_endpoint=re_, level=level, metric=name,
                    difference_right_minus_left=b[2][j] - a[2][j], ci_lower=lo, ci_upper=hi,
                    n_patients=len(a[0]), n_windows=len(a[4]), defined_replicates=defined,
                    design_note=c["design_note"], bootstrap_key=key))
    return results, arrays


def seed_summary(groups, runs, caches, results):
    output = []
    for group in groups:
        ids = group["runs"]
        require(len(ids) >= 2 and len(ids) == len(set(ids)), "Need >=2 distinct runs for seed SD")
        specs = [runs[r]["spec"] for r in ids]
        require(all(s.get("training_protocol_verified") is True for s in specs),
                "Seed summary blocked: training protocols have not been verified")
        require(all(s.get("protocol_id") and s.get("protocol_evidence") for s in specs),
                "Seed summary requires protocol_id and protocol_evidence for every run")
        require(len({s["protocol_id"] for s in specs}) == 1, "Seed protocols differ")
        require(all(isinstance(s.get("seed"), int) for s in specs), "Missing verified training seeds")
        require(len({s["seed"] for s in specs}) == len(specs), "Duplicate training seeds")
        for r in ids[1:]:
            compare(dict(id="seed_cohort_check", left=ids[0], right=r,
                         design_note="Verify exact cohorts for user-attested matching protocols"), runs, caches)
        frame = pd.DataFrame([r for r in results if r["run"] in ids])
        for key, rows in frame.groupby(["split", "endpoint", "level", "metric"]):
            require(len(rows) == len(ids), "Seed group has missing/extra endpoint metrics")
            values = rows.estimate.to_numpy(float)
            output.append(dict(group=group["id"], split=key[0], endpoint=key[1], level=key[2],
                metric=key[3], n_seeds=len(ids), mean=float(np.mean(values)),
                sample_sd=float(np.std(values, ddof=1)),
                seeds=",".join(str(s["seed"]) for s in specs)))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261001)
    args = parser.parse_args(argv)
    require(args.bootstrap >= 2 and args.bootstrap_seed >= 0, "Invalid bootstrap settings")
    require(not args.out.exists(), "Output folder already exists; choose a new folder")
    spec_path = args.runs.resolve()
    config = json.loads(spec_path.read_text())
    require(config.get("runs"), "No runs supplied")
    require(len({r["id"] for r in config["runs"]}) == len(config["runs"]), "Duplicate run id")
    loaded, caches, rows, arrays = {}, {}, [], {}
    for spec in config["runs"]:
        print("VALIDATING", spec["id"], flush=True)
        data = load_run(spec, spec_path.parent)
        loaded[spec["id"]] = data
        r, a, cache = evaluate_run(data, args.bootstrap, args.bootstrap_seed)
        rows.extend(r); arrays.update(a); caches[spec["id"]] = cache
        print("EVALUATED", spec["id"], data["audit"]["n_exported_windows"], flush=True)
    paired = []
    comparisons = config.get("comparisons", [])
    require(len({c["id"] for c in comparisons}) == len(comparisons), "Duplicate comparison id")
    for c in comparisons:
        r, a = compare(c, loaded, caches)
        paired.extend(r); arrays.update(a)
    seeds = seed_summary(config.get("seed_groups", []), loaded, caches, rows)
    args.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(args.out / "metrics.csv", index=False)
    if paired:
        pd.DataFrame(paired).to_csv(args.out / "paired_differences.csv", index=False)
    if seeds:
        pd.DataFrame(seeds).to_csv(args.out / "seed_summary.csv", index=False)
    np.savez_compressed(args.out / "bootstrap_replicates.npz", **arrays)
    json_write(args.out / "audit.json", {
        "runs": [r["audit"] for r in loaded.values()], "config": config,
        "bootstrap": {"replicates": args.bootstrap, "seed": args.bootstrap_seed,
                      "sampling": "P patients with replacement, all their windows retained",
                      "interval": "percentile 2.5%-97.5%; no refitting during resampling"},
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
        "script_sha256": sha256(__file__), "config_sha256": sha256(spec_path),
        "limitations": ["No waveform inference or calibration was rerun by this summarizer.",
          "Patient bootstrap conditions on each fitted checkpoint and calibrator.",
          "Training protocol equivalence requires verification of actual training records.",
          "Waveform MAE/RMSE use exported per-window errors; no raw-waveform recheck.",
          "Patient-mean LoA describe between-patient mean agreement, not tracking accuracy.",
          "Window LoA use pooled window differences; these are not repeated-measures-adjusted LoA."]})
    print("DONE", args.out.resolve(), flush=True)


if __name__ == "__main__":
    main()
