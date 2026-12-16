#!/usr/bin/env python3
"""Inventory explicit checkpoints; evaluate complete training/test tau and pressure.

Uses the original flat project evaluator and model. No training, CO calibration,
checkpoint ranking on test, partial-cohort substitution, or output overwrite.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

PROTOCOL = "seed_tau_pressure_full_training_test_20261012_v1"
SUPPORT = "rebuttal_evaluation_20261001"
SPLITS = ("test", "training")  # Complete test outputs are delivered first.
COHORT = {
    "training": dict(input=616385, pressure_windows=225058, pressure_patients=1478,
                     tau_windows=122398, tau_patients=1427),
    "test": dict(input=165136, pressure_windows=59239, pressure_patients=498,
                 tau_windows=34869, tau_patients=475),
}
REQUIRED = ("evaluate_v9_tau.py", "v9a_inference.py", "training_v9_tauA.py",
            "training_v9_core.py", "dataset_vitaldb4.py", "make_tau_consistency_validation.py",
            f"{SUPPORT}/evaluate_exports.py", f"{SUPPORT}/seed_evaluation_20261012.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def module_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_info(path):
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(checkpoint, dict), f"Checkpoint is not a mapping: {path}")
    history = checkpoint.get("history", {})
    require(isinstance(history, dict), "Checkpoint history is not a mapping")
    info = {key: checkpoint.get(key) for key in
            ("seed", "architecture", "training_variant", "best_epoch", "best_model_metric",
             "best_val_score", "manifest_csv", "eval_manifest_csv")}
    info["completed_blocks_in_history"] = len(history.get("stage", []))
    info["stage_counts"] = dict(Counter(history.get("stage", [])))
    info["has_ema_state"] = isinstance(checkpoint.get("ema_state"), dict)
    info["loss_weights_in_history"] = {}
    for key in ("nibp_w", "tau_dia_w", "distill_w", "tau_morph_w"):
        values = history.get(key, [])
        finite = [float(x) for x in values if math.isfinite(float(x))]
        info["loss_weights_in_history"][key] = {
            "minimum": min(finite) if finite else None,
            "maximum": max(finite) if finite else None,
            "last": finite[-1] if finite else None,
            "nonzero_blocks": sum(x != 0 for x in finite),
            "nonfinite_blocks": len(values) - len(finite),
            "profile_sha256": hashlib.sha256(json.dumps(finite).encode()).hexdigest(),
        }
    return checkpoint, info


def inventory(args):
    """Read-only directory inventory. Filenames/status are not proof of validity."""
    root = args.project.expanduser().resolve()
    require(root.is_dir(), f"Missing project directory: {root}")
    skip = {".git", ".codex", ".agents", "__pycache__", ".venv", "venv", "node_modules",
            "containers", "cache"}
    paths, other_checkpoints, visited, records, errors = [], [], 0, [], []
    for directory, children, files in os.walk(root, followlinks=False):
        parent = Path(directory)
        depth = len(parent.relative_to(root).parts)
        children[:] = sorted(d for d in children if d not in skip and depth < args.max_depth)
        for name in sorted(files):
            visited += 1
            require(visited <= args.max_files, "Inventory file limit reached; no complete inventory produced")
            if name.endswith(".pt") and re.search(r"v9|ablation", name, re.I):
                if name.endswith("_best.pt"):
                    paths.append(parent / name)
                else:
                    other_checkpoints.append(str(parent / name))
    for path in sorted(paths):
        record = {"checkpoint": str(path), "bytes": path.stat().st_size,
                  "filename_says_best": path.name.endswith("_best.pt"),
                  "checkpoint_metadata_checked": False, "nearby_records": []}
        seen = set()
        for ancestor in [path.parent, *path.parents]:
            if ancestor != root and root not in ancestor.parents:
                break
            for name in ("run_manifest.json", "status.json", "provenance/source_sha256.json"):
                candidate = ancestor / name
                if candidate.is_file() and candidate not in seen:
                    seen.add(candidate)
                    try:
                        value = json.loads(candidate.read_text())
                        if name == "run_manifest.json":
                            plan = value.get("plan", value)
                            value = {k: plan.get(k) for k in
                                     ("variant", "seed", "training_blocks", "minibatches_per_block",
                                      "batch_size", "output_directory", "configuration", "controls")}
                        record["nearby_records"].append({"path": str(candidate), "content": value})
                    except (ValueError, OSError) as exc:
                        errors.append({"path": str(candidate), "error": str(exc)})
            if ancestor == root:
                break
        # Original-launcher A/B manifests live outside runs/.
        tag = path.stem.removeprefix("run_seed_42_").removesuffix("_best")
        candidate = root / SUPPORT / "ablation_runs" / tag / "run_manifest.json"
        if candidate.is_file() and candidate not in seen:
            try:
                record["nearby_records"].append({"path": str(candidate),
                                                  "content": json.loads(candidate.read_text())})
            except (ValueError, OSError) as exc:
                errors.append({"path": str(candidate), "error": str(exc)})
        if args.inspect_checkpoints:
            try:
                _, info = checkpoint_info(path)
                record.update(checkpoint_metadata_checked=True, metadata=info)
            except Exception as exc:
                errors.append({"path": str(path), "error": f"Checkpoint inspection failed: {exc}"})
        records.append(record)
    print(json.dumps({"project": str(root), "checkpoints": records,
                      "other_checkpoint_paths_not_inspected": sorted(other_checkpoints), "errors": errors,
                      "scope": "Local project descendants only; external symlinked directories are not traversed.",
                      "limits": {"max_depth": args.max_depth, "max_files": args.max_files},
                      "files_written": 0,
                      "next_step": "Select explicit validation-best checkpoint paths; never rank seeds on test."},
                     indent=2, ensure_ascii=False, allow_nan=False))
    require(not errors, "Inventory contains errors; inspect them before claiming a complete audit")


def file_check(project, checkpoint, data_root, expected_seed, run_id, check_shards=False):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", run_id) is not None, "Unsafe run id")
    require(expected_seed >= 0, "Seed must be nonnegative")
    require(checkpoint.is_file() and checkpoint.stat().st_size > 0, f"Missing/empty checkpoint: {checkpoint}")
    require(project in checkpoint.parents, "Checkpoint must be inside the explicitly mounted original project")
    require(checkpoint.name.endswith("_best.pt"), "Select the validation-best *_best.pt checkpoint explicitly")
    for relative in REQUIRED:
        p = project / relative
        require(p.is_file() and p.stat().st_size > 0, f"Missing/empty original project file: {p}")
    evaluator = (project / "evaluate_v9_tau.py").read_text()
    for token in ("--require_tau_targets", '"checkpoint_sha256": checkpoint_sha256', "tau_valid_eval"):
        require(token in evaluator, f"Original evaluator is missing required support: {token}")
    metadata = {}
    for split in SPLITS:
        name = "testing" if split == "test" else "training"
        path = data_root / "materialized_vitaldb_kfold/meta/fold_000" / f"{name}_meta.csv"
        require(path.is_file(), f"Missing complete split metadata: {path}")
        total = 0
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            require({"parquet", "fs", "n_selected_windows", "n_rows"}.issubset(reader.fieldnames or []),
                    f"Incorrect materialized metadata columns: {path}")
            for row in reader:
                count = int(row["n_selected_windows"])
                require(count >= 0, f"Negative selected-window count: {path}")
                total += count
                if check_shards:
                    shard = Path(row["parquet"])
                    require(shard.is_file() and shard.stat().st_size > 0, f"Missing/empty materialized shard: {shard}")
        require(total == COHORT[split]["input"], f"{split}: input count {total} differs from paper cohort")
        metadata[split] = {"path": str(path), "sha256": sha256(path), "input_windows": total}
    return metadata


def preflight(project, checkpoint, expected_seed):
    import torch
    import pandas as pd
    import numpy as np
    import pyarrow
    import matplotlib
    import scipy
    import tabulate
    sys.path.insert(0, str(project))
    original = module_file(project / "evaluate_v9_tau.py", "hipno_original_evaluator")
    import v9a_inference
    checkpoint_data, info = checkpoint_info(checkpoint)
    require(info["seed"] == expected_seed, f"Expected seed {expected_seed}, checkpoint records {info['seed']}")
    history = checkpoint_data["history"]
    require(info["completed_blocks_in_history"] == 140 and len(history.get("loss", [])) == 140,
            "A complete 140-block run is required; checkpoint history is incomplete or uses another budget")
    require(all(math.isfinite(float(v)) for v in history["loss"]), "Nonfinite training loss in checkpoint history")
    require(all(item["nonfinite_blocks"] == 0 for item in info["loss_weights_in_history"].values()),
            "Nonfinite loss weights in checkpoint history")
    require(info["best_model_metric"] == "val_tau_log_mae", "Checkpoint selection metric is not val_tau_log_mae")
    epoch = info["best_epoch"]
    require(isinstance(epoch, int) and 61 <= epoch <= 140, "Best epoch must use the paper's blocks 61..140 eligibility")
    scores = history.get("val_tau_log_mae", [])
    require(len(scores) == 140, "Missing complete validation-score history")
    score = float(info["best_val_score"])
    require(math.isfinite(score) and math.isclose(float(scores[epoch - 1]), score, rel_tol=1e-7, abs_tol=1e-9),
            "Best checkpoint score does not match its validation history")
    eligible = [float(v) for v in scores[60:] if math.isfinite(float(v))]
    require(eligible and math.isclose(min(eligible), score, rel_tol=1e-7, abs_tol=1e-9),
            "Recorded best score is not the minimum eligible validation score")
    model = original._make_model(SimpleNamespace(hidden_dim=256, latent_dim=64, nx=16,
                                                encoder_temporal_stride=1))
    state = v9a_inference.load_checkpoint_state(checkpoint_data, "ema",
                                              parameter_names=dict(model.named_parameters()).keys())
    v9a_inference.validate_v9a_checkpoint(checkpoint_data, state)
    model.load_state_dict(state, strict=True)
    for key, tensor in state.items():
        if torch.is_floating_point(tensor):
            require(bool(torch.isfinite(tensor).all()), f"Nonfinite model/EMA state: {key}")
    return {**info, "checkpoint_sha256": sha256(checkpoint),
            "state": "ema", "training_protocol_verified": False,
            "limitation": "Checkpoint validates seed, history, selection and weights. Full training configuration still requires run logs/source manifests.",
            "software": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                         "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
                         "matplotlib": matplotlib.__version__, "scipy": scipy.__version__, "tabulate": tabulate.__version__}}


def command_run(command, log):
    print("RUNNING", " ".join(map(str, command)), flush=True)
    # Stream to Slurm output AND a per-stage log, including failures.
    with Path(log).open("x") as stream:
        process = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            require(process.wait() == 0, f"Command failed; see {log}")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def verified_export(project, directory, split, checkpoint_audit, meta):
    import numpy as np
    import pandas as pd
    stats = module_file(project / SUPPORT / "evaluate_exports.py", "hipno_export_checks")
    spec = {"id": "export_check", "split": split, "window_csv": str(directory / "window_metrics.csv")}
    data = stats.load_run(spec, directory)
    frame, audit = data["df"], data["audit"]
    expected = COHORT[split]
    observed = {"pressure_windows": len(frame), "pressure_patients": audit["n_patients"],
                "tau_windows": audit["n_tau_windows"], "tau_patients": audit["n_tau_patients"]}
    require(all(observed[k] == expected[k] for k in observed),
            f"{split}: evaluated cohort differs from paper: {observed}; expected {expected}")
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text())
    for key, value in {"checkpoint_sha256": checkpoint_audit["checkpoint_sha256"],
                       "checkpoint_state": "ema", "meta_csv_sha256": meta["sha256"],
                       "nibp_mode": "valid_subset", "abp_endpoint": "blend", "dt_units": "seconds",
                       "split": split, "max_steps": 0, "batch_size": 16,
                       "require_tau_targets": True, "n_input_windows": expected["input"],
                       "n_windows": expected["pressure_windows"], "n_patients": expected["pressure_patients"]}.items():
        require(summary.get(key) == value, f"{split}: summary mismatch for {key}")
    for col, value in (("checkpoint_sha256", checkpoint_audit["checkpoint_sha256"]),
                       ("meta_csv_sha256", meta["sha256"]), ("checkpoint_state", "ema"),
                       ("abp_endpoint", "blend")):
        require(col in frame and frame[col].eq(value).all(), f"{split}: export lineage mismatch: {col}")
    require(summary.get("n_excluded_invalid_nibp") == expected["input"] - expected["pressure_windows"],
            "Excluded-input count mismatch")
    require(summary["tau"]["n"] == expected["tau_windows"], "Tau count mismatch in summary")
    runtime = summary["runtime"]
    for key, value in {"grid_points": 250, "chunk_duration": 10.0, "nx": 16, "hidden_dim": 256,
                       "latent_dim": 64, "encoder_temporal_stride": 1, "amp_enabled": True,
                       "amp_dtype": "torch.bfloat16", "device": "cuda"}.items():
        require(runtime.get(key) == value, f"{split}: runtime differs: {key}")
    patient_path = directory / "patient_metrics.csv"
    patients = pd.read_csv(patient_path, dtype={"subject_id": "string"}).set_index("subject_id").sort_index()
    require(patients.index.is_unique and len(patients) == expected["pressure_patients"], "Incorrect patient export")
    valid = stats.boolean(frame["tau_valid_eval"], "tau_valid_eval")
    for col in ("pred_sbp", "true_sbp", "pred_dbp", "true_dbp", "pred_map", "true_map",
                "pred_pp", "true_pp", "tau_pred", "tau_obs", "log_tau_pred", "tau_obs_log"):
        subset = frame.loc[valid] if col.startswith("tau_") or col == "log_tau_pred" else frame
        grouped = subset.groupby("subject_id", sort=True)[col].mean()
        actual = patients.loc[grouped.index, col + "_mean"].to_numpy(float)
        require(np.allclose(actual, grouped.to_numpy(float), rtol=1e-6, atol=2e-6),
                f"Patient means disagree with window export: {col}")
    return {**observed, "summary_sha256": sha256(summary_path), "window_sha256": sha256(directory / "window_metrics.csv"),
            "patient_sha256": sha256(patient_path), "cohort_hashes": summary.get("cohort_hashes")}, set(frame.subject_id.astype(str))


def pressure_figures(project, inference, split, out):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stats = module_file(project / SUPPORT / "evaluate_exports.py", "hipno_plot_checks")
    df = stats.read_frame(inference / "window_metrics.csv", split)
    patient = df.groupby("subject_id", sort=True)[[f"{kind}_{v}" for v in ("sbp", "dbp", "map", "pp")
                                                  for kind in ("pred", "true")]].mean()
    out.mkdir(parents=True, exist_ok=False)
    for kind in ("agreement", "bland_altman"):
        fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
        for row, (label, frame) in enumerate((("Window", df), ("Patient means", patient))):
            for col, variable in enumerate(("sbp", "dbp", "map", "pp")):
                pred = frame[f"pred_{variable}"].to_numpy(float)
                ref = frame[f"true_{variable}"].to_numpy(float)
                require(np.isfinite(pred).all() and np.isfinite(ref).all(), "Nonfinite plot inputs")
                diff = pred - ref
                ax = axes[row, col]
                if kind == "agreement":
                    x, y = ref, pred
                    lower, upper = min(x.min(), y.min()), max(x.max(), y.max())
                    pad = max((upper - lower) * .03, .1)
                    ax.plot([lower-pad, upper+pad], [lower-pad, upper+pad], "--", color="gray", linewidth=1)
                    ax.set_xlim(lower-pad, upper+pad); ax.set_ylim(lower-pad, upper+pad)
                    ax.set_xlabel("Reference (mmHg)"); ax.set_ylabel("Prediction (mmHg)")
                    ax.set_aspect("equal", adjustable="box")
                    annotation = f"MAE={np.abs(diff).mean():.3f} mmHg"
                else:
                    x, y = (pred + ref) / 2, diff
                    bias, sd = diff.mean(), diff.std(ddof=1)
                    for value, style in ((bias, "-"), (bias-1.96*sd, "--"), (bias+1.96*sd, "--")):
                        ax.axhline(value, linestyle=style, color="gray", linewidth=1)
                    ax.set_xlabel("Mean of prediction/reference (mmHg)")
                    ax.set_ylabel("Prediction - reference (mmHg)")
                    annotation = f"Bias={bias:.3f}; LoA [{bias-1.96*sd:.3f}, {bias+1.96*sd:.3f}]"
                if row == 0:
                    dots = ax.hexbin(x, y, gridsize=50, mincnt=1, bins="log", cmap="viridis", linewidths=0)
                    fig.colorbar(dots, ax=ax, label="Window count (log color scale)", shrink=.65)
                else:
                    ax.scatter(x, y, s=10, alpha=.6, linewidths=0)
                ax.set_title(f"{label}: {variable.upper()} (n={len(frame):,})\n{annotation}", fontsize=10)
        suffix = "Window LoA describe pooled differences; no repeated-measures adjustment." if kind == "bland_altman" else "All eligible observations included; no plot-based filtering."
        fig.suptitle(f"{split.capitalize()}: blended pressure\n{suffix}", fontsize=12)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"pressure_{kind}_{split}.{ext}", dpi=180)
        plt.close(fig)


def postprocess(project, root, split, run_id, seed, repetitions, bootstrap_seed):
    import numpy as np
    import pandas as pd
    spec = {"runs": [{"id": f"{run_id}_{split}", "seed": seed, "split": split,
                      "seed_evidence": "Verified checkpoint metadata; see checkpoint_audit.json",
                      "training_protocol_verified": False, "protocol_id": None,
                      "window_csv": f"inference/{split}/window_metrics.csv",
                      "cohort_label": f"Complete paper {split} NIBP-valid cohort; reference-valid tau subset",
                      "co_unavailable_reason": "CO was not requested in this evaluation"}],
            "comparisons": [], "seed_groups": []}
    spec_path = root / f"runs_{split}.json"
    write_json(spec_path, spec)
    command_run([sys.executable, "-u", "-B", project / SUPPORT / "evaluate_exports.py",
                 "--runs", spec_path, "--out", root / "statistics" / split,
                 "--bootstrap", repetitions, "--bootstrap-seed", bootstrap_seed], root / f"statistics_{split}.log")
    # Add the original mean-of-window waveform correlation and bias definitions.
    stats = module_file(project / SUPPORT / "evaluate_exports.py", "hipno_waveform_stats")
    df = stats.read_frame(root / "inference" / split / "window_metrics.csv", split)
    extra = []
    arrays = {}
    for col, name in (("abp_corr", "mean_window_pearson_r"), ("abp_bias", "mean_window_bias")):
        values = stats.numeric(df, col)  # A nonfinite value stops; it is never silently omitted.
        for level in ("window", "patient_balanced_windows"):
            ids, _, point, boot = stats.estimate(col, df[stats.KEYS], values, np.zeros(len(df)),
                                               level, repetitions, bootstrap_seed)
            # Bias recovers mean signed values; MAE would erase the sign.
            index = 3
            lo, hi, defined = stats.interval(boot[:, index])
            key = f"{run_id}_{split}__waveform__{level}__{name}"
            arrays[key] = boot[:, index]
            extra.append(dict(run=f"{run_id}_{split}", split=split, endpoint="waveform", level=level,
                              metric=name, estimate=point[index], ci_lower=lo, ci_upper=hi,
                              n_windows=len(df), n_patients=len(ids), bootstrap_replicates=repetitions,
                              defined_replicates=defined, bootstrap_key=key))
    pd.DataFrame(extra).to_csv(root / "statistics" / split / "waveform_additional_metrics.csv", index=False)
    np.savez_compressed(root / "statistics" / split / "waveform_additional_bootstrap.npz", **arrays)
    metrics = pd.concat([pd.read_csv(root / "statistics" / split / "metrics.csv"), pd.DataFrame(extra)], ignore_index=True)
    summary = json.loads((root / "inference" / split / "summary.json").read_text())
    for endpoint in ("sbp", "dbp", "map", "pp", "tau_seconds", "tau_log"):
        expected = (summary["tau"]["seconds" if endpoint == "tau_seconds" else "log_seconds"]
                    if endpoint.startswith("tau_") else summary["abp"][endpoint])
        for metric, source in (("mae", "mae"), ("rmse", "rmse"), ("pearson_r", "pearson"), ("bias", "bias")):
            row = metrics[(metrics.endpoint == endpoint) & (metrics.level == "window") & (metrics.metric == metric)]
            require(len(row) == 1, f"Missing/duplicated metric: {endpoint}/{metric}")
            value = row.estimate.iloc[0]
            matches = (metric == "pearson_r" and np.isnan(value)) if expected[source] is None else np.isclose(
                value, expected[source], rtol=1e-5, atol=2e-6)
            require(matches, f"Recomputed window metric differs from original summary: {endpoint}/{metric}")
    rows = []
    for (endpoint, level), frame in metrics.groupby(["endpoint", "level"], sort=False):
        row = dict(split=split, seed=seed, endpoint=endpoint, level=level,
                   n_windows=int(frame.n_windows.iloc[0]), n_patients=int(frame.n_patients.iloc[0]))
        for _, item in frame.iterrows():
            for source, suffix in (("estimate", ""), ("ci_lower", "_ci_lower"), ("ci_upper", "_ci_upper")):
                row[item.metric + suffix] = item[source]
        rows.append(row)
    pd.DataFrame(rows).to_csv(root / f"results_{split}.csv", index=False)
    command_run([sys.executable, "-u", "-B", project / "make_tau_consistency_validation.py",
                 "--eval_dir", root / "inference", "--out_dir", root / "figures" / "tau" / split,
                 "--splits", split], root / f"tau_figures_{split}.log")
    pressure_figures(project, root / "inference" / split, split, root / "figures" / "pressure" / split)
    write_json(root / f"SUCCESS_{split}.json", {"split": split, "finished_utc": timestamp(),
                                              "full_cohort": True, "bootstrap_replicates": repetitions})


def run(args):
    project, checkpoint, data_root = args.project.resolve(), args.checkpoint.resolve(), args.data_root.resolve()
    metadata = file_check(project, checkpoint, data_root, args.expected_seed, args.run_id, check_shards=True)
    require(args.bootstrap == 5000, "Full rows use 5000 patient bootstrap replicates; protocol is fixed")
    require(args.bootstrap_seed >= 0, "Invalid bootstrap seed")
    audit = preflight(project, checkpoint, args.expected_seed)
    import torch
    require(torch.cuda.is_available(), "CUDA is unavailable; no CPU/device substitution permitted")
    require(not args.out.exists(), f"Output directory exists; choose a fresh run id: {args.out}")
    require(os.environ.get("PINN_AMP_DTYPE") == "bfloat16", "PINN_AMP_DTYPE must be bfloat16")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "checkpoint_audit.json", audit)
    manifest = {"protocol": PROTOCOL, "started_utc": timestamp(), "checkpoint": str(checkpoint),
                "checkpoint_sha256": audit["checkpoint_sha256"], "seed": args.expected_seed,
                "run_id": args.run_id, "splits": list(SPLITS), "metadata": metadata,
                "source_sha256": {name: sha256(project / name) for name in REQUIRED},
                "bootstrap": {"replicates": args.bootstrap, "seed": args.bootstrap_seed,
                              "interval": "Patient cluster percentile 2.5%-97.5%"},
                "device": torch.cuda.get_device_name(0), "training_protocol_verified": False,
                "definitions": {"window": "Each eligible window contributes once.",
                                "patient_means": "Average prediction and reference separately within each patient, then compute agreement across patients.",
                                "patient_balanced_windows": "Give each patient equal total weight while retaining within-patient window errors.",
                                "tau_log": "Natural logarithm first, then average within patients for patient_means.",
                                "tau_log_of_patient_mean_seconds": "Average seconds within patients, then take the natural logarithm; distinct estimand.",
                                "waveform": "Mean per-window waveform metrics; patient_balanced_windows means average within patients first. No patient-mean waveform trace is reconstructed."},
                "caveats": ["Bootstrap CIs condition on this trained checkpoint; they are not cross-seed uncertainty.",
                            "Training metrics are in-sample.", "Drug interventions and CO are not evaluated.",
                            "Pressure plots use scalar SBP/DBP/MAP/PP; raw waveform traces are not exported."]}
    write_json(args.out / "execution_manifest.json", manifest)
    subjects = {}
    for split in SPLITS:
        out = args.out / "inference" / split
        command = [sys.executable, "-u", "-B", project / "evaluate_v9_tau.py", "--ckpt", checkpoint,
                   "--meta_csv", metadata[split]["path"], "--split", split, "--state", "ema", "--out_dir", out,
                   "--device", "cuda", "--batch_size", "16", "--num_workers", "0", "--max_steps", "0",
                   "--dt_units", "seconds", "--grid_points", "250", "--chunk_duration", "10", "--nx", "16",
                   "--hidden_dim", "256", "--latent_dim", "64", "--encoder_temporal_stride", "1",
                   "--abp_endpoint", "blend", "--nibp_mode", "valid_subset", "--require_tau_targets", "1",
                   "--amp", "1", "--arrow_use_threads", "0"]
        command_run(command, args.out / f"inference_{split}.log")
        require(sha256(checkpoint) == audit["checkpoint_sha256"], "Checkpoint changed while evaluating")
        verified, subjects[split] = verified_export(project, out, split, audit, metadata[split])
        write_json(args.out / f"export_audit_{split}.json", verified)
        if split == "training":
            require(not subjects["training"].intersection(subjects["test"]), "Patient overlap between training and test exports")
        postprocess(project, args.out, split, args.run_id, args.expected_seed, args.bootstrap, args.bootstrap_seed)
    require(sha256(checkpoint) == audit["checkpoint_sha256"], "Checkpoint changed during evaluation")
    for relative, digest in manifest["source_sha256"].items():
        require(sha256(project / relative) == digest, f"Source changed during evaluation: {relative}")
    write_json(args.out / "SUCCESS.json", {"protocol": PROTOCOL, "finished_utc": timestamp(), "splits": list(SPLITS)})
    print("COMPLETE", args.out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    inv = sub.add_parser("inventory", help="Read-only server checkpoint inventory")
    inv.add_argument("--project", type=Path, required=True)
    inv.add_argument("--inspect-checkpoints", action="store_true", help="Requires torch; safe weights_only metadata inspection")
    inv.add_argument("--max-depth", type=int, default=12)
    inv.add_argument("--max-files", type=int, default=200000)
    for name in ("check", "checkpoint-check", "run"):
        p = sub.add_parser(name)
        p.add_argument("--project", type=Path, required=True)
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--expected-seed", type=int, required=True)
        p.add_argument("--run-id", required=True)
        if name != "checkpoint-check":
            p.add_argument("--data-root", type=Path, required=True)
        if name == "run":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--bootstrap", type=int, default=5000)
            p.add_argument("--bootstrap-seed", type=int, default=20261001)
    args = parser.parse_args()
    if args.mode == "inventory":
        inventory(args)
    elif args.mode == "check":
        metadata = file_check(args.project.resolve(), args.checkpoint.resolve(), args.data_root.resolve(),
                              args.expected_seed, args.run_id)
        print(json.dumps({"file_check": "passed", "metadata": metadata,
                          "not_checked": ["Checkpoint seed/history/EMA", "Waveform shard contents", "CUDA"]}, indent=2))
    elif args.mode == "checkpoint-check":
        print(json.dumps(preflight(args.project.resolve(), args.checkpoint.resolve(), args.expected_seed), indent=2, allow_nan=False))
    else:
        run(args)


if __name__ == "__main__":
    main()
