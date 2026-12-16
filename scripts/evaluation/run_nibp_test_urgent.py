#!/usr/bin/env python3
"""Complete validation or test seed42 NIBP-loss comparison: tau and pressure.
Uses unchanged complete split metadata. Training-split inference is skipped;
existing training exports are not read or modified. No CO fitting or truncation.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import evaluate_exports as e
from evaluate_exports import require, sha256, json_write, KEYS

PROTOCOL_ID = "nibp_loss_validation_test_v2"
FULL_SHA = "eec163ad0b7e123704e260500331afe1e65ee8ba70481a378c9ea338e684c903"
ABLATION_SHA = "49235a06a2e6dd19fd46ace285faa3e03568168617203056bab84b6b86d8cdd6"
ENDPOINTS = ["tau_log", "tau_seconds", "map", "sbp", "dbp", "pp", "abp_mae", "abp_rmse"]
SCHEDULES = ["stage", "direct_alpha", "wk_delta_scale", "lr", "wave_w", "phys_w",
    "param_w", "distill_w", "co_sup_w", "cvp_w", "tau_dia_w", "tau_morph_w",
    "tau_morph_internal_w", "pv_anchor_w", "qscale_gauge_w"]
COUNTS_BY_SPLIT = {
    "test": dict(n_input_windows=165136, n_excluded_invalid_nibp=105897,
                 n_windows=59239, n_patients=498),
    "validation": dict(n_input_windows=163978, n_excluded_invalid_nibp=102004,
                       n_windows=61974, n_patients=495),
}
TAU_BY_SPLIT = {"test": (34869, 475), "validation": (37888, 474)}

def equal_value(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b

def validate_checkpoints(paths):
    import torch
    require(torch.cuda.is_available(), "CUDA unavailable; CPU substitution is not allowed.")
    require(torch.cuda.is_bf16_supported(), "Assigned GPU does not support BF16.")
    info, histories = {}, {}
    for name, p in paths.items():
        expected = FULL_SHA if name == "full" else ABLATION_SHA
        require(sha256(p) == expected, f"{name}: checkpoint hash differs from the audited file.")
        c = torch.load(p, map_location="cpu", weights_only=True)
        require(c.get("seed") == 42, f"{name}: expected seed 42.")
        require(c.get("best_model_metric") == "val_tau_log_mae", "Checkpoint selection rule differs.")
        require(c.get("architecture") == "training_v9_tau_slow_wk_routed", "Wrong architecture.")
        require(bool(c.get("ema_state")), f"{name}: EMA state absent.")
        h = c["history"]
        require(len(h["stage"]) == 140, f"{name}: expected 140 training blocks.")
        info[name] = {k: c.get(k) for k in ["seed", "best_epoch", "best_val_score",
            "best_model_metric", "architecture", "training_variant", "manifest_csv",
            "eval_manifest_csv", "slow_state_controls", "tau_morphology_loss"]}
        info[name].update(path=str(p), sha256=expected,
                         alpha=float(c["model_state"]["direct_blend_alpha"].item()))
        histories[name] = h
        del c
    require(all(x == 0 for x in histories["no_nibp"]["nibp_w"]), "NIBP loss is not always zero.")
    require(math.isclose(max(histories["full"]["nibp_w"]), .03, abs_tol=1e-10),
            "Full checkpoint does not have expected NIBP weight.")
    for key in SCHEDULES:
        a, b = histories["full"][key], histories["no_nibp"][key]
        require(len(a) == len(b) and all(equal_value(x, y) for x, y in zip(a, b)),
                f"Recorded schedule differs: {key}")
    return info

def evaluator_command(project, checkpoint, meta, out, split):
    return [sys.executable, "-u", "-B", str(project / "evaluate_v9_tau.py"),
        "--ckpt", str(checkpoint), "--meta_csv", str(meta), "--split", split,
        "--state", "ema", "--out_dir", str(out), "--device", "cuda",
        "--batch_size", "16", "--num_workers", "0", "--max_steps", "0",
        "--dt_units", "seconds", "--grid_points", "250", "--chunk_duration", "10",
        "--nx", "16", "--hidden_dim", "256", "--latent_dim", "64",
        "--encoder_temporal_stride", "1", "--abp_endpoint", "blend",
        "--nibp_mode", "valid_subset", "--require_tau_targets", "1",
        "--amp", "1", "--arrow_use_threads", "0"]


def run_command(command, log, project):
    print("COMMAND", json.dumps(command), "LOG", str(log), flush=True)
    started = time.monotonic()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               PINN_DT_UNITS="seconds", PINN_AMP_DTYPE="bfloat16")
    with log.open("x") as f:
        subprocess.run(command, cwd=project, env=env, stdout=f,
                       stderr=subprocess.STDOUT, check=True)
    return round(time.monotonic() - started, 3)

def validate_export(directory, name, meta_sha, checkpoint, split):
    counts = COUNTS_BY_SPLIT[split]
    tau_windows, tau_patients = TAU_BY_SPLIT[split]
    summary_path, csv = directory / "summary.json", directory / "window_metrics.csv"
    require(summary_path.is_file() and csv.is_file(), f"Incomplete export: {directory}")
    s = json.loads(summary_path.read_text())
    wanted = dict(checkpoint_sha256=FULL_SHA if name == "full" else ABLATION_SHA,
                  meta_csv_sha256=meta_sha, checkpoint_state="ema", split=split,
                  abp_endpoint="blend", dt_units="seconds", nibp_mode="valid_subset",
                  require_tau_targets=True, max_steps=0, batch_size=16, num_workers=0,
                  **counts)
    for key, value in wanted.items():
        require(s.get(key) == value, f"{name}: summary {key}={s.get(key)!r}, expected {value!r}")
    runtime = dict(device="cuda", amp_enabled=True, amp_dtype="torch.bfloat16",
        grid_points=250, chunk_duration=10., nx=16, hidden_dim=256, latent_dim=64,
        encoder_temporal_stride=1, dense_valid_subset_batching=True)
    for key, value in runtime.items():
        require(s.get("runtime", {}).get(key) == value, f"{name}: runtime mismatch for {key}")
    df = e.read_frame(csv, split)
    require(len(df) == counts["n_windows"] and df.subject_id.nunique() == counts["n_patients"],
            f"{name}: full pressure cohort is incomplete or changed.")
    for key, value in [("checkpoint_sha256", wanted["checkpoint_sha256"]),
                       ("meta_csv_sha256", meta_sha), ("checkpoint_state", "ema"),
                       ("abp_endpoint", "blend")]:
        require(key in df and df[key].eq(value).all(), f"{name}: CSV provenance mismatch: {key}")
    require(df.checkpoint.eq(str(checkpoint)).all(), f"{name}: checkpoint path mismatch.")
    valid = e.boolean(df.tau_valid_eval, "tau_valid_eval")
    require(int(valid.sum()) == tau_windows and df.loc[valid, "subject_id"].nunique() == tau_patients,
            f"{name}: full tau cohort is incomplete or changed.")
    require(s.get("tau", {}).get("n") == tau_windows, f"{name}: tau summary count mismatch.")
    return df, dict(csv=str(csv), csv_sha256=sha256(csv), summary=str(summary_path),
                    summary_sha256=sha256(summary_path))

def verify_cached_source(directory, project, checkpoint, meta, split):
    # The earlier 8-step runner records training, validation, test in that order.
    command_index = {"validation": 1, "test": 2}[split]
    manifest = directory.parent.parent / "execution_manifest.json"
    require(manifest.is_file(), f"{split} cache has no execution_manifest.json.")
    m = json.loads(manifest.read_text())
    require(int(m.get("completed_steps", 0)) >= command_index + 1,
            f"Cached {split} inference has no completed-step record.")
    recorded = {x["path"]: x["sha256"] for x in m.get("code", [])}
    for filename in ["evaluate_v9_tau.py", "training_v9_tauA.py", "training_v9_core.py",
                     "dataset_vitaldb4.py", "v9a_inference.py"]:
        source = project / filename
        require(recorded.get(str(source.resolve())) == sha256(source),
                f"Cached inference code differs or was not recorded: {source.name}")
    commands = m.get("commands", [])
    require(len(commands) > command_index, f"Cached {split} command missing.")
    command = commands[command_index]
    require(str(project / "evaluate_v9_tau.py") in command, "Cached evaluator path differs.")
    require(command.count("--out_dir") == 1 and
            Path(command[command.index("--out_dir") + 1]).resolve() == directory.resolve(),
            "Cache directory does not match its recorded inference command.")
    require(command.count("--meta_csv") == 1, "Cached metadata argument missing.")
    cached_meta = Path(command[command.index("--meta_csv") + 1])
    require(cached_meta.is_file() and sha256(cached_meta) == sha256(meta),
            f"Cached metadata content differs from the complete {split} metadata.")
    settings = {"--ckpt": str(checkpoint), "--split": split,
        "--state": "ema", "--device": "cuda", "--batch_size": "16", "--num_workers": "0",
        "--max_steps": "0", "--dt_units": "seconds", "--grid_points": "250",
        "--chunk_duration": "10", "--nx": "16", "--hidden_dim": "256", "--latent_dim": "64",
        "--encoder_temporal_stride": "1", "--abp_endpoint": "blend",
        "--nibp_mode": "valid_subset", "--require_tau_targets": "1", "--amp": "1",
        "--arrow_use_threads": "0"}
    for flag, value in settings.items():
        require(command.count(flag) == 1 and command[command.index(flag)+1] == value,
                f"Cached inference command differs: {flag}")
    return dict(path=str(manifest), sha256=sha256(manifest))

def validate_pair(full, ablated):
    e.aligned(full, ablated, "Complete-split paired comparison")
    for key in ["true_sbp", "true_dbp", "true_map", "true_pp"]:
        e.same_reference(e.numeric(full, key), e.numeric(ablated, key), key)
    a, b = e.boolean(full.tau_valid_eval, "full tau mask"), e.boolean(ablated.tau_valid_eval, "no_nibp tau mask")
    require(np.array_equal(a, b), "Tau eligibility differs between models.")
    e.same_reference(full.loc[a, "tau_obs"].to_numpy(float),
                     ablated.loc[b, "tau_obs"].to_numpy(float), "Tau reference")

def statistics(out, exports, split):
    counts = COUNTS_BY_SPLIT[split]
    tau_windows, tau_patients = TAU_BY_SPLIT[split]
    stats = out / "statistics"
    require(not stats.exists(), "Statistics output already exists.")
    runs, caches, rows, arrays = {}, {}, [], {}
    specs = []
    for name in ["full", "no_nibp"]:
        spec = dict(id=name, seed=42, split=split, window_csv=exports[name]["csv"],
            training_protocol_verified=False, seed_evidence="Checkpoint SHA256 and saved schedules checked.",
            cohort_label=f"Complete original fold000 NIBP-valid {split} reconstruction cohort; tau-valid subset",
            co_unavailable_reason="CO is not part of this experiment.")
        specs.append(spec)
        print("STATISTICS", name, "5000 patient-clustered bootstrap replicates", flush=True)
        runs[name] = e.load_run(spec, out)
        r, a, cache = e.evaluate_run(runs[name], 5000, 20261001)
        rows.extend(r); arrays.update(a); caches[name] = cache
    comparison = dict(id="no_nibp_minus_full", left="full", right="no_nibp",
        endpoints=ENDPOINTS, design_note=f"Complete {split} seed42 retraining comparison. Only NIBP loss is intended removed; NIBP input retained. Historical full launch environment not completely recorded.")
    paired, a = e.compare(comparison, runs, caches)
    arrays.update(a)
    # Additional explicitly defined patient-mean-then-log estimand. The shared
    # engine has already computed it with the same patient bootstrap draws.
    endpoint, level = "tau_log_of_patient_mean_seconds", "patient_means"
    left, right = caches["full"][endpoint, level], caches["no_nibp"][endpoint, level]
    e.aligned(left[4], right[4], endpoint)
    e.same_reference(left[6], right[6], endpoint)
    require(np.array_equal(left[0], right[0]) and left[1] == right[1],
            "Patient-mean-then-log bootstrap identities differ.")
    for j, metric in enumerate(left[1]):
        delta = right[3][:, j] - left[3][:, j]
        lo, hi, defined = e.interval(delta)
        key = f"no_nibp_minus_full__{endpoint}__{level}__{metric}"
        arrays[key] = delta
        paired.append(dict(comparison="no_nibp_minus_full", left="full", right="no_nibp",
            left_endpoint=endpoint, right_endpoint=endpoint, level=level, metric=metric,
            difference_right_minus_left=right[2][j]-left[2][j], ci_lower=lo, ci_upper=hi,
            n_patients=len(left[0]), n_windows=len(left[4]), defined_replicates=defined,
            design_note=comparison["design_note"], bootstrap_key=key))
    stats.mkdir()
    metrics = pd.DataFrame(rows)
    metrics.to_csv(stats / "metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(stats / "paired_differences.csv", index=False)
    np.savez_compressed(stats / "bootstrap_replicates.npz", **arrays)
    json_write(stats / "runs.json", dict(runs=specs, comparisons=[comparison],
        additional_paired_endpoint=endpoint, seed_groups=[]))
    json_write(stats / "audit.json", dict(bootstrap_replicates=5000, bootstrap_seed=20261001,
        interval="patient-clustered paired percentile 2.5%-97.5%",
        runs=[runs[n]["audit"] for n in ["full", "no_nibp"]],
        statistics_source_sha256=sha256(e.__file__),
        limitation="Conditions on these two trained checkpoints; no training-seed uncertainty."))
    table = []
    for d in paired:
        ep = "waveform" if d["left_endpoint"].startswith("abp_") else d["left_endpoint"]
        selected = metrics[(metrics.endpoint == ep) & (metrics.level == d["level"]) &
                           (metrics.metric == d["metric"])]
        require(len(selected) == 2, "Incomplete comparison table.")
        row = dict(endpoint=ep, level=d["level"], metric=d["metric"],
                   n_windows=d["n_windows"], n_patients=d["n_patients"])
        for name in ["full", "no_nibp"]:
            value = selected[selected.run == name].iloc[0]
            row.update({name:value.estimate, name+"_ci_lower":value.ci_lower,
                        name+"_ci_upper":value.ci_upper})
        row.update(delta_no_nibp_minus_full=d["difference_right_minus_left"],
                   delta_ci_lower=d["ci_lower"], delta_ci_upper=d["ci_upper"])
        table.append(row)
    frame = pd.DataFrame(table)
    frame.to_csv(out / "paired_table.csv", index=False)
    text = (
        f"COMPLETE {split.upper()} NIBP-LOSS ABLATION: SEED 42\n"
        f"Pressure: {counts['n_windows']} windows / {counts['n_patients']} patients. "
        f"Tau: {tau_windows} windows / {tau_patients} patients.\n"
        f"All {counts['n_input_windows']} original {split} input windows read/processed before the original eligibility filters.\n"
        "Training inference skipped; existing training exports untouched.\n"
        "Validation is the model-selection split; only test is held-out evaluation.\n"
        "No patient sampling, no max_steps truncation, no partial-cohort result.\n"
        "Delta = no_nibp minus full; positive error delta means higher error without NIBP loss.\n"
        "5000 paired patient-clustered bootstrap replicates; fixed trained models.\n"
        "window: each window equally weighted. patient_balanced_windows: each patient equally weighted.\n"
        "patient_means: first form each patient's prediction and reference means, then calculate metrics.\n"
        "tau_log/patient_means: mean of window logs.\n"
        "tau_log_of_patient_mean_seconds/patient_means: log of the patient mean in seconds.\n"
        "Waveform MAE/RMSE rows are means of per-window errors, not errors of patient mean waveforms.\n"
        "Only seed42; no CO; tau reference remains a pressure-derived proxy.\n\n"
        + frame.to_string(index=False) + "\n")
    (out / "RESULTS.txt").write_text(text)
    print("COMPLETE_SPLIT_RESULTS", split, str(out / "RESULTS.txt"), flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], required=True)
    p.add_argument("--full-checkpoint", type=Path, required=True)
    p.add_argument("--ablation-checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--full-cache-dir", type=Path,
                   help="Reuse a completed, strictly verified full-model export for --split.")
    args = p.parse_args()
    split = args.split
    counts = COUNTS_BY_SPLIT[split]
    tau_windows, tau_patients = TAU_BY_SPLIT[split]
    project, meta, out = args.project.resolve(), args.meta.resolve(), args.out.resolve()
    paths = dict(full=args.full_checkpoint.resolve(), no_nibp=args.ablation_checkpoint.resolve())
    require(not out.exists(), f"Refusing to overwrite output: {out}")
    for f in [meta, *paths.values(), project / "evaluate_v9_tau.py"]:
        require(f.is_file(), f"Missing input: {f}")
    source = (project / "evaluate_v9_tau.py").read_text()
    require("--require_tau_targets" in source and '"checkpoint_sha256": checkpoint_sha256' in source,
            "Original evaluator is incompatible; check its version before running.")
    meta_sha = sha256(meta)
    md = pd.read_csv(meta)
    require("n_selected_windows" in md and
            pd.to_numeric(md.n_selected_windows, errors="raise").sum() == counts["n_input_windows"],
            f"Input is not the expected complete {split} metadata.")
    checkpoint_info = validate_checkpoints(paths)
    exports, cached_frame = {}, None
    cache_source = None
    if args.full_cache_dir:
        cache_dir = args.full_cache_dir.resolve()
        # An explicitly supplied cache that fails validation stops the job.
        # It is never replaced silently with a different source or smaller cohort.
        cache_source = verify_cached_source(cache_dir, project, paths["full"], meta, split)
        cached_frame, exports["full"] = validate_export(cache_dir, "full", meta_sha, paths["full"], split)
        print("REUSING_VERIFIED_COMPLETE_SPLIT", split, "full", str(cache_dir), flush=True)
    out.mkdir(parents=True)
    audit = dict(protocol=PROTOCOL_ID, status="running", scope=f"complete original {split} only; training inference skipped",
        checkpoint_info=checkpoint_info, meta=dict(path=str(meta), sha256=meta_sha),
        expected_pressure_counts=counts, expected_tau_windows=tau_windows,
        expected_tau_patients=tau_patients, bootstrap_replicates=5000,
        cache_source=cache_source, exports=exports, completed_inference=[],
        source=[dict(path=str(f), sha256=sha256(f)) for f in
                sorted(set(project.glob("*.py")) | {Path(__file__).resolve(), Path(e.__file__).resolve()})])
    json_write(out / "audit.json", audit)
    started = time.monotonic()
    try:
        frames = {} if cached_frame is None else {"full": cached_frame}
        for name in ["no_nibp", "full"]:
            if name in frames:
                continue
            target = out / "inference" / name
            command = evaluator_command(project, paths[name], meta, target, split)
            print("COMPLETE_SPLIT_INFERENCE", split, name, "max_steps=0; training skipped", flush=True)
            duration = run_command(command, out / f"{name}_inference.log", project)
            frames[name], exports[name] = validate_export(target, name, meta_sha, paths[name], split)
            audit["completed_inference"].append(dict(model=name, elapsed_seconds=duration))
            json_write(out / "audit.json", audit)
        require(sha256(meta) == meta_sha, f"{split} metadata changed during evaluation.")
        for item in exports.values():
            require(sha256(item["csv"]) == item["csv_sha256"], "Prediction export changed during evaluation.")
        for item in audit["source"]:
            require(sha256(item["path"]) == item["sha256"], "Evaluation code changed during this job.")
        validate_pair(frames["full"], frames["no_nibp"])
        statistics(out, exports, split)
        audit["status"] = "complete"
        (out / "SUCCESS").write_text(f"Complete {split} paired evaluation and 5000-replicate statistics.\n")
    except BaseException as exc:
        audit.update(status="incomplete", error=str(exc))
        raise
    finally:
        audit["elapsed_seconds"] = round(time.monotonic() - started, 3)
        json_write(out / "audit.json", audit)
    print("COMPLETE", str(out), flush=True)

if __name__ == "__main__":
    main()
