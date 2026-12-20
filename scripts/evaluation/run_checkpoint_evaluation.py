#!/usr/bin/env python3
"""Plan or run one v9 checkpoint's pressure/tau and matched-HR CO evaluation.

No training, checkpoint selection, SSH, source modification, or fallback evaluator.
The default only prints the proposed commands. --execute runs them.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from evaluate_exports import json_write, require, sha256


CHECKPOINTS = {
    "full_seed42": (42, "runs/full_seed_42/run_seed_42_v9_A_nibp_fold_00_rerun_seed0_best.pt"),
    **{f"full_seed{i}": (i, f"runs/full_seeds_05/run_seed_{i:02d}_v9_A_fold000_full_best.pt")
       for i in range(6)},
    "no_direct_tau_seed42": (
        42, "runs/no_direct_tau_loss_seed/run_seed_42_v9_A_nibp_fold_00_no_direct_tau_seed42_job1591_best.pt"),
    "no_distillation_seed42": (
        42, "runs/no_distillation_loss_seed/run_seed_42_v9_A_nibp_fold_00_no_distillation_seed42_job1590_best.pt"),
    "no_nibp_loss_seed42": (
        42, "runs/no_nibp_loss_seed/run_seed_42_v9_A_nibp_fold_00_no_nibp_loss_job1582_best.pt"),
}


def resolve_checkpoint(args):
    if args.run_id not in CHECKPOINTS:
        require(args.checkpoint is not None and args.expected_seed is not None,
                "Custom run IDs require both --checkpoint and --expected-seed")
        return args.checkpoint.resolve(), args.expected_seed

    seed, relative_path = CHECKPOINTS[args.run_id]
    checkpoint = (args.project / relative_path).resolve()
    require(args.checkpoint is None or args.checkpoint.resolve() == checkpoint,
            f"--checkpoint does not match {args.run_id}: expected {checkpoint}")
    require(args.expected_seed is None or args.expected_seed == seed,
            f"--expected-seed does not match {args.run_id}: expected {seed}")
    return checkpoint, seed


def plan(args):
    project, out = args.project.resolve(), args.out.resolve()
    checkpoint, meta, ehr = args.checkpoint.resolve(), args.meta_dir.resolve(), args.ehr_csv.resolve()
    require(not out.exists(), "Output directory already exists; refuse to mix results")
    require(args.batch_size > 0 and args.num_workers >= 0, "Invalid loader settings")
    require(args.bootstrap >= 2, "Need at least two bootstrap replicates")
    require(args.device == "cuda" or args.amp == 0, "CPU/MPS inference requires --amp 0")
    package = project / "src" / "hipno"
    scripts = [package / "evaluation/evaluate_v9_tau.py", package / "data/attach_vitaldb_co_labels.py",
               package / "calibration/co_calibration.py"]
    dependencies = [package / "models/training_v9_core.py", package / "models/training_v9_tauA.py",
                    package / "data/dataset_vitaldb4.py", package / "evaluation/v9a_inference.py"]
    inputs = [checkpoint, ehr] + [meta / (s + "_meta.csv") for s in
                                 ["training", "validation", "testing"]]
    for p in scripts + dependencies + inputs:
        require(p.is_file(), f"Required file is missing: {p}")
    require("paper_co_abcde_v1" in scripts[2].read_text(),
            "co_calibration.py is not the expected matched-HR A-E implementation")
    commands = []
    py = [sys.executable, "-B"]
    for split, meta_name in [("training", "training"), ("validation", "validation"), ("test", "testing")]:
        commands.append(py + [str(scripts[0]), "--ckpt", str(checkpoint), "--meta_csv",
            str(meta / (meta_name + "_meta.csv")), "--split", split, "--state", args.state,
            "--out_dir", str(out / "inference" / split), "--device", args.device,
            "--batch_size", str(args.batch_size), "--num_workers", str(args.num_workers),
            "--max_steps", "0", "--dt_units", args.dt_units, "--grid_points", "250",
            "--chunk_duration", "10", "--nx", "16", "--hidden_dim", "256", "--latent_dim", "64",
            "--encoder_temporal_stride", "1", "--abp_endpoint", "blend",
            "--nibp_mode", "valid_subset", "--require_tau_targets", "1", "--amp", str(args.amp),
            "--arrow_use_threads", "0"])
    for split, meta_name in [("training", "training"), ("validation", "validation"), ("test", "testing")]:
        commands.append(py + [str(scripts[1]), "--window_csv",
            str(out / "inference" / split / "window_metrics.csv"), "--meta_csv",
            str(meta / (meta_name + "_meta.csv")), "--checkpoint_path", str(checkpoint),
            "--out_csv", str(out / "co_labels" / (split + "_window_metrics.csv"))])
    commands.append(py + [str(scripts[2]), "--train_csv", str(out / "co_labels/training_window_metrics.csv"),
        "--eval_csv", "validation=" + str(out / "co_labels/validation_window_metrics.csv"),
        "--eval_csv", "test=" + str(out / "co_labels/test_window_metrics.csv"),
        "--ehr_csv", str(ehr), "--device_column", "co_label_source",
        "--alphas", "0,0.001,0.01,0.1,1,10,100", "--huber_alphas", "0.001,0.01,0.1,1,10,100",
        "--huber_epsilons", "1.35,1.5,2", "--cv_folds", "5", "--out_dir", str(out / "co")])
    commands.append(py + [str(Path(__file__).with_name("evaluate_exports.py").resolve()),
        "--runs", str(out / "runs.json"), "--out", str(out / "statistics"),
        "--bootstrap", str(args.bootstrap), "--bootstrap-seed", str(args.bootstrap_seed)])
    return commands, scripts + dependencies, inputs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2],
                   help="HIPNO repository root (default: this checkout)")
    p.add_argument("--checkpoint", type=Path, help="Manual checkpoint path for a custom run ID")
    p.add_argument("--meta-dir", type=Path, required=True)
    p.add_argument("--ehr-csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run-id", required=True,
                   help="Packaged run ID (" + ", ".join(CHECKPOINTS) +
                        ") or a custom ID with --checkpoint and --expected-seed")
    p.add_argument("--expected-seed", type=int, help="Required for custom run IDs")
    p.add_argument("--state", choices=["ema", "model"], default="ema")
    p.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    p.add_argument("--dt-units", choices=["seconds", "hz"], required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", choices=[0, 1], type=int, default=1)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--bootstrap-seed", type=int, default=20261001)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    import re
    require(re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id) is not None, "Unsafe run id")
    args.checkpoint, args.expected_seed = resolve_checkpoint(args)
    commands, code, inputs = plan(args)
    for i, cmd in enumerate(commands, 1):
        print(f"STEP {i}: {shlex.join(cmd)}", flush=True)
    if not args.execute:
        print("PLAN ONLY: files_written=0; add --execute to run.")
        return
    import torch
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    require(isinstance(checkpoint, dict), "Checkpoint does not contain a metadata dictionary")
    require(checkpoint.get("seed") == args.expected_seed, "Checkpoint seed does not match --expected-seed")
    metadata = {k: checkpoint.get(k) for k in ["seed", "best_epoch", "best_val_score",
                "best_model_metric", "architecture", "training_variant", "train_mode",
                "ablation_controls", "slow_state_controls", "tau_morphology_loss",
                "manifest_csv", "eval_manifest_csv"]}
    del checkpoint
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "co_labels").mkdir()
    # Record the packaged modules and the two evaluation entry files.
    runner = Path(__file__).resolve()
    code = sorted(set(code) | {runner, runner.with_name("evaluate_exports.py")})
    manifest = {"status": "running", "checkpoint_metadata": metadata, "commands": commands,
        "inputs": [{"path": str(f.resolve()), "sha256": sha256(f)} for f in inputs],
        "code": [{"path": str(f.resolve()), "sha256": sha256(f)} for f in code],
        "options": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    json_write(args.out / "execution_manifest.json", manifest)
    runs = []
    for split in ["validation", "test"]:
        runs.append(dict(id=args.run_id + "_" + split, seed=args.expected_seed, split=split,
            seed_evidence="weights_only checkpoint metadata, recorded in execution_manifest.json",
            training_protocol_verified=False, protocol_id=None,
            cohort_label="NIBP-valid reconstruction; tau-valid subset; matched-HR CO shared A-E subset",
            window_csv=f"inference/{split}/window_metrics.csv", co_summary="co/summary.json",
            co_csv=f"co/{split}_calibrated_window_predictions.csv"))
    json_write(args.out / "runs.json", dict(runs=runs, comparisons=[], seed_groups=[]))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    src = str(args.project.resolve() / "src")
    pythonpath = env.get("PYTHONPATH", "")
    if pythonpath.partition(os.pathsep)[0] != src:
        env["PYTHONPATH"] = src + os.pathsep + pythonpath if pythonpath else src
    try:
        for i, command in enumerate(commands, 1):
            print(f"RUNNING STEP {i}/{len(commands)}", flush=True)
            with (args.out / f"step_{i:02d}.log").open("x") as log:
                subprocess.run(command, cwd=args.project, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            manifest["completed_steps"] = i
            json_write(args.out / "execution_manifest.json", manifest)
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        json_write(args.out / "execution_manifest.json", manifest)
        raise
    manifest["status"] = "complete"
    json_write(args.out / "execution_manifest.json", manifest)
    print("COMPLETE", args.out.resolve())


if __name__ == "__main__":
    main()
