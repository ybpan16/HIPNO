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


def plan(args):
    project, out = args.project.resolve(), args.out.resolve()
    checkpoint, meta, ehr = args.checkpoint.resolve(), args.meta_dir.resolve(), args.ehr_csv.resolve()
    require(not out.exists(), "Output directory already exists; refuse to mix results")
    require(args.batch_size > 0 and args.num_workers >= 0, "Invalid loader settings")
    require(args.bootstrap >= 2, "Need at least two bootstrap replicates")
    require(args.device == "cuda" or args.amp == 0, "CPU/MPS inference requires --amp 0")
    scripts = [project / n for n in ["evaluate_v9_tau.py", "attach_vitaldb_co_labels.py", "co_calibration.py"]]
    # Explicitly check the root-module implementation and its direct local imports.
    dependencies = [project / n for n in ["training_v9_core.py", "training_v9_tauA.py",
                                           "dataset_vitaldb4.py", "v9a_inference.py"]]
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
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--meta-dir", type=Path, required=True)
    p.add_argument("--ehr-csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--expected-seed", type=int, required=True)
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
    # Hash all root Python modules, including helpers used by the upstream code.
    # This records the implementation actually present; it does not certify that
    # the source equals the version used to train a historical checkpoint.
    code = sorted(set(code) | set(args.project.glob("*.py")) |
                  set(Path(__file__).parent.glob("*.py")))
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
