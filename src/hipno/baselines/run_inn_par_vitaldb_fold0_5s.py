#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from hipno.baselines.baseline_views import export_baseline_view
from hipno.baselines.inn_par_launcher import (
    evaluate_inn_par_run,
    generate_inn_par_run,
    prepare_inn_par_run,
    train_inn_par_benchmark,
)
from hipno.baselines.manifest import (
    build_unified_manifest,
    manifest_summary_json,
    validate_unified_manifest,
)
from hipno.baselines.patient_metrics import compute_patient_metrics


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _require_file(path: str | Path, label: str) -> Path:
    resolved = _resolve(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {label}: {resolved}")
    return resolved


def _require_dir(path: str | Path, label: str) -> Path:
    resolved = _resolve(path)
    if not resolved.is_dir():
        raise FileNotFoundError(f"Missing {label}: {resolved}")
    return resolved


def _print_step(name: str, summary: dict[str, Any]) -> None:
    print(f"\n===== {name} =====", flush=True)
    print(manifest_summary_json(summary), flush=True)


def _validate_unified(path: Path, *, split: str) -> dict[str, Any]:
    summary = validate_unified_manifest(path)
    if not summary.get("valid", False):
        raise ValueError(
            f"Unified {split} manifest is invalid:\n"
            f"{json.dumps(summary, indent=2, sort_keys=True)}"
        )
    return summary


def _validate_5s_config(config_path: Path, *, target_fs_hz: float, window_sec: float, step_sec: float, signal_length: int) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_length = int(round(float(target_fs_hz) * float(window_sec)))
    if int(signal_length) != expected_length:
        raise ValueError(
            "INN-PAR 5 s benchmark requires signal_length == round(target_fs_hz * window_sec): "
            f"{signal_length} vs {expected_length}."
        )
    checks = {
        "target_fs_hz": (float(config["target_fs_hz"]), float(target_fs_hz)),
        "window_sec": (float(config["window_sec"]), float(window_sec)),
        "step_sec": (float(config["step_sec"]), float(step_sec)),
        "signal_length": (int(config["signal_length"]), int(signal_length)),
    }
    mismatches = {
        key: {"actual": actual, "expected": expected}
        for key, (actual, expected) in checks.items()
        if actual != expected
    }
    if mismatches:
        raise ValueError(
            "Prepared INN-PAR config does not match requested 5 s benchmark settings:\n"
            f"{json.dumps(mismatches, indent=2, sort_keys=True)}"
        )
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export 5 s VitalDB fold 0 INN-PAR windows, train INN-PAR on the train split, "
            "generate test predictions, and compute patient-level benchmark metrics."
        )
    )
    script_dir = Path(__file__).resolve().parents[3]
    parser.add_argument("--project-dir", default=str(script_dir))
    parser.add_argument("--vitaldb-root", default=os.getenv("VITALDB_ROOT") or os.getenv("VITALDB_DATA_ROOT"))
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--train-meta", default=None)
    parser.add_argument("--val-meta", default=None)
    parser.add_argument("--test-meta", default=None)
    parser.add_argument("--source", default="vitaldb")

    parser.add_argument("--run-root", default=None)
    parser.add_argument("--manifest-dir", default=None)
    parser.add_argument("--export-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--table-csv", default=None)
    parser.add_argument("--overwrite-table", action="store_true")

    parser.add_argument("--upstream-repo", default=None)
    parser.add_argument("--target-fs-hz", type=float, default=125.0)
    parser.add_argument("--window-sec", type=float, default=5.0)
    parser.add_argument("--step-sec", type=float, default=5.0)
    parser.add_argument("--signal-length", type=int, default=625)

    parser.add_argument("--max-step", type=int, default=500)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--test-batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1)

    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=2025)
    parser.add_argument("--patient-metrics-chunk-size", type=int, default=2048)
    parser.add_argument("--label", default="INN-PAR 5s VitalDB train")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    project_dir = _require_dir(args.project_dir, "project directory")
    upstream_repo = _require_dir(args.upstream_repo or project_dir / "INNPAR-PPG2ABP", "INN-PAR upstream repo")
    for name in ("network.py", "data.py", "losses.py", "utils.py"):
        _require_file(upstream_repo / name, f"INN-PAR {name}")

    fold_dir = f"fold_{int(args.fold_index):03d}"
    vitaldb_root = _resolve(args.vitaldb_root or project_dir / "data" / "vitaldb")
    default_meta_dir = vitaldb_root / "materialized_vitaldb_kfold" / "meta" / fold_dir
    train_meta = _require_file(args.train_meta or default_meta_dir / "training_meta.csv", "training metadata")
    val_meta = _require_file(args.val_meta or default_meta_dir / "validation_meta.csv", "validation metadata")
    test_meta = _require_file(args.test_meta or default_meta_dir / "testing_meta.csv", "testing metadata")

    run_root = _resolve(args.run_root or project_dir / "results" / "baselines" / "server_runs_vitaldb" / fold_dir)
    manifest_dir = _resolve(args.manifest_dir or run_root / "manifests")
    export_dir = _resolve(args.export_dir or run_root / "exports_inn_par_5s")
    run_name = args.run_name or f"inn_par_seed{int(args.seed)}_5s"
    run_dir = _resolve(run_root / run_name)
    table_csv = _resolve(args.table_csv or run_root / "patient_table_rows.csv")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "logs" / "baselines").mkdir(parents=True, exist_ok=True)

    unified_train = manifest_dir / "unified_train.csv"
    unified_val = manifest_dir / "unified_val.csv"
    unified_test = manifest_dir / "unified_test.csv"
    train_export = export_dir / "inn_par_train"
    val_export = export_dir / "inn_par_val"
    test_export = export_dir / "inn_par_test"

    print("===== INN-PAR VitalDB 5s fold run =====", flush=True)
    print(
        manifest_summary_json(
            {
                "project_dir": str(project_dir),
                "fold_dir": fold_dir,
                "train_meta": str(train_meta),
                "val_meta": str(val_meta),
                "test_meta": str(test_meta),
                "upstream_repo": str(upstream_repo),
                "run_dir": str(run_dir),
                "table_csv": str(table_csv),
                "target_fs_hz": float(args.target_fs_hz),
                "window_sec": float(args.window_sec),
                "step_sec": float(args.step_sec),
                "signal_length": int(args.signal_length),
                "device": args.device,
                "seed": int(args.seed),
            }
        ),
        flush=True,
    )

    summaries: dict[str, Any] = {}
    summaries["build_unified_train"] = build_unified_manifest(
        train_meta, unified_train, split="train", source=args.source
    )
    _print_step("build unified train", summaries["build_unified_train"])
    summaries["build_unified_val"] = build_unified_manifest(
        val_meta, unified_val, split="val", source=args.source
    )
    _print_step("build unified val", summaries["build_unified_val"])
    summaries["build_unified_test"] = build_unified_manifest(
        test_meta, unified_test, split="test", source=args.source
    )
    _print_step("build unified test", summaries["build_unified_test"])

    summaries["validate_unified_train"] = _validate_unified(unified_train, split="train")
    _print_step("validate unified train", summaries["validate_unified_train"])
    summaries["validate_unified_val"] = _validate_unified(unified_val, split="val")
    _print_step("validate unified val", summaries["validate_unified_val"])
    summaries["validate_unified_test"] = _validate_unified(unified_test, split="test")
    _print_step("validate unified test", summaries["validate_unified_test"])

    summaries["export_train"] = export_baseline_view(unified_train, "inn_par", train_export)
    _print_step("export INN-PAR train records", summaries["export_train"])
    summaries["export_val"] = export_baseline_view(unified_val, "inn_par", val_export)
    _print_step("export INN-PAR val records", summaries["export_val"])
    summaries["export_test"] = export_baseline_view(unified_test, "inn_par", test_export)
    _print_step("export INN-PAR test records", summaries["export_test"])

    summaries["prepare_5s"] = prepare_inn_par_run(
        [
            train_export / "export_manifest.csv",
            val_export / "export_manifest.csv",
            test_export / "export_manifest.csv",
        ],
        run_dir,
        target_fs_hz=float(args.target_fs_hz),
        window_sec=float(args.window_sec),
        step_sec=float(args.step_sec),
        signal_length=int(args.signal_length),
    )
    _print_step("prepare INN-PAR 5s memmaps", summaries["prepare_5s"])
    prepared_config = _validate_5s_config(
        run_dir / "prepared_data" / "inn_par_benchmark_config.json",
        target_fs_hz=float(args.target_fs_hz),
        window_sec=float(args.window_sec),
        step_sec=float(args.step_sec),
        signal_length=int(args.signal_length),
    )

    summaries["train"] = train_inn_par_benchmark(
        run_dir,
        upstream_repo,
        max_step=int(args.max_step),
        batch_size=int(args.train_batch_size),
        lr=float(args.lr),
        num_workers=int(args.num_workers),
        checkpoint_interval=int(args.checkpoint_interval),
        pin_memory=args.pin_memory,
        device=args.device,
        seed=int(args.seed),
    )
    _print_step("train INN-PAR", summaries["train"])

    summaries["generate"] = generate_inn_par_run(
        run_dir,
        upstream_repo,
        checkpoint_path=summaries["train"]["checkpoint"],
        batch_size=int(args.test_batch_size),
        num_workers=int(args.num_workers),
        pin_memory=args.pin_memory,
        device=args.device,
        seed=int(args.seed),
    )
    _print_step("generate INN-PAR test predictions", summaries["generate"])

    summaries["evaluate"] = evaluate_inn_par_run(run_dir)
    _print_step("evaluate INN-PAR run", summaries["evaluate"])

    metrics_json = run_dir / "metrics" / "patient_metrics.json"
    summaries["patient_metrics"] = compute_patient_metrics(
        run_dir,
        method="inn_par",
        method_label=args.label,
        output_json=metrics_json,
        output_csv=table_csv,
        overwrite_csv=bool(args.overwrite_table),
        n_bootstrap=int(args.bootstrap_samples),
        seed=int(args.bootstrap_seed),
        chunk_size=int(args.patient_metrics_chunk_size),
    )
    _print_step("patient metrics", summaries["patient_metrics"]["table_row"])

    pipeline_summary = {
        "run_dir": str(run_dir),
        "prepared_config": prepared_config,
        "train_summary": str(run_dir / "inn_par_train_summary.json"),
        "generation_summary": str(run_dir / "inn_par_generation_summary.json"),
        "evaluation_metrics": str(run_dir / "metrics" / "inn_par_metrics.json"),
        "patient_metrics": str(metrics_json),
        "table_csv": str(table_csv),
        "table_row": summaries["patient_metrics"]["table_row"],
    }
    pipeline_summary_path = run_dir / "inn_par_5s_pipeline_summary.json"
    pipeline_summary_path.write_text(
        json.dumps(pipeline_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _print_step("pipeline summary", pipeline_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
