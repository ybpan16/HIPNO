"""Launch one isolated, explicitly configured v9-A ablation training run."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

from hipno.training.ablation_controls import VARIANT_DISABLED, resolve_controls


EXPECTED_WINDOWS = {"training": 616385, "validation": 163978, "testing": 165136}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_file(path: Path) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Required nonempty file is missing: {path}")
    return path


def load_config(project: Path, variant: str) -> tuple[dict[str, str], Path]:
    config = require_file(project / "configs/training/ablations" / f"{variant}.sh")
    # Do not inherit a previous experiment's PINN_* settings.
    clean = {k: v for k, v in os.environ.items() if not k.startswith("PINN_")}
    clean["PROJECT_DIR"] = str(project)
    result = subprocess.run(
        ["bash", "-c", 'set -euo pipefail; source "$1"; env -0', "config", str(config)],
        env=clean, check=True, stdout=subprocess.PIPE,
    )
    env = {}
    for item in result.stdout.split(b"\0"):
        if item:
            key, value = item.split(b"=", 1)
            env[os.fsdecode(key)] = os.fsdecode(value)
    if env.get("PINN_ABLATION_VARIANT") != variant:
        raise ValueError("Requested ablation and sourced configuration disagree.")
    resolve_controls(env)
    return env, config


def metadata_check(path: Path, expected_windows: int) -> dict:
    require_file(path)
    total = 0
    shards = set()
    first = None
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"parquet", "fs", "n_selected_windows", "n_rows"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"Materialized metadata schema is invalid: {path}")
        for number, row in enumerate(reader, 2):
            if None in row or any(row.get(k) is None or not row[k].strip() for k in required):
                raise ValueError(f"Incomplete metadata row {number}: {path}")
            windows = int(row["n_selected_windows"])
            fs = float(row["fs"])
            if windows <= 0 or int(row["n_rows"]) <= 0 or not math.isfinite(fs) or fs <= 1:
                raise ValueError(f"Invalid metadata values on row {number}: {path}")
            shard = Path(row["parquet"])
            if not shard.is_absolute():
                shard = path.parent / shard
            shard = require_file(shard.resolve())
            if shard in shards:
                raise ValueError(f"Duplicate shard in metadata: {shard}")
            shards.add(shard)
            first = first or shard
            total += windows
    if total != expected_windows:
        raise ValueError(f"{path}: expected {expected_windows} windows, found {total}.")
    return {"windows": total, "shards": len(shards), "first_shard": str(first), "sha256": digest(path)}


def selected_check(path: Path) -> dict:
    """Reject truncated exports and verify full split sizes and patient separation."""
    require_file(path)
    counts = {name: 0 for name in EXPECTED_WINDOWS}
    subjects = {name: set() for name in counts}
    keys = set()
    identities = []
    required = {"split", "subject_id", "clean_window_id", "waveform_qc_pass"}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"Selected-window schema is invalid: {path}")
        for number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Truncated or malformed selected-window row {number}: {path}")
            split = {"test": "testing", "train": "training"}.get(row["split"], row["split"])
            if split not in counts:
                raise ValueError(f"Invalid split on row {number}: {row['split']!r}")
            subject = row["subject_id"].strip()
            subject = re.sub(r"^(-?\d+)\.0$", r"\1", subject)
            key = row["clean_window_id"].strip()
            if not subject or subject.lower() in {"nan", "none"} or not key or key in keys:
                raise ValueError(f"Missing patient/key or duplicate window on row {number}.")
            if row["waveform_qc_pass"].strip().lower() not in {"true", "1", "1.0"}:
                raise ValueError(f"Selected window does not pass waveform QC on row {number}.")
            keys.add(key)
            identities.append(f"{split}|{subject}|{key}")
            counts[split] += 1
            subjects[split].add(subject)
    if counts != EXPECTED_WINDOWS:
        raise ValueError(f"Selected-window counts differ: expected {EXPECTED_WINDOWS}, found {counts}.")
    names = list(subjects)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if subjects[left] & subjects[right]:
                raise ValueError(f"Patients overlap between {left} and {right}.")
    identity_hash = hashlib.sha256("\n".join(sorted(identities)).encode()).hexdigest()
    return {"windows": counts, "patients": {k: len(v) for k, v in subjects.items()},
            "window_identity_sha256": identity_hash, "sha256": digest(path)}


def preflight(env: dict[str, str], require_cuda: bool) -> dict:
    import pyarrow.parquet as pq
    import torch
    from hipno.ablations.models import training_v9_tauA  # validates training imports

    checks = {}
    for split, variable in [("training", "PINN_TRAINING_META_CSV"), ("validation", "PINN_VALIDATION_META_CSV")]:
        checks[split] = metadata_check(Path(env[variable]), EXPECTED_WINDOWS[split])
        shard = Path(checks[split]["first_shard"])
        required = {"II", "PLETH", "ABP", "timestamp", "clean_window_order", "subject_id", "record_id", "hadm_id",
                    "nibp_valid", "nibp_sbp_label", "nibp_dbp_label", "nibp_map_label", "nearest_nibp_delta_sec"}
        names = set(pq.ParquetFile(shard).schema_arrow.names)
        if not required <= names:
            raise ValueError(f"Required training columns missing in {shard}: {sorted(required - names)}")
    checks["selected_windows"] = selected_check(Path(env["PINN_SELECTED_WINDOWS_CSV"]))
    manifest = require_file(Path(env["PINN_MATERIALIZED_WINDOWS_MANIFEST"]))
    checks["materialized_manifest"] = selected_check(manifest)
    if checks["materialized_manifest"]["window_identity_sha256"] != checks["selected_windows"]["window_identity_sha256"]:
        raise ValueError("Selected and materialized manifests contain different split/patient/window identities.")
    cache = require_file(Path(env["PINN_TAU_MORPH_SEGMENTS"]))
    if cache.suffix.lower() != ".parquet":
        raise ValueError("This matched protocol expects the precomputed M250 morphology Parquet cache.")
    pf = pq.ParquetFile(cache)
    columns = {"window_key", "dia_start", "dia_end", "p_inf", "target_T"}
    if not columns <= set(pf.schema_arrow.names) or pf.metadata.num_rows == 0:
        raise ValueError(f"Morphology cache schema is invalid or empty: {cache}")
    import numpy as np
    for batch in pf.iter_batches(columns=sorted(columns), batch_size=65536):
        frame = batch.to_pandas()
        valid = (frame.target_T.eq(250) & frame.dia_start.ge(0) & frame.dia_end.gt(frame.dia_start)
                 & frame.dia_end.le(frame.target_T) & np.isfinite(frame.p_inf)
                 & frame.window_key.notna() & frame.window_key.astype(str).str.len().gt(0))
        if not valid.all():
            raise ValueError(f"Invalid segment or non-M250 morphology cache: {cache}")
    checks["morphology_cache"] = {"rows": pf.metadata.num_rows, "sha256": digest(cache)}
    checks["runtime"] = {"python": sys.version, "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if require_cuda:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Exactly one visible CUDA device is required per ablation process.")
        if not torch.cuda.is_bf16_supported():
            raise ValueError("The reference configuration uses BF16; the selected GPU must support it.")
        checks["runtime"]["gpu"] = torch.cuda.get_device_name(0)
    return checks


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", required=True, choices=sorted(VARIANT_DISABLED))
    p.add_argument("--project-root", required=True, type=Path)
    p.add_argument("--data-root", type=Path, help="VitalDB root containing materialized_vitaldb_kfold and split_vitaldb_kfold.")
    p.add_argument("--morph-cache", type=Path, help="Override the reference M250 morphology cache path.")
    p.add_argument("--gpu", help="One physical GPU index or CUDA GPU/MIG UUID; no comma-separated lists.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--run-name", help="Optional unique directory name within the variant/seed directory.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print configuration only; no data checks or training.")
    mode.add_argument("--preflight", action="store_true", help="Check data, configuration, and runtime; do not train.")
    return p


def main() -> None:
    args = parser().parse_args()
    project = args.project_root.expanduser().resolve()
    env, config = load_config(project, args.variant)
    if args.seed < 0 or args.seed > 2**32 - 1:
        raise ValueError("Seed must be an integer in [0, 2**32 - 1].")
    env["PINN_SEEDS"] = str(args.seed)
    data_root = args.data_root or (Path(os.environ["VITALDB_DATA_ROOT"]) if os.environ.get("VITALDB_DATA_ROOT") else None)
    if data_root is None and not args.dry_run:
        raise ValueError("Supply --data-root or VITALDB_DATA_ROOT.")
    if data_root is not None:
        root = data_root.expanduser().resolve()
        materialized = root / "materialized_vitaldb_kfold"
        env.update({
            "PINN_DATA_ROOT": str(materialized),
            "PINN_TRAINING_META_CSV": str(materialized / "meta/fold_000/training_meta.csv"),
            "PINN_VALIDATION_META_CSV": str(materialized / "meta/fold_000/validation_meta.csv"),
            "PINN_MATERIALIZED_WINDOWS_MANIFEST": str(materialized / "fold_000/materialized_windows_manifest.csv"),
            "PINN_SELECTED_WINDOWS_CSV": str(root / "split_vitaldb_kfold/fold_0/selected_windows.csv"),
        })
    if args.morph_cache is not None:
        env["PINN_TAU_MORPH_SEGMENTS"] = str(args.morph_cache.expanduser().resolve())
    if args.gpu is not None:
        if not re.fullmatch(r"(?:\d+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)", args.gpu):
            raise ValueError("--gpu must select one GPU index or CUDA UUID.")
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    elif not args.dry_run and not args.preflight:
        raise ValueError("Select one GPU with --gpu before starting training.")
    name = args.run_name or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("--run-name must be a single safe directory name.")
    output_root = (args.output_root or project / "ablation_outputs").expanduser().resolve()
    run_dir = output_root / args.variant / f"seed_{args.seed}" / name
    controls = resolve_controls(env)
    plan = {
        "variant": args.variant, "controls": controls, "output_directory": str(run_dir),
        "training_blocks": 140, "minibatches_per_block": 9000, "batch_size": 16,
        "seed": args.seed, "validation_minibatches": 500,
        "configuration": {k: v for k, v in sorted(env.items()) if k.startswith("PINN_")},
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES", "not selected"),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    # Set CUDA visibility before the first torch import in this process.
    for key in list(os.environ):
        if key.startswith("PINN_"):
            del os.environ[key]
    os.environ.update(env)
    checks = preflight(env, require_cuda=args.gpu is not None)
    if args.preflight:
        print(json.dumps({"status": "preflight_passed_no_training", "plan": plan, "checks": checks}, indent=2))
        return
    # Never reuse a run directory, including one left by an interrupted job.
    run_dir.mkdir(parents=True, exist_ok=False)
    provenance = run_dir / "provenance"
    provenance.mkdir()
    snapshot = provenance / "src"
    shutil.copytree(project / "src", snapshot, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    config_files = [config, config.parent / "_common.sh", project / "configs/training/v9_tauA_seed42_fold000.sh"]
    for path in config_files:
        shutil.copy2(path, provenance / path.name)
    hashes = {str(p.relative_to(snapshot)): digest(p) for p in sorted(snapshot.rglob("*.py"))}
    (provenance / "source_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (run_dir / "run_manifest.json").write_text(json.dumps({"plan": plan, "preflight": checks}, indent=2) + "\n")
    env.update({
        "PYTHONPATH": str(snapshot),
        "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(run_dir / "cache/matplotlib"),
        "TORCHINDUCTOR_CACHE_DIR": str(run_dir / "cache/torchinductor"),
        "TRITON_CACHE_DIR": str(run_dir / "cache/triton"),
        "PYTHONUNBUFFERED": "1",
    })
    for variable in ("MPLCONFIGDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        Path(env[variable]).mkdir(parents=True)
    log = run_dir / "training.log"
    command = [sys.executable, "-u", "-m", "hipno.ablations.models.training_v9_tauA"]
    status_file = run_dir / "status.json"
    def status(state: str, **extra) -> None:
        status_file.write_text(json.dumps({"state": state, "utc": dt.datetime.now(dt.timezone.utc).isoformat(), **extra}, indent=2) + "\n")
    print(f"[{args.variant}] GPU={args.gpu}; log={log}", flush=True)
    process = None
    old_handlers = {}
    def stop(signum, _frame):
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signum)
        raise KeyboardInterrupt
    for signum in (signal.SIGINT, signal.SIGTERM):
        old_handlers[signum] = signal.signal(signum, stop)
    try:
        status("running", command=command)
        with log.open("x") as stream:
            process = subprocess.Popen(command, cwd=run_dir, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            code = process.wait()
        if code != 0:
            raise RuntimeError(f"Training exited with status {code}; inspect {log}")
        stem = f"run_seed_{args.seed:02d}_{env['PINN_ARTIFACT_TAG']}"
        final = require_file(run_dir / "runs" / f"{stem}.pt")
        best = require_file(run_dir / "runs" / f"{stem}_best.pt")
        status("completed", final_checkpoint=str(final), best_checkpoint=str(best))
        print(f"[{args.variant}] completed; best checkpoint={best}", flush=True)
    except BaseException as exc:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        status("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        for signum, old in old_handlers.items():
            signal.signal(signum, old)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        raise SystemExit(f"[ablation] {exc}") from exc
