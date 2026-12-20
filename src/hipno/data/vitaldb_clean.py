#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import hashlib
import json
import math
import os
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


REQUIRED_WAVEFORM_COLUMNS = ("II", "PLETH", "ABP")
REQUIRED_SCAN_SOURCE_COLUMNS = ("timestamp", "fs", "subject_id", *REQUIRED_WAVEFORM_COLUMNS)
PREFERRED_SOURCE_COLUMNS = ("timestamp", "fs", "subject_id", "record_id", "hadm_id", "caseid", *REQUIRED_WAVEFORM_COLUMNS)
SPLITS = ("training", "validation", "testing")
MATERIALIZED_META_COLUMNS = [
    "subject_id",
    "record_id",
    "hadm_id",
    "fs",
    "parquet",
    "split",
    "source_parquet",
    "n_selected_windows",
    "n_rows",
]

QC_WINDOW_COLUMNS = [
    "qc_valid",
    "failure_reason",
    "subject_id",
    "record_id",
    "hadm_id",
    "caseid",
    "source_manifest_row",
    "parquet",
    "fs",
    "window_sec",
    "window_index",
    "start_row",
    "end_row",
    "start_time",
    "end_time",
    "n_samples",
    "n_ecg_peaks",
    "n_pleth_peaks",
    "n_abp_peaks",
    "n_abp_troughs",
    "n_matched_beats",
    "ecg_abp_lag_mean_sec",
    "ecg_abp_lag_std_sec",
    "ecg_abp_match_fraction",
    "sbp",
    "dbp",
    "map",
    "pp",
    "ecg_spread_p95_p05",
    "pleth_spread_p95_p05",
]


def _safe_token(value: Any) -> str:
    token = "".join(ch if str(ch).isalnum() else "_" for ch in str(value).strip())
    token = token.strip("_")
    return token or "value"


def _resolve_path(path_value: Any, base_dir: Path) -> Path:
    path = Path(str(path_value)).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_manifest_csv(path: Path, *, purpose: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{purpose} CSV does not exist: {path}\n"
            "For VitalDB, run the `convert` step first to create `converted_meta.csv`, "
            "or pass the path to an existing manifest such as `training_meta.csv`."
        )
    if not path.is_file():
        raise FileNotFoundError(f"{purpose} path is not a file: {path}")
    return pd.read_csv(path)


def _require_numeric_series(series: pd.Series, *, name: str, dtype: Any = np.float64) -> np.ndarray:
    values = series.to_numpy()
    try:
        out = np.asarray(values, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Column {name!r} must be numeric.") from exc
    return out


def _require_id_column(frame: pd.DataFrame, column: str) -> pd.Series:
    try:
        values = pd.to_numeric(frame[column], errors="raise")
    except Exception as exc:
        raise ValueError(f"clinical CSV column {column!r} must contain only numeric IDs.") from exc
    if values.isna().any():
        raise ValueError(f"clinical CSV column {column!r} contains missing IDs.")
    return values.astype(int)


def _timestamp_seconds(values: pd.Series) -> np.ndarray:
    raw = values.to_numpy()
    if np.issubdtype(raw.dtype, np.datetime64):
        ns = raw.astype("datetime64[ns]").astype(np.int64)
        return (ns - ns[0]).astype(np.float64) / 1e9
    t = _require_numeric_series(values, name="timestamp", dtype=np.float64)
    return t - t[0]


def _stable_seed(seed: int, *parts: Any) -> int:
    h = hashlib.sha256()
    h.update(str(int(seed)).encode("utf-8"))
    for part in parts:
        h.update(b"\0")
        h.update(str(part).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], byteorder="little", signed=False) % (2**32)


def _truthy(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def _load_vital_qc_module():
    from hipno.data import dataset_vitaldb3 as qc

    return qc


def make_vital_criteria(window_sec: float, min_valid_ratio: float):
    qc = _load_vital_qc_module()
    base = qc.VitalWindowCriteria(
        min_valid_ratio=float(min_valid_ratio),
        min_duration_sec=float(window_sec),
    )
    min_beats = max(3, int(math.floor(float(window_sec) * float(base.min_hr_bpm) / 60.0)))
    return replace(
        base,
        min_duration_sec=float(window_sec),
        min_ecg_beats=min_beats,
        min_abp_beats=min_beats,
        min_pleth_beats=min_beats,
        min_matched_ecg_abp_beats=min_beats,
    )


def _finite_spread(x: np.ndarray) -> float:
    y = np.asarray(x, dtype=np.float64)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return float("nan")
    return float(np.percentile(y, 95.0) - np.percentile(y, 5.0))


def _scalar_or_empty(row: dict[str, Any], key: str) -> Any:
    value = row.get(key, "")
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return value


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _optional_metadata(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    if column not in frame.columns:
        return {}
    value = frame[column].iloc[0]
    return {} if _is_missing_scalar(value) else {column: value}


def evaluate_window(
    *,
    signal_np: dict[str, np.ndarray],
    s0: int,
    s1: int,
    fs: float,
    criteria: Any,
) -> tuple[bool, str, dict[str, Any]]:
    qc = _load_vital_qc_module()
    metrics: dict[str, Any] = {}

    for col in REQUIRED_WAVEFORM_COLUMNS:
        sig = signal_np[col][s0:s1]
        finite = np.isfinite(sig)
        if not qc._basic_signal_quality(sig, criteria):
            return False, f"signal_quality:{col}", metrics
        if finite.sum() < int(criteria.min_duration_sec * fs * criteria.min_valid_ratio):
            return False, f"finite_duration:{col}", metrics

    ecg = signal_np["II"][s0:s1].astype(np.float64, copy=False)
    pleth = signal_np["PLETH"][s0:s1].astype(np.float64, copy=False)
    abp = signal_np["ABP"][s0:s1].astype(np.float64, copy=False)

    if not qc._ecg_artifact_quality(ecg, fs, criteria):
        return False, "ecg_artifact_quality", metrics

    r_peaks = qc.detect_r_peaks_ecg(ecg, fs)
    metrics["n_ecg_peaks"] = int(len(r_peaks))
    if len(r_peaks) < criteria.min_ecg_beats:
        return False, "ecg_peak_count", metrics
    if not qc._event_interval_quality(r_peaks, fs, criteria, criteria.max_rr_cv):
        return False, "ecg_interval_quality", metrics

    pleth_ok, pleth_peaks = qc.validate_pleth_window(pleth, fs, criteria)
    metrics["n_pleth_peaks"] = int(len(pleth_peaks))
    if not pleth_ok:
        return False, "pleth_quality", metrics

    abp_ok, abp_peaks, abp_troughs = qc.validate_abp_window(abp, fs, criteria)
    metrics["n_abp_peaks"] = int(len(abp_peaks))
    metrics["n_abp_troughs"] = int(len(abp_troughs))
    if not abp_ok:
        return False, "abp_quality", metrics

    matched_r, matched_abp, lags_sec = qc.match_ecg_to_abp_peaks(r_peaks, abp_peaks, fs, criteria)
    metrics["n_matched_beats"] = int(len(matched_r))
    denom = max(1, min(len(r_peaks), len(abp_peaks)))
    match_fraction = float(len(matched_r) / denom)
    metrics["ecg_abp_match_fraction"] = match_fraction
    if len(matched_r) < criteria.min_matched_ecg_abp_beats:
        return False, "ecg_abp_match_count", metrics
    if match_fraction < criteria.min_ecg_abp_match_fraction:
        return False, "ecg_abp_match_fraction", metrics
    if not qc._event_interval_quality(matched_r, fs, criteria, criteria.max_rr_cv):
        return False, "matched_ecg_interval_quality", metrics
    if not qc._matched_lag_quality(lags_sec, criteria):
        return False, "ecg_abp_lag_quality", metrics
    if not qc._validate_matched_abp_cycles(abp, matched_abp, abp_troughs, criteria):
        return False, "matched_abp_cycle_quality", metrics
    if abs(len(matched_r) - len(pleth_peaks)) > criteria.max_beat_count_mismatch:
        return False, "pleth_ecg_beat_count_mismatch", metrics

    metrics["ecg_abp_lag_mean_sec"] = float(np.mean(lags_sec)) if lags_sec.size else float("nan")
    metrics["ecg_abp_lag_std_sec"] = float(np.std(lags_sec)) if lags_sec.size else float("nan")
    metrics["sbp"] = float(np.max(abp))
    metrics["dbp"] = float(np.min(abp))
    metrics["map"] = float(np.mean(abp))
    metrics["pp"] = float(np.max(abp) - np.min(abp))
    metrics["ecg_spread_p95_p05"] = _finite_spread(ecg)
    metrics["pleth_spread_p95_p05"] = _finite_spread(pleth)
    return True, "", metrics


def _schema_names(path: Path) -> list[str]:
    return pq.ParquetFile(path).schema_arrow.names


def validate_existing_converted_parquet(
    *,
    path: Path,
    subject_id: int,
    record_id: str,
    caseid: int,
    fs: float,
) -> int:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Converted parquet does not exist: {path}")

    parquet = pq.ParquetFile(path)
    n_rows = int(parquet.metadata.num_rows)
    if n_rows <= 0:
        raise ValueError(f"Converted parquet is empty: {path}")

    required = ("timestamp", "fs", "subject_id", "record_id", "hadm_id", "caseid", *REQUIRED_WAVEFORM_COLUMNS)
    names = set(parquet.schema_arrow.names)
    missing = [c for c in required if c not in names]
    if missing:
        raise ValueError(f"Existing converted parquet is missing required columns {missing}: {path}")

    for batch in parquet.iter_batches(columns=["subject_id", "record_id", "caseid", "fs"], batch_size=262144):
        table = pa.Table.from_batches([batch])
        sid = np.asarray(table["subject_id"].to_numpy(), dtype=np.int64)
        cid = np.asarray(table["caseid"].to_numpy(), dtype=np.int64)
        fs_values = np.asarray(table["fs"].to_numpy(), dtype=np.float64)
        rid = table["record_id"].to_pylist()

        if not np.all(sid == int(subject_id)):
            raise ValueError(f"Existing parquet subject_id does not match expected {subject_id}: {path}")
        if not np.all(cid == int(caseid)):
            raise ValueError(f"Existing parquet caseid does not match expected {caseid}: {path}")
        if not np.allclose(fs_values, float(fs), rtol=0.0, atol=1e-6):
            raise ValueError(f"Existing parquet fs does not match expected {fs}: {path}")
        if any(str(x) != str(record_id) for x in rid):
            raise ValueError(f"Existing parquet record_id does not match expected {record_id}: {path}")

    return n_rows


def scan_manifest_record(
    row_index: int,
    row: dict[str, Any],
    manifest_dir: str,
    window_sec: float,
    min_valid_ratio: float,
    valid_only: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_base = Path(manifest_dir)
    source_path = _resolve_path(row["parquet"], manifest_base)
    summary = {
        "source_manifest_row": int(row_index),
        "subject_id": _scalar_or_empty(row, "subject_id"),
        "record_id": _scalar_or_empty(row, "record_id"),
        "parquet": str(source_path),
        "n_windows": 0,
        "n_good_windows": 0,
        "failure_counts_json": "{}",
    }

    if not source_path.exists():
        raise FileNotFoundError(f"Missing parquet: {source_path}")
    fs = float(row["fs"])
    if not np.isfinite(fs) or fs <= 1.0:
        raise ValueError(f"Invalid fs in manifest row {row_index}: {row['fs']}")

    names = set(_schema_names(source_path))
    missing = [c for c in REQUIRED_SCAN_SOURCE_COLUMNS if c not in names]
    if missing:
        raise ValueError(f"Missing required source columns: {missing}")

    read_cols = list(REQUIRED_SCAN_SOURCE_COLUMNS)
    for optional in ("record_id", "hadm_id", "caseid"):
        if optional in names and optional not in read_cols:
            read_cols.append(optional)
    df = pd.read_parquet(source_path, columns=read_cols)

    if df.empty:
        raise ValueError(f"Empty parquet: {source_path}")
    parquet_fs = _require_numeric_series(df["fs"].iloc[: min(len(df), 1024)], name="fs", dtype=np.float64)
    if not np.isfinite(parquet_fs).all():
        raise ValueError(f"Parquet fs column has non-finite values: {source_path}")
    if not np.allclose(parquet_fs, fs, rtol=0.0, atol=1e-6):
        raise ValueError(f"Manifest fs={fs} does not match parquet fs samples in {source_path}")

    criteria = make_vital_criteria(window_sec=window_sec, min_valid_ratio=min_valid_ratio)
    chunk_rows = int(round(fs * float(window_sec)))
    if chunk_rows <= 0:
        raise ValueError(f"Invalid chunk rows from fs={fs}, window_sec={window_sec}")

    n_rows = int(len(df))
    n_windows = int(n_rows // chunk_rows)
    summary["n_windows"] = n_windows
    signal_np = {
        col: np.ascontiguousarray(_require_numeric_series(df[col], name=col, dtype=np.float32))
        for col in REQUIRED_WAVEFORM_COLUMNS
    }

    ts = df["timestamp"].to_numpy()
    hadm_id = row.get("hadm_id", df["hadm_id"].iloc[0] if "hadm_id" in df.columns else "")
    caseid = row.get("caseid", df["caseid"].iloc[0] if "caseid" in df.columns else "")
    rows: list[dict[str, Any]] = []
    failure_counts: dict[str, int] = {}

    for widx in range(n_windows):
        s0 = int(widx * chunk_rows)
        s1 = int(s0 + chunk_rows)
        ok, reason, metrics = evaluate_window(
            signal_np=signal_np,
            s0=s0,
            s1=s1,
            fs=fs,
            criteria=criteria,
        )
        if ok:
            summary["n_good_windows"] = int(summary["n_good_windows"]) + 1
        else:
            failure_counts[reason] = int(failure_counts.get(reason, 0)) + 1
            if valid_only:
                continue

        out = {
            "qc_valid": bool(ok),
            "failure_reason": reason,
            "subject_id": row["subject_id"],
            "record_id": row["record_id"],
            "hadm_id": hadm_id,
            "caseid": caseid,
            "source_manifest_row": int(row_index),
            "parquet": str(source_path),
            "fs": fs,
            "window_sec": float(window_sec),
            "window_index": int(widx),
            "start_row": s0,
            "end_row": s1,
            "start_time": ts[s0],
            "end_time": ts[s1 - 1],
            "n_samples": int(s1 - s0),
        }
        for key in QC_WINDOW_COLUMNS:
            if key not in out:
                out[key] = metrics.get(key, "")
        rows.append(out)

    summary["failure_counts_json"] = json.dumps(failure_counts, sort_keys=True)
    return rows, summary


def _scan_task(task: tuple[Any, ...]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return scan_manifest_record(*task)


def command_convert(args: argparse.Namespace) -> int:
    if float(args.interval) <= 0.0:
        raise ValueError("--interval must be positive.")
    if args.ssl_cert_file is not None:
        cert_path = Path(args.ssl_cert_file).expanduser().resolve()
        if not cert_path.exists() or not cert_path.is_file():
            raise FileNotFoundError(f"--ssl-cert-file does not point to a file: {cert_path}")
        os.environ["SSL_CERT_FILE"] = str(cert_path)
        os.environ["REQUESTS_CA_BUNDLE"] = str(cert_path)

    try:
        import vitaldb
    except Exception as exc:
        raise RuntimeError("The convert command requires the vitaldb Python package.") from exc

    clinical = pd.read_csv(args.clinical_csv)
    required = {"caseid", "subjectid"}
    missing = required - set(clinical.columns)
    if missing:
        raise ValueError(f"clinical CSV is missing required columns: {sorted(missing)}")

    clinical = clinical.copy()
    clinical["caseid"] = _require_id_column(clinical, "caseid")
    clinical["subjectid"] = _require_id_column(clinical, "subjectid")

    track_names = list(args.tracks)
    qualified_caseids = sorted(int(x) for x in vitaldb.find_cases(track_names))
    qualified = clinical[clinical["caseid"].isin(qualified_caseids)].copy()
    if args.limit_cases is not None:
        qualified = qualified.sort_values("caseid").head(int(args.limit_cases)).copy()
    if qualified.empty:
        raise RuntimeError(
            f"No clinical cases match VitalDB tracks {track_names}. "
            "Check the clinical CSV and requested track names."
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    meta_dir = Path(args.meta_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    fs = int(round(1.0 / float(args.interval)))
    manifest_rows: list[dict[str, Any]] = []

    for rec in qualified[["caseid", "subjectid"]].drop_duplicates().itertuples(index=False):
        caseid = int(rec.caseid)
        subject_id = int(rec.subjectid)
        record_id = f"case_{caseid}"
        out_path = output_dir / f"subject_{subject_id}" / f"{record_id}.parquet"
        row = {
            "subject_id": subject_id,
            "record_id": record_id,
            "hadm_id": "",
            "fs": fs,
            "parquet": str(out_path),
            "caseid": caseid,
        }

        if out_path.exists():
            if args.overwrite:
                pass
            elif args.resume_existing:
                n_rows = validate_existing_converted_parquet(
                    path=out_path,
                    subject_id=subject_id,
                    record_id=record_id,
                    caseid=caseid,
                    fs=fs,
                )
                manifest_rows.append(row)
                print(f"[resume] case={caseid} subject={subject_id} rows={n_rows}", flush=True)
                continue
            else:
                raise FileExistsError(f"Output exists; pass --overwrite to replace or --resume-existing to validate/reuse: {out_path}")

        vals = vitaldb.load_case(caseid, track_names, float(args.interval))
        if vals is None:
            raise RuntimeError(f"vitaldb.load_case returned None for case {caseid}.")
        arr = np.asarray(vals)
        if arr.ndim != 2 or arr.shape[1] != len(track_names):
            raise RuntimeError(f"Unexpected VitalDB array shape for case {caseid}: {arr.shape}")
        df = pd.DataFrame(
            {
                "subject_id": np.full(arr.shape[0], subject_id, dtype=np.int64),
                "record_id": np.full(arr.shape[0], record_id, dtype=object),
                "hadm_id": np.full(arr.shape[0], "", dtype=object),
                "caseid": np.full(arr.shape[0], caseid, dtype=np.int64),
                "timestamp": np.arange(arr.shape[0], dtype=np.float64) * float(args.interval),
                "fs": np.full(arr.shape[0], fs, dtype=np.int64),
                "II": arr[:, 0].astype(np.float64, copy=False),
                "PLETH": arr[:, 1].astype(np.float64, copy=False),
                "ABP": arr[:, 2].astype(np.float64, copy=False),
            }
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False, compression=args.compression)
        manifest_rows.append(row)
        print(f"[convert] case={caseid} subject={subject_id} rows={len(df)}", flush=True)

    manifest = pd.DataFrame(manifest_rows).sort_values(["subject_id", "caseid"]) if manifest_rows else pd.DataFrame()
    manifest_path = meta_dir / "converted_meta.csv"
    manifest.to_csv(manifest_path, index=False)
    summary = {
        "clinical_rows": int(len(clinical)),
        "qualified_cases_from_api": int(len(qualified_caseids)),
        "qualified_cases_with_subjectid": int(qualified["caseid"].nunique()) if not qualified.empty else 0,
        "converted_records": int(len(manifest_rows)),
        "interval_sec": float(args.interval),
        "fs": fs,
        "tracks": track_names,
        "manifest": str(manifest_path),
    }
    _json_dump(meta_dir / "convert_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def command_inspect_raw(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = _read_manifest_csv(Path(args.meta_csv).expanduser().resolve(), purpose="raw inspection meta")
    required = {"subject_id", "record_id", "fs", "parquet"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"meta CSV is missing required columns: {sorted(missing)}")

    rng = random.Random(int(args.seed))
    indices = list(range(len(meta)))
    if not indices:
        raise ValueError("meta CSV contains no records to inspect.")
    rng.shuffle(indices)
    indices = indices[: int(args.n_records)]

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = (
        Path(args.path_base).expanduser().resolve()
        if args.path_base is not None
        else Path(args.meta_csv).expanduser().resolve().parent
    )
    rows: list[dict[str, Any]] = []

    for plot_idx, row_index in enumerate(indices):
        row = meta.iloc[row_index].to_dict()
        path = _resolve_path(row["parquet"], manifest_dir)
        names = set(_schema_names(path))
        missing_cols = [c for c in REQUIRED_SCAN_SOURCE_COLUMNS if c not in names]
        if missing_cols:
            raise ValueError(f"{path} is missing required columns: {missing_cols}")

        df = pd.read_parquet(path, columns=list(REQUIRED_SCAN_SOURCE_COLUMNS))
        fs = float(row["fs"])
        n_rows = int(len(df))
        duration_sec = float(n_rows / fs)
        step = max(1, int(math.ceil(n_rows / max(1, int(args.max_points)))))
        view = df.iloc[::step].copy()
        t = _timestamp_seconds(view["timestamp"])
        if not np.isfinite(t).all():
            raise ValueError(f"{path} contains non-finite timestamps.")

        fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
        for ax, col in zip(axes, REQUIRED_WAVEFORM_COLUMNS):
            y = _require_numeric_series(view[col], name=col, dtype=np.float64)
            ax.plot(t, y, linewidth=0.8)
            ax.set_ylabel(col)
            ax.grid(True, alpha=0.25)
        axes[-1].set_xlabel("Time since record start (s)")
        fig.suptitle(f"subject={row['subject_id']} record={row['record_id']} duration={duration_sec / 60.0:.1f} min")
        fig.tight_layout()
        out_path = out_dir / f"{plot_idx:03d}_subject_{_safe_token(row['subject_id'])}_record_{_safe_token(row['record_id'])}.png"
        fig.savefig(out_path, dpi=160)
        plt.close(fig)

        stat_row = {
            "subject_id": row["subject_id"],
            "record_id": row["record_id"],
            "parquet": str(path),
            "fs": fs,
            "n_rows": n_rows,
            "duration_sec": duration_sec,
            "plot": str(out_path),
        }
        for col in REQUIRED_WAVEFORM_COLUMNS:
            values = _require_numeric_series(df[col], name=col, dtype=np.float64)
            finite = values[np.isfinite(values)]
            stat_row[f"{col}_finite_ratio"] = float(finite.size / max(1, values.size))
            stat_row[f"{col}_p01"] = float(np.percentile(finite, 1.0)) if finite.size else float("nan")
            stat_row[f"{col}_p50"] = float(np.percentile(finite, 50.0)) if finite.size else float("nan")
            stat_row[f"{col}_p99"] = float(np.percentile(finite, 99.0)) if finite.size else float("nan")
        rows.append(stat_row)

    summary_path = out_dir / "raw_inspection.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"[inspect] wrote {len(rows)} plots and {summary_path}")
    return 0


def command_qc(args: argparse.Namespace) -> int:
    meta_path = Path(args.meta_csv).expanduser().resolve()
    meta = _read_manifest_csv(meta_path, purpose="QC meta")
    if float(args.window_sec) <= 0.0:
        raise ValueError("--window-sec must be positive.")
    if not (0.0 < float(args.min_valid_ratio) <= 1.0):
        raise ValueError("--min-valid-ratio must be in (0, 1].")
    if int(args.num_workers) <= 0:
        raise ValueError("--num-workers must be positive.")
    required = {"subject_id", "record_id", "fs", "parquet"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"meta CSV is missing required columns: {sorted(missing)}")
    if meta.empty:
        raise ValueError("meta CSV contains no records to scan.")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    windows_path = out_dir / "qc_windows.csv"
    record_summary_path = out_dir / "qc_record_summary.csv"
    subject_summary_path = out_dir / "qc_subject_summary.csv"

    path_base = Path(args.path_base).expanduser().resolve() if args.path_base is not None else meta_path.parent
    tasks = [
        (idx, row, str(path_base), float(args.window_sec), float(args.min_valid_ratio), bool(args.valid_only))
        for idx, row in enumerate(meta.to_dict(orient="records"))
    ]

    record_summaries: list[dict[str, Any]] = []
    n_window_rows = 0
    with windows_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=QC_WINDOW_COLUMNS, extrasaction="ignore")
        writer.writeheader()

        executor: futures.ProcessPoolExecutor | None = None
        if int(args.num_workers) <= 1:
            iterator = (scan_manifest_record(*task) for task in tasks)
        else:
            executor = futures.ProcessPoolExecutor(max_workers=int(args.num_workers))
            iterator = executor.map(_scan_task, tasks)

        try:
            for rows, summary in iterator:
                for row in rows:
                    writer.writerow(row)
                n_window_rows += len(rows)
                record_summaries.append(summary)
                if len(record_summaries) % 25 == 0:
                    print(f"[qc] records={len(record_summaries)}/{len(tasks)} window_rows={n_window_rows}", flush=True)
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=False)

    record_df = pd.DataFrame(record_summaries)
    record_df.to_csv(record_summary_path, index=False)
    if record_df.empty:
        subject_summary = pd.DataFrame(columns=["subject_id", "n_records", "n_windows", "n_good_windows", "good_fraction"])
    else:
        subject_summary = (
            record_df.groupby("subject_id", dropna=False)
            .agg(
                n_records=("record_id", "nunique"),
                n_windows=("n_windows", "sum"),
                n_good_windows=("n_good_windows", "sum"),
            )
            .reset_index()
        )
        subject_summary["good_fraction"] = subject_summary["n_good_windows"] / subject_summary["n_windows"].clip(lower=1)
        subject_summary = subject_summary.sort_values(["n_good_windows", "subject_id"], ascending=[False, True])
    subject_summary.to_csv(subject_summary_path, index=False)

    summary = {
        "meta_csv": str(meta_path),
        "window_sec": float(args.window_sec),
        "min_valid_ratio": float(args.min_valid_ratio),
        "valid_only": bool(args.valid_only),
        "records_scanned": int(len(record_df)),
        "window_rows_written": int(n_window_rows),
        "total_windows": int(record_df["n_windows"].sum()) if not record_df.empty else 0,
        "total_good_windows": int(record_df["n_good_windows"].sum()) if not record_df.empty else 0,
        "subjects_with_good_windows": int((subject_summary["n_good_windows"] > 0).sum()) if not subject_summary.empty else 0,
        "qc_windows": str(windows_path),
        "record_summary": str(record_summary_path),
        "subject_summary": str(subject_summary_path),
    }
    _json_dump(out_dir / "qc_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _allocate_largest_remainder(total: int, weights: list[int]) -> list[int]:
    if total < 0:
        raise ValueError("total must be non-negative")
    if not weights:
        return []
    weight_sum = int(sum(weights))
    if weight_sum <= 0:
        raise ValueError("Cannot allocate across empty strata.")
    ideals = [float(total) * float(w) / float(weight_sum) for w in weights]
    floors = [int(math.floor(x)) for x in ideals]
    remaining = int(total - sum(floors))
    order = sorted(range(len(weights)), key=lambda i: (ideals[i] - floors[i], weights[i]), reverse=True)
    out = floors[:]
    for i in order[:remaining]:
        out[i] += 1
    return out


def _make_subject_strata(subject_df: pd.DataFrame, n_strata: int) -> list[pd.DataFrame]:
    ordered = subject_df.sort_values(["n_good_windows", "subject_id"], ascending=[True, True]).reset_index(drop=True)
    if ordered.empty:
        return []
    n = min(max(1, int(n_strata)), len(ordered))
    return [ordered.iloc[idx].copy() for idx in np.array_split(np.arange(len(ordered)), n) if len(idx)]


def _select_subjects_stratified(
    eligible: pd.DataFrame,
    total_target: int,
    n_strata: int,
    seed: int,
) -> pd.DataFrame:
    if len(eligible) < total_target:
        raise ValueError(f"Need {total_target} eligible subjects, found {len(eligible)}")
    strata = _make_subject_strata(eligible, n_strata)
    counts = _allocate_largest_remainder(total_target, [len(s) for s in strata])
    selected: list[pd.DataFrame] = []
    for stratum_id, (stratum, count) in enumerate(zip(strata, counts)):
        if count <= 0:
            continue
        rng = random.Random(_stable_seed(seed, "select", stratum_id))
        order = list(range(len(stratum)))
        rng.shuffle(order)
        part = stratum.iloc[order[:count]].copy()
        part["stratum"] = int(stratum_id)
        selected.append(part)
    out = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
    if len(out) != total_target:
        raise RuntimeError(f"Internal subject selection count mismatch: {len(out)} != {total_target}")
    return out


def _assign_splits_stratified(
    selected: pd.DataFrame,
    targets: dict[str, int],
    seed: int,
) -> pd.DataFrame:
    remaining_targets = dict(targets)
    remaining_subjects = int(sum(targets.values()))
    rows: list[pd.DataFrame] = []

    for stratum_id, group in selected.groupby("stratum", sort=True):
        subjects = group.copy().reset_index(drop=True)
        rng = random.Random(_stable_seed(seed, "split", stratum_id))
        order = list(range(len(subjects)))
        rng.shuffle(order)
        subjects = subjects.iloc[order].reset_index(drop=True)
        n = len(subjects)

        if n == remaining_subjects:
            alloc = dict(remaining_targets)
        else:
            split_names = list(SPLITS)
            ideals = {
                split: float(remaining_targets[split]) * float(n) / float(remaining_subjects)
                for split in split_names
            }
            alloc = {split: int(math.floor(ideals[split])) for split in split_names}
            assigned = int(sum(alloc.values()))
            need = int(n - assigned)
            order_splits = sorted(
                split_names,
                key=lambda s: (ideals[s] - alloc[s], remaining_targets[s]),
                reverse=True,
            )
            for split in order_splits:
                if need <= 0:
                    break
                if alloc[split] < remaining_targets[split]:
                    alloc[split] += 1
                    need -= 1
            if need != 0:
                raise RuntimeError("Internal split allocation failed to assign all subjects")

        start = 0
        for split in SPLITS:
            k = int(alloc[split])
            if k:
                part = subjects.iloc[start : start + k].copy()
                part["split"] = split
                rows.append(part)
            start += k
            remaining_targets[split] -= k
        remaining_subjects -= n

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    for split, target in targets.items():
        observed = int((out["split"] == split).sum())
        if observed != target:
            raise RuntimeError(f"Split {split} has {observed} subjects; expected {target}")
    return out


def _sampling_target(n_good: int, min_windows: int, max_windows: int, alpha: float) -> int:
    if not (0.0 < float(alpha) <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if min_windows <= 0 or max_windows < min_windows:
        raise ValueError("window bounds must satisfy 0 < min <= max")
    if int(n_good) < int(min_windows):
        raise ValueError(f"Subject has {n_good} good windows, below required minimum {min_windows}.")
    return int(min(int(max_windows), max(int(min_windows), int(round(float(alpha) * n_good)))))


def _temporal_stratified_sample(group: pd.DataFrame, n_keep: int, seed: int) -> pd.DataFrame:
    sort_cols = [c for c in ["record_id", "window_index", "start_row"] if c in group.columns]
    ordered = group.sort_values(sort_cols).reset_index(drop=True)
    if n_keep >= len(ordered):
        sampled = ordered.copy()
    else:
        rng = random.Random(seed)
        chosen: list[int] = []
        for bin_indices in np.array_split(np.arange(len(ordered)), int(n_keep)):
            options = [int(x) for x in bin_indices]
            chosen.append(rng.choice(options))
        sampled = ordered.iloc[chosen].copy()
    return sampled.reset_index(drop=True)


def command_split_sample(args: argparse.Namespace) -> int:
    qc_path = Path(args.qc_windows).expanduser().resolve()
    qc_df = _read_manifest_csv(qc_path, purpose="QC windows")
    required = {"qc_valid", "subject_id", "record_id", "parquet", "fs", "window_index", "start_row", "end_row"}
    missing = required - set(qc_df.columns)
    if missing:
        raise ValueError(f"QC windows CSV is missing required columns: {sorted(missing)}")

    qc_df = qc_df.copy()
    qc_df["subject_key"] = qc_df["subject_id"].astype(str)
    good = qc_df[qc_df["qc_valid"].map(_truthy)].copy()
    if good.empty:
        raise ValueError("QC windows CSV contains no passing windows.")

    split_targets = {
        "training": int(args.n_training_subjects),
        "validation": int(args.n_validation_subjects),
        "testing": int(args.n_testing_subjects),
    }
    if any(v < 0 for v in split_targets.values()):
        raise ValueError("Split subject counts must be non-negative.")
    total_subjects = int(sum(split_targets.values()))
    if total_subjects <= 0:
        raise ValueError("At least one subject must be requested across the splits.")
    split_cfg = {
        "training": (int(args.training_min_windows), int(args.training_max_windows), float(args.training_alpha)),
        "validation": (int(args.validation_min_windows), int(args.validation_max_windows), float(args.validation_alpha)),
        "testing": (int(args.testing_min_windows), int(args.testing_max_windows), float(args.testing_alpha)),
    }
    eligibility_min = int(args.eligibility_min_windows) if args.eligibility_min_windows is not None else min(
        cfg[0] for cfg in split_cfg.values()
    )

    subject_summary = (
        good.groupby("subject_key", dropna=False)
        .agg(
            subject_id=("subject_id", "first"),
            n_good_windows=("qc_valid", "size"),
            n_records=("record_id", lambda x: x.astype(str).nunique()),
        )
        .reset_index()
    )
    eligible = subject_summary[subject_summary["n_good_windows"] >= eligibility_min].copy()
    selected = _select_subjects_stratified(
        eligible=eligible,
        total_target=total_subjects,
        n_strata=int(args.strata),
        seed=int(args.seed),
    )
    split_subjects = _assign_splits_stratified(selected, split_targets, seed=int(args.seed))

    selected_windows: list[pd.DataFrame] = []
    subject_rows: list[dict[str, Any]] = []
    for subject_order, subj in split_subjects.reset_index(drop=True).iterrows():
        split = str(subj["split"])
        subject_key = str(subj["subject_key"])
        min_w, max_w, alpha = split_cfg[split]
        windows = good[good["subject_key"] == subject_key].copy()
        n_good = int(len(windows))
        n_keep = _sampling_target(n_good, min_w, max_w, alpha)
        sampled = _temporal_stratified_sample(
            windows,
            n_keep=n_keep,
            seed=_stable_seed(int(args.seed), "windows", split, subject_key),
        )
        sampled["split"] = split
        sampled["split_subject_order"] = int(subject_order)
        sampled["subject_window_order"] = np.arange(len(sampled), dtype=np.int64)
        sampled["clean_window_id"] = [
            f"{split}_{_safe_token(subject_key)}_{i:06d}" for i in range(len(sampled))
        ]
        selected_windows.append(sampled)
        subject_rows.append(
            {
                "split": split,
                "subject_id": subj["subject_id"],
                "subject_key": subject_key,
                "stratum": int(subj["stratum"]),
                "n_records": int(subj["n_records"]),
                "n_good_windows": n_good,
                "n_sampled_windows": n_keep,
                "sampling_min_windows": min_w,
                "sampling_max_windows": max_w,
                "sampling_alpha": alpha,
            }
        )

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    split_subjects_path = out_dir / "split_subjects.csv"
    selected_windows_path = out_dir / "selected_windows.csv"
    subject_sampling_path = out_dir / "subject_sampling_summary.csv"

    selected_df = pd.concat(selected_windows, ignore_index=True)
    subject_sampling = pd.DataFrame(subject_rows)
    subject_sampling.to_csv(subject_sampling_path, index=False)
    split_subjects.to_csv(split_subjects_path, index=False)
    selected_df.to_csv(selected_windows_path, index=False)

    summary = {
        "qc_windows": str(qc_path),
        "eligible_subjects": int(len(eligible)),
        "eligibility_min_windows": eligibility_min,
        "split_targets": split_targets,
        "sampling": {
            split: {"min_windows": cfg[0], "max_windows": cfg[1], "alpha": cfg[2]}
            for split, cfg in split_cfg.items()
        },
        "selected_subjects": int(len(split_subjects)),
        "selected_windows": int(len(selected_df)),
        "selected_windows_by_split": {
            split: int((selected_df["split"] == split).sum()) for split in SPLITS
        },
        "split_subjects_csv": str(split_subjects_path),
        "selected_windows_csv": str(selected_windows_path),
        "subject_sampling_summary_csv": str(subject_sampling_path),
    }
    _json_dump(out_dir / "split_sample_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _read_source_columns(source_path: Path) -> list[str]:
    names = _schema_names(source_path)
    required_missing = [c for c in REQUIRED_SCAN_SOURCE_COLUMNS if c not in names]
    if required_missing:
        raise ValueError(f"{source_path} is missing required columns: {required_missing}")
    return [c for c in PREFERRED_SOURCE_COLUMNS if c in names]


def _append_constant_columns(table: pa.Table, values: dict[str, Any], length: int) -> pa.Table:
    out = table
    for name, value in values.items():
        arr = pa.array([value] * int(length))
        if name in out.column_names:
            idx = out.column_names.index(name)
            out = out.set_column(idx, name, arr)
        else:
            out = out.append_column(name, arr)
    return out


def _write_shard_from_source(
    *,
    source_path: Path,
    specs: pd.DataFrame,
    output_path: Path,
    columns: list[str],
    metadata_values: dict[str, Any],
    compression: str,
) -> int:
    specs = specs.sort_values(["start_row", "end_row"]).reset_index(drop=True)
    starts = specs["start_row"].astype(int).to_numpy()
    ends = specs["end_row"].astype(int).to_numpy()
    if starts.size == 0:
        raise ValueError(f"Cannot write an empty shard: {output_path}")
    if np.any(ends <= starts):
        raise ValueError(f"Shard {output_path} contains non-positive row intervals.")
    if starts.size > 1 and np.any(starts[1:] < ends[:-1]):
        raise ValueError(f"Shard {output_path} contains overlapping row intervals.")
    if specs["subject_window_order"].astype(int).duplicated().any():
        raise ValueError(f"Shard {output_path} contains duplicate subject_window_order values.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    parquet = pq.ParquetFile(source_path)
    writer: pq.ParquetWriter | None = None
    cursor = 0
    spec_idx = 0
    written = 0

    try:
        for batch in parquet.iter_batches(columns=columns, batch_size=262144):
            batch_len = int(batch.num_rows)
            batch_start = cursor
            batch_end = cursor + batch_len
            cursor = batch_end

            while spec_idx < len(specs) and int(specs.loc[spec_idx, "end_row"]) <= batch_start:
                spec_idx += 1
            j = spec_idx
            while j < len(specs) and int(specs.loc[j, "start_row"]) < batch_end:
                s0 = int(specs.loc[j, "start_row"])
                s1 = int(specs.loc[j, "end_row"])
                overlap_start = max(s0, batch_start)
                overlap_end = min(s1, batch_end)
                if overlap_end > overlap_start:
                    offset = int(overlap_start - batch_start)
                    length = int(overlap_end - overlap_start)
                    sliced = batch.slice(offset, length)
                    table = pa.Table.from_batches([sliced])
                    table = _append_constant_columns(table, metadata_values, length)
                    table = _append_constant_columns(
                        table,
                        {
                            "clean_window_id": str(specs.loc[j, "clean_window_id"]),
                            "clean_window_order": int(specs.loc[j, "subject_window_order"]),
                            "clean_source_row_start": s0,
                            "clean_source_row_end": s1,
                        },
                        length,
                    )
                    if writer is None:
                        writer = pq.ParquetWriter(output_path, table.schema, compression=compression)
                    writer.write_table(table)
                    written += length
                if s1 <= batch_end:
                    j += 1
                else:
                    break
    finally:
        if writer is not None:
            writer.close()

    expected = int((specs["end_row"].astype(int) - specs["start_row"].astype(int)).sum())
    if written != expected:
        raise RuntimeError(f"Shard write mismatch for {output_path}: wrote {written}, expected {expected}")
    return written


def command_materialize(args: argparse.Namespace) -> int:
    selected_path = Path(args.selected_windows).expanduser().resolve()
    selected = _read_manifest_csv(selected_path, purpose="selected windows")
    if int(args.windows_per_shard) <= 0:
        raise ValueError("--windows-per-shard must be positive.")
    required = {
        "split",
        "subject_id",
        "record_id",
        "parquet",
        "fs",
        "start_row",
        "end_row",
        "clean_window_id",
        "subject_window_order",
    }
    missing = required - set(selected.columns)
    if missing:
        raise ValueError(f"selected windows CSV is missing required columns: {sorted(missing)}")
    if selected.empty:
        raise ValueError("selected windows CSV contains no windows to materialize.")
    if not selected["split"].isin(SPLITS).all():
        bad = sorted(set(selected.loc[~selected["split"].isin(SPLITS), "split"].astype(str)))
        raise ValueError(f"selected windows CSV contains unsupported split names: {bad}")
    if (selected["end_row"].astype(int) <= selected["start_row"].astype(int)).any():
        raise ValueError("selected windows CSV contains non-positive row intervals.")
    if selected["clean_window_id"].astype(str).duplicated().any():
        raise ValueError("selected windows CSV contains duplicate clean_window_id values.")
    duplicate_order = selected.duplicated(["split", "subject_id", "subject_window_order"])
    if duplicate_order.any():
        raise ValueError("selected windows CSV contains duplicate subject_window_order values within a split/subject.")

    out_dir = Path(args.out_dir).expanduser().resolve()
    shard_dir = out_dir / "shards"
    meta_dir = out_dir / "meta"
    shard_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    rows_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    window_manifest_rows: list[dict[str, Any]] = []
    selected = selected.copy()
    selected["source_parquet"] = selected["parquet"].astype(str)

    group_cols = ["split", "subject_id", "record_id", "source_parquet"]
    for group_key, group in selected.groupby(group_cols, sort=True):
        split, subject_id, record_id, source_raw = group_key
        source_path = _resolve_path(source_raw, selected_path.parent)
        columns = _read_source_columns(source_path)
        group = group.sort_values(["start_row", "end_row"]).reset_index(drop=True)
        fs_values = group["fs"].astype(float).to_numpy()
        if not np.isfinite(fs_values).all() or not np.allclose(fs_values, fs_values[0], rtol=0.0, atol=1e-6):
            raise ValueError(
                f"Selected windows for split={split} subject={subject_id} record={record_id} "
                f"source={source_path} do not have a constant finite fs."
            )
        if "n_samples" in group.columns:
            n_samples = group["n_samples"].astype(int).to_numpy()
            interval_lengths = (
                group["end_row"].astype(int).to_numpy()
                - group["start_row"].astype(int).to_numpy()
            )
            if not np.array_equal(n_samples, interval_lengths):
                raise ValueError(
                    f"Selected windows for split={split} subject={subject_id} record={record_id} "
                    f"source={source_path} have n_samples inconsistent with start_row/end_row."
                )
        chunks = [
            group.iloc[i : i + int(args.windows_per_shard)].copy()
            for i in range(0, len(group), int(args.windows_per_shard))
        ]

        for shard_idx, shard_specs in enumerate(chunks):
            shard_name = (
                f"{split}/subject_{_safe_token(subject_id)}/"
                f"record_{_safe_token(record_id)}_shard_{shard_idx:04d}.parquet"
            )
            out_path = shard_dir / shard_name
            n_rows = _write_shard_from_source(
                source_path=source_path,
                specs=shard_specs,
                output_path=out_path,
                columns=columns,
                metadata_values={
                    "subject_id": subject_id,
                    "record_id": record_id,
                    "hadm_id": shard_specs["hadm_id"].iloc[0] if "hadm_id" in shard_specs.columns else "",
                    "fs": float(shard_specs["fs"].iloc[0]),
                    **_optional_metadata(shard_specs, "caseid"),
                },
                compression=args.compression,
            )
            meta_row = {
                "subject_id": subject_id,
                "record_id": record_id,
                "hadm_id": shard_specs["hadm_id"].iloc[0] if "hadm_id" in shard_specs.columns else "",
                "fs": float(shard_specs["fs"].iloc[0]),
                "parquet": str(out_path),
                "split": split,
                "source_parquet": str(source_path),
                "n_selected_windows": int(len(shard_specs)),
                "n_rows": int(n_rows),
            }
            rows_by_split[str(split)].append(meta_row)
            for _, spec in shard_specs.iterrows():
                rec = spec.to_dict()
                rec["materialized_parquet"] = str(out_path)
                rec["materialized_shard_rows"] = int(n_rows)
                window_manifest_rows.append(rec)
            print(
                f"[materialize] split={split} subject={subject_id} record={record_id} "
                f"shard={shard_idx} windows={len(shard_specs)}",
                flush=True,
            )

    output_meta_paths: dict[str, str] = {}
    for split in SPLITS:
        meta_df = pd.DataFrame(rows_by_split[split], columns=MATERIALIZED_META_COLUMNS)
        filename = {
            "training": "training_meta.csv",
            "validation": "validation_meta.csv",
            "testing": "testing_meta.csv",
        }[split]
        path = meta_dir / filename
        meta_df.to_csv(path, index=False)
        output_meta_paths[split] = str(path)

    materialized_manifest = out_dir / "materialized_windows_manifest.csv"
    pd.DataFrame(window_manifest_rows).to_csv(materialized_manifest, index=False)
    summary = {
        "selected_windows": str(selected_path),
        "out_dir": str(out_dir),
        "windows_per_shard": int(args.windows_per_shard),
        "meta_csvs": output_meta_paths,
        "materialized_windows_manifest": str(materialized_manifest),
        "shards_by_split": {split: int(len(rows_by_split[split])) for split in SPLITS},
        "windows_by_split": {split: int((selected["split"] == split).sum()) for split in SPLITS},
    }
    _json_dump(out_dir / "materialize_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "VitalDB cleaning pipeline: convert raw cases, inspect raw signals, scan 8s QC windows, "
            "split subjects, sample temporally dispersed windows, and materialize training shards."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="Download/convert VitalDB cases with explicit ECG_II, PLETH, ART tracks.")
    p.add_argument("--clinical-csv", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--meta-dir", required=True)
    p.add_argument("--tracks", nargs=3, default=["ECG_II", "PLETH", "ART"])
    p.add_argument("--interval", type=float, default=1.0 / 500.0)
    p.add_argument(
        "--ssl-cert-file",
        default=None,
        help="Optional CA bundle path for HTTPS verification, e.g. `python -c 'import certifi; print(certifi.where())'`.",
    )
    p.add_argument("--limit-cases", type=int, default=None)
    p.add_argument("--compression", default="snappy")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--resume-existing",
        action="store_true",
        help="Validate and reuse existing converted parquet files instead of overwriting them.",
    )
    p.set_defaults(func=command_convert)

    p = sub.add_parser("inspect-raw", help="Plot downsampled raw converted records and write raw summaries.")
    p.add_argument("--meta-csv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--path-base", default=None, help="Base directory for relative parquet paths. Defaults to meta CSV directory.")
    p.add_argument("--n-records", type=int, default=24)
    p.add_argument("--max-points", type=int, default=20000)
    p.add_argument("--seed", type=int, default=2025)
    p.set_defaults(func=command_inspect_raw)

    p = sub.add_parser("qc", help="Scan non-overlapping windows and write an auditable QC index.")
    p.add_argument("--meta-csv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--path-base", default=None, help="Base directory for relative parquet paths. Defaults to meta CSV directory.")
    p.add_argument("--window-sec", type=float, default=8.0)
    p.add_argument("--min-valid-ratio", type=float, default=0.98)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--valid-only", action="store_true", help="Write only QC-passing rows to qc_windows.csv.")
    p.set_defaults(func=command_qc)

    p = sub.add_parser("split-sample", help="Split eligible subjects and sample temporally dispersed good windows.")
    p.add_argument("--qc-windows", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--strata", type=int, default=10)
    p.add_argument("--n-training-subjects", type=int, default=500)
    p.add_argument("--n-validation-subjects", type=int, default=100)
    p.add_argument("--n-testing-subjects", type=int, default=200)
    p.add_argument("--eligibility-min-windows", type=int, default=None)
    p.add_argument("--training-min-windows", type=int, default=200)
    p.add_argument("--training-max-windows", type=int, default=800)
    p.add_argument("--training-alpha", type=float, default=0.30)
    p.add_argument("--validation-min-windows", type=int, default=200)
    p.add_argument("--validation-max-windows", type=int, default=500)
    p.add_argument("--validation-alpha", type=float, default=0.25)
    p.add_argument("--testing-min-windows", type=int, default=200)
    p.add_argument("--testing-max-windows", type=int, default=800)
    p.add_argument("--testing-alpha", type=float, default=0.30)
    p.set_defaults(func=command_split_sample)

    p = sub.add_parser("materialize", help="Write selected windows into subject/record shard parquets.")
    p.add_argument("--selected-windows", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--windows-per-shard", type=int, default=128)
    p.add_argument("--compression", default="snappy")
    p.set_defaults(func=command_materialize)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
