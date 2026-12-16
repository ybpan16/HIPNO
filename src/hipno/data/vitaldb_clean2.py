#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


REQUIRED_WAVEFORM_COLUMNS = ("II", "PLETH", "ABP")
NIBP_COLUMNS = ("NIBP_SBP", "NIBP_DBP", "NIBP_MAP")
REQUIRED_SCAN_SOURCE_COLUMNS = ("timestamp", "fs", "subject_id", *REQUIRED_WAVEFORM_COLUMNS, *NIBP_COLUMNS)
DEFAULT_OPTIONAL_TRACK_SPECS = (
    "CVP=Solar8000/CVP|EV1000/CVP|SNUADC/CVP",
    "CO=Vigileo/CO|EV1000/CO|Vigilance/CO|CardioQ/CO|Solar8000/CO",
    "CI=Vigileo/CI|EV1000/CI|Vigilance/CI|CardioQ/CI",
    "SV=Vigileo/SV|EV1000/SV|Vigilance/SV|CardioQ/SV",
    "SVR=Vigileo/SVR|EV1000/SVR|Vigilance/SVR|CardioQ/SVR",
)
DEFAULT_OPTIONAL_LABEL_FINITE_FRACTION_OVERRIDES = ("CVP=0.8",)
SPLITS = ("training", "validation", "testing")
MATERIALIZED_META_COLUMNS = [
    "subject_id",
    "record_id",
    "hadm_id",
    "fs",
    "parquet",
    "split",
    "split_mode",
    "fold_id",
    "active_fold_index",
    "n_folds",
    "source_parquet",
    "n_selected_windows",
    "n_rows",
]

QC_WINDOW_COLUMNS = [
    "qc_valid",
    "failure_reason",
    "eligibility_level",
    "level1_waveforms_available",
    "level2_nibp_nearby",
    "level3_qc_nibp_pass",
    "level4_tau_duration_pass",
    "waveform_qc_pass",
    "nibp_available",
    "nibp_range_pass",
    "nearest_nibp_delta_sec",
    "nearest_nibp_row",
    "nibp_sbp",
    "nibp_dbp",
    "nibp_map",
    "nibp_pp",
    "tau_candidate_duration_pass",
    "tau_candidate_run_id",
    "tau_candidate_run_window_count",
    "tau_candidate_run_duration_sec",
    "tau_run_id",
    "tau_run_window_count",
    "tau_run_duration_sec",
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

_VITAL_QC_MODULE = None


def _safe_token(value: Any) -> str:
    token = "".join(ch if str(ch).isalnum() else "_" for ch in str(value).strip())
    token = token.strip("_")
    return token or "value"


def _safe_column_name(value: Any) -> str:
    token = _safe_token(value).upper()
    if not token:
        raise ValueError("Optional signal column name cannot be empty.")
    if not (token[0].isalpha() or token[0] == "_"):
        token = f"X_{token}"
    return token


def _parse_optional_track_specs(specs: list[str] | tuple[str, ...]) -> list[tuple[str, tuple[str, ...]]]:
    parsed: list[tuple[str, tuple[str, ...]]] = []
    seen: set[str] = set()
    for raw in specs:
        text = str(raw).strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(
                "Optional tracks must use NAME=TRACK syntax, "
                f"got {text!r}."
            )
        name_raw, track_raw = text.split("=", 1)
        name = _safe_column_name(name_raw)
        aliases = tuple(alias.strip() for alias in track_raw.split("|") if alias.strip())
        if not aliases:
            raise ValueError(f"Optional track {text!r} has an empty VitalDB track name.")
        if name in seen:
            raise ValueError(f"Duplicate optional signal column name: {name}")
        if name in REQUIRED_WAVEFORM_COLUMNS or name in NIBP_COLUMNS:
            raise ValueError(f"Optional signal name {name!r} conflicts with a required signal column.")
        parsed.append((name, aliases))
        seen.add(name)
    return parsed


def _parse_signal_fraction_specs(specs: list[str] | tuple[str, ...]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for raw in specs:
        text = str(raw).strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(f"Finite-fraction overrides must use NAME=VALUE syntax, got {text!r}.")
        name_raw, value_raw = text.split("=", 1)
        name = _safe_column_name(name_raw)
        try:
            value = float(value_raw)
        except ValueError as exc:
            raise ValueError(f"Finite-fraction override for {name} must be numeric.") from exc
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"Finite-fraction override for {name} must be in [0, 1].")
        parsed[name] = value
    return parsed


def _validate_fraction(value: Any, *, name: str) -> float:
    out = float(value)
    if not np.isfinite(out) or out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be in [0, 1].")
    return out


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
    global _VITAL_QC_MODULE
    if _VITAL_QC_MODULE is not None:
        return _VITAL_QC_MODULE
    module_path = Path(__file__).resolve().parent / "dataset_vitaldb3.py"
    spec = importlib.util.spec_from_file_location("dataset_vitaldb3", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load VitalDB QC module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("dataset_vitaldb3", module)
    spec.loader.exec_module(module)
    _VITAL_QC_MODULE = module
    return module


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


def _waveforms_available(
    *,
    signal_np: dict[str, np.ndarray],
    s0: int,
    s1: int,
    min_valid_ratio: float,
) -> bool:
    for col in REQUIRED_WAVEFORM_COLUMNS:
        sig = np.asarray(signal_np[col][s0:s1])
        if sig.ndim != 1 or sig.size == 0:
            return False
        finite = np.isfinite(sig)
        if float(finite.mean()) < float(min_valid_ratio):
            return False
    return True


def _extract_nibp_events(signal_np: dict[str, np.ndarray], timestamp_sec: np.ndarray) -> dict[str, np.ndarray]:
    # NIBP is a sparse monitor observation, not a waveform. Consecutive identical
    # finite rows are treated as one emitted cuff value; no interpolation is used.
    values = np.stack([np.asarray(signal_np[col], dtype=np.float64) for col in NIBP_COLUMNS], axis=1)
    finite = np.isfinite(values).all(axis=1)
    idx = np.flatnonzero(finite)
    if idx.size == 0:
        return {
            "rows": np.empty(0, dtype=np.int64),
            "time_sec": np.empty(0, dtype=np.float64),
            "values": np.empty((0, len(NIBP_COLUMNS)), dtype=np.float64),
        }

    event_values = values[idx]
    keep = np.ones(idx.size, dtype=bool)
    if idx.size > 1:
        new_run = (idx[1:] - idx[:-1]) > 1
        value_changed = np.any(event_values[1:] != event_values[:-1], axis=1)
        keep[1:] = new_run | value_changed

    event_rows = idx[keep].astype(np.int64, copy=False)
    return {
        "rows": event_rows,
        "time_sec": np.asarray(timestamp_sec[event_rows], dtype=np.float64),
        "values": event_values[keep].astype(np.float64, copy=False),
    }


def _nearest_nibp_event(
    events: dict[str, np.ndarray],
    target_sec: float,
    max_delta_sec: float,
) -> dict[str, Any]:
    times = events["time_sec"]
    if times.size == 0:
        return {
            "nibp_available": False,
            "nearest_nibp_delta_sec": float("nan"),
            "nearest_nibp_row": "",
            "nibp_sbp": float("nan"),
            "nibp_dbp": float("nan"),
            "nibp_map": float("nan"),
            "nibp_pp": float("nan"),
        }

    pos = int(np.searchsorted(times, float(target_sec), side="left"))
    candidates = [i for i in (pos - 1, pos) if 0 <= i < times.size]
    if not candidates:
        raise RuntimeError("Internal NIBP nearest-neighbor search produced no candidates.")
    best = min(candidates, key=lambda i: abs(float(times[i]) - float(target_sec)))
    delta = float(times[best] - float(target_sec))
    if abs(delta) > float(max_delta_sec):
        return {
            "nibp_available": False,
            "nearest_nibp_delta_sec": delta,
            "nearest_nibp_row": int(events["rows"][best]),
            "nibp_sbp": float("nan"),
            "nibp_dbp": float("nan"),
            "nibp_map": float("nan"),
            "nibp_pp": float("nan"),
        }

    sbp, dbp, map_value = [float(x) for x in events["values"][best]]
    return {
        "nibp_available": True,
        "nearest_nibp_delta_sec": delta,
        "nearest_nibp_row": int(events["rows"][best]),
        "nibp_sbp": sbp,
        "nibp_dbp": dbp,
        "nibp_map": map_value,
        "nibp_pp": sbp - dbp,
    }


def _nibp_range_pass(nibp: dict[str, Any], criteria: Any) -> bool:
    if not bool(nibp.get("nibp_available", False)):
        return False
    sbp = float(nibp["nibp_sbp"])
    dbp = float(nibp["nibp_dbp"])
    map_value = float(nibp["nibp_map"])
    pp = sbp - dbp
    if not np.isfinite([sbp, dbp, map_value, pp]).all():
        return False
    if not (dbp < map_value < sbp):
        return False
    if not (criteria.min_sbp_mmHg <= sbp <= criteria.max_sbp_mmHg):
        return False
    if not (criteria.min_dbp_mmHg <= dbp <= criteria.max_dbp_mmHg):
        return False
    if not (criteria.min_map_mmHg <= map_value <= criteria.max_map_mmHg):
        return False
    if not (criteria.min_abp_pp_mmHg <= pp <= criteria.max_abp_pp_mmHg):
        return False
    return True


def _mark_tau_duration_runs(rows: list[dict[str, Any]], min_duration_sec: float) -> None:
    _mark_duration_runs(
        rows,
        predicate_key="waveform_qc_pass",
        pass_key="tau_candidate_duration_pass",
        run_prefix="tau_candidate_run",
        min_duration_sec=float(min_duration_sec),
        upgrade_level=None,
    )
    _mark_duration_runs(
        rows,
        predicate_key="level3_qc_nibp_pass",
        pass_key="level4_tau_duration_pass",
        run_prefix="tau_run",
        min_duration_sec=float(min_duration_sec),
        upgrade_level=4,
    )


def _mark_duration_runs(
    rows: list[dict[str, Any]],
    *,
    predicate_key: str,
    pass_key: str,
    run_prefix: str,
    min_duration_sec: float,
    upgrade_level: int | None,
) -> None:
    for row in rows:
        row[pass_key] = False
        row[f"{run_prefix}_id"] = -1
        row[f"{run_prefix}_window_count"] = 0
        row[f"{run_prefix}_duration_sec"] = 0.0

    if float(min_duration_sec) <= 0.0:
        raise ValueError("minimum continuous duration must be positive.")

    run: list[int] = []
    run_id = 0

    def flush_run() -> None:
        nonlocal run_id
        if not run:
            return
        duration = 0.0
        for idx in run:
            row = rows[idx]
            duration += float(row["n_samples"]) / float(row["fs"])
        if duration >= float(min_duration_sec):
            for idx in run:
                rows[idx][pass_key] = True
                if upgrade_level is not None:
                    rows[idx]["eligibility_level"] = int(upgrade_level)
                rows[idx][f"{run_prefix}_id"] = run_id
                rows[idx][f"{run_prefix}_window_count"] = len(run)
                rows[idx][f"{run_prefix}_duration_sec"] = duration
            run_id += 1

    prev_end = None
    for idx, row in enumerate(rows):
        active = bool(row.get(predicate_key, False))
        contiguous = prev_end is not None and int(row["start_row"]) == int(prev_end)
        if active and (not run or contiguous):
            run.append(idx)
        else:
            flush_run()
            run = [idx] if active else []
        prev_end = int(row["end_row"]) if active else None
    flush_run()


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


def _optional_metadata_columns(names: Any) -> list[str]:
    excluded = {"source_manifest_row", "source_parquet"}
    return sorted(
        str(name)
        for name in names
        if str(name).startswith("has_") or (str(name).startswith("source_") and str(name) not in excluded)
    )


def _first_non_missing(values: pd.Series) -> Any:
    for value in values:
        if not _is_missing_scalar(value) and str(value) != "":
            return value
    return ""


def _join_unique_nonempty(values: pd.Series) -> str:
    seen: list[str] = []
    for value in values:
        if _is_missing_scalar(value):
            continue
        text = str(value)
        if not text or text in seen:
            continue
        seen.append(text)
    return "|".join(seen)


def _optional_signal_label_columns(signal_col: str) -> list[str]:
    prefix = _safe_column_name(signal_col).lower()
    return [
        f"{prefix}_label",
        f"{prefix}_valid",
        f"{prefix}_finite_fraction",
        f"{prefix}_min_finite_fraction",
        f"{prefix}_label_source",
    ]


def _optional_signal_label_constants(spec: pd.Series) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in spec.index:
        text = str(name)
        if text == "qc_valid" or text.startswith("nibp_"):
            continue
        if not (
            text.endswith("_label")
            or text.endswith("_valid")
            or text.endswith("_finite_fraction")
            or text.endswith("_min_finite_fraction")
            or text.endswith("_label_source")
        ):
            continue
        value = spec.get(text, "")
        if text.endswith("_valid"):
            out[text] = bool(_truthy(value))
        elif text.endswith("_label_source"):
            out[text] = "" if _is_missing_scalar(value) else str(value)
        elif text.endswith("_label") or text.endswith("_finite_fraction"):
            out[text] = _float_or_nan(value)
    return out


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


def _optional_numeric_signal_columns(schema: pa.Schema) -> list[str]:
    excluded = {
        "timestamp",
        "fs",
        "subject_id",
        "record_id",
        "hadm_id",
        "caseid",
        *REQUIRED_WAVEFORM_COLUMNS,
        *NIBP_COLUMNS,
    }
    out: list[str] = []
    for field in schema:
        name = str(field.name)
        if name in excluded or name.startswith("has_") or name.startswith("source_"):
            continue
        if pa.types.is_integer(field.type) or pa.types.is_floating(field.type):
            out.append(name)
    return sorted(out)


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

    required = (
        "timestamp",
        "fs",
        "subject_id",
        "record_id",
        "hadm_id",
        "caseid",
        *REQUIRED_WAVEFORM_COLUMNS,
        *NIBP_COLUMNS,
    )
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
    nibp_window_sec: float,
    tau_min_continuous_sec: float,
    optional_label_min_finite_fraction: float,
    optional_label_finite_fraction_overrides: dict[str, float],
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
        "n_level1_windows": 0,
        "n_level2_windows": 0,
        "n_level3_windows": 0,
        "n_level4_windows": 0,
        "n_waveform_qc_windows": 0,
        "n_level3_good_windows": 0,
        "n_tau_candidate_windows": 0,
        "failure_counts_json": "{}",
    }

    if not source_path.exists():
        raise FileNotFoundError(f"Missing parquet: {source_path}")
    fs = float(row["fs"])
    if not np.isfinite(fs) or fs <= 1.0:
        raise ValueError(f"Invalid fs in manifest row {row_index}: {row['fs']}")
    optional_label_min_finite_fraction = _validate_fraction(
        optional_label_min_finite_fraction,
        name="optional_label_min_finite_fraction",
    )
    optional_label_finite_fraction_overrides = {
        _safe_column_name(name): _validate_fraction(value, name=f"optional label finite fraction override {name}")
        for name, value in dict(optional_label_finite_fraction_overrides).items()
    }

    schema = pq.ParquetFile(source_path).schema_arrow
    names = set(schema.names)
    missing = [c for c in REQUIRED_SCAN_SOURCE_COLUMNS if c not in names]
    if missing:
        raise ValueError(f"Missing required source columns: {missing}")

    source_optional_meta_cols = _optional_metadata_columns(names)
    source_optional_signal_cols = _optional_numeric_signal_columns(schema)
    manifest_optional_meta_cols = _optional_metadata_columns(row.keys())
    read_cols = list(REQUIRED_SCAN_SOURCE_COLUMNS)
    for optional in ("record_id", "hadm_id", "caseid"):
        if optional in names and optional not in read_cols:
            read_cols.append(optional)
    for optional in source_optional_meta_cols:
        if optional in names and optional not in read_cols:
            read_cols.append(optional)
    for optional in source_optional_signal_cols:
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
        for col in (*REQUIRED_WAVEFORM_COLUMNS, *NIBP_COLUMNS)
    }
    optional_signal_np = {
        col: np.ascontiguousarray(_require_numeric_series(df[col], name=col, dtype=np.float64))
        for col in source_optional_signal_cols
    }
    optional_source_np: dict[str, np.ndarray] = {}
    for col in source_optional_signal_cols:
        source_col = f"source_{_safe_column_name(col)}"
        if source_col in df.columns:
            optional_source_np[col] = df[source_col].astype(str).to_numpy()

    ts = df["timestamp"].to_numpy()
    ts_sec = _timestamp_seconds(df["timestamp"])
    nibp_events = _extract_nibp_events(signal_np, ts_sec)
    hadm_id = row.get("hadm_id", df["hadm_id"].iloc[0] if "hadm_id" in df.columns else "")
    caseid = row.get("caseid", df["caseid"].iloc[0] if "caseid" in df.columns else "")
    optional_meta: dict[str, Any] = {}
    for key in sorted(set(manifest_optional_meta_cols) | set(source_optional_meta_cols)):
        if key in row and not _is_missing_scalar(row.get(key, "")) and str(row.get(key, "")) != "":
            optional_meta[key] = row[key]
        elif key in df.columns:
            if key.startswith("has_"):
                optional_meta[key] = any(_truthy(value) for value in df[key])
            else:
                optional_meta[key] = _join_unique_nonempty(df[key])
        else:
            optional_meta[key] = ""
    for signal_col in source_optional_signal_cols:
        safe_name = _safe_column_name(signal_col)
        has_key = f"has_{safe_name}"
        source_key = f"source_{safe_name}"
        existing_has = optional_meta.get(has_key, "")
        if _is_missing_scalar(existing_has) or str(existing_has) == "":
            values = _require_numeric_series(df[signal_col], name=signal_col, dtype=np.float64)
            optional_meta[has_key] = bool(np.isfinite(values).any())
        if _truthy(optional_meta.get(has_key, False)):
            existing_source = optional_meta.get(source_key, "")
            if _is_missing_scalar(existing_source) or str(existing_source) == "":
                optional_meta[source_key] = signal_col
        elif source_key not in optional_meta:
            optional_meta[source_key] = ""
    summary.update(optional_meta)
    rows: list[dict[str, Any]] = []
    failure_counts: dict[str, int] = {}

    for widx in range(n_windows):
        s0 = int(widx * chunk_rows)
        s1 = int(s0 + chunk_rows)
        level1 = _waveforms_available(
            signal_np=signal_np,
            s0=s0,
            s1=s1,
            min_valid_ratio=float(min_valid_ratio),
        )
        midpoint_sec = float(0.5 * (ts_sec[s0] + ts_sec[s1 - 1]))
        nibp = _nearest_nibp_event(
            nibp_events,
            target_sec=midpoint_sec,
            max_delta_sec=float(nibp_window_sec),
        )
        level2 = bool(level1 and nibp["nibp_available"])

        waveform_ok = False
        waveform_reason = ""
        metrics: dict[str, Any] = {}
        if level1:
            waveform_ok, waveform_reason, metrics = evaluate_window(
                signal_np=signal_np,
                s0=s0,
                s1=s1,
                fs=fs,
                criteria=criteria,
            )
        else:
            waveform_reason = "level1_waveform_availability"

        nibp_ok = _nibp_range_pass(nibp, criteria)
        level3 = bool(level2 and waveform_ok and nibp_ok)
        level = 3 if level3 else 2 if level2 else 1 if level1 else 0
        if level1:
            summary["n_level1_windows"] = int(summary["n_level1_windows"]) + 1
        if level2:
            summary["n_level2_windows"] = int(summary["n_level2_windows"]) + 1
        if waveform_ok:
            summary["n_waveform_qc_windows"] = int(summary["n_waveform_qc_windows"]) + 1
        if level3:
            summary["n_level3_windows"] = int(summary["n_level3_windows"]) + 1
            summary["n_level3_good_windows"] = int(summary["n_level3_good_windows"]) + 1
        else:
            if not level1:
                reason = "level1_waveform_availability"
            elif not level2:
                reason = "level2_nibp_nearby"
            elif not waveform_ok:
                reason = f"waveform_qc:{waveform_reason}"
            elif not nibp_ok:
                reason = "nibp_physiologic_range"
            else:
                reason = "level3_unknown"
            failure_counts[reason] = int(failure_counts.get(reason, 0)) + 1

        optional_labels: dict[str, Any] = {}
        for signal_col, values in optional_signal_np.items():
            safe_signal = _safe_column_name(signal_col)
            prefix = safe_signal.lower()
            segment = values[s0:s1]
            finite = np.isfinite(segment)
            finite_fraction = float(finite.mean()) if finite.size else 0.0
            min_finite_fraction = float(
                optional_label_finite_fraction_overrides.get(
                    safe_signal,
                    optional_label_min_finite_fraction,
                )
            )
            valid = bool(finite.any() and finite_fraction >= min_finite_fraction)
            optional_labels[f"{prefix}_label"] = float(np.mean(segment[finite])) if valid else float("nan")
            optional_labels[f"{prefix}_valid"] = valid
            optional_labels[f"{prefix}_finite_fraction"] = finite_fraction
            optional_labels[f"{prefix}_min_finite_fraction"] = min_finite_fraction
            if valid and signal_col in optional_source_np:
                optional_labels[f"{prefix}_label_source"] = _join_unique_nonempty(
                    pd.Series(optional_source_np[signal_col][s0:s1][finite])
                )
            else:
                optional_labels[f"{prefix}_label_source"] = signal_col if valid else ""

        out = {
            "qc_valid": bool(level3),
            "failure_reason": "" if level3 else reason,
            "eligibility_level": int(level),
            "level1_waveforms_available": bool(level1),
            "level2_nibp_nearby": bool(level2),
            "level3_qc_nibp_pass": bool(level3),
            "level4_tau_duration_pass": False,
            "waveform_qc_pass": bool(waveform_ok),
            "nibp_available": bool(nibp["nibp_available"]),
            "nibp_range_pass": bool(nibp_ok),
            "nearest_nibp_delta_sec": nibp["nearest_nibp_delta_sec"],
            "nearest_nibp_row": nibp["nearest_nibp_row"],
            "nibp_sbp": nibp["nibp_sbp"],
            "nibp_dbp": nibp["nibp_dbp"],
            "nibp_map": nibp["nibp_map"],
            "nibp_pp": nibp["nibp_pp"],
            "tau_candidate_duration_pass": False,
            "tau_candidate_run_id": -1,
            "tau_candidate_run_window_count": 0,
            "tau_candidate_run_duration_sec": 0.0,
            "tau_run_id": -1,
            "tau_run_window_count": 0,
            "tau_run_duration_sec": 0.0,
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
            **optional_meta,
            **optional_labels,
        }
        for key in QC_WINDOW_COLUMNS:
            if key not in out:
                out[key] = metrics.get(key, "")
        rows.append(out)

    _mark_tau_duration_runs(rows, min_duration_sec=float(tau_min_continuous_sec))
    summary["n_tau_candidate_windows"] = int(sum(1 for row in rows if bool(row["tau_candidate_duration_pass"])))
    summary["n_level4_windows"] = int(sum(1 for row in rows if bool(row["level4_tau_duration_pass"])))
    if valid_only:
        rows = [row for row in rows if bool(row["qc_valid"])]

    summary["failure_counts_json"] = json.dumps(failure_counts, sort_keys=True)
    return rows, summary


def _scan_task(task: tuple[Any, ...]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return scan_manifest_record(*task)


def _expected_qc_window_count(row: dict[str, Any], manifest_dir: Path, window_sec: float) -> int:
    source_path = _resolve_path(row["parquet"], manifest_dir)
    fs = float(row["fs"])
    if not np.isfinite(fs) or fs <= 1.0:
        raise ValueError(f"Invalid fs for QC resume check: {row['fs']}")
    chunk_rows = int(round(fs * float(window_sec)))
    if chunk_rows <= 0:
        raise ValueError(f"Invalid chunk rows from fs={fs}, window_sec={window_sec}")
    n_rows = int(pq.ParquetFile(source_path).metadata.num_rows)
    return int(n_rows // chunk_rows)


def _completed_qc_source_rows(
    windows_path: Path,
    expected_windows: dict[int, int],
) -> set[int]:
    if not windows_path.exists() or not windows_path.is_file() or windows_path.stat().st_size == 0:
        return set()

    try:
        header = pd.read_csv(windows_path, nrows=0).columns
    except pd.errors.EmptyDataError:
        return set()
    required = {"source_manifest_row", "window_index"}
    if not required.issubset(set(header)):
        return set()

    observed: dict[int, set[int]] = {}
    for chunk in pd.read_csv(
        windows_path,
        usecols=["source_manifest_row", "window_index"],
        chunksize=500000,
    ):
        source_values = pd.to_numeric(chunk["source_manifest_row"], errors="coerce")
        window_values = pd.to_numeric(chunk["window_index"], errors="coerce")
        valid = source_values.notna() & window_values.notna()
        if not valid.any():
            continue
        part = pd.DataFrame(
            {
                "source_manifest_row": source_values[valid].astype(int),
                "window_index": window_values[valid].astype(int),
            }
        )
        for source_row, group in part.groupby("source_manifest_row", sort=False):
            source_int = int(source_row)
            if source_int not in expected_windows:
                continue
            observed.setdefault(source_int, set()).update(int(x) for x in group["window_index"].tolist())

    completed: set[int] = set()
    for source_row, expected in expected_windows.items():
        if expected <= 0:
            continue
        window_indices = observed.get(int(source_row), set())
        if len(window_indices) == int(expected) and window_indices == set(range(int(expected))):
            completed.add(int(source_row))
    return completed


def _copy_qc_rows_by_source(
    *,
    source_path: Path,
    output_path: Path,
    fieldnames: list[str],
    keep_source_rows: set[int],
) -> int:
    count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with source_path.open("r", newline="", encoding="utf-8") as src, output_path.open("w", newline="", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in reader:
            try:
                source_row = int(float(row.get("source_manifest_row", "")))
            except ValueError:
                continue
            if source_row not in keep_source_rows:
                continue
            writer.writerow(row)
            count += 1
    return count


def _record_summaries_from_qc_windows(windows_path: Path) -> list[dict[str, Any]]:
    summaries: dict[int, dict[str, Any]] = {}
    failure_counts: dict[int, dict[str, int]] = {}
    optional_sources: dict[int, dict[str, list[str]]] = {}

    with windows_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        optional_cols = _optional_metadata_columns(reader.fieldnames or [])
        for row in reader:
            try:
                source_row = int(float(row.get("source_manifest_row", "")))
            except ValueError:
                continue
            summary = summaries.get(source_row)
            if summary is None:
                summary = {
                    "source_manifest_row": source_row,
                    "subject_id": row.get("subject_id", ""),
                    "record_id": row.get("record_id", ""),
                    "parquet": row.get("parquet", ""),
                    "n_windows": 0,
                    "n_level1_windows": 0,
                    "n_level2_windows": 0,
                    "n_level3_windows": 0,
                    "n_level4_windows": 0,
                    "n_waveform_qc_windows": 0,
                    "n_level3_good_windows": 0,
                    "n_tau_candidate_windows": 0,
                    "failure_counts_json": "{}",
                }
                for col in optional_cols:
                    summary[col] = False if col.startswith("has_") else ""
                summaries[source_row] = summary
                failure_counts[source_row] = {}
                optional_sources[source_row] = {col: [] for col in optional_cols if col.startswith("source_")}

            summary["n_windows"] = int(summary["n_windows"]) + 1
            if _truthy(row.get("level1_waveforms_available", False)):
                summary["n_level1_windows"] = int(summary["n_level1_windows"]) + 1
            if _truthy(row.get("level2_nibp_nearby", False)):
                summary["n_level2_windows"] = int(summary["n_level2_windows"]) + 1
            if _truthy(row.get("level3_qc_nibp_pass", False)):
                summary["n_level3_windows"] = int(summary["n_level3_windows"]) + 1
                summary["n_level3_good_windows"] = int(summary["n_level3_good_windows"]) + 1
            if _truthy(row.get("level4_tau_duration_pass", False)):
                summary["n_level4_windows"] = int(summary["n_level4_windows"]) + 1
            if _truthy(row.get("waveform_qc_pass", False)):
                summary["n_waveform_qc_windows"] = int(summary["n_waveform_qc_windows"]) + 1
            if _truthy(row.get("tau_candidate_duration_pass", False)):
                summary["n_tau_candidate_windows"] = int(summary["n_tau_candidate_windows"]) + 1
            if not _truthy(row.get("qc_valid", False)):
                reason = str(row.get("failure_reason", "") or "unknown")
                failure_counts[source_row][reason] = int(failure_counts[source_row].get(reason, 0)) + 1

            for col in optional_cols:
                value = row.get(col, "")
                if col.startswith("has_"):
                    summary[col] = bool(_truthy(summary.get(col, False)) or _truthy(value))
                else:
                    if _is_missing_scalar(value) or str(value) == "":
                        continue
                    values = optional_sources[source_row].setdefault(col, [])
                    for part in str(value).split("|"):
                        if part and part not in values:
                            values.append(part)

    out: list[dict[str, Any]] = []
    for source_row in sorted(summaries):
        summary = summaries[source_row]
        for col, values in optional_sources.get(source_row, {}).items():
            summary[col] = "|".join(values)
        summary["failure_counts_json"] = json.dumps(failure_counts[source_row], sort_keys=True)
        out.append(summary)
    return out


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

    waveform_tracks = list(args.tracks)
    nibp_tracks = list(args.nibp_tracks)
    optional_track_specs = _parse_optional_track_specs(list(args.optional_tracks))
    optional_columns = [name for name, _ in optional_track_specs]
    optional_tracks = [track for _, aliases in optional_track_specs for track in aliases]
    required_tracks = [*waveform_tracks, *nibp_tracks]
    load_tracks = [*required_tracks, *optional_tracks]
    qualified_caseids = sorted(int(x) for x in vitaldb.find_cases(required_tracks))
    qualified = clinical[clinical["caseid"].isin(qualified_caseids)].copy()
    if args.limit_cases is not None:
        qualified = qualified.sort_values("caseid").head(int(args.limit_cases)).copy()
    if qualified.empty:
        raise RuntimeError(
            f"No clinical cases match all required VitalDB tracks {required_tracks}. "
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
        for name in optional_columns:
            row[f"has_{name}"] = ""
            row[f"source_{name}"] = ""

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

        vals = vitaldb.load_case(caseid, load_tracks, float(args.interval))
        if vals is None:
            raise RuntimeError(f"vitaldb.load_case returned None for case {caseid}.")
        arr = np.asarray(vals)
        if arr.ndim != 2 or arr.shape[1] != len(load_tracks):
            raise RuntimeError(f"Unexpected VitalDB array shape for case {caseid}: {arr.shape}")
        data = {
            "subject_id": np.full(arr.shape[0], subject_id, dtype=np.int64),
            "record_id": np.full(arr.shape[0], record_id, dtype=object),
            "hadm_id": np.full(arr.shape[0], "", dtype=object),
            "caseid": np.full(arr.shape[0], caseid, dtype=np.int64),
            "timestamp": np.arange(arr.shape[0], dtype=np.float64) * float(args.interval),
            "fs": np.full(arr.shape[0], fs, dtype=np.int64),
            "II": arr[:, 0].astype(np.float64, copy=False),
            "PLETH": arr[:, 1].astype(np.float64, copy=False),
            "ABP": arr[:, 2].astype(np.float64, copy=False),
            "NIBP_SBP": arr[:, 3].astype(np.float64, copy=False),
            "NIBP_DBP": arr[:, 4].astype(np.float64, copy=False),
            "NIBP_MAP": arr[:, 5].astype(np.float64, copy=False),
        }
        optional_offset = len(required_tracks)
        cursor = optional_offset
        for name, aliases in optional_track_specs:
            candidates = arr[:, cursor : cursor + len(aliases)].astype(np.float64, copy=False)
            cursor += len(aliases)
            values = np.full(arr.shape[0], np.nan, dtype=np.float64)
            source_values = np.full(arr.shape[0], "", dtype=object)
            missing_rows = np.ones(arr.shape[0], dtype=bool)
            for alias_idx in range(candidates.shape[1]):
                candidate = candidates[:, alias_idx]
                take = missing_rows & np.isfinite(candidate)
                if not take.any():
                    continue
                values[take] = candidate[take]
                source_values[take] = aliases[alias_idx]
                missing_rows[take] = False
            present = bool((~missing_rows).any())
            source = _join_unique_nonempty(pd.Series(source_values))
            data[name] = values
            data[f"has_{name}"] = np.full(arr.shape[0], present, dtype=bool)
            data[f"source_{name}"] = source_values
            row[f"has_{name}"] = present
            row[f"source_{name}"] = source
        df = pd.DataFrame(data)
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
        "waveform_tracks": waveform_tracks,
        "nibp_tracks": nibp_tracks,
        "optional_tracks": {name: list(aliases) for name, aliases in optional_track_specs},
        "required_tracks": required_tracks,
        "loaded_tracks": load_tracks,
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
    if float(args.nibp_window_sec) <= 0.0:
        raise ValueError("--nibp-window-sec must be positive.")
    if float(args.tau_min_continuous_sec) <= 0.0:
        raise ValueError("--tau-min-continuous-sec must be positive.")
    optional_label_min_finite_fraction = _validate_fraction(
        args.optional_label_min_finite_fraction,
        name="--optional-label-min-finite-fraction",
    )
    optional_label_finite_fraction_overrides = _parse_signal_fraction_specs(
        list(args.optional_label_finite_fraction)
    )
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
    if bool(args.resume_existing) and bool(args.valid_only):
        raise ValueError("--resume-existing is not supported with --valid-only because filtered rows cannot prove record completeness.")
    optional_window_columns = set(_optional_metadata_columns(meta.columns))
    for row in meta.to_dict(orient="records"):
        source_path = _resolve_path(row["parquet"], path_base)
        schema = pq.ParquetFile(source_path).schema_arrow
        optional_window_columns.update(_optional_metadata_columns(schema.names))
        for signal_col in _optional_numeric_signal_columns(schema):
            safe_name = _safe_column_name(signal_col)
            optional_window_columns.add(f"has_{safe_name}")
            optional_window_columns.add(f"source_{safe_name}")
            optional_window_columns.update(_optional_signal_label_columns(signal_col))
    window_fieldnames = list(dict.fromkeys([*QC_WINDOW_COLUMNS, *sorted(optional_window_columns)]))
    tasks = [
        (
            idx,
            row,
            str(path_base),
            float(args.window_sec),
            float(args.min_valid_ratio),
            float(args.nibp_window_sec),
            float(args.tau_min_continuous_sec),
            optional_label_min_finite_fraction,
            optional_label_finite_fraction_overrides,
            bool(args.valid_only),
        )
        for idx, row in enumerate(meta.to_dict(orient="records"))
    ]

    completed_source_rows: set[int] = set()
    if bool(args.resume_existing):
        expected_windows = {
            idx: _expected_qc_window_count(row, path_base, float(args.window_sec))
            for idx, row in enumerate(meta.to_dict(orient="records"))
        }
        completed_source_rows = _completed_qc_source_rows(windows_path, expected_windows)
        if completed_source_rows:
            tmp_path = windows_path.with_name(f"{windows_path.name}.resume_tmp")
            kept_rows = _copy_qc_rows_by_source(
                source_path=windows_path,
                output_path=tmp_path,
                fieldnames=window_fieldnames,
                keep_source_rows=completed_source_rows,
            )
            os.replace(tmp_path, windows_path)
            print(
                f"[qc resume] kept {len(completed_source_rows)} complete records "
                f"and {kept_rows} existing window rows",
                flush=True,
            )

    tasks_to_run = [task for task in tasks if int(task[0]) not in completed_source_rows]
    record_summaries: list[dict[str, Any]] = (
        _record_summaries_from_qc_windows(windows_path)
        if completed_source_rows and windows_path.exists()
        else []
    )
    n_window_rows = int(sum(int(summary["n_windows"]) for summary in record_summaries))

    write_mode = "a" if completed_source_rows and windows_path.exists() else "w"
    with windows_path.open(write_mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=window_fieldnames, extrasaction="ignore")
        if write_mode == "w":
            writer.writeheader()

        executor: futures.ProcessPoolExecutor | None = None
        if int(args.num_workers) <= 1:
            iterator = (scan_manifest_record(*task) for task in tasks_to_run)
        else:
            executor = futures.ProcessPoolExecutor(max_workers=int(args.num_workers))
            iterator = executor.map(_scan_task, tasks_to_run)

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
        subject_summary = pd.DataFrame(
            columns=[
                "subject_id",
                "n_records",
                "n_windows",
                "n_level1_windows",
                "n_level2_windows",
                "n_level3_windows",
                "n_level4_windows",
                "n_waveform_qc_windows",
                "n_level3_good_windows",
                "n_tau_candidate_windows",
                "waveform_qc_fraction",
                "level3_good_fraction",
                "tau_candidate_fraction",
            ]
        )
    else:
        subject_summary = (
            record_df.groupby("subject_id", dropna=False)
            .agg(
                n_records=("record_id", "nunique"),
                n_windows=("n_windows", "sum"),
                n_level1_windows=("n_level1_windows", "sum"),
                n_level2_windows=("n_level2_windows", "sum"),
                n_level3_windows=("n_level3_windows", "sum"),
                n_level4_windows=("n_level4_windows", "sum"),
                n_waveform_qc_windows=("n_waveform_qc_windows", "sum"),
                n_level3_good_windows=("n_level3_good_windows", "sum"),
                n_tau_candidate_windows=("n_tau_candidate_windows", "sum"),
            )
            .reset_index()
        )
        for col in _optional_metadata_columns(record_df.columns):
            grouped = record_df.groupby("subject_id", dropna=False)[col]
            if col.startswith("has_"):
                values = grouped.agg(lambda x: any(_truthy(v) for v in x))
            else:
                values = grouped.agg(_join_unique_nonempty)
            subject_summary[col] = subject_summary["subject_id"].map(values)
        subject_summary["waveform_qc_fraction"] = (
            subject_summary["n_waveform_qc_windows"] / subject_summary["n_windows"].clip(lower=1)
        )
        subject_summary["level3_good_fraction"] = (
            subject_summary["n_level3_good_windows"] / subject_summary["n_windows"].clip(lower=1)
        )
        subject_summary["tau_candidate_fraction"] = (
            subject_summary["n_tau_candidate_windows"] / subject_summary["n_windows"].clip(lower=1)
        )
        subject_summary = subject_summary.sort_values(["n_waveform_qc_windows", "subject_id"], ascending=[False, True])
    subject_summary.to_csv(subject_summary_path, index=False)

    summary = {
        "meta_csv": str(meta_path),
        "window_sec": float(args.window_sec),
        "min_valid_ratio": float(args.min_valid_ratio),
        "nibp_window_sec": float(args.nibp_window_sec),
        "tau_min_continuous_sec": float(args.tau_min_continuous_sec),
        "optional_label_min_finite_fraction": optional_label_min_finite_fraction,
        "optional_label_finite_fraction_overrides": optional_label_finite_fraction_overrides,
        "valid_only": bool(args.valid_only),
        "resume_existing": bool(args.resume_existing),
        "records_resumed": int(len(completed_source_rows)),
        "records_run": int(len(tasks_to_run)),
        "records_scanned": int(len(record_df)),
        "window_rows_written": int(n_window_rows),
        "total_windows": int(record_df["n_windows"].sum()) if not record_df.empty else 0,
        "total_level1_windows": int(record_df["n_level1_windows"].sum()) if not record_df.empty else 0,
        "total_level2_windows": int(record_df["n_level2_windows"].sum()) if not record_df.empty else 0,
        "total_level3_windows": int(record_df["n_level3_windows"].sum()) if not record_df.empty else 0,
        "total_level4_windows": int(record_df["n_level4_windows"].sum()) if not record_df.empty else 0,
        "total_waveform_qc_windows": int(record_df["n_waveform_qc_windows"].sum()) if not record_df.empty else 0,
        "total_level3_good_windows": int(record_df["n_level3_good_windows"].sum()) if not record_df.empty else 0,
        "total_tau_candidate_windows": int(record_df["n_tau_candidate_windows"].sum()) if not record_df.empty else 0,
        "subjects_with_waveform_qc_windows": int((subject_summary["n_waveform_qc_windows"] > 0).sum()) if not subject_summary.empty else 0,
        "subjects_with_level3_windows": int((subject_summary["n_level3_windows"] > 0).sum()) if not subject_summary.empty else 0,
        "subjects_with_level4_windows": int((subject_summary["n_level4_windows"] > 0).sum()) if not subject_summary.empty else 0,
        "subjects_with_tau_candidate_windows": int((subject_summary["n_tau_candidate_windows"] > 0).sum()) if not subject_summary.empty else 0,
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


def _split_targets_from_fractions(total: int, fractions: dict[str, float]) -> dict[str, int]:
    if total <= 0:
        raise ValueError("Cannot split zero eligible subjects.")
    split_names = list(SPLITS)
    vals = [float(fractions[name]) for name in split_names]
    if any(v < 0.0 for v in vals):
        raise ValueError("Split fractions must be non-negative.")
    frac_sum = float(sum(vals))
    if not np.isfinite(frac_sum) or frac_sum <= 0.0:
        raise ValueError("At least one split fraction must be positive.")
    vals = [v / frac_sum for v in vals]
    ideals = [float(total) * v for v in vals]
    floors = [int(math.floor(x)) for x in ideals]
    remaining = int(total - sum(floors))
    order = sorted(range(len(vals)), key=lambda i: (ideals[i] - floors[i], vals[i]), reverse=True)
    out = floors[:]
    for i in order[:remaining]:
        out[i] += 1
    return dict(zip(split_names, out))


def _make_subject_strata(subject_df: pd.DataFrame, n_strata: int) -> list[pd.DataFrame]:
    if "stratification_key" in subject_df.columns:
        ordered = subject_df.sort_values(
            ["stratification_key", "n_good_windows", "subject_id"],
            ascending=[True, True, True],
        ).reset_index(drop=True)
        return [
            group.copy().reset_index(drop=True)
            for _, group in ordered.groupby("stratification_key", sort=True)
        ]
    ordered = subject_df.sort_values(["n_good_windows", "subject_id"], ascending=[True, True]).reset_index(drop=True)
    if ordered.empty:
        return []
    n = min(max(1, int(n_strata)), len(ordered))
    return [ordered.iloc[idx].copy() for idx in np.array_split(np.arange(len(ordered)), n) if len(idx)]


def _add_stratification_key(subject_df: pd.DataFrame, n_count_bins: int) -> pd.DataFrame:
    out = subject_df.sort_values(["n_good_windows", "subject_id"], ascending=[True, True]).reset_index(drop=True)
    if out.empty:
        out["window_count_bin"] = pd.Series(dtype=int)
        out["stratification_key"] = pd.Series(dtype=str)
        return out

    n_bins = min(max(1, int(n_count_bins)), len(out))
    bin_ids = np.zeros(len(out), dtype=np.int64)
    for bin_id, indices in enumerate(np.array_split(np.arange(len(out)), n_bins)):
        bin_ids[indices] = int(bin_id)
    out["window_count_bin"] = bin_ids

    bool_cols = ["has_level3_nibp", "has_cvp_any", "has_co_any", "has_cvp_co", "has_svr"]
    for col in bool_cols:
        if col not in out.columns:
            out[col] = False
        out[col] = out[col].map(_truthy)

    out["stratification_key"] = [
        (
            f"w{int(row.window_count_bin)}"
            f"_nibp{int(bool(row.has_level3_nibp))}"
            f"_cvp{int(bool(row.has_cvp_any))}"
            f"_co{int(bool(row.has_co_any))}"
        )
        for row in out.itertuples(index=False)
    ]
    return out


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


def _assign_kfolds_stratified(
    selected: pd.DataFrame,
    n_folds: int,
    seed: int,
) -> pd.DataFrame:
    if int(n_folds) < 3:
        raise ValueError("--n-folds must be at least 3 so each fold can define train/validation/testing.")
    if len(selected) < int(n_folds):
        raise ValueError(f"Need at least {n_folds} eligible subjects for {n_folds}-fold assignment.")

    rows: list[pd.DataFrame] = []
    for stratum_id, group in selected.groupby("stratum", sort=True):
        subjects = group.copy().reset_index(drop=True)
        rng = random.Random(_stable_seed(seed, "kfold", stratum_id))
        order = list(range(len(subjects)))
        rng.shuffle(order)
        subjects = subjects.iloc[order].reset_index(drop=True)

        fold_order = [int((i + int(stratum_id)) % int(n_folds)) for i in range(int(n_folds))]
        subjects["fold_id"] = [fold_order[i % int(n_folds)] for i in range(len(subjects))]
        rows.append(subjects)

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(out) != len(selected):
        raise RuntimeError(f"Internal kfold assignment mismatch: {len(out)} != {len(selected)}")
    if out["subject_key"].astype(str).duplicated().any():
        raise RuntimeError("Internal kfold assignment duplicated a subject.")
    observed_folds = sorted(int(x) for x in out["fold_id"].unique())
    expected_folds = list(range(int(n_folds)))
    if observed_folds != expected_folds:
        raise RuntimeError(f"K-fold assignment produced folds {observed_folds}, expected {expected_folds}")
    return out


def _split_from_fold(fold_id: int, *, fold_index: int, n_folds: int) -> str:
    if int(fold_id) == int(fold_index):
        return "testing"
    if int(fold_id) == ((int(fold_index) + 1) % int(n_folds)):
        return "validation"
    return "training"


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


def _count_truthy(values: pd.Series) -> int:
    return int(sum(1 for value in values if _truthy(value)))


def _eligible_window_mask(qc_df: pd.DataFrame, *, mode: str, eligible_level: int) -> tuple[pd.Series, str]:
    if mode == "waveform_qc":
        if "waveform_qc_pass" not in qc_df.columns:
            raise ValueError("QC windows CSV is missing required column 'waveform_qc_pass' for waveform_qc eligibility.")
        return qc_df["waveform_qc_pass"].map(_truthy), "waveform_qc_pass"
    if mode == "level":
        if int(eligible_level) < 1 or int(eligible_level) > 4:
            raise ValueError("--eligible-level must be one of 1, 2, 3, or 4.")
        return qc_df["eligibility_level"] >= int(eligible_level), f"level_{int(eligible_level)}_plus"
    raise ValueError("--eligible-mode must be 'waveform_qc' or 'level'.")


def command_split_sample(args: argparse.Namespace) -> int:
    qc_path = Path(args.qc_windows).expanduser().resolve()
    qc_df = _read_manifest_csv(qc_path, purpose="QC windows")
    required = {
        "eligibility_level",
        "waveform_qc_pass",
        "subject_id",
        "record_id",
        "parquet",
        "fs",
        "window_index",
        "start_row",
        "end_row",
    }
    missing = required - set(qc_df.columns)
    if missing:
        raise ValueError(f"QC windows CSV is missing required columns: {sorted(missing)}")

    qc_df = qc_df.copy()
    qc_df["subject_key"] = qc_df["subject_id"].astype(str)
    qc_df["eligibility_level"] = pd.to_numeric(qc_df["eligibility_level"], errors="raise").astype(int)
    for optional_flag in ("has_CVP", "has_CO", "has_SVR"):
        if optional_flag not in qc_df.columns:
            qc_df[optional_flag] = False
    eligible_mode = str(args.eligible_mode)
    eligible_level = int(args.eligible_level)
    eligible_mask, eligible_selector = _eligible_window_mask(
        qc_df,
        mode=eligible_mode,
        eligible_level=eligible_level,
    )
    good = qc_df[eligible_mask].copy()
    if good.empty:
        raise ValueError(f"QC windows CSV contains no windows matching eligibility selector {eligible_selector!r}.")

    split_cfg = {
        "training": (int(args.training_min_windows), int(args.training_max_windows), float(args.training_alpha)),
        "validation": (int(args.validation_min_windows), int(args.validation_max_windows), float(args.validation_alpha)),
        "testing": (int(args.testing_min_windows), int(args.testing_max_windows), float(args.testing_alpha)),
    }
    eligibility_min = int(args.eligibility_min_windows) if args.eligibility_min_windows is not None else min(
        cfg[0] for cfg in split_cfg.values()
    )

    all_subject_counts = (
        qc_df.groupby("subject_key", dropna=False)
        .agg(
            subject_id=("subject_id", "first"),
            n_records=("record_id", lambda x: x.astype(str).nunique()),
            n_level1_windows=("eligibility_level", lambda x: int((x >= 1).sum())),
            n_level2_windows=("eligibility_level", lambda x: int((x >= 2).sum())),
            n_level3_windows=("eligibility_level", lambda x: int((x >= 3).sum())),
            n_level4_windows=("eligibility_level", lambda x: int((x >= 4).sum())),
            n_waveform_qc_windows=("waveform_qc_pass", _count_truthy),
            has_cvp_any=("has_CVP", lambda x: any(_truthy(v) for v in x)),
            has_co_any=("has_CO", lambda x: any(_truthy(v) for v in x)),
            has_svr=("has_SVR", lambda x: any(_truthy(v) for v in x)),
        )
        .reset_index()
    )
    eligible_counts = (
        good.groupby("subject_key", dropna=False)
        .agg(n_good_windows=("eligibility_level", "size"))
        .reset_index()
    )
    subject_summary = all_subject_counts.merge(eligible_counts, on="subject_key", how="left")
    subject_summary["n_good_windows"] = subject_summary["n_good_windows"].fillna(0).astype(int)
    subject_summary["has_level3_nibp"] = subject_summary["n_level3_windows"] > 0
    subject_summary["has_cvp_co"] = subject_summary["has_cvp_any"].map(_truthy) & subject_summary["has_co_any"].map(_truthy)
    subject_summary = _add_stratification_key(subject_summary, int(args.strata))
    eligible = subject_summary[subject_summary["n_good_windows"] >= eligibility_min].copy()
    if eligible.empty:
        raise ValueError(
            f"No subjects have at least {eligibility_min} windows matching {eligible_selector!r}."
        )

    split_mode = str(args.split_mode)
    if split_mode not in {"holdout", "kfold"}:
        raise ValueError("--split-mode must be 'holdout' or 'kfold'.")

    if split_mode == "holdout":
        explicit_counts = [
            args.n_training_subjects,
            args.n_validation_subjects,
            args.n_testing_subjects,
        ]
        if any(v is not None for v in explicit_counts):
            if any(v is None for v in explicit_counts):
                raise ValueError(
                    "When using explicit split counts, provide all of "
                    "--n-training-subjects, --n-validation-subjects, and --n-testing-subjects."
                )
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
        else:
            total_subjects = int(len(eligible))
            split_targets = _split_targets_from_fractions(
                total_subjects,
                {
                    "training": float(args.training_frac),
                    "validation": float(args.validation_frac),
                    "testing": float(args.testing_frac),
                },
            )

        selected = _select_subjects_stratified(
            eligible=eligible,
            total_target=total_subjects,
            n_strata=int(args.strata),
            seed=int(args.seed),
        )
        split_subjects = _assign_splits_stratified(selected, split_targets, seed=int(args.seed))
        split_subjects["fold_id"] = 0
    else:
        if any(
            v is not None
            for v in [args.n_training_subjects, args.n_validation_subjects, args.n_testing_subjects]
        ):
            raise ValueError("Explicit split counts are not supported with --split-mode kfold.")
        n_folds = int(args.n_folds)
        fold_index = int(args.fold_index)
        if fold_index < 0 or fold_index >= n_folds:
            raise ValueError("--fold-index must satisfy 0 <= fold-index < n-folds.")
        total_subjects = int(len(eligible))
        split_targets = {}
        selected = _select_subjects_stratified(
            eligible=eligible,
            total_target=total_subjects,
            n_strata=int(args.strata),
            seed=int(args.seed),
        )
        split_subjects = _assign_kfolds_stratified(selected, n_folds=n_folds, seed=int(args.seed))
        split_subjects["split"] = [
            _split_from_fold(int(fid), fold_index=fold_index, n_folds=n_folds)
            for fid in split_subjects["fold_id"].tolist()
        ]
        split_targets = {
            split: int((split_subjects["split"] == split).sum()) for split in SPLITS
        }

    active_fold_index = int(args.fold_index) if split_mode == "kfold" else 0
    active_n_folds = int(args.n_folds) if split_mode == "kfold" else 1
    split_subjects["split_mode"] = split_mode
    split_subjects["active_fold_index"] = active_fold_index
    split_subjects["n_folds"] = active_n_folds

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
        sampled["fold_id"] = int(subj["fold_id"])
        sampled["split_mode"] = split_mode
        sampled["active_fold_index"] = active_fold_index
        sampled["n_folds"] = active_n_folds
        sampled["split_subject_order"] = int(subject_order)
        sampled["subject_window_order"] = np.arange(len(sampled), dtype=np.int64)
        sampled["clean_window_id"] = [
            f"{split}_{_safe_token(subject_key)}_{i:06d}" for i in range(len(sampled))
        ]
        selected_windows.append(sampled)
        subject_rows.append(
            {
                "split": split,
                "fold_id": int(subj["fold_id"]),
                "split_mode": split_mode,
                "active_fold_index": active_fold_index,
                "n_folds": active_n_folds,
                "subject_id": subj["subject_id"],
                "subject_key": subject_key,
                "stratum": int(subj["stratum"]),
                "stratification_key": str(subj.get("stratification_key", "")),
                "window_count_bin": int(subj.get("window_count_bin", -1)),
                "n_records": int(subj["n_records"]),
                "n_good_windows": n_good,
                "n_level1_windows": int(subj.get("n_level1_windows", 0)),
                "n_level2_windows": int(subj.get("n_level2_windows", 0)),
                "n_level3_windows": int(subj.get("n_level3_windows", 0)),
                "n_level4_windows": int(subj.get("n_level4_windows", 0)),
                "n_waveform_qc_windows": int(subj.get("n_waveform_qc_windows", 0)),
                "has_level3_nibp": bool(_truthy(subj.get("has_level3_nibp", False))),
                "has_cvp_any": bool(_truthy(subj.get("has_cvp_any", False))),
                "has_co_any": bool(_truthy(subj.get("has_co_any", False))),
                "has_cvp_co": bool(_truthy(subj.get("has_cvp_co", False))),
                "has_svr": bool(_truthy(subj.get("has_svr", False))),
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
    subject_split_counts = selected_df.groupby("subject_key")["split"].nunique()
    if int((subject_split_counts > 1).sum()) != 0:
        raise RuntimeError("Subject-level split leakage detected in selected windows.")
    subject_sampling = pd.DataFrame(subject_rows)
    anchor_subjects_by_split = {}
    for split in SPLITS:
        part = subject_sampling[subject_sampling["split"] == split]
        anchor_subjects_by_split[split] = {
            "n_subjects": int(len(part)),
            "n_level3_nibp": int(part["has_level3_nibp"].map(_truthy).sum()) if "has_level3_nibp" in part.columns else 0,
            "n_CVP": int(part["has_cvp_any"].map(_truthy).sum()) if "has_cvp_any" in part.columns else 0,
            "n_CO": int(part["has_co_any"].map(_truthy).sum()) if "has_co_any" in part.columns else 0,
            "n_CVP_CO": int(part["has_cvp_co"].map(_truthy).sum()) if "has_cvp_co" in part.columns else 0,
            "n_SVR": int(part["has_svr"].map(_truthy).sum()) if "has_svr" in part.columns else 0,
        }
    optional_label_valid_cols = sorted(
        col
        for col in selected_df.columns
        if str(col).endswith("_valid") and str(col) != "qc_valid" and not str(col).startswith("nibp_")
    )
    label_windows_by_split = {}
    for split in SPLITS:
        part = selected_df[selected_df["split"] == split]
        label_windows_by_split[split] = {
            col.removesuffix("_valid"): int(part[col].map(_truthy).sum())
            for col in optional_label_valid_cols
        }
    subject_sampling.to_csv(subject_sampling_path, index=False)
    split_subjects.to_csv(split_subjects_path, index=False)
    selected_df.to_csv(selected_windows_path, index=False)

    summary = {
        "qc_windows": str(qc_path),
        "split_mode": split_mode,
        "fold_index": int(args.fold_index) if split_mode == "kfold" else 0,
        "n_folds": int(args.n_folds) if split_mode == "kfold" else 1,
        "eligible_mode": eligible_mode,
        "eligible_selector": eligible_selector,
        "eligible_level": eligible_level,
        "eligible_subjects": int(len(eligible)),
        "eligibility_min_windows": eligibility_min,
        "split_fractions": {
            "training": float(args.training_frac),
            "validation": float(args.validation_frac),
            "testing": float(args.testing_frac),
        },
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
        "anchor_subjects_by_split": anchor_subjects_by_split,
        "optional_label_windows_by_split": label_windows_by_split,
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
    return names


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


def _float_or_nan(value: Any) -> float:
    if _is_missing_scalar(value):
        return float("nan")
    out = float(value)
    return out if np.isfinite(out) else float("nan")


def _nibp_label_constants(spec: pd.Series) -> dict[str, Any]:
    return {
        "nibp_sbp_label": _float_or_nan(spec.get("nibp_sbp", float("nan"))),
        "nibp_dbp_label": _float_or_nan(spec.get("nibp_dbp", float("nan"))),
        "nibp_map_label": _float_or_nan(spec.get("nibp_map", float("nan"))),
        "nibp_valid": bool(_truthy(spec.get("nibp_range_pass", False))),
        "nearest_nibp_delta_sec": _float_or_nan(spec.get("nearest_nibp_delta_sec", float("nan"))),
    }


def _window_optional_metadata_constants(spec: pd.Series) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in _optional_metadata_columns(spec.index):
        value = spec.get(name, "")
        if not _is_missing_scalar(value):
            out[name] = value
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
                    optional_metadata = {
                        key: value
                        for key, value in _window_optional_metadata_constants(specs.loc[j]).items()
                        if key not in table.column_names
                    }
                    table = _append_constant_columns(
                        table,
                        {
                            "clean_window_id": str(specs.loc[j, "clean_window_id"]),
                            "clean_window_order": int(specs.loc[j, "subject_window_order"]),
                            "clean_source_row_start": s0,
                            "clean_source_row_end": s1,
                            **_nibp_label_constants(specs.loc[j]),
                            **optional_metadata,
                            **_optional_signal_label_constants(specs.loc[j]),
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
        "nibp_sbp",
        "nibp_dbp",
        "nibp_map",
        "nibp_range_pass",
        "nearest_nibp_delta_sec",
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
    if "split_mode" not in selected.columns:
        selected["split_mode"] = "holdout"
    selected["split_mode"] = selected["split_mode"].astype(str)
    split_modes = sorted(selected["split_mode"].unique().tolist())
    if len(split_modes) != 1:
        raise ValueError(f"selected windows CSV must contain one split_mode, found {split_modes}.")
    materialize_split_mode = split_modes[0]
    if materialize_split_mode not in {"holdout", "kfold"}:
        raise ValueError(f"selected windows CSV contains unsupported split_mode {materialize_split_mode!r}.")
    if materialize_split_mode == "kfold":
        if "active_fold_index" not in selected.columns:
            raise ValueError("kfold selected windows CSV must include active_fold_index.")
        if "n_folds" not in selected.columns:
            raise ValueError("kfold selected windows CSV must include n_folds.")
        active_fold_values = sorted(selected["active_fold_index"].astype(int).unique().tolist())
        if len(active_fold_values) != 1:
            raise ValueError(f"kfold selected windows CSV must contain one active_fold_index, found {active_fold_values}.")
        active_fold_index = int(active_fold_values[0])
        n_fold_values = sorted(selected["n_folds"].astype(int).unique().tolist())
        if len(n_fold_values) != 1:
            raise ValueError(f"kfold selected windows CSV must contain one n_folds value, found {n_fold_values}.")
        n_folds = int(n_fold_values[0])
        if active_fold_index < 0 or active_fold_index >= n_folds:
            raise ValueError("kfold selected windows CSV has active_fold_index outside [0, n_folds).")
        fold_prefix = f"fold_{active_fold_index:03d}"
        meta_dir = meta_dir / fold_prefix
        meta_dir.mkdir(parents=True, exist_ok=True)
        run_artifact_dir = out_dir / fold_prefix
        run_artifact_dir.mkdir(parents=True, exist_ok=True)
    else:
        active_fold_index = 0
        n_folds = 1
        fold_prefix = ""
        run_artifact_dir = out_dir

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
            shard_prefix = f"{fold_prefix}/" if fold_prefix else ""
            shard_name = (
                f"{shard_prefix}{split}/subject_{_safe_token(subject_id)}/"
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
                    "split": split,
                    "split_mode": materialize_split_mode,
                    "fold_id": int(shard_specs["fold_id"].iloc[0]) if "fold_id" in shard_specs.columns else 0,
                    "active_fold_index": active_fold_index,
                    "n_folds": n_folds,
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
                "split_mode": materialize_split_mode,
                "fold_id": int(shard_specs["fold_id"].iloc[0]) if "fold_id" in shard_specs.columns else 0,
                "active_fold_index": active_fold_index,
                "n_folds": n_folds,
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

    materialized_manifest = run_artifact_dir / "materialized_windows_manifest.csv"
    pd.DataFrame(window_manifest_rows).to_csv(materialized_manifest, index=False)
    summary = {
        "selected_windows": str(selected_path),
        "out_dir": str(out_dir),
        "run_artifact_dir": str(run_artifact_dir),
        "split_mode": materialize_split_mode,
        "active_fold_index": active_fold_index,
        "n_folds": n_folds,
        "windows_per_shard": int(args.windows_per_shard),
        "meta_csvs": output_meta_paths,
        "materialized_windows_manifest": str(materialized_manifest),
        "shards_by_split": {split: int(len(rows_by_split[split])) for split in SPLITS},
        "windows_by_split": {split: int((selected["split"] == split).sum()) for split in SPLITS},
    }
    _json_dump(run_artifact_dir / "materialize_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "VitalDB cleaning pipeline: convert raw cases with required waveform/NIBP tracks plus optional covariates, inspect raw signals, "
            "assign Level 1-4 eligibility, split subjects without leakage, sample temporally dispersed "
            "windows, and materialize training shards."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="Download/convert VitalDB cases with explicit ECG_II, PLETH, ART, NIBP, and optional covariate tracks.")
    p.add_argument("--clinical-csv", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--meta-dir", required=True)
    p.add_argument("--tracks", nargs=3, default=["ECG_II", "PLETH", "ART"])
    p.add_argument("--nibp-tracks", nargs=3, default=["Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP", "Solar8000/NIBP_MBP"])
    p.add_argument(
        "--optional-tracks",
        nargs="*",
        default=list(DEFAULT_OPTIONAL_TRACK_SPECS),
        help=(
            "Optional NAME=TRACK1|TRACK2 covariates to load when present. "
            "Alias tracks are coalesced row-wise in the given order, and missing optional tracks do not affect cohort eligibility."
        ),
    )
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
    p.add_argument("--nibp-window-sec", type=float, default=300.0, help="Nearest NIBP observation must be within this many seconds of the window midpoint.")
    p.add_argument(
        "--tau-min-continuous-sec",
        type=float,
        default=30.0,
        help=(
            "Minimum contiguous duration for tau_candidate_duration_pass from waveform QC; "
            "Level 4 remains the nested Level 3 NIBP-QC subset with the same duration rule."
        ),
    )
    p.add_argument(
        "--optional-label-min-finite-fraction",
        type=float,
        default=0.0,
        help=(
            "Default minimum finite fraction required for optional window labels. "
            "A value of 0 requires at least one finite sample; per-signal overrides can make waveform-like labels stricter."
        ),
    )
    p.add_argument(
        "--optional-label-finite-fraction",
        nargs="*",
        default=list(DEFAULT_OPTIONAL_LABEL_FINITE_FRACTION_OVERRIDES),
        help=(
            "Per-signal optional label finite-fraction thresholds, e.g. CVP=0.8 CO=0.0. "
            "Names refer to converted optional columns after NAME=TRACK aliasing."
        ),
    )
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument(
        "--resume-existing",
        action="store_true",
        help=(
            "Resume an interrupted QC run by keeping complete source_manifest_row records "
            "from an existing qc_windows.csv and rerunning missing or partial records."
        ),
    )
    p.add_argument("--valid-only", action="store_true", help="Diagnostic only: write only Level 3+ rows. Do not use this for the main waveform-QC cohort.")
    p.set_defaults(func=command_qc)

    p = sub.add_parser("split-sample", help="Split eligible subjects and sample temporally dispersed eligible windows.")
    p.add_argument("--qc-windows", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--strata", type=int, default=10)
    p.add_argument("--eligible-mode", choices=["waveform_qc", "level"], default="waveform_qc")
    p.add_argument("--eligible-level", type=int, default=3)
    p.add_argument("--split-mode", choices=["holdout", "kfold"], default="holdout")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--fold-index", type=int, default=0)
    p.add_argument("--training-frac", type=float, default=0.70)
    p.add_argument("--validation-frac", type=float, default=0.15)
    p.add_argument("--testing-frac", type=float, default=0.15)
    p.add_argument("--n-training-subjects", type=int, default=None)
    p.add_argument("--n-validation-subjects", type=int, default=None)
    p.add_argument("--n-testing-subjects", type=int, default=None)
    p.add_argument("--eligibility-min-windows", type=int, default=None)
    p.add_argument("--training-min-windows", type=int, default=1)
    p.add_argument("--training-max-windows", type=int, default=800)
    p.add_argument("--training-alpha", type=float, default=1.0)
    p.add_argument("--validation-min-windows", type=int, default=1)
    p.add_argument("--validation-max-windows", type=int, default=500)
    p.add_argument("--validation-alpha", type=float, default=1.0)
    p.add_argument("--testing-min-windows", type=int, default=1)
    p.add_argument("--testing-max-windows", type=int, default=500)
    p.add_argument("--testing-alpha", type=float, default=1.0)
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
