#!/usr/bin/env python3
"""Attach materialized VitalDB CO labels and ECG-HR to window-level exports.

The join key is (subject_id, record_id, clean_window_order). This keeps model
evaluation outputs separate from data labels while producing an analysis table
for downstream CO calibration.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .dataset_vitaldb4 import (
    VitalWindowCriteria,
    match_ecg_to_abp_peaks,
    validate_abp_window,
    validate_ecg_window,
)


KEY_COLUMNS = ("subject_id", "record_id", "clean_window_order")
HR_METHOD_ID = "ecg_abp_monotone_matched_rr_median_v1"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Attach CO labels and ECG-derived HR to HIPNO window metrics."
    )
    p.add_argument(
        "--window_csv",
        required=True,
        help="Window metrics CSV produced by a HIPNO waveform evaluation.",
    )
    p.add_argument("--meta_csv", required=True, help="Materialized split metadata CSV.")
    p.add_argument("--out_csv", required=True)
    p.add_argument("--min_co_l_min", type=float, default=1.0)
    p.add_argument("--max_co_l_min", type=float, default=15.0)
    p.add_argument("--arrow_use_threads", type=int, default=0)
    p.add_argument(
        "--checkpoint_path",
        default="",
        help=(
            "Checkpoint file used to create window_csv. If omitted, the unique path in "
            "window_csv['checkpoint'] is used. Its bytes are hashed; no placeholder is accepted."
        ),
    )
    return p.parse_args()


def _require_columns(df: pd.DataFrame, cols: tuple[str, ...] | list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["subject_id"] = pd.to_numeric(out["subject_id"], errors="coerce").astype("Int64")
    out["record_id"] = out["record_id"].astype(str)
    out["clean_window_order"] = pd.to_numeric(out["clean_window_order"], errors="coerce").astype("Int64")
    if out[list(KEY_COLUMNS)].isna().any(axis=None):
        bad = out[out[list(KEY_COLUMNS)].isna().any(axis=1)].head(5)
        raise ValueError(f"Non-finite window join keys found, examples:\n{bad[list(KEY_COLUMNS)]}")
    return out


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value) and np.isfinite(float(value))
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y", "valid"}


def _scalar(values: np.ndarray, idx: int):
    value = values[int(idx)]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _source_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "null", "<na>"} else text


def _sha256_file(path: Path) -> str:
    source = path.expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Checkpoint provenance requires a regular file: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _attach_checkpoint_sha256(
    window: pd.DataFrame,
    explicit_checkpoint: str,
) -> tuple[pd.DataFrame, str, Path]:
    output = window.copy()
    if explicit_checkpoint:
        checkpoint_path = Path(explicit_checkpoint).expanduser().resolve(strict=True)
        output["checkpoint"] = str(checkpoint_path)
    else:
        if "checkpoint" not in output.columns:
            raise ValueError(
                "window_csv has no checkpoint column; provide --checkpoint_path so its real "
                "file content can be hashed."
            )
        checkpoint_values = output["checkpoint"].astype("string").str.strip()
        invalid = checkpoint_values.isna() | checkpoint_values.eq("")
        if bool(invalid.any()):
            raise ValueError("window_csv contains empty checkpoint paths.")
        unique_paths = checkpoint_values.unique().tolist()
        if len(unique_paths) != 1:
            raise ValueError(f"window_csv contains multiple checkpoint paths: {unique_paths}.")
        checkpoint_path = Path(str(unique_paths[0])).expanduser().resolve(strict=True)

    digest = _sha256_file(checkpoint_path)
    if "checkpoint_sha256" in output.columns:
        existing = output["checkpoint_sha256"].astype("string").str.strip()
        nonempty = existing[existing.notna() & existing.ne("")].unique().tolist()
        if nonempty and nonempty != [digest]:
            raise ValueError(
                f"window_csv checkpoint_sha256 {nonempty} does not match actual file hash {digest}."
            )
    output["checkpoint_sha256"] = digest
    return output, digest, checkpoint_path


def _hr_from_peaks(peaks: np.ndarray, fs: float) -> float:
    peaks = np.asarray(peaks, dtype=np.int64).reshape(-1)
    if peaks.size < 2:
        return float("nan")
    rr = np.diff(peaks.astype(float)) / float(fs)
    rr = rr[np.isfinite(rr) & (rr > 0.0)]
    if rr.size == 0:
        return float("nan")
    return float(60.0 / np.median(rr))


def _lag_audit(lags_sec: np.ndarray, criteria: VitalWindowCriteria) -> dict[str, float | bool]:
    lags = np.asarray(lags_sec, dtype=float).reshape(-1)
    mean = float(np.mean(lags)) if lags.size else float("nan")
    cv = float(np.std(lags) / mean) if lags.size and mean > 0.0 else float("nan")
    valid = (
        lags.size >= int(criteria.min_matched_ecg_abp_beats)
        and np.isfinite(lags).all()
        and bool((lags >= float(criteria.min_ecg_abp_lag_sec)).all())
        and bool((lags <= float(criteria.max_ecg_abp_lag_sec)).all())
        and np.isfinite(cv)
        and cv <= float(criteria.max_ecg_abp_lag_cv)
    )
    return {
        "ecg_abp_lag_mean_sec": mean,
        "ecg_abp_lag_cv": cv,
        "ecg_abp_lag_valid": bool(valid),
    }


def _matched_ecg_hr(
    ecg: np.ndarray,
    abp: np.ndarray,
    fs: float,
) -> dict[str, float | int]:
    criteria = VitalWindowCriteria()
    raw_r_peaks = validate_ecg_window(
        np.asarray(ecg, dtype=float),
        float(fs),
        criteria,
    )
    abp_ok, abp_peaks, _ = validate_abp_window(
        np.asarray(abp, dtype=float),
        float(fs),
        criteria,
    )
    raw_hr = _hr_from_peaks(raw_r_peaks, fs)
    if raw_r_peaks.size == 0 or not abp_ok:
        return {
            "hr_ecg_raw_bpm": raw_hr,
            "hr_ecg_bpm": float("nan"),
            "n_ecg_peaks_raw": int(raw_r_peaks.size),
            "n_ecg_peaks_matched": 0,
            "n_abp_peaks_for_hr": int(abp_peaks.size),
            "ecg_abp_hr_match_fraction": 0.0,
            "ecg_abp_lag_mean_sec": float("nan"),
            "ecg_abp_lag_cv": float("nan"),
            "ecg_abp_lag_valid": False,
        }

    matched_r, _, lags_sec = match_ecg_to_abp_peaks(
        raw_r_peaks,
        abp_peaks,
        float(fs),
        criteria,
    )
    denominator = max(1, min(int(raw_r_peaks.size), int(abp_peaks.size)))
    match_fraction = float(matched_r.size) / float(denominator)
    matched_hr = _hr_from_peaks(matched_r, fs)
    lag_audit = _lag_audit(lags_sec, criteria)
    if (
        matched_r.size < int(criteria.min_matched_ecg_abp_beats)
        or match_fraction < float(criteria.min_ecg_abp_match_fraction)
        or not np.isfinite(matched_hr)
        or not float(criteria.min_hr_bpm) <= matched_hr <= float(criteria.max_hr_bpm)
        or not bool(lag_audit["ecg_abp_lag_valid"])
    ):
        matched_hr = float("nan")

    return {
        "hr_ecg_raw_bpm": raw_hr,
        "hr_ecg_bpm": matched_hr,
        "n_ecg_peaks_raw": int(raw_r_peaks.size),
        "n_ecg_peaks_matched": int(matched_r.size),
        "n_abp_peaks_for_hr": int(abp_peaks.size),
        "ecg_abp_hr_match_fraction": match_fraction,
        **lag_audit,
    }


def _resolve_parquet(path_text: str, meta_dir: Path) -> Path:
    path = Path(str(path_text))
    if not path.is_absolute():
        path = meta_dir / path
    return path


def extract_labels(window_df: pd.DataFrame, meta_csv: str, *, arrow_use_threads: bool) -> pd.DataFrame:
    meta_path = Path(meta_csv)
    meta = pd.read_csv(meta_path)
    _require_columns(meta, ["subject_id", "record_id", "parquet"], str(meta_path))

    needed = {
        (int(row.subject_id), str(row.record_id), int(row.clean_window_order))
        for row in window_df.loc[:, KEY_COLUMNS].itertuples(index=False)
    }
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, str, int]] = set()
    meta_dir = meta_path.parent

    for meta_row in meta.itertuples(index=False):
        subject_id = int(getattr(meta_row, "subject_id"))
        record_id = str(getattr(meta_row, "record_id"))
        if not any(k[0] == subject_id and k[1] == record_id for k in needed):
            continue

        parquet_path = _resolve_parquet(str(getattr(meta_row, "parquet")), meta_dir)
        if not parquet_path.exists():
            raise FileNotFoundError(f"Materialized parquet not found: {parquet_path}")

        parquet = pq.ParquetFile(parquet_path, memory_map=True)
        names = set(parquet.schema_arrow.names)
        required = [
            "II",
            "ABP",
            "fs",
            "subject_id",
            "record_id",
            "clean_window_order",
            "co_label",
        ]
        missing = [c for c in required if c not in names]
        if missing:
            raise ValueError(f"{parquet_path} is missing required columns: {missing}")
        optional = [c for c in ("co_valid", "co_label_source") if c in names]
        columns = required + optional
        table = parquet.read(columns=columns, use_threads=bool(arrow_use_threads))
        orders = table.column("clean_window_order").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64)
        if orders.size == 0:
            continue
        changes = np.flatnonzero(orders[1:] != orders[:-1]) + 1
        starts = np.concatenate([np.asarray([0], dtype=np.int64), changes.astype(np.int64)])
        ends = np.concatenate([changes.astype(np.int64), np.asarray([orders.size], dtype=np.int64)])

        ecg = table.column("II").combine_chunks().to_numpy(zero_copy_only=False).astype(float)
        abp = table.column("ABP").combine_chunks().to_numpy(zero_copy_only=False).astype(float)
        fs_col = table.column("fs").combine_chunks().to_numpy(zero_copy_only=False).astype(float)
        co_label = table.column("co_label").combine_chunks().to_numpy(zero_copy_only=False)
        co_valid = table.column("co_valid").combine_chunks().to_numpy(zero_copy_only=False) if "co_valid" in names else None
        co_source = (
            table.column("co_label_source").combine_chunks().to_numpy(zero_copy_only=False)
            if "co_label_source" in names
            else None
        )

        for s0, s1 in zip(starts, ends):
            clean_order = int(orders[int(s0)])
            key = (subject_id, record_id, clean_order)
            if key not in needed or key in seen:
                continue
            raw = pd.to_numeric(pd.Series([_scalar(co_label, int(s0))]), errors="coerce").iloc[0]
            valid_raw = bool(np.isfinite(raw))
            if co_valid is not None:
                valid_raw = valid_raw and _truthy(_scalar(co_valid, int(s0)))
            source = _source_text(_scalar(co_source, int(s0))) if co_source is not None else ""
            hr = _matched_ecg_hr(
                ecg[int(s0) : int(s1)],
                abp[int(s0) : int(s1)],
                float(fs_col[int(s0)]),
            )
            rows.append(
                {
                    "subject_id": subject_id,
                    "record_id": record_id,
                    "clean_window_order": clean_order,
                    "co_ref_l_min": float(raw) if np.isfinite(raw) else float("nan"),
                    "co_valid_raw": bool(valid_raw),
                    "co_label_source": source,
                    "hr_method_id": HR_METHOD_ID,
                    **hr,
                }
            )
            seen.add(key)

    missing_keys = needed - seen
    if missing_keys:
        examples = sorted(missing_keys)[:5]
        raise RuntimeError(f"Could not match {len(missing_keys)} windows to materialized parquet rows; examples={examples}")
    return pd.DataFrame(rows)


def main() -> None:
    args = _parse_args()
    window = pd.read_csv(args.window_csv)
    _require_columns(window, list(KEY_COLUMNS), args.window_csv)
    window = _normalize_keys(window)
    window, checkpoint_sha256, checkpoint_path = _attach_checkpoint_sha256(
        window,
        str(args.checkpoint_path).strip(),
    )

    labels = extract_labels(window, args.meta_csv, arrow_use_threads=bool(args.arrow_use_threads))
    labels = _normalize_keys(labels)
    if labels.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("Extracted label table contains duplicate window keys.")

    out = window.merge(labels, on=list(KEY_COLUMNS), how="left", validate="one_to_one")
    out["co_label_valid_eval"] = (
        out["co_valid_raw"].astype(bool)
        & np.isfinite(pd.to_numeric(out["co_ref_l_min"], errors="coerce"))
        & (pd.to_numeric(out["co_ref_l_min"], errors="coerce") >= float(args.min_co_l_min))
        & (pd.to_numeric(out["co_ref_l_min"], errors="coerce") <= float(args.max_co_l_min))
    )
    criteria = VitalWindowCriteria()
    matched_hr = pd.to_numeric(out["hr_ecg_bpm"], errors="coerce")
    matched_count = pd.to_numeric(out["n_ecg_peaks_matched"], errors="coerce")
    match_fraction = pd.to_numeric(out["ecg_abp_hr_match_fraction"], errors="coerce")
    lag_valid = out["ecg_abp_lag_valid"].astype(bool)
    out["hr_matched_valid"] = (
        np.isfinite(matched_hr)
        & matched_count.ge(int(criteria.min_matched_ecg_abp_beats))
        & match_fraction.ge(float(criteria.min_ecg_abp_match_fraction))
        & matched_hr.ge(float(criteria.min_hr_bpm))
        & matched_hr.le(float(criteria.max_hr_bpm))
        & lag_valid
    )
    out["co_valid_eval"] = (
        out["co_label_valid_eval"].astype(bool)
        & out["hr_matched_valid"].astype(bool)
    )
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(
        f"[saved] {out_path} rows={len(out)} "
        f"co_label_valid={int(out['co_label_valid_eval'].sum())} "
        f"hr_matched_valid={int(out['hr_matched_valid'].sum())} "
        f"co_valid_eval={int(out['co_valid_eval'].sum())} "
        f"hr_matched_finite={int(np.isfinite(pd.to_numeric(out['hr_ecg_bpm'], errors='coerce')).sum())} "
        f"hr_raw_finite={int(np.isfinite(pd.to_numeric(out['hr_ecg_raw_bpm'], errors='coerce')).sum())}"
    )
    print(f"[checkpoint] path={checkpoint_path} sha256={checkpoint_sha256}")


if __name__ == "__main__":
    main()
