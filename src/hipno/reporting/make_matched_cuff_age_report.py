#!/usr/bin/env python3
"""Cuff-age coverage and blended ABP errors on one fixed matched test cohort.

This analysis is intentionally separate from direct/physics branch evaluation.
It uses the final blended predictions already present in the matched-CO test
CSV and joins them one-to-one to the exact materialized-window manifest.

For each prespecified cuff-age bin it reports both a window-weighted error
estimand and an equal-patient estimand.  Both use the same nonparametric
patient-cluster bootstrap draws so that marginal bin contrasts retain the
dependence induced by patients contributing to more than one bin.

The stored timing variable is defined by preprocessing as

    nearest_nibp_delta_sec = cuff_event_time - waveform_window_midpoint.

Consequently, ``cuff_age_sec`` below is the absolute time to the *nearest*
valid cuff observation.  It is not elapsed time since the most recent past
cuff observation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PREDICTION_KEY_COLUMNS = ("subject_id", "record_id", "clean_window_order")
MANIFEST_KEY_COLUMNS = ("subject_id", "record_id", "subject_window_order")
BIN_SPECS = (
    (0.0, 60.0, "0-60"),
    (60.0, 180.0, "61-180"),
    (180.0, 300.0, "181-300"),
)
BIN_CONTRASTS = (
    ("61-180_minus_0-60", "61-180", "0-60"),
    ("181-300_minus_0-60", "181-300", "0-60"),
    ("181-300_minus_61-180", "181-300", "61-180"),
)
ERROR_COLUMNS = (
    ("abp_mae", "blended_waveform_mae_mmhg", "mmHg"),
    ("map_abs_error", "blended_map_mae_mmhg", "mmHg"),
)
ESTIMAND_SPECS = (
    (
        "method_1_window_level",
        "window",
        "Arithmetic mean of all per-window errors in the cuff-age bin.",
    ),
    (
        "method_2_patient_aggregated",
        "patient_balanced",
        (
            "Arithmetic mean error within each patient and cuff-age bin, followed by "
            "an equal-weight arithmetic mean across contributing patients."
        ),
    ),
)
PROTOCOL_ID = "v9a_matched_test_nearest_cuff_age_blended_abp_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Report nearest-cuff coverage, age distribution, and final blended "
            "waveform/MAP MAE for the fixed matched test cohort."
        )
    )
    parser.add_argument("--matched-predictions-csv", required=True)
    parser.add_argument(
        "--co-summary-json",
        required=True,
        help="CO calibration summary that records the exact matched test CSV hash and cohort size.",
    )
    parser.add_argument(
        "--eval-summary-json",
        required=True,
        help="Evaluation summary proving endpoint=blend and nibp_mode=valid_subset.",
    )
    parser.add_argument(
        "--materialize-summary-json",
        required=True,
        help=(
            "Exact fold-level materialize_summary.json. Its recorded manifest and "
            "QC lineage are followed without path guessing."
        ),
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--expected-windows", type=int, default=15509)
    parser.add_argument("--expected-patients", type=int, default=120)
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=2000,
        help="Number of nonparametric patient-cluster bootstrap replicates.",
    )
    parser.add_argument(
        "--ci",
        type=float,
        default=95.0,
        help="Central percentile confidence-interval width.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260720,
        help="Random seed for the shared patient-cluster bootstrap draws.",
    )
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, *, purpose: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {purpose}: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{purpose} must be a JSON object: {path}")
    return value


def _resolve_recorded_file(raw: Any, *, source: Path, field: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{source} does not record a non-empty {field!r} path.")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = source.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{source} field {field!r} points to a missing file: {path}")
    return path


def _load_nibp_window_sec(qc_summary_path: Path) -> tuple[float, dict[str, Any]]:
    payload = _load_json(qc_summary_path, purpose="cleaning QC summary")
    if "nibp_window_sec" not in payload:
        raise KeyError(f"{qc_summary_path} does not record nibp_window_sec.")
    cutoff = float(payload["nibp_window_sec"])
    if not math.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError(f"{qc_summary_path} has invalid nibp_window_sec={cutoff!r}.")
    return cutoff, payload


def _load_preprocessing_lineage(
    materialize_summary_path: Path,
    *,
    meta_path: Path,
    materialized_split: str,
    expected_input_windows: int,
) -> tuple[Path, dict[str, Any]]:
    materialize = _load_json(materialize_summary_path, purpose="materialization summary")
    meta_csvs = materialize.get("meta_csvs")
    if not isinstance(meta_csvs, dict) or materialized_split not in meta_csvs:
        raise KeyError(
            f"{materialize_summary_path} does not record meta_csvs[{materialized_split!r}]."
        )
    recorded_meta = _resolve_recorded_file(
        meta_csvs[materialized_split],
        source=materialize_summary_path,
        field=f"meta_csvs.{materialized_split}",
    )
    if not recorded_meta.samefile(meta_path):
        raise ValueError(
            "Materialization lineage points to a different runtime meta CSV: "
            f"recorded={recorded_meta}, supplied={meta_path}."
        )
    windows_by_split = materialize.get("windows_by_split")
    if not isinstance(windows_by_split, dict) or int(
        windows_by_split.get(materialized_split, -1)
    ) != int(expected_input_windows):
        raise ValueError(
            f"{materialize_summary_path} windows_by_split does not match evaluation n_input_windows."
        )
    selected_path = _resolve_recorded_file(
        materialize.get("selected_windows"),
        source=materialize_summary_path,
        field="selected_windows",
    )
    manifest_path = _resolve_recorded_file(
        materialize.get("materialized_windows_manifest"),
        source=materialize_summary_path,
        field="materialized_windows_manifest",
    )
    split_summary_path = selected_path.parent / "split_sample_summary.json"
    split_summary = _load_json(split_summary_path, purpose="split/sample summary")
    recorded_selected = _resolve_recorded_file(
        split_summary.get("selected_windows_csv"),
        source=split_summary_path,
        field="selected_windows_csv",
    )
    if not recorded_selected.samefile(selected_path):
        raise ValueError(
            "Split/sample lineage points to a different selected_windows.csv: "
            f"materialize={selected_path}, split_summary={recorded_selected}."
        )
    selected_by_split = split_summary.get("selected_windows_by_split")
    if not isinstance(selected_by_split, dict) or int(
        selected_by_split.get(materialized_split, -1)
    ) != int(expected_input_windows):
        raise ValueError(
            f"{split_summary_path} selected_windows_by_split does not match evaluation n_input_windows."
        )
    qc_windows_path = _resolve_recorded_file(
        split_summary.get("qc_windows"),
        source=split_summary_path,
        field="qc_windows",
    )
    qc_summary_path = qc_windows_path.parent / "qc_summary.json"
    qc_summary = _load_json(qc_summary_path, purpose="cleaning QC summary")
    recorded_qc_windows = _resolve_recorded_file(
        qc_summary.get("qc_windows"),
        source=qc_summary_path,
        field="qc_windows",
    )
    if not recorded_qc_windows.samefile(qc_windows_path):
        raise ValueError(
            "QC lineage points to a different qc_windows table: "
            f"split_summary={qc_windows_path}, qc_summary={recorded_qc_windows}."
        )
    audit = {
        "materialize_summary": {
            "path": str(materialize_summary_path),
            "sha256": _sha256_file(materialize_summary_path),
        },
        "selected_windows": {
            "path": str(selected_path),
            "sha256": _sha256_file(selected_path),
        },
        "materialized_windows_manifest": {
            "path": str(manifest_path),
            "sha256": _sha256_file(manifest_path),
        },
        "split_sample_summary": {
            "path": str(split_summary_path),
            "sha256": _sha256_file(split_summary_path),
        },
        "qc_windows": {
            "path": str(qc_windows_path),
            "sha256_status": "NOT_COMPUTED_NOT_READ_BY_THIS_ANALYSIS",
        },
        "qc_summary": {
            "path": str(qc_summary_path),
            "sha256": _sha256_file(qc_summary_path),
        },
        "materialized_split": materialized_split,
        "n_input_windows": int(expected_input_windows),
    }
    return qc_summary_path, audit


def _strict_bool(series: pd.Series, *, name: str) -> pd.Series:
    values: list[bool] = []
    for raw in series.tolist():
        if isinstance(raw, np.generic):
            raw = raw.item()
        if isinstance(raw, bool):
            values.append(raw)
        elif isinstance(raw, (int, float)) and math.isfinite(float(raw)) and float(raw) in {0.0, 1.0}:
            values.append(bool(int(raw)))
        elif isinstance(raw, str) and raw.strip().lower() in {"true", "false"}:
            values.append(raw.strip().lower() == "true")
        else:
            raise ValueError(f"{name} contains a noncanonical boolean value: {raw!r}")
    return pd.Series(values, index=series.index, dtype=bool)


def _normalize_id(series: pd.Series, *, name: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"{name} contains missing identifiers.")
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="raise").to_numpy(float)
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError(f"{name} must contain finite integer identifiers.")
        return pd.Series([str(int(value)) for value in numeric], index=series.index, dtype="string")
    text = series.astype("string")
    if text.isna().any() or text.str.strip().eq("").any():
        raise ValueError(f"{name} contains missing or empty identifiers.")
    return text


def _integer_series(series: pd.Series, *, name: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="raise").to_numpy(float)
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError(f"{name} must contain finite integers.")
    return pd.Series(numeric.astype(np.int64), index=series.index)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], *, source: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"{source} is missing required columns: {missing}")


def _single_text(frame: pd.DataFrame, column: str, *, source: Path) -> str:
    values = frame[column].astype(str).unique().tolist()
    if len(values) != 1:
        raise ValueError(f"{source}.{column} must contain exactly one value; found {values!r}.")
    return values[0]


def _validate_co_summary(
    summary_path: Path,
    predictions_path: Path,
    *,
    expected_windows: int,
    expected_patients: int,
) -> dict[str, Any]:
    summary = _load_json(summary_path, purpose="CO calibration summary")
    outputs = summary.get("calibrated_prediction_outputs")
    if not isinstance(outputs, dict) or not isinstance(outputs.get("test"), dict):
        raise KeyError(f"{summary_path} does not record calibrated_prediction_outputs.test.")
    test_output = outputs["test"]
    recorded_path = test_output.get("path")
    if not isinstance(recorded_path, str) or not recorded_path.strip():
        raise ValueError("CO summary does not record a non-empty matched test CSV path.")
    actual_hash = _sha256_file(predictions_path)
    if test_output.get("sha256") != actual_hash:
        raise ValueError(
            "Matched prediction SHA256 does not match the CO summary: "
            f"expected={test_output.get('sha256')!r}, actual={actual_hash}."
        )
    if int(test_output.get("n_rows", -1)) != int(expected_windows):
        raise ValueError("CO summary test row count does not match --expected-windows.")
    shared = summary.get("shared_cohort", {}).get("split_counts", {}).get("test", {})
    if int(shared.get("n_rows", -1)) != int(expected_windows) or int(
        shared.get("n_subjects", -1)
    ) != int(expected_patients):
        raise ValueError("CO summary shared test cohort is not the requested window/patient cohort.")
    return summary


def _load_predictions(
    path: Path,
    *,
    expected_windows: int,
    expected_patients: int,
) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing matched prediction CSV: {path}")
    frame = pd.read_csv(
        path,
        dtype={"split": "string", "subject_id": "string", "record_id": "string"},
        low_memory=False,
    )
    required = (
        "split",
        *PREDICTION_KEY_COLUMNS,
        "start",
        "end",
        "abp_endpoint",
        "abp_mae",
        "true_map",
        "pred_map",
        "co_valid_eval",
        "hr_matched_valid",
        "checkpoint",
        "checkpoint_sha256",
        "checkpoint_state",
        "architecture",
        "meta_csv",
    )
    _require_columns(frame, required, source=path)
    if len(frame) != int(expected_windows):
        raise ValueError(f"Matched CSV has {len(frame)} rows; expected {expected_windows}.")
    frame["subject_id"] = _normalize_id(frame["subject_id"], name=f"{path}.subject_id")
    frame["record_id"] = _normalize_id(frame["record_id"], name=f"{path}.record_id")
    frame["clean_window_order"] = _integer_series(
        frame["clean_window_order"], name=f"{path}.clean_window_order"
    )
    if frame.duplicated(list(PREDICTION_KEY_COLUMNS)).any():
        raise ValueError(f"{path} contains duplicate matched-window keys.")
    if frame["subject_id"].nunique() != int(expected_patients):
        raise ValueError(
            f"Matched CSV has {frame['subject_id'].nunique()} patients; expected {expected_patients}."
        )
    if _single_text(frame, "split", source=path) != "test":
        raise ValueError("Matched prediction CSV must contain only split='test'.")
    if _single_text(frame, "abp_endpoint", source=path) != "blend":
        raise ValueError("Matched prediction CSV must contain only final endpoint='blend'.")
    for column in ("co_valid_eval", "hr_matched_valid"):
        frame[column] = _strict_bool(frame[column], name=f"{path}.{column}")
        if not bool(frame[column].all()):
            raise ValueError(f"Every requested matched test row must have {column}=True.")
    for column in ("start", "end", "abp_mae", "true_map", "pred_map"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if not np.isfinite(frame[column].to_numpy(float)).all():
            raise ValueError(f"{path}.{column} must be finite for every matched row.")
    if bool((frame["end"] <= frame["start"]).any()):
        raise ValueError("Matched prediction windows must have end > start.")
    if bool((frame["abp_mae"] < 0.0).any()):
        raise ValueError("Matched prediction waveform MAE cannot be negative.")
    for column in ("checkpoint", "checkpoint_sha256", "checkpoint_state", "architecture", "meta_csv"):
        _single_text(frame, column, source=path)
    frame["map_abs_error"] = np.abs(frame["pred_map"] - frame["true_map"])
    return frame


def _validate_eval_summary(path: Path, predictions: pd.DataFrame) -> dict[str, Any]:
    summary = _load_json(path, purpose="evaluation summary")
    expected = {
        "split": "test",
        "abp_endpoint": "blend",
        "nibp_mode": "valid_subset",
    }
    for field, value in expected.items():
        if summary.get(field) != value:
            raise ValueError(f"{path} must record {field}={value!r}; got {summary.get(field)!r}.")
    n_input = int(summary.get("n_input_windows", -1))
    n_excluded = int(summary.get("n_excluded_invalid_nibp", -1))
    n_evaluated = int(summary.get("n_windows", -1))
    if n_input <= 0 or n_excluded < 0 or n_evaluated <= 0:
        raise ValueError("Evaluation summary has invalid NIBP cohort counts.")
    if n_input - n_excluded != n_evaluated:
        raise ValueError(
            "Evaluation summary NIBP accounting is inconsistent: "
            f"{n_input} - {n_excluded} != {n_evaluated}."
        )
    if int(summary.get("n_windows", -1)) < len(predictions):
        raise ValueError("Evaluation summary has fewer windows than the matched test subset.")
    comparisons = {
        "checkpoint": _single_text(predictions, "checkpoint", source=path),
        "checkpoint_state": _single_text(predictions, "checkpoint_state", source=path),
        "architecture": _single_text(predictions, "architecture", source=path),
        "meta_csv": _single_text(predictions, "meta_csv", source=path),
    }
    for field, value in comparisons.items():
        if str(summary.get(field)) != str(value):
            raise ValueError(f"Evaluation summary {field!r} does not match the matched CSV.")
    return summary


def _load_manifest_and_lineage(
    materialize_summary_path: Path,
    *,
    eval_summary: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any], Path, Path]:
    materialize = _load_json(materialize_summary_path, purpose="materialization summary")
    meta_csvs = materialize.get("meta_csvs")
    if not isinstance(meta_csvs, dict) or "testing" not in meta_csvs:
        raise KeyError(f"{materialize_summary_path} does not record meta_csvs.testing.")
    recorded_meta = _resolve_recorded_file(
        meta_csvs["testing"], source=materialize_summary_path, field="meta_csvs.testing"
    )
    expected_input_windows = int(eval_summary.get("n_input_windows", -1))
    if expected_input_windows <= 0:
        raise ValueError("Evaluation summary does not record a positive n_input_windows.")
    qc_summary_path, lineage = _load_preprocessing_lineage(
        materialize_summary_path,
        meta_path=recorded_meta,
        materialized_split="testing",
        expected_input_windows=expected_input_windows,
    )
    nibp_window_sec, qc_summary = _load_nibp_window_sec(qc_summary_path)
    if not math.isclose(nibp_window_sec, 300.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            "This fixed report requires the executed preprocessing cutoff nibp_window_sec=300; "
            f"the QC summary records {nibp_window_sec}."
        )
    manifest_path = Path(lineage["materialized_windows_manifest"]["path"])
    manifest = pd.read_csv(
        manifest_path,
        dtype={"split": "string", "subject_id": "string", "record_id": "string"},
        low_memory=False,
    )
    required = (
        "split",
        *MANIFEST_KEY_COLUMNS,
        "start_time",
        "end_time",
        "nearest_nibp_delta_sec",
        "nibp_available",
        "nibp_range_pass",
    )
    _require_columns(manifest, required, source=manifest_path)
    manifest = manifest.loc[manifest["split"].astype(str).eq("testing")].copy()
    if len(manifest) != expected_input_windows:
        raise ValueError(
            "Testing manifest row count does not match evaluation n_input_windows: "
            f"manifest={len(manifest)}, evaluation={expected_input_windows}."
        )
    manifest["subject_id"] = _normalize_id(
        manifest["subject_id"], name=f"{manifest_path}.subject_id"
    )
    manifest["record_id"] = _normalize_id(
        manifest["record_id"], name=f"{manifest_path}.record_id"
    )
    manifest["subject_window_order"] = _integer_series(
        manifest["subject_window_order"], name=f"{manifest_path}.subject_window_order"
    )
    if manifest.duplicated(list(MANIFEST_KEY_COLUMNS)).any():
        raise ValueError(f"{manifest_path} contains duplicate testing-window keys.")
    for column in ("nibp_available", "nibp_range_pass"):
        manifest[column] = _strict_bool(manifest[column], name=f"{manifest_path}.{column}")
    if bool((manifest["nibp_range_pass"] & ~manifest["nibp_available"]).any()):
        raise ValueError("Manifest has nibp_range_pass=True while nibp_available=False.")
    for column in ("start_time", "end_time", "nearest_nibp_delta_sec"):
        manifest[column] = pd.to_numeric(manifest[column], errors="raise").astype(float)
    if not np.isfinite(manifest[["start_time", "end_time"]].to_numpy(float)).all():
        raise ValueError("Manifest start_time/end_time must be finite.")
    valid = manifest["nibp_range_pass"].to_numpy(bool)
    deltas = manifest["nearest_nibp_delta_sec"].to_numpy(float)
    if not np.isfinite(deltas[valid]).all():
        raise ValueError("Manifest valid-cuff windows must have finite nearest_nibp_delta_sec.")
    if bool((np.abs(deltas[valid]) > nibp_window_sec + 1e-9).any()):
        raise ValueError("Manifest valid-cuff windows exceed the executed 300-second cutoff.")
    lineage["qc_summary_payload"] = qc_summary
    lineage["evaluation_recorded_meta_csv"] = str(eval_summary["meta_csv"])
    lineage["materialization_runtime_meta_csv"] = str(recorded_meta)
    lineage["cross_runtime_identity_check"] = (
        "The materialized testing count must equal evaluation n_input_windows, and every "
        "matched key plus start/end time must join exactly. Historical path strings are "
        "recorded but are not treated as portable file identity."
    )
    return manifest, lineage, manifest_path, qc_summary_path


def _join_exact_cohort(predictions: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    labels = manifest.rename(
        columns={
            "subject_window_order": "clean_window_order",
            "start_time": "manifest_start_time",
            "end_time": "manifest_end_time",
        }
    )
    columns = (
        *PREDICTION_KEY_COLUMNS,
        "manifest_start_time",
        "manifest_end_time",
        "nearest_nibp_delta_sec",
        "nibp_available",
        "nibp_range_pass",
    )
    joined = predictions.merge(
        labels.loc[:, columns],
        on=list(PREDICTION_KEY_COLUMNS),
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )
    if not bool(joined["_merge"].eq("both").all()):
        examples = joined.loc[
            joined["_merge"] != "both", list(PREDICTION_KEY_COLUMNS)
        ].head(8)
        raise ValueError(
            "Materialized manifest does not contain every matched prediction key; "
            f"examples={examples.to_dict(orient='records')}."
        )
    joined = joined.drop(columns="_merge")
    for prediction_column, manifest_column in (
        ("start", "manifest_start_time"),
        ("end", "manifest_end_time"),
    ):
        if not np.allclose(
            joined[prediction_column].to_numpy(float),
            joined[manifest_column].to_numpy(float),
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                f"Matched prediction {prediction_column} values do not equal materialized {manifest_column}."
            )
    joined["valid_cuff_match"] = (
        joined["nibp_available"].astype(bool)
        & joined["nibp_range_pass"].astype(bool)
        & np.isfinite(joined["nearest_nibp_delta_sec"].to_numpy(float))
    )
    joined["cuff_age_sec"] = np.where(
        joined["valid_cuff_match"],
        np.abs(joined["nearest_nibp_delta_sec"].to_numpy(float)),
        np.nan,
    )
    joined["cuff_age_group_sec"] = pd.cut(
        joined["cuff_age_sec"],
        bins=[spec[0] for spec in BIN_SPECS] + [BIN_SPECS[-1][1]],
        labels=[spec[2] for spec in BIN_SPECS],
        include_lowest=True,
        right=True,
        ordered=True,
    )
    valid = joined["valid_cuff_match"].to_numpy(bool)
    if joined.loc[valid, "cuff_age_group_sec"].isna().any():
        raise RuntimeError("At least one valid cuff age was not assigned to the fixed 0-300 s bins.")
    return joined


def _json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _percentile_interval(values: np.ndarray, ci: float) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Bootstrap interval requires a non-empty finite one-dimensional array.")
    tail = (100.0 - float(ci)) / 2.0
    low, high = np.percentile(array, [tail, 100.0 - tail], method="linear")
    return float(low), float(high)


def _bootstrap_bin_errors(
    joined: pd.DataFrame,
    *,
    n_resamples: int,
    ci: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate both cuff-bin estimands from shared patient-cluster draws."""

    if int(n_resamples) <= 0:
        raise ValueError("--n-resamples must be positive.")
    if not 0.0 < float(ci) < 100.0:
        raise ValueError("--ci must be strictly between 0 and 100.")
    required = ("subject_id", "valid_cuff_match", "cuff_age_group_sec", "abp_mae", "map_abs_error")
    missing = [column for column in required if column not in joined.columns]
    if missing:
        raise KeyError(f"Joined cuff-age cohort is missing bootstrap columns: {missing}")

    work = joined.loc[joined["valid_cuff_match"].astype(bool), required].copy()
    if work.empty:
        raise ValueError("No valid cuff-matched windows remain for bootstrap analysis.")
    for source_column, _, _ in ERROR_COLUMNS:
        values = pd.to_numeric(work[source_column], errors="raise").to_numpy(float)
        if not np.isfinite(values).all() or bool((values < 0.0).any()):
            raise ValueError(f"Bootstrap error column {source_column!r} must be finite and non-negative.")
        work[source_column] = values

    subjects = np.asarray(sorted(work["subject_id"].astype(str).unique().tolist()), dtype=object)
    if len(subjects) < 2:
        raise ValueError("Patient-cluster bootstrap requires at least two patients.")
    subject_index = {subject: index for index, subject in enumerate(subjects)}
    bin_labels = [spec[2] for spec in BIN_SPECS]
    bin_index = {label: index for index, label in enumerate(bin_labels)}
    n_subjects = len(subjects)
    n_bins = len(bin_labels)

    counts = np.zeros((n_subjects, n_bins), dtype=np.int64)
    sums = {
        output_column: np.zeros((n_subjects, n_bins), dtype=float)
        for _, output_column, _ in ERROR_COLUMNS
    }
    for (subject, bin_label), group in work.groupby(
        ["subject_id", "cuff_age_group_sec"], observed=True, sort=True
    ):
        label = str(bin_label)
        if label not in bin_index:
            raise ValueError(f"Unexpected cuff-age bin label in bootstrap cohort: {label!r}")
        subject_position = subject_index[str(subject)]
        bin_position = bin_index[label]
        counts[subject_position, bin_position] = int(len(group))
        for source_column, output_column, _ in ERROR_COLUMNS:
            sums[output_column][subject_position, bin_position] = float(group[source_column].sum())

    eligible = counts > 0
    n_patients_by_bin = eligible.sum(axis=0).astype(np.int64)
    if bool((counts.sum(axis=0) == 0).any()):
        empty = [bin_labels[index] for index in np.flatnonzero(counts.sum(axis=0) == 0)]
        raise ValueError(f"Cuff-age bootstrap has empty observed bins: {empty}")
    if bool((n_patients_by_bin < 2).any()):
        too_small = {
            bin_labels[index]: int(n_patients_by_bin[index])
            for index in np.flatnonzero(n_patients_by_bin < 2)
        }
        raise ValueError(
            "Every cuff-age bin requires at least two contributing patient clusters; "
            f"observed={too_small}."
        )

    patient_means: dict[str, np.ndarray] = {}
    for _, output_column, _ in ERROR_COLUMNS:
        means = np.zeros((n_subjects, n_bins), dtype=float)
        np.divide(sums[output_column], counts, out=means, where=eligible)
        patient_means[output_column] = means

    rng = np.random.default_rng(int(seed))
    draws = rng.integers(
        0,
        n_subjects,
        size=(int(n_resamples), n_subjects),
        endpoint=False,
    )
    multiplicities = np.zeros((int(n_resamples), n_subjects), dtype=np.int64)
    replicate_indices = np.repeat(np.arange(int(n_resamples)), n_subjects)
    np.add.at(multiplicities, (replicate_indices, draws.reshape(-1)), 1)

    replicate_window_counts = multiplicities @ counts
    replicate_patient_draws = multiplicities @ eligible.astype(np.int64)
    if bool((replicate_window_counts <= 0).any()) or bool((replicate_patient_draws <= 0).any()):
        bad = np.argwhere((replicate_window_counts <= 0) | (replicate_patient_draws <= 0))[0]
        raise ValueError(
            "A global patient-cluster bootstrap replicate has no contribution to a cuff-age bin; "
            f"replicate={int(bad[0]) + 1}, bin={bin_labels[int(bad[1])]!r}."
        )

    replicate_unique_patients = (multiplicities > 0).astype(np.int64) @ eligible.astype(np.int64)
    point_values: dict[tuple[str, str], np.ndarray] = {}
    replicate_values: dict[tuple[str, str], np.ndarray] = {}
    for _, output_column, _ in ERROR_COLUMNS:
        point_values[("method_1_window_level", output_column)] = (
            sums[output_column].sum(axis=0) / counts.sum(axis=0)
        )
        replicate_values[("method_1_window_level", output_column)] = (
            multiplicities @ sums[output_column]
        ) / replicate_window_counts
        point_values[("method_2_patient_aggregated", output_column)] = (
            patient_means[output_column].sum(axis=0) / n_patients_by_bin
        )
        replicate_values[("method_2_patient_aggregated", output_column)] = (
            multiplicities @ patient_means[output_column]
        ) / replicate_patient_draws

    interval_by_label = {
        label: "[0,60]" if lower == 0.0 else f"({int(lower)},{int(upper)}]"
        for lower, upper, label in BIN_SPECS
    }
    method_lookup = {
        method: (level, definition) for method, level, definition in ESTIMAND_SPECS
    }
    metric_rows: list[dict[str, Any]] = []
    for method, level, definition in ESTIMAND_SPECS:
        for bin_position, label in enumerate(bin_labels):
            row: dict[str, Any] = {
                "method": method,
                "estimand_level": level,
                "estimand_definition": definition,
                "cuff_age_group_sec": label,
                "interval": interval_by_label[label],
                "n_windows": int(counts[:, bin_position].sum()),
                "n_patients": int(n_patients_by_bin[bin_position]),
                "n_estimand_units": (
                    int(counts[:, bin_position].sum())
                    if level == "window"
                    else int(n_patients_by_bin[bin_position])
                ),
                "n_resamples": int(n_resamples),
                "ci_percent": float(ci),
                "bootstrap_seed": int(seed),
                "bootstrap_unit": "patient",
                "status": "complete",
            }
            for _, output_column, _ in ERROR_COLUMNS:
                values = replicate_values[(method, output_column)][:, bin_position]
                low, high = _percentile_interval(values, float(ci))
                row[output_column] = float(point_values[(method, output_column)][bin_position])
                row[f"{output_column}_ci_low"] = low
                row[f"{output_column}_ci_high"] = high
            metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows)

    replicate_rows: list[dict[str, Any]] = []
    for replicate in range(int(n_resamples)):
        for method, level, _ in ESTIMAND_SPECS:
            for bin_position, label in enumerate(bin_labels):
                row = {
                    "replicate": replicate + 1,
                    "method": method,
                    "estimand_level": level,
                    "cuff_age_group_sec": label,
                    "bootstrap_sample_size_patients": n_subjects,
                    "n_contributing_patient_draws": int(
                        replicate_patient_draws[replicate, bin_position]
                    ),
                    "n_unique_contributing_patients": int(
                        replicate_unique_patients[replicate, bin_position]
                    ),
                    "n_contributing_windows": int(
                        replicate_window_counts[replicate, bin_position]
                    ),
                }
                for _, output_column, _ in ERROR_COLUMNS:
                    row[output_column] = float(
                        replicate_values[(method, output_column)][replicate, bin_position]
                    )
                replicate_rows.append(row)
    replicates = pd.DataFrame(replicate_rows)

    contrast_rows: list[dict[str, Any]] = []
    for method, level, definition in ESTIMAND_SPECS:
        for comparison, older_label, younger_label in BIN_CONTRASTS:
            older = bin_index[older_label]
            younger = bin_index[younger_label]
            row = {
                "method": method,
                "estimand_level": level,
                "estimand_definition": definition,
                "comparison": comparison,
                "older_cuff_age_group_sec": older_label,
                "younger_cuff_age_group_sec": younger_label,
                "contrast_definition": "older cuff-age bin minus younger cuff-age bin",
                "n_patients_older_bin": int(n_patients_by_bin[older]),
                "n_patients_younger_bin": int(n_patients_by_bin[younger]),
                "n_patients_in_both_bins": int((eligible[:, older] & eligible[:, younger]).sum()),
                "n_resamples": int(n_resamples),
                "ci_percent": float(ci),
                "bootstrap_seed": int(seed),
                "bootstrap_unit": "patient",
                "status": "complete",
            }
            for _, output_column, _ in ERROR_COLUMNS:
                difference = (
                    replicate_values[(method, output_column)][:, older]
                    - replicate_values[(method, output_column)][:, younger]
                )
                low, high = _percentile_interval(difference, float(ci))
                contrast_column = f"{output_column}_difference"
                row[contrast_column] = float(
                    point_values[(method, output_column)][older]
                    - point_values[(method, output_column)][younger]
                )
                row[f"{contrast_column}_ci_low"] = low
                row[f"{contrast_column}_ci_high"] = high
            contrast_rows.append(row)
    contrasts = pd.DataFrame(contrast_rows)

    if set(metrics["method"].astype(str)) != set(method_lookup):
        raise RuntimeError("Bootstrap output is missing a prespecified cuff-age estimand.")
    return metrics, contrasts, replicates


def _estimate_ci_text(row: Any, column: str) -> str:
    return (
        f"{float(getattr(row, column)):.3f} "
        f"[{float(getattr(row, f'{column}_ci_low')):.3f}, "
        f"{float(getattr(row, f'{column}_ci_high')):.3f}]"
    )


def _markdown_report(
    overall: dict[str, Any],
    bins: pd.DataFrame,
    contrasts: pd.DataFrame,
    *,
    n_resamples: int,
    ci: float,
    seed: int,
) -> str:
    lines = [
        "# Matched-test cuff-age report",
        "",
        (
            f"Cohort: {overall['n_windows']:,} windows from "
            f"{overall['n_patients']:,} patients; final blended ABP endpoint."
        ),
        "",
        (
            f"Valid cuff match: {overall['n_valid_cuff_windows']:,}/"
            f"{overall['n_windows']:,} ({overall['valid_cuff_percent']:.2f}%). "
            f"Missing/invalid: {overall['n_missing_cuff_windows']:,}/"
            f"{overall['n_windows']:,} ({overall['missing_cuff_percent']:.2f}%)."
        ),
        "",
        (
            "Coverage caveat: this cohort was created by an evaluation run with "
            "`nibp_mode=valid_subset`; therefore 100% valid and 0% missing is a "
            "conditioning property of this cohort, not an estimate of cuff availability "
            "before NIBP filtering."
        ),
        "",
        (
            "Among valid matches, absolute nearest-cuff age: "
            f"median {overall['cuff_age_median_sec']:.3f} s; "
            f"IQR [{overall['cuff_age_q1_sec']:.3f}, {overall['cuff_age_q3_sec']:.3f}] s; "
            f"95th percentile {overall['cuff_age_p95_sec']:.3f} s; "
            f"maximum {overall['cuff_age_max_sec']:.3f} s."
        ),
        "",
        "## Bootstrap protocol",
        "",
        (
            f"Both methods use the same {int(n_resamples):,} global patient-cluster draws "
            f"(seed {int(seed)}); intervals are central {float(ci):g}% percentile intervals. "
            "A sampled patient contributes all of that patient's windows in every cuff-age bin."
        ),
        "",
    ]
    method_titles = {
        "method_1_window_level": (
            "Method 1 — window-level estimator with patient-cluster bootstrap",
            (
                "The point estimate is the arithmetic mean across all windows in the bin; "
                "patients with more eligible windows receive more point-estimand weight."
            ),
        ),
        "method_2_patient_aggregated": (
            "Method 2 — patient-aggregated equal-patient estimator",
            (
                "Errors are first averaged within each patient and bin, then contributing "
                "patients are averaged with equal weight; bootstrap resampling remains by patient."
            ),
        ),
    }
    for method, _, _ in ESTIMAND_SPECS:
        title, definition = method_titles[method]
        lines.extend(
            (
                f"## {title}",
                "",
                definition,
                "",
                (
                    "| Cuff age (s) | Windows | Patients | Blended waveform MAE, "
                    f"{float(ci):g}% CI (mmHg) | Blended MAP MAE, {float(ci):g}% CI (mmHg) |"
                ),
                "|---|---:|---:|---:|---:|",
            )
        )
        selected = bins.loc[bins["method"].astype(str).eq(method)]
        for row in selected.itertuples(index=False):
            lines.append(
                f"| {row.cuff_age_group_sec} | {int(row.n_windows):,} | {int(row.n_patients):,} "
                f"| {_estimate_ci_text(row, 'blended_waveform_mae_mmhg')} "
                f"| {_estimate_ci_text(row, 'blended_map_mae_mmhg')} |"
            )
        lines.extend(
            (
                "",
                "### Pairwise cuff-age contrasts",
                "",
                "Positive values mean greater error in the older cuff-age bin.",
                "",
                (
                    "| Contrast (older − younger) | Waveform MAE difference, "
                    f"{float(ci):g}% CI (mmHg) | MAP MAE difference, {float(ci):g}% CI (mmHg) |"
                ),
                "|---|---:|---:|",
            )
        )
        selected_contrasts = contrasts.loc[contrasts["method"].astype(str).eq(method)]
        for row in selected_contrasts.itertuples(index=False):
            lines.append(
                f"| {row.older_cuff_age_group_sec} − {row.younger_cuff_age_group_sec} "
                f"| {_estimate_ci_text(row, 'blended_waveform_mae_mmhg_difference')} "
                f"| {_estimate_ci_text(row, 'blended_map_mae_mmhg_difference')} |"
            )
        lines.append("")
    lines.extend(
        (
            (
                "Definition: cuff age is `abs(nearest_nibp_delta_sec)`, the absolute offset "
                "to the nearest valid cuff observation. Groups are [0,60], (60,180], and "
                "(180,300] seconds. Pairwise intervals are percentiles of the replicate-wise "
                "older-minus-younger difference calculated from the shared patient draws."
            ),
            "",
        )
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Path]:
    if int(args.expected_windows) <= 0 or int(args.expected_patients) <= 0:
        raise ValueError("Expected cohort sizes must be positive.")
    if int(args.n_resamples) <= 0:
        raise ValueError("--n-resamples must be positive.")
    if not 0.0 < float(args.ci) < 100.0:
        raise ValueError("--ci must be strictly between 0 and 100.")
    predictions_path = Path(args.matched_predictions_csv).expanduser().resolve()
    co_summary_path = Path(args.co_summary_json).expanduser().resolve()
    eval_summary_path = Path(args.eval_summary_json).expanduser().resolve()
    materialize_summary_path = Path(args.materialize_summary_json).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    outputs = {
        "overall": out_dir / "matched_cuff_age_overall.csv",
        "bins": out_dir / "matched_cuff_age_bins.csv",
        "contrasts": out_dir / "matched_cuff_age_bin_contrasts.csv",
        "replicates": out_dir / "matched_cuff_age_bootstrap_replicates.csv",
        "assignments": out_dir / "matched_cuff_age_window_assignments.csv",
        "report": out_dir / "matched_cuff_age_report.md",
        "summary": out_dir / "matched_cuff_age_summary.json",
    }
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")

    co_summary = _validate_co_summary(
        co_summary_path,
        predictions_path,
        expected_windows=int(args.expected_windows),
        expected_patients=int(args.expected_patients),
    )
    predictions = _load_predictions(
        predictions_path,
        expected_windows=int(args.expected_windows),
        expected_patients=int(args.expected_patients),
    )
    eval_summary = _validate_eval_summary(eval_summary_path, predictions)
    manifest, lineage, manifest_path, qc_summary_path = _load_manifest_and_lineage(
        materialize_summary_path,
        eval_summary=eval_summary,
    )
    joined = _join_exact_cohort(predictions, manifest)

    n_windows = int(len(joined))
    n_patients = int(joined["subject_id"].nunique())
    valid_mask = joined["valid_cuff_match"].to_numpy(bool)
    n_valid = int(valid_mask.sum())
    n_missing = int(n_windows - n_valid)
    if n_valid <= 0:
        raise ValueError("The matched test cohort contains no valid cuff matches.")
    if n_missing != 0:
        raise ValueError(
            "The evaluation summary records nibp_mode='valid_subset', but the exact matched "
            f"cohort contains {n_missing} rows without a valid cuff match. This is a lineage "
            "contradiction, not reportable missingness."
        )
    ages = joined.loc[valid_mask, "cuff_age_sec"].to_numpy(float)
    q1, median, q3, p95 = np.quantile(ages, [0.25, 0.50, 0.75, 0.95], method="linear")
    overall = {
        "n_windows": n_windows,
        "n_patients": n_patients,
        "n_valid_cuff_windows": n_valid,
        "valid_cuff_percent": 100.0 * n_valid / n_windows,
        "n_missing_cuff_windows": n_missing,
        "missing_cuff_percent": 100.0 * n_missing / n_windows,
        "cuff_age_median_sec": float(median),
        "cuff_age_q1_sec": float(q1),
        "cuff_age_q3_sec": float(q3),
        "cuff_age_iqr_width_sec": float(q3 - q1),
        "cuff_age_p95_sec": float(p95),
        "cuff_age_max_sec": float(np.max(ages)),
    }

    bins, contrasts, replicates = _bootstrap_bin_errors(
        joined,
        n_resamples=int(args.n_resamples),
        ci=float(args.ci),
        seed=int(args.bootstrap_seed),
    )
    window_rows = bins.loc[bins["method"].astype(str).eq("method_1_window_level")]
    if int(window_rows["n_windows"].sum()) != n_valid:
        raise RuntimeError("Fixed cuff-age bin counts do not sum to the valid-cuff cohort.")

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([overall]).to_csv(outputs["overall"], index=False)
    bins.to_csv(outputs["bins"], index=False)
    contrasts.to_csv(outputs["contrasts"], index=False)
    replicates.to_csv(outputs["replicates"], index=False)
    assignment_columns = [
        *PREDICTION_KEY_COLUMNS,
        "start",
        "end",
        "nearest_nibp_delta_sec",
        "valid_cuff_match",
        "cuff_age_sec",
        "cuff_age_group_sec",
        "abp_mae",
        "map_abs_error",
    ]
    joined.loc[:, assignment_columns].to_csv(outputs["assignments"], index=False)
    outputs["report"].write_text(
        _markdown_report(
            overall,
            bins,
            contrasts,
            n_resamples=int(args.n_resamples),
            ci=float(args.ci),
            seed=int(args.bootstrap_seed),
        ),
        encoding="utf-8",
    )

    summary = {
        "protocol_id": PROTOCOL_ID,
        "cohort": {
            "definition": "Exact matched-HR CO calibration test prediction cohort.",
            "expected_windows": int(args.expected_windows),
            "expected_patients": int(args.expected_patients),
            "observed_windows": n_windows,
            "observed_patients": n_patients,
        },
        "cuff_match_definition": (
            "nibp_available AND nibp_range_pass AND finite nearest_nibp_delta_sec; "
            "missing is the complement within the fixed matched cohort."
        ),
        "coverage_interpretation": (
            "The source evaluation used nibp_mode=valid_subset. Therefore valid=100% and "
            "missing=0% are true within this already-filtered 15,509-window cohort, but do "
            "not estimate pre-filter cuff availability."
        ),
        "cuff_age_definition": (
            "abs(nearest_nibp_delta_sec), where delta is cuff_event_time minus "
            "waveform_window_midpoint; this is nearest-cuff absolute offset, not past-only age."
        ),
        "bin_definition": "[0,60], (60,180], (180,300] seconds; displayed as 0-60, 61-180, 181-300.",
        "error_estimands": {
            "method_1_window_level": {
                "estimand_level": "window",
                "definition": ESTIMAND_SPECS[0][2],
            },
            "method_2_patient_aggregated": {
                "estimand_level": "patient_balanced",
                "within_patient_bin_aggregation": "arithmetic mean of per-window errors",
                "across_patient_aggregation": "equal-weight arithmetic mean",
                "definition": ESTIMAND_SPECS[1][2],
            },
        },
        "bootstrap": {
            "method": "nonparametric patient-cluster bootstrap",
            "sampling_frame": "all patients in the fixed matched test cohort",
            "unit": "patient",
            "n_resamples": int(args.n_resamples),
            "seed": int(args.bootstrap_seed),
            "ci_percent": float(args.ci),
            "interval": "central percentile interval",
            "draw_rule": "draw N patient IDs with replacement from the N cohort patients",
            "duplication_rule": (
                "A patient drawn k times contributes all of that patient's eligible in-bin "
                "windows k times for method 1 and the patient-bin mean error k times for method 2."
            ),
            "shared_draws_across_bins_metrics_and_methods": True,
            "invalid_replicate_handling": (
                "Fail explicitly if any replicate has no contributing window or patient for a bin."
            ),
            "contrast_definition": (
                "Replicate-wise older-bin minus younger-bin difference; no common-patient "
                "restriction and no subtraction of marginal CI endpoints."
            ),
            "n_attempted_replicates": int(args.n_resamples),
            "n_used_replicates": int(args.n_resamples),
        },
        "overall": overall,
        "bins": bins.to_dict(orient="records"),
        "contrasts": contrasts.to_dict(orient="records"),
        "lineage": lineage,
        "co_calibration_protocol_id": co_summary.get("co_calibration_protocol_id"),
        "inputs": {
            "matched_predictions_csv": {
                "path": str(predictions_path),
                "sha256": _sha256_file(predictions_path),
            },
            "co_summary_json": {"path": str(co_summary_path), "sha256": _sha256_file(co_summary_path)},
            "eval_summary_json": {
                "path": str(eval_summary_path),
                "sha256": _sha256_file(eval_summary_path),
            },
            "materialize_summary_json": {
                "path": str(materialize_summary_path),
                "sha256": _sha256_file(materialize_summary_path),
            },
            "materialized_windows_manifest": {
                "path": str(manifest_path),
                "sha256": _sha256_file(manifest_path),
            },
            "qc_summary_json": {
                "path": str(qc_summary_path),
                "sha256": _sha256_file(qc_summary_path),
            },
        },
    }
    summary["outputs"] = {
        key: {"path": str(path), "sha256": _sha256_file(path)}
        for key, path in outputs.items()
        if key != "summary"
    }
    outputs["summary"].write_text(
        json.dumps(_json_clean(summary), indent=2) + "\n", encoding="utf-8"
    )
    return outputs


def main() -> None:
    outputs = run(parse_args())
    for label, path in outputs.items():
        print(f"[matched-cuff-age] {label}: {path}")


if __name__ == "__main__":
    main()
