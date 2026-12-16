#!/usr/bin/env python3
"""Canonical paper pipeline for CO calibration, validation, and device analysis.

This file owns the prespecified Models A--E, their deterministic training-only
calibration, test-set subgroup/trend evaluation, and device-specific forward
delay analyses. CardioQ and Vigilance use device-patient-held-out D/E refits on
one combined cohort per device. EV1000 uses the main D/E calibrators and remains
stratified by source split. Generic patient-cluster bootstrap mathematics lives
in paper_eval_shared.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pandas as pd

from hipno.evaluation.paper_eval_shared import (
    add_bootstrap_arguments,
    add_stage_argument,
    as_bool,
    bootstrap_agreement,
    bootstrap_trend,
    adjacent_pairs,
    patient_pair_groups,
    patient_trend_groups,
    _validate_bootstrap_protocol,
)


CO_CALIBRATION_PROTOCOL_ID = "paper_co_abcde_v1"

CO_CALIBRATION_PROTOCOL_COLUMN = "co_calibration_protocol_id"

CO_CALIBRATOR_ARTIFACT_ID_COLUMN = "co_calibrator_artifact_id"

KEY_COLUMNS = ("subject_id", "record_id", "clean_window_order")

CO_REF_COL = "co_ref_l_min"

CO_VALID_COL = "co_valid_eval"

BASE_FEATURES = (
    "log_map_pred",
    "log_pp_pred",
    "log_hr_bpm",
    "log_tau_pred",
)

EHR_FEATURES = (
    "age_years",
    "sex_male",
    "log_bsa_m2",
)

EHR_SUBGROUP_COLUMNS = (
    "height_cm",
    "weight_kg",
    "bmi_kg_m2",
    "bmi_from_height_weight_kg_m2",
)

LATENT_FLOW_FEATURES = (
    "log_U_mean",
)

MODEL_DESCRIPTIONS = {
    "A": "Pressure, pulse pressure, heart rate, and tau population regression without latent U.",
    "B": "Model A plus age, sex, and body-surface area.",
    "C": "Model B plus device/source indicators.",
    "D": "Model C plus the pre-specified mean latent-flow feature log(U_mean).",
    "E": "Patient-level Huber population regression using the same features as Model D.",
}

MODEL_FEATURES = {
    "A": BASE_FEATURES,
    "B": BASE_FEATURES + EHR_FEATURES,
    "C": BASE_FEATURES + EHR_FEATURES,
    "D": BASE_FEATURES + EHR_FEATURES + LATENT_FLOW_FEATURES,
    "E": BASE_FEATURES + EHR_FEATURES + LATENT_FLOW_FEATURES,
}

MODEL_ORDER = ("A", "B", "C", "D", "E")

DEVICE_AWARE_MODELS = frozenset({"C", "D", "E"})

PATIENT_HUBER_MODELS = frozenset({"E"})

DEVICE_HOLDOUT_MODELS = ("D", "E")

DEVICE_HOLDOUT_FEATURES = tuple(MODEL_FEATURES["D"])

SHARED_COHORT_FEATURES = tuple(
    dict.fromkeys(
        feature
        for model_name in MODEL_ORDER
        for feature in MODEL_FEATURES[model_name]
    )
)

CALIBRATED_PREDICTION_COLUMNS = tuple(f"pred_model_{name}" for name in MODEL_ORDER)

MATCHED_HR_AUDIT_COLUMNS = (
    "hr_ecg_raw_bpm",
    "hr_ecg_bpm",
    "n_ecg_peaks_raw",
    "n_ecg_peaks_matched",
    "n_abp_peaks_for_hr",
    "ecg_abp_hr_match_fraction",
    "ecg_abp_lag_mean_sec",
    "ecg_abp_lag_cv",
    "ecg_abp_lag_valid",
)

MATCHED_HR_METHOD_ID = "ecg_abp_monotone_matched_rr_median_v1"

PREDICTION_LINEAGE_COLUMNS = (
    "checkpoint_sha256",
    "checkpoint_state",
    "architecture",
    "checkpoint",
    "meta_csv",
    "split",
)

EXPECTED_SOURCE_SPLIT = {
    "train": "training",
    "validation": "validation",
    "test": "test",
}

CROSS_SPLIT_LINEAGE_COLUMNS = (
    "checkpoint_sha256",
    "checkpoint_state",
    "architecture",
)


def _sha256_file(path: str | Path) -> str:
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Expected a regular input file, got {source}.")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _file_artifact(path: str | Path) -> dict[str, str]:
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Expected a regular file, got {source}.")
    return {"path": str(source), "sha256": _sha256_file(source)}

def _canonical_identity_sha256(identity: dict[str, Any]) -> str:
    canonical_json = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

def calibrated_prediction_payload_sha256(
    frame: pd.DataFrame,
    *,
    device_column: str,
) -> str:
    numeric_columns = [*SHARED_COHORT_FEATURES, CO_REF_COL, *CALIBRATED_PREDICTION_COLUMNS]
    text_columns = [device_column, *PREDICTION_LINEAGE_COLUMNS]
    required = [*KEY_COLUMNS, *numeric_columns, *text_columns]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Calibrated prediction payload is missing columns: {missing}.")

    canonical = frame.loc[:, required].copy()
    subject_id = pd.to_numeric(canonical["subject_id"], errors="raise").to_numpy(dtype=float)
    clean_order = pd.to_numeric(
        canonical["clean_window_order"], errors="raise"
    ).to_numpy(dtype=float)
    for name, values in (("subject_id", subject_id), ("clean_window_order", clean_order)):
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"Calibrated prediction payload {name} must contain finite integers.")
    canonical["subject_id"] = subject_id.astype(np.int64)
    canonical["clean_window_order"] = clean_order.astype(np.int64)

    record_raw = canonical["record_id"].astype("string")
    record = record_raw.str.strip()
    if bool(
        (
            record.isna()
            | record.eq("")
            | record.str.lower().isin({"nan", "none", "null"})
            | record_raw.ne(record).fillna(False)
        ).any()
    ):
        raise ValueError("Calibrated prediction payload contains invalid record_id values.")
    canonical["record_id"] = record.astype(str)

    for column in numeric_columns:
        values = pd.to_numeric(canonical[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Calibrated prediction payload numeric column {column!r} must be finite."
            )
        canonical[column] = values

    for column in text_columns:
        raw = canonical[column].astype("string")
        values = raw.str.strip()
        if bool((values.isna() | values.eq("") | raw.ne(values).fillna(False)).any()):
            raise ValueError(
                f"Calibrated prediction payload text column {column!r} must be complete and canonical."
            )
        canonical[column] = values.astype(str)

    canonical = canonical.sort_values(list(KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    if bool(canonical.duplicated(list(KEY_COLUMNS), keep=False).any()):
        raise ValueError("Calibrated prediction payload contains duplicate window keys.")

    rows: list[list[Any]] = []
    for row in canonical.itertuples(index=False, name=None):
        values: list[Any] = []
        for column, value in zip(required, row):
            if column in numeric_columns:
                values.append(float(value).hex())
            elif column in {"subject_id", "clean_window_order"}:
                values.append(int(value))
            else:
                values.append(str(value))
        rows.append(values)
    payload = {"columns": required, "rows": rows}
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

def _collect_input_artifacts(
    *,
    train_csv: str,
    eval_csv: dict[str, str],
    ehr_csv: str,
    device_map_csv: str,
) -> dict[str, Any]:
    prediction_paths = {"train": train_csv, **eval_csv}
    observed_splits = set(prediction_paths)
    expected_splits = set(EXPECTED_SOURCE_SPLIT)
    if observed_splits != expected_splits:
        raise ValueError(
            "Input artifact collection requires exactly train, validation, and test prediction CSVs; "
            f"missing={sorted(expected_splits - observed_splits)}, "
            f"unexpected={sorted(observed_splits - expected_splits)}."
        )
    return {
        "window_predictions_by_calibration_split": {
            split: _file_artifact(prediction_paths[split])
            for split in EXPECTED_SOURCE_SPLIT
        },
        "ehr_csv": _file_artifact(ehr_csv),
        "device_map_csv": _file_artifact(device_map_csv) if device_map_csv else None,
    }

def _input_sha256_identity(input_artifacts: dict[str, Any]) -> dict[str, Any]:
    return {
        "window_predictions_by_calibration_split": {
            split: input_artifacts["window_predictions_by_calibration_split"][split]["sha256"]
            for split in EXPECTED_SOURCE_SPLIT
        },
        "ehr_csv": input_artifacts["ehr_csv"]["sha256"],
        "device_map_csv": (
            input_artifacts["device_map_csv"]["sha256"]
            if input_artifacts["device_map_csv"] is not None
            else None
        ),
    }

def _csv_floats(text: str) -> list[float]:
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected at least one numeric value, got {text!r}")
    if len(vals) != len(set(vals)):
        raise ValueError(f"Numeric grid contains duplicate values: {text!r}")
    return vals

def _parse_eval_csvs(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--eval_csv must be NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"Invalid --eval_csv entry: {item!r}")
        if name == "train":
            raise ValueError("--eval_csv split name 'train' is reserved for --train_csv.")
        if name in out:
            raise ValueError(f"Duplicate eval name: {name}")
        out[name] = path
    return out

def _safe_log(s: pd.Series, name: str) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").astype(float)
    return np.log(x.where(x > 0.0)).rename(name)

def _co_valid_mask(df: pd.DataFrame, *, min_co: float, max_co: float) -> pd.Series:
    missing = [column for column in (CO_REF_COL, CO_VALID_COL) if column not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required CO columns: {missing}")
    if not pd.api.types.is_bool_dtype(df[CO_VALID_COL].dtype):
        raise TypeError(f"{CO_VALID_COL} must be a boolean column, got dtype={df[CO_VALID_COL].dtype}")
    co = pd.to_numeric(df[CO_REF_COL], errors="coerce")
    declared_valid_nonfinite = df[CO_VALID_COL] & ~np.isfinite(co)
    if bool(declared_valid_nonfinite.any()):
        rows = df.index[declared_valid_nonfinite].tolist()[:8]
        raise ValueError(
            f"Rows declared {CO_VALID_COL}=True must have finite {CO_REF_COL}; rows={rows}."
        )
    valid = np.isfinite(co) & (co >= min_co) & (co <= max_co)
    valid = valid & df[CO_VALID_COL]
    return pd.Series(valid, index=df.index)

def _required_single_lineage_value(df: pd.DataFrame, path: str, column: str) -> str:
    if column not in df.columns:
        raise ValueError(f"{path} is missing required prediction-lineage column {column!r}.")
    raw_text = df[column].astype("string")
    value_text = raw_text.str.strip()
    invalid = value_text.isna() | value_text.eq("")
    if bool(invalid.any()):
        raise ValueError(
            f"{path} contains {int(invalid.sum())} empty values in prediction-lineage column {column!r}."
        )
    noncanonical = raw_text.ne(value_text).fillna(False)
    if bool(noncanonical.any()):
        raise ValueError(
            f"{path} contains {int(noncanonical.sum())} values with surrounding whitespace "
            f"in prediction-lineage column {column!r}."
        )
    values = value_text.unique().tolist()
    if len(values) != 1:
        raise ValueError(
            f"{path} must contain exactly one value in prediction-lineage column {column!r}; "
            f"found {len(values)} values: {values}."
        )
    return str(values[0])

def _extract_prediction_lineage(df: pd.DataFrame, path: str, split_name: str) -> dict[str, str]:
    if split_name not in EXPECTED_SOURCE_SPLIT:
        raise ValueError(
            f"Unsupported calibration split {split_name!r}; expected exactly "
            f"{sorted(EXPECTED_SOURCE_SPLIT)}."
        )
    if df.empty:
        raise ValueError(f"{path} contains no prediction rows.")
    lineage = {
        column: _required_single_lineage_value(df, path, column)
        for column in PREDICTION_LINEAGE_COLUMNS
    }
    expected_split = EXPECTED_SOURCE_SPLIT[split_name]
    if lineage["split"] != expected_split:
        raise ValueError(
            f"{path} has source split {lineage['split']!r}, but calibration split "
            f"{split_name!r} requires {expected_split!r}."
        )
    checkpoint_sha256 = lineage["checkpoint_sha256"]
    if len(checkpoint_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in checkpoint_sha256
    ):
        raise ValueError(
            f"{path} has invalid checkpoint_sha256 {checkpoint_sha256!r}; "
            "expected 64 lowercase hexadecimal characters."
        )
    return lineage

def _validate_cross_split_lineage(lineage_by_split: dict[str, dict[str, str]]) -> dict[str, Any]:
    observed_splits = set(lineage_by_split)
    expected_splits = set(EXPECTED_SOURCE_SPLIT)
    if observed_splits != expected_splits:
        raise ValueError(
            "CO calibration requires exactly train, validation, and test prediction inputs; "
            f"missing={sorted(expected_splits - observed_splits)}, "
            f"unexpected={sorted(observed_splits - expected_splits)}."
        )

    unified: dict[str, Any] = {}
    for column in CROSS_SPLIT_LINEAGE_COLUMNS:
        values = {split: lineage_by_split[split][column] for split in EXPECTED_SOURCE_SPLIT}
        if len(set(values.values())) != 1:
            raise ValueError(f"Prediction lineage differs across splits for {column!r}: {values}.")
        unified[column] = values["train"]

    unified["checkpoint_by_calibration_split"] = {
        split: lineage_by_split[split]["checkpoint"] for split in EXPECTED_SOURCE_SPLIT
    }
    meta_csv_by_split = {
        split: lineage_by_split[split]["meta_csv"] for split in EXPECTED_SOURCE_SPLIT
    }
    if len(set(meta_csv_by_split.values())) != len(meta_csv_by_split):
        raise ValueError(
            "Training, validation, and test prediction inputs must reference distinct metadata manifests; "
            f"observed={meta_csv_by_split}."
        )
    unified["meta_csv_by_calibration_split"] = meta_csv_by_split
    unified["source_split_by_calibration_split"] = {
        split: lineage_by_split[split]["split"] for split in EXPECTED_SOURCE_SPLIT
    }
    return unified

def _assert_subject_disjoint(prediction_sets: dict[str, pd.DataFrame]) -> None:
    subject_sets = {
        split: set(frame["subject_id"].astype(str))
        for split, frame in prediction_sets.items()
    }
    splits = list(subject_sets)
    for index, left in enumerate(splits):
        for right in splits[index + 1 :]:
            overlap = sorted(subject_sets[left].intersection(subject_sets[right]))
            if overlap:
                raise RuntimeError(
                    "CO calibration requires patient-disjoint train/validation/test splits; "
                    f"{left} and {right} share {len(overlap)} subjects, examples={overlap[:8]}."
                )

def _read_window_csv(
    path: str,
    split_name: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, str]]:
    df = pd.read_csv(path)
    lineage = _extract_prediction_lineage(df, path, split_name)
    for col in ("subject_id", "record_id", "clean_window_order"):
        if col not in df.columns:
            raise ValueError(f"{path} is missing key column {col}.")
    df = df.copy()
    subject_id = pd.to_numeric(df["subject_id"], errors="coerce")
    clean_order = pd.to_numeric(df["clean_window_order"], errors="coerce")
    record_id = df["record_id"].astype("string").str.strip()
    invalid_key = subject_id.isna() | clean_order.isna() | record_id.isna() | record_id.eq("")
    if bool(invalid_key.any()):
        raise ValueError(f"{path} contains {int(invalid_key.sum())} rows with invalid window keys.")
    df["dataset"] = split_name
    df["subject_id"] = subject_id.astype("Int64")
    df["clean_window_order"] = clean_order.astype("Int64")
    df["record_id"] = record_id.astype(str)
    duplicates = df.duplicated(list(KEY_COLUMNS), keep=False)
    if bool(duplicates.any()):
        raise ValueError(f"{path} contains {int(duplicates.sum())} rows with duplicate window keys.")
    valid = _co_valid_mask(df, min_co=float(args.min_co_l_min), max_co=float(args.max_co_l_min))
    df = df.loc[valid].copy()
    df[CO_REF_COL] = pd.to_numeric(df[CO_REF_COL], errors="coerce")
    return df.reset_index(drop=True), lineage

def _caseid_from_record_id(record_id: pd.Series) -> pd.Series:
    text = record_id.astype(str).str.strip()
    return pd.to_numeric(text.str.replace(r"^case_", "", regex=True), errors="coerce").astype("Int64")

def _merge_ehr(df: pd.DataFrame, ehr_csv: str) -> pd.DataFrame:
    ehr = pd.read_csv(ehr_csv)
    columns = [
        "subject_id",
        "age_years",
        "sex_male",
        "bsa_m2",
        *EHR_SUBGROUP_COLUMNS,
    ]
    missing = [column for column in columns if column not in ehr.columns]
    if missing:
        raise ValueError(f"{ehr_csv} is missing required EHR columns: {missing}")
    collisions = [column for column in columns[1:] if column in df.columns]
    if collisions:
        raise ValueError(f"Window CSV already contains EHR columns that would be overwritten: {collisions}")
    ehr = ehr.copy()
    subject_id = pd.to_numeric(ehr["subject_id"], errors="coerce")
    if bool(subject_id.isna().any()):
        raise ValueError(f"{ehr_csv} contains invalid subject_id values.")
    ehr["subject_id"] = subject_id.astype("Int64")
    dup = ehr["subject_id"].duplicated().sum()
    if dup:
        raise ValueError(f"{ehr_csv} contains duplicate subject_id rows: {dup}")
    for column in columns[1:]:
        ehr[column] = pd.to_numeric(ehr[column], errors="coerce")
    invalid_sex = ehr["sex_male"].notna() & ~ehr["sex_male"].isin((0.0, 1.0))
    if bool(invalid_sex.any()):
        raise ValueError(f"{ehr_csv} contains sex_male values outside {{0, 1}}.")
    invalid_bsa = ehr["bsa_m2"].notna() & (ehr["bsa_m2"] <= 0.0)
    if bool(invalid_bsa.any()):
        raise ValueError(f"{ehr_csv} contains non-positive bsa_m2 values.")
    for column in EHR_SUBGROUP_COLUMNS:
        invalid = ehr[column].notna() & (ehr[column] <= 0.0)
        if bool(invalid.any()):
            raise ValueError(f"{ehr_csv} contains non-positive {column} values.")
    return df.merge(ehr.loc[:, columns], on="subject_id", how="left", validate="many_to_one")

def _merge_device_map(df: pd.DataFrame, device_map_csv: str, device_column: str) -> pd.DataFrame:
    if not device_map_csv:
        return df
    if not device_column:
        raise ValueError("--device_map_csv requires --device_column.")
    if device_column in df.columns:
        raise ValueError(
            f"Window CSV already contains device column {device_column!r}; do not also pass --device_map_csv."
        )
    dev = pd.read_csv(device_map_csv)
    if device_column not in dev.columns:
        raise ValueError(f"{device_map_csv} is missing requested device column {device_column!r}.")
    df = df.copy()
    if "caseid" not in df.columns:
        df["caseid"] = _caseid_from_record_id(df["record_id"])

    def unique_mapping(key: str) -> pd.DataFrame:
        mapping = dev.loc[:, [key, device_column]].copy()
        mapping[device_column] = mapping[device_column].astype("string").str.strip()
        mapping = mapping.dropna(subset=[key, device_column])
        mapping = mapping.loc[mapping[device_column].ne("")].drop_duplicates()
        duplicate_keys = mapping[key].duplicated(keep=False)
        if bool(duplicate_keys.any()):
            conflicts = mapping.loc[duplicate_keys, key].drop_duplicates().head(5).tolist()
            raise ValueError(
                f"{device_map_csv} maps {key} to multiple {device_column} values; examples={conflicts}"
            )
        return mapping

    if "caseid" in dev.columns:
        dev = dev.copy()
        dev["caseid"] = pd.to_numeric(dev["caseid"], errors="coerce").astype("Int64")
        return df.merge(unique_mapping("caseid"), on="caseid", how="left", validate="many_to_one")
    if "record_id" in dev.columns:
        dev = dev.copy()
        dev["record_id"] = dev["record_id"].astype("string").str.strip()
        return df.merge(unique_mapping("record_id"), on="record_id", how="left", validate="many_to_one")
    if "subject_id" in dev.columns:
        dev = dev.copy()
        dev["subject_id"] = pd.to_numeric(dev["subject_id"], errors="coerce").astype("Int64")
        return df.merge(unique_mapping("subject_id"), on="subject_id", how="left", validate="many_to_one")
    raise ValueError(f"{device_map_csv} needs one join key: caseid, record_id, or subject_id.")

def _add_transformed_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    raw_columns = (
        "pred_map",
        "pred_pp",
        "hr_ecg_bpm",
        "tau_pred",
        "U_mean",
        "age_years",
        "sex_male",
        "bsa_m2",
    )
    missing = [column for column in raw_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required manuscript A--E columns: {missing}")

    df["map_pred_for_calibrator"] = pd.to_numeric(df["pred_map"], errors="coerce")
    df["pp_pred_for_calibrator"] = pd.to_numeric(df["pred_pp"], errors="coerce")
    df["hr_bpm_for_calibrator"] = pd.to_numeric(df["hr_ecg_bpm"], errors="coerce")
    df["tau_for_calibrator"] = pd.to_numeric(df["tau_pred"], errors="coerce")

    df["log_map_pred"] = _safe_log(df["map_pred_for_calibrator"], "log_map_pred")
    df["log_pp_pred"] = _safe_log(df["pp_pred_for_calibrator"], "log_pp_pred")
    df["log_hr_bpm"] = _safe_log(df["hr_bpm_for_calibrator"], "log_hr_bpm")
    df["log_tau_pred"] = _safe_log(df["tau_for_calibrator"], "log_tau_pred")

    df["log_U_mean"] = _safe_log(df["U_mean"], "log_U_mean")
    df["log_bsa_m2"] = _safe_log(df["bsa_m2"], "log_bsa_m2")
    return df

def _require_finite_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
    *,
    context: str,
) -> None:
    cols = list(columns)
    missing = [column for column in cols if column not in df.columns]
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}.")
    numeric = df.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=float))
    if not bool(finite.all()):
        invalid_counts = {
            column: int((~finite[:, index]).sum())
            for index, column in enumerate(cols)
            if bool((~finite[:, index]).any())
        }
        raise ValueError(
            f"{context} contains non-finite required values: {invalid_counts}. "
            "The manuscript A--E cohort is shared, so rows are not discarded per model."
        )

def _require_shared_calibration_cohort(
    prediction_sets: dict[str, pd.DataFrame],
    device_column: str,
) -> dict[str, dict[str, int]]:
    if not prediction_sets:
        raise ValueError("The manuscript A--E calibration cohort has no splits.")
    cohort_info: dict[str, dict[str, int]] = {}
    required_numeric = (*SHARED_COHORT_FEATURES, CO_REF_COL)
    for split, frame in prediction_sets.items():
        if frame.empty:
            raise ValueError(f"The shared manuscript A--E cohort is empty for split={split!r}.")
        _require_finite_columns(
            frame,
            required_numeric,
            context=f"Shared manuscript A--E cohort split={split}",
        )
        reference = pd.to_numeric(frame[CO_REF_COL], errors="raise").to_numpy(dtype=float)
        if bool((reference <= 0.0).any()):
            raise ValueError(
                f"Shared manuscript A--E cohort split={split} contains non-positive {CO_REF_COL}; "
                "log-CO calibration requires a positive reference for every row."
            )
        if device_column not in frame.columns:
            raise ValueError(
                f"Shared manuscript A--E cohort split={split} is missing required device column "
                f"{device_column!r}."
            )
        device = frame[device_column].astype("string").str.strip()
        invalid_device = device.isna() | device.eq("")
        if bool(invalid_device.any()):
            raise ValueError(
                f"Shared manuscript A--E cohort split={split} contains "
                f"{int(invalid_device.sum())} missing {device_column!r} values."
            )
        raw_device = frame[device_column].astype("string")
        if bool(raw_device.ne(device).fillna(False).any()):
            raise ValueError(
                f"Shared manuscript A--E cohort split={split} contains noncanonical "
                f"whitespace in {device_column!r}."
            )
        cohort_info[split] = {
            "n_rows": int(len(frame)),
            "n_subjects": int(frame["subject_id"].nunique()),
        }
    return cohort_info

def _require_matched_hr_provenance(
    prediction_sets: dict[str, pd.DataFrame],
) -> dict[str, dict[str, float | int | str]]:
    audit: dict[str, dict[str, float | int | str]] = {}
    for split, frame in prediction_sets.items():
        if "hr_method_id" not in frame.columns:
            raise ValueError(
                f"CO calibration split={split!r} lacks hr_method_id. "
                "Re-run attach_vitaldb_co_labels.py before fitting Models A--E."
            )
        method_values = frame["hr_method_id"].astype("string").str.strip().unique().tolist()
        if method_values != [MATCHED_HR_METHOD_ID]:
            raise ValueError(
                f"CO calibration split={split!r} has unsupported HR methods: {method_values}."
            )
        missing = [column for column in MATCHED_HR_AUDIT_COLUMNS if column not in frame]
        if missing:
            raise ValueError(
                f"CO calibration split={split!r} lacks matched-HR provenance columns {missing}. "
                "Re-run attach_vitaldb_co_labels.py before fitting Models A--E."
            )
        _require_finite_columns(
            frame,
            MATCHED_HR_AUDIT_COLUMNS,
            context=f"Matched ECG-ABP HR provenance split={split}",
        )
        raw_count = frame["n_ecg_peaks_raw"].to_numpy(float)
        matched_count = frame["n_ecg_peaks_matched"].to_numpy(float)
        abp_count = frame["n_abp_peaks_for_hr"].to_numpy(float)
        fraction = frame["ecg_abp_hr_match_fraction"].to_numpy(float)
        lag_valid = frame["ecg_abp_lag_valid"].to_numpy(bool)
        matched_hr = frame["hr_ecg_bpm"].to_numpy(float)
        if bool((matched_count > raw_count).any()) or bool((matched_count > abp_count).any()):
            raise ValueError(f"CO calibration split={split!r} has impossible matched peak counts.")
        if bool((matched_count < 3).any()) or bool((fraction < 0.75).any()):
            raise ValueError(
                f"CO calibration split={split!r} contains unqualified matched ECG-ABP HR."
            )
        if not bool(lag_valid.all()):
            raise ValueError(
                f"CO calibration split={split!r} contains invalid ECG-ABP lag sequences."
            )
        if bool((matched_hr < 45.0).any()) or bool((matched_hr > 180.0).any()):
            raise ValueError(
                f"CO calibration split={split!r} contains matched HR outside [45, 180] bpm."
            )
        raw_hr = frame["hr_ecg_raw_bpm"].to_numpy(float)
        audit[split] = {
            "hr_method_id": MATCHED_HR_METHOD_ID,
            "n_windows": int(len(frame)),
            "raw_hr_mean_bpm": float(np.mean(raw_hr)),
            "raw_hr_median_bpm": float(np.median(raw_hr)),
            "matched_hr_mean_bpm": float(np.mean(matched_hr)),
            "matched_hr_median_bpm": float(np.median(matched_hr)),
            "raw_to_matched_hr_median_ratio": float(np.median(raw_hr / matched_hr)),
            "matched_peak_fraction_median": float(np.median(fraction)),
            "ecg_abp_lag_mean_sec": float(np.mean(frame["ecg_abp_lag_mean_sec"])),
            "ecg_abp_lag_cv_median": float(np.median(frame["ecg_abp_lag_cv"])),
        }
    return audit

def _rank_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"Rank-correlation inputs have different shapes: {x.shape} and {y.shape}.")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Rank-correlation inputs must be finite; non-finite pairs are not discarded.")
    if x.size < 2:
        return None
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    return _pearson(rx, ry)

def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"Correlation inputs have different shapes: {x.shape} and {y.shape}.")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Correlation inputs must be finite; non-finite pairs are not discarded.")
    if x.size < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def agreement_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if pred.shape != ref.shape:
        raise ValueError(f"Agreement inputs have different shapes: {pred.shape} and {ref.shape}.")
    if not (np.isfinite(pred).all() and np.isfinite(ref).all()):
        raise ValueError("Agreement inputs must be finite; non-finite pairs are not discarded.")
    if pred.size == 0:
        return {
            "n": 0,
            "bias": None,
            "sd_diff": None,
            "loa_lower": None,
            "loa_upper": None,
            "mae": None,
            "rmse": None,
            "mean_ref": None,
            "percentage_error": None,
            "pearson": None,
            "spearman": None,
        }
    diff = pred - ref
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if diff.size > 1 else None
    mean_ref = float(np.mean(ref))
    return {
        "n": int(pred.size),
        "bias": bias,
        "sd_diff": sd,
        "loa_lower": bias - 1.96 * sd if sd is not None else None,
        "loa_upper": bias + 1.96 * sd if sd is not None else None,
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mean_ref": mean_ref,
        "percentage_error": float(1.96 * sd / mean_ref * 100.0) if sd is not None and mean_ref > 0 else None,
        "pearson": _pearson(pred, ref),
        "spearman": _rank_corr(pred, ref),
    }

def patient_level_metrics(df: pd.DataFrame, pred_col: str) -> dict[str, Any]:
    needed = df.loc[:, ["subject_id", pred_col, CO_REF_COL]].copy()
    paired = needed[[pred_col, CO_REF_COL]].apply(pd.to_numeric, errors="raise").to_numpy(float)
    if not np.isfinite(paired).all():
        raise ValueError("Patient-level CO metrics require finite prediction/reference pairs.")
    if needed.empty:
        return agreement_metrics(np.asarray([]), np.asarray([]))
    patient = needed.groupby("subject_id", as_index=False).median(numeric_only=True)
    return agreement_metrics(patient[pred_col].to_numpy(float), patient[CO_REF_COL].to_numpy(float))

@dataclass
class RidgeModel:
    features: list[str]
    alpha: float
    mean_: np.ndarray
    scale_: np.ndarray
    coef_: np.ndarray
    intercept_: float
    target: str = "log_co_l_min"
    inactive_features: tuple[str, ...] = ()

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        _require_finite_columns(df, self.features, context="Ridge prediction cohort")
        x = df.loc[:, self.features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        z = (x - self.mean_) / self.scale_
        prediction = self.intercept_ + z @ self.coef_
        if not bool(np.isfinite(prediction).all()):
            raise RuntimeError("Ridge produced non-finite log-CO predictions.")
        return prediction

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        prediction = np.exp(self.predict_log(df))
        if not bool(np.isfinite(prediction).all()):
            raise RuntimeError("Ridge produced non-finite CO predictions.")
        return prediction

@dataclass
class PatientHuberModel:
    features: list[str]
    alpha: float
    epsilon: float
    mean_: np.ndarray
    scale_: np.ndarray
    coef_: np.ndarray
    intercept_: float
    residual_scale_: float
    n_fit_subjects: int
    n_iterations: int
    target: str = "patient_median_log_co_l_min"
    inactive_features: tuple[str, ...] = ()

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        _require_finite_columns(df, self.features, context="Patient-level Huber prediction cohort")
        x = df.loc[:, self.features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        z = (x - self.mean_) / self.scale_
        prediction = self.intercept_ + z @ self.coef_
        if not bool(np.isfinite(prediction).all()):
            raise RuntimeError("Patient-level Huber produced non-finite log-CO predictions.")
        return prediction

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        prediction = np.exp(self.predict_log(df))
        if not bool(np.isfinite(prediction).all()):
            raise RuntimeError("Patient-level Huber produced non-finite CO predictions.")
        return prediction

def _patient_median_training_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    columns = ["subject_id", *features, CO_REF_COL]
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Patient-level Huber regression is missing columns: {missing}")
    numeric = df.loc[:, columns].copy()
    if bool(numeric["subject_id"].isna().any()):
        raise ValueError("Patient-level Huber regression received missing subject_id values.")
    for col in [*features, CO_REF_COL]:
        numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
    _require_finite_columns(
        numeric,
        [*features, CO_REF_COL],
        context="Patient-level Huber training cohort",
    )
    if bool((numeric[CO_REF_COL].to_numpy(dtype=float) <= 0.0).any()):
        raise ValueError("Patient-level Huber regression requires positive CO references in every row.")
    patient = numeric.groupby("subject_id", as_index=False, sort=True).median(numeric_only=True)
    if patient.empty:
        raise ValueError("Patient-level Huber regression has no patient rows.")
    return patient

def _solve_huber_normal_equations(
    design: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> np.ndarray:
    penalty = np.eye(design.shape[1], dtype=float)
    penalty[0, 0] = 0.0
    lhs = (design.T * weights[None, :]) @ design + float(alpha) * penalty
    rhs = (design.T * weights[None, :]) @ target
    if float(alpha) == 0.0:
        return np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return np.linalg.solve(lhs, rhs)

def _standardize_training_design(
    x: np.ndarray,
    features: list[str],
    context: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Standardize a fixed design while retaining fold-constant columns.

    A categorical indicator can be constant within one subject-grouped CV
    training fold. After centering, that column contains only zeros and its
    regularized coefficient is uniquely zero. A unit scale keeps prediction
    algebra defined without changing the prespecified feature set.
    """
    mean = np.mean(x, axis=0)
    raw_scale = np.std(x, axis=0, ddof=0)
    if not (np.isfinite(mean).all() and np.isfinite(raw_scale).all()):
        raise ValueError(f"{context} produced non-finite standardization statistics.")
    inactive_mask = raw_scale <= 0.0
    scale = np.where(inactive_mask, 1.0, raw_scale)
    standardized = (x - mean) / scale
    standardized[:, inactive_mask] = 0.0
    inactive = tuple(
        features[index] for index in np.flatnonzero(inactive_mask)
    )
    return mean, scale, standardized, inactive

def _fit_patient_huber_rows(
    patient: pd.DataFrame,
    features: list[str],
    alpha: float,
    epsilon: float,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
) -> PatientHuberModel:
    if not np.isfinite(float(alpha)) or float(alpha) < 0.0:
        raise ValueError("Patient-level Huber alpha must be finite and non-negative.")
    if not np.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
        raise ValueError("Patient-level Huber epsilon must be finite and positive.")
    x_full = patient.loc[:, features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    target = pd.to_numeric(patient[CO_REF_COL], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(x_full).all() and np.isfinite(target).all()):
        raise ValueError("Patient-level Huber regression received non-finite patient rows.")
    if bool((target <= 0.0).any()):
        raise ValueError("Patient-level Huber regression requires positive patient-median CO references.")
    y = np.log(target)
    x = x_full
    mean, scale, z, inactive = _standardize_training_design(
        x,
        features,
        context="Patient-level Huber regression",
    )
    design = np.column_stack([np.ones(len(z), dtype=float), z])
    beta = _solve_huber_normal_equations(design, y, np.ones(len(y), dtype=float), float(alpha))
    initial_residual = y - design @ beta
    initial_center = float(np.median(initial_residual))
    residual_scale = 1.4826 * float(np.median(np.abs(initial_residual - initial_center)))
    if not np.isfinite(residual_scale) or residual_scale <= 0.0:
        raise RuntimeError("Patient-level Huber residual scale is degenerate.")
    from scipy.optimize import minimize

    penalty = np.ones(design.shape[1], dtype=float)
    penalty[0] = 0.0

    def objective(value: np.ndarray) -> tuple[float, np.ndarray]:
        residual = y - design @ value
        standardized = residual / residual_scale
        absolute = np.abs(standardized)
        quadratic = absolute <= float(epsilon)
        rho = np.where(
            quadratic,
            0.5 * standardized**2,
            float(epsilon) * absolute - 0.5 * float(epsilon) ** 2,
        )
        psi = np.where(quadratic, standardized, float(epsilon) * np.sign(standardized))
        loss = residual_scale**2 * float(np.sum(rho))
        loss += 0.5 * float(alpha) * float(np.sum((penalty * value) ** 2))
        gradient = -residual_scale * (design.T @ psi) + float(alpha) * penalty * value
        return loss, gradient

    result = minimize(
        objective,
        beta,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iterations), "ftol": 1e-12, "gtol": float(tolerance)},
    )
    if not bool(result.success):
        raise RuntimeError(f"Patient-level Huber optimization failed: {result.message}")
    beta = np.asarray(result.x, dtype=float)
    iterations = int(result.nit)
    return PatientHuberModel(
        features=list(features),
        alpha=float(alpha),
        epsilon=float(epsilon),
        mean_=mean,
        scale_=scale,
        coef_=beta[1:],
        intercept_=float(beta[0]),
        residual_scale_=float(residual_scale),
        n_fit_subjects=int(len(patient)),
        n_iterations=int(iterations),
        inactive_features=inactive,
    )

def fit_patient_huber(
    df: pd.DataFrame,
    features: list[str],
    alpha: float,
    epsilon: float,
) -> PatientHuberModel:
    patient = _patient_median_training_frame(df, features)
    return _fit_patient_huber_rows(patient, features, alpha, epsilon)

def _patient_balanced_weights(subject_ids: pd.Series) -> np.ndarray:
    sid = subject_ids.astype(str).to_numpy()
    out = np.zeros(len(sid), dtype=float)
    unique = sorted(set(sid.tolist()))
    if not unique:
        return out
    group_weight = 1.0 / float(len(unique))
    for u in unique:
        idx = np.flatnonzero(sid == u)
        out[idx] = group_weight / float(idx.size)
    return out

def fit_ridge(
    df: pd.DataFrame,
    features: list[str],
    alpha: float,
) -> RidgeModel:
    if not np.isfinite(float(alpha)) or float(alpha) < 0.0:
        raise ValueError("Ridge alpha must be finite and non-negative.")
    missing = [column for column in ["subject_id", *features, CO_REF_COL] if column not in df.columns]
    if missing:
        raise ValueError(f"Ridge training data is missing required columns: {missing}.")
    x_full = df.loc[:, features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    target = pd.to_numeric(df[CO_REF_COL], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(x_full).all() and np.isfinite(target).all()):
        raise ValueError("fit_ridge received non-finite training data.")
    if bool((target <= 0.0).any()):
        raise ValueError("fit_ridge requires positive CO references in every training row.")
    y = np.log(target)
    x = x_full
    mean, scale, z, inactive = _standardize_training_design(
        x,
        features,
        context="Ridge regression",
    )
    w = _patient_balanced_weights(df["subject_id"])
    if not np.isfinite(w).all() or float(w.sum()) <= 0.0:
        raise ValueError("Invalid patient-balanced ridge weights.")
    w = w / w.sum()
    y_bar = float(np.sum(w * y))
    z_bar = np.sum(z * w[:, None], axis=0)
    zc = z - z_bar
    yc = y - y_bar
    xtw = zc.T * w[None, :]
    lhs = xtw @ zc + float(alpha) * np.eye(zc.shape[1], dtype=float)
    rhs = xtw @ yc
    if float(alpha) == 0.0:
        coef = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    else:
        coef = np.linalg.solve(lhs, rhs)
    intercept = y_bar - float(z_bar @ coef)
    return RidgeModel(
        features=list(features),
        alpha=float(alpha),
        mean_=mean,
        scale_=scale,
        coef_=coef,
        intercept_=intercept,
        inactive_features=inactive,
    )

def _subject_fold(subject_id: Any, n_folds: int) -> int:
    text = str(subject_id).encode("utf-8")
    digest = hashlib.sha1(text).hexdigest()
    return int(digest[:8], 16) % int(n_folds)

def select_patient_huber_by_group_cv(
    df: pd.DataFrame,
    features: list[str],
    alphas: list[float],
    epsilons: list[float],
    n_folds: int,
) -> tuple[float, float, list[dict[str, Any]]]:
    patient = _patient_median_training_frame(df, features)
    subjects = sorted(patient["subject_id"].astype(str).unique().tolist())
    if len(subjects) < 2:
        raise ValueError("Patient-level Huber cross-validation requires at least two subjects.")
    folds = min(int(n_folds), len(subjects))
    patient = patient.copy()
    patient["_cv_fold"] = patient["subject_id"].map(lambda s: _subject_fold(s, folds))
    windows = df.copy()
    windows["_cv_fold"] = windows["subject_id"].map(lambda s: _subject_fold(s, folds))
    observed_folds = set(patient["_cv_fold"].astype(int).unique().tolist())
    missing_folds = sorted(set(range(folds)).difference(observed_folds))
    if missing_folds:
        raise RuntimeError(f"Subject hash assignment left empty Huber CV folds: {missing_folds}")
    rows: list[dict[str, Any]] = []
    for epsilon in epsilons:
        for alpha in alphas:
            fold_scores: list[float] = []
            for fold in range(folds):
                tr = patient[patient["_cv_fold"] != fold].copy()
                va = windows[windows["_cv_fold"] == fold].copy()
                model = _fit_patient_huber_rows(tr, features, alpha, epsilon)
                va["_pred"] = model.predict(va)
                score = patient_level_metrics(va, "_pred")["mae"]
                if not np.isfinite(score):
                    raise RuntimeError(
                        f"Non-finite Huber CV MAE for fold={fold}, alpha={alpha}, epsilon={epsilon}."
                    )
                fold_scores.append(float(score))
            mean_score = float(np.mean(fold_scores))
            rows.append(
                {
                    "alpha": float(alpha),
                    "epsilon": float(epsilon),
                    "cv_patient_mae": mean_score,
                    "n_folds": int(len(fold_scores)),
                }
            )
    if not rows:
        raise ValueError("Patient-level Huber cross-validation requires non-empty alpha and epsilon grids.")
    best = min(rows, key=lambda row: (row["cv_patient_mae"], row["alpha"], row["epsilon"]))
    return float(best["alpha"]), float(best["epsilon"]), rows

def select_alpha_by_group_cv(
    df: pd.DataFrame,
    features: list[str],
    alphas: list[float],
    n_folds: int,
) -> tuple[float, list[dict[str, Any]]]:
    subjects = sorted(df["subject_id"].astype(str).unique().tolist())
    if len(subjects) < 2:
        raise ValueError("Ridge cross-validation requires at least two subjects.")
    folds = min(int(n_folds), len(subjects))
    df = df.copy()
    df["_cv_fold"] = df["subject_id"].map(lambda s: _subject_fold(s, folds))
    observed_folds = set(df["_cv_fold"].astype(int).unique().tolist())
    missing_folds = sorted(set(range(folds)).difference(observed_folds))
    if missing_folds:
        raise RuntimeError(f"Subject hash assignment left empty ridge CV folds: {missing_folds}")
    rows = []
    for alpha in alphas:
        fold_scores = []
        for fold in range(folds):
            tr = df[df["_cv_fold"] != fold].copy()
            va = df[df["_cv_fold"] == fold].copy()
            model = fit_ridge(tr, features, alpha)
            va = va.copy()
            va["_pred"] = model.predict(va)
            score = patient_level_metrics(va, "_pred")["mae"]
            if not np.isfinite(score):
                raise RuntimeError(f"Non-finite ridge CV MAE for fold={fold}, alpha={alpha}.")
            fold_scores.append(float(score))
        mean_score = float(np.mean(fold_scores))
        rows.append({"alpha": float(alpha), "cv_patient_mae": mean_score, "n_folds": int(len(fold_scores))})
    if not rows:
        raise ValueError("Ridge cross-validation requires a non-empty alpha grid.")
    best = min(rows, key=lambda row: (row["cv_patient_mae"], row["alpha"]))
    return float(best["alpha"]), rows

def _one_hot_device(df_train: pd.DataFrame, all_sets: dict[str, pd.DataFrame], device_column: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], list[str]]:
    if device_column not in df_train.columns:
        raise ValueError(f"Device-aware model requires source column {device_column!r}.")
    train_dev = df_train[device_column].astype("string").str.strip()
    if bool((train_dev.isna() | train_dev.eq("")).any()):
        raise ValueError(f"Training rows contain missing {device_column!r} values.")
    levels = sorted(train_dev.unique().tolist())
    if len(levels) < 2:
        raise ValueError(f"Device-aware model needs at least two training source levels; got {levels}.")
    # Drop the first level as the reference category.
    feature_cols = [f"device__{lvl}" for lvl in levels[1:]]

    def add(df: pd.DataFrame) -> pd.DataFrame:
        if device_column not in df.columns:
            raise ValueError(f"Device-aware model requires source column {device_column!r} in every split.")
        out = df.copy()
        dev = out[device_column].astype("string").str.strip()
        if bool((dev.isna() | dev.eq("")).any()):
            raise ValueError(f"Rows contain missing {device_column!r} values.")
        unknown = sorted(set(dev.unique().tolist()).difference(levels))
        if unknown:
            raise ValueError(f"Rows contain device levels absent from training: {unknown}")
        for lvl, col in zip(levels[1:], feature_cols):
            out[col] = (dev == lvl).astype(float)
        return out

    return add(df_train), {k: add(v) for k, v in all_sets.items()}, feature_cols

def _metric_rows(split: str, model: str, level: str, metrics: dict[str, Any], subgroup: str = "all") -> dict[str, Any]:
    return {"split": split, "model": model, "level": level, "subgroup": subgroup, **metrics}

def _subgroup_labels(ref: pd.Series, edges: list[float]) -> pd.Series:
    if len(edges) != 2:
        raise ValueError("This script expects exactly two CO subgroup edges.")
    low, high = float(edges[0]), float(edges[1])
    co = pd.to_numeric(ref, errors="coerce")
    labels = pd.Series(pd.NA, index=ref.index, dtype="string")
    labels.loc[co < low] = f"low_<{low:g}"
    labels.loc[(co >= low) & (co < high)] = f"normal_{low:g}-{high:g}"
    labels.loc[co >= high] = f"high_>={high:g}"
    return labels

def _evaluate_predictions(df: pd.DataFrame, pred_col: str, split: str, model_name: str, subgroup_edges: list[float], device_column: str | None) -> list[dict[str, Any]]:
    rows = []
    rows.append(_metric_rows(split, model_name, "window", agreement_metrics(df[pred_col].to_numpy(float), df[CO_REF_COL].to_numpy(float))))
    rows.append(_metric_rows(split, model_name, "patient", patient_level_metrics(df, pred_col)))

    subgroup = _subgroup_labels(df[CO_REF_COL], subgroup_edges)
    for label in sorted([x for x in subgroup.dropna().unique().tolist()]):
        sub = df.loc[subgroup == label]
        if not sub.empty:
            rows.append(
                _metric_rows(
                    split,
                    model_name,
                    "window",
                    agreement_metrics(sub[pred_col].to_numpy(float), sub[CO_REF_COL].to_numpy(float)),
                    subgroup=str(label),
                )
            )
            rows.append(_metric_rows(split, model_name, "patient", patient_level_metrics(sub, pred_col), subgroup=str(label)))

    if device_column and device_column in df.columns:
        dev = df[device_column].astype("string").str.strip()
        for label in sorted([x for x in dev.dropna().unique().tolist() if x]):
            sub = df.loc[dev == label]
            if not sub.empty:
                rows.append(
                    _metric_rows(
                        split,
                        model_name,
                        "window_device",
                        agreement_metrics(sub[pred_col].to_numpy(float), sub[CO_REF_COL].to_numpy(float)),
                        subgroup=str(label),
                    )
                )
                rows.append(
                    _metric_rows(split, model_name, "patient_device", patient_level_metrics(sub, pred_col), subgroup=str(label))
                )
    return rows

def _jsonify_model(model: RidgeModel | PatientHuberModel) -> dict[str, Any]:
    out = {
        "features": model.features,
        "alpha": model.alpha,
        "target": model.target,
        "intercept": model.intercept_,
        "coef": {f: float(c) for f, c in zip(model.features, model.coef_.tolist())},
        "feature_mean": {f: float(c) for f, c in zip(model.features, model.mean_.tolist())},
        "feature_scale": {f: float(c) for f, c in zip(model.features, model.scale_.tolist())},
        "inactive_features": list(model.inactive_features),
    }
    if isinstance(model, RidgeModel):
        out["estimator"] = "ridge"
    else:
        out.update(
            {
                "estimator": "patient_level_huber",
                "epsilon": model.epsilon,
                "residual_scale": model.residual_scale_,
                "n_fit_subjects": model.n_fit_subjects,
                "n_iterations": model.n_iterations,
            }
        )
    return out

def _verify_existing_calibration_outputs(
    *,
    args: argparse.Namespace,
    eval_paths: dict[str, str],
    output_paths: list[Path],
    alphas: list[float],
    huber_alphas: list[float],
    huber_epsilons: list[float],
    subgroup_edges: list[float],
) -> None:
    missing = [str(path) for path in output_paths if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Cannot reuse a partial CO calibration artifact; missing outputs: "
            f"{missing}."
        )
    summary_path = output_paths[-1]
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read existing CO calibration summary {summary_path}: {exc}") from exc

    if summary.get("co_calibration_protocol_id") != CO_CALIBRATION_PROTOCOL_ID:
        raise RuntimeError(
            "Existing CO calibration protocol does not match the requested implementation: "
            f"{summary.get('co_calibration_protocol_id')!r}."
        )
    if summary.get("model_order") != list(MODEL_ORDER):
        raise RuntimeError("Existing CO calibration has a different model order.")

    current_inputs = _collect_input_artifacts(
        train_csv=args.train_csv,
        eval_csv=eval_paths,
        ehr_csv=args.ehr_csv,
        device_map_csv=args.device_map_csv,
    )
    if summary.get("input_artifacts") != current_inputs:
        raise RuntimeError(
            "Existing CO calibration was not built from the current matched-HR labels/EHR inputs."
        )

    identity = summary.get("calibrator_identity")
    if not isinstance(identity, dict):
        raise RuntimeError("Existing CO calibration summary is missing calibrator_identity.")
    artifact_id = str(summary.get("co_calibrator_artifact_id", ""))
    if _canonical_identity_sha256(identity) != artifact_id:
        raise RuntimeError("Existing CO calibrator artifact identity does not verify.")
    expected_configuration = {
        "ridge_alphas": alphas,
        "huber_alphas": huber_alphas,
        "huber_epsilons": huber_epsilons,
        "cv_folds": int(args.cv_folds),
        "min_train_rows": int(args.min_train_rows),
        "min_eval_rows": int(args.min_eval_rows),
        "min_co_l_min": float(args.min_co_l_min),
        "max_co_l_min": float(args.max_co_l_min),
        "co_subgroup_edges_l_min": subgroup_edges,
        "device_column": str(args.device_column),
    }
    if identity.get("fit_configuration") != expected_configuration:
        raise RuntimeError(
            "Existing CO calibration fit configuration differs from the requested configuration."
        )

    models = summary.get("models")
    if not isinstance(models, dict) or set(models) != set(MODEL_ORDER):
        raise RuntimeError("Existing CO calibration summary has incomplete model metadata.")
    for model_name in MODEL_ORDER:
        model_metadata = models[model_name].get("model", {})
        if "inactive_features" not in model_metadata:
            raise RuntimeError(
                f"Existing Model {model_name} predates explicit inactive-feature provenance."
            )

    expected_metrics = summary.get("metrics_output")
    if expected_metrics != _file_artifact(output_paths[0]):
        raise RuntimeError("Existing CO metrics file does not match its recorded SHA-256 artifact.")

    prediction_outputs = summary.get("calibrated_prediction_outputs")
    if not isinstance(prediction_outputs, dict):
        raise RuntimeError("Existing summary is missing calibrated prediction artifacts.")
    prediction_paths = {
        "train": output_paths[1],
        "validation": output_paths[2],
        "test": output_paths[3],
    }
    for split, path in prediction_paths.items():
        recorded = prediction_outputs.get(split)
        current = _file_artifact(path)
        if not isinstance(recorded, dict) or any(
            recorded.get(key) != current[key] for key in ("path", "sha256")
        ):
            raise RuntimeError(
                f"Existing {split} calibrated predictions do not match their recorded artifact."
            )
        metadata = pd.read_csv(
            path,
            usecols=[CO_CALIBRATION_PROTOCOL_COLUMN, CO_CALIBRATOR_ARTIFACT_ID_COLUMN],
        )
        if int(recorded.get("n_rows", -1)) != len(metadata):
            raise RuntimeError(f"Existing {split} calibrated prediction row count changed.")
        if set(metadata[CO_CALIBRATION_PROTOCOL_COLUMN].astype(str)) != {
            CO_CALIBRATION_PROTOCOL_ID
        }:
            raise RuntimeError(f"Existing {split} predictions have invalid protocol metadata.")
        if set(metadata[CO_CALIBRATOR_ARTIFACT_ID_COLUMN].astype(str)) != {artifact_id}:
            raise RuntimeError(f"Existing {split} predictions have invalid artifact identity metadata.")

    print(
        f"[verified] reusing complete CO calibration artifact: {summary_path} "
        f"artifact_id={artifact_id}"
    )

def _run_calibration(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_paths = _parse_eval_csvs(args.eval_csv)
    expected_eval_splits = set(EXPECTED_SOURCE_SPLIT) - {"train"}
    observed_eval_splits = set(eval_paths)
    if observed_eval_splits != expected_eval_splits:
        raise ValueError(
            "--eval_csv must provide exactly validation and test inputs; "
            f"missing={sorted(expected_eval_splits - observed_eval_splits)}, "
            f"unexpected={sorted(observed_eval_splits - expected_eval_splits)}."
        )
    alphas = _csv_floats(args.alphas)
    huber_alphas = _csv_floats(args.huber_alphas)
    huber_epsilons = _csv_floats(args.huber_epsilons)
    subgroup_edges = _csv_floats(args.co_subgroup_edges)
    output_paths = [
        out_dir / "metrics_long.csv",
        out_dir / "train_calibrated_window_predictions.csv",
        out_dir / "validation_calibrated_window_predictions.csv",
        out_dir / "test_calibrated_window_predictions.csv",
        out_dir / "summary.json",
    ]
    existing_outputs = [str(path) for path in output_paths if path.exists()]
    if existing_outputs:
        if not bool(args.reuse_existing):
            raise FileExistsError(f"CO calibration outputs already exist: {existing_outputs}")
        _verify_existing_calibration_outputs(
            args=args,
            eval_paths=eval_paths,
            output_paths=output_paths,
            alphas=alphas,
            huber_alphas=huber_alphas,
            huber_epsilons=huber_epsilons,
            subgroup_edges=subgroup_edges,
        )
        return
    if any(not np.isfinite(alpha) or alpha < 0.0 for alpha in alphas):
        raise ValueError("--alphas must contain finite non-negative values.")
    if any(not np.isfinite(alpha) or alpha <= 0.0 for alpha in huber_alphas):
        raise ValueError("--huber_alphas must contain finite positive values.")
    if any(not np.isfinite(epsilon) or epsilon <= 0.0 for epsilon in huber_epsilons):
        raise ValueError("--huber_epsilons must contain finite positive values.")
    if len(subgroup_edges) != 2 or not subgroup_edges[0] < subgroup_edges[1]:
        raise ValueError("--co_subgroup_edges must contain exactly two increasing values.")
    if int(args.cv_folds) < 2:
        raise ValueError("--cv_folds must be at least 2.")
    if int(args.min_train_rows) < 1 or int(args.min_eval_rows) < 1:
        raise ValueError("--min_train_rows and --min_eval_rows must be positive.")
    if not float(args.min_co_l_min) < float(args.max_co_l_min):
        raise ValueError("--min_co_l_min must be smaller than --max_co_l_min.")

    input_artifacts = _collect_input_artifacts(
        train_csv=args.train_csv,
        eval_csv=eval_paths,
        ehr_csv=args.ehr_csv,
        device_map_csv=args.device_map_csv,
    )
    loaded_sets = {
        "train": _read_window_csv(args.train_csv, "train", args),
        **{name: _read_window_csv(path, name, args) for name, path in eval_paths.items()},
    }
    pred_sets: dict[str, pd.DataFrame] = {name: loaded[0] for name, loaded in loaded_sets.items()}
    lineage_by_split = {name: loaded[1] for name, loaded in loaded_sets.items()}
    prediction_lineage = _validate_cross_split_lineage(lineage_by_split)
    _assert_subject_disjoint(pred_sets)
    pred_sets = {name: _merge_ehr(df, args.ehr_csv) for name, df in pred_sets.items()}

    device_column = str(args.device_column).strip()
    if not device_column:
        raise ValueError("--device_column must name the source column used by Models C--E.")
    if args.device_map_csv:
        pred_sets = {name: _merge_device_map(df, args.device_map_csv, device_column) for name, df in pred_sets.items()}

    pred_sets = {name: _add_transformed_features(df) for name, df in pred_sets.items()}
    matched_hr_audit = _require_matched_hr_provenance(pred_sets)
    shared_cohort_counts = _require_shared_calibration_cohort(pred_sets, device_column)
    if shared_cohort_counts["train"]["n_rows"] < int(args.min_train_rows):
        raise RuntimeError(
            "The shared manuscript A--E training cohort has only "
            f"{shared_cohort_counts['train']['n_rows']} rows; min_train_rows={args.min_train_rows}."
        )
    for split in ("validation", "test"):
        if shared_cohort_counts[split]["n_rows"] < int(args.min_eval_rows):
            raise RuntimeError(
                f"The shared manuscript A--E {split} cohort has only "
                f"{shared_cohort_counts[split]['n_rows']} rows; min_eval_rows={args.min_eval_rows}."
            )

    device_levels = sorted(
        pred_sets["train"][device_column].astype("string").str.strip().unique().tolist()
    )
    if len(device_levels) < 2:
        raise ValueError(
            f"Device-aware A--E calibration requires at least two training levels; got {device_levels}."
        )
    device_train, device_eval, device_features = _one_hot_device(
        pred_sets["train"],
        {split: pred_sets[split] for split in ("validation", "test")},
        device_column,
    )
    device_sets = {"train": device_train, **device_eval}
    for split, frame in device_sets.items():
        _require_finite_columns(
            frame,
            device_features,
            context=f"Device indicators for shared manuscript A--E cohort split={split}",
        )

    metric_rows: list[dict[str, Any]] = []
    model_info: dict[str, Any] = {}
    prediction_columns = {f"pred_model_{model_name}" for model_name in MODEL_ORDER}
    reserved_output_columns = prediction_columns | {
        CO_CALIBRATION_PROTOCOL_COLUMN,
        CO_CALIBRATOR_ARTIFACT_ID_COLUMN,
    }
    collisions = {
        split: sorted(reserved_output_columns.intersection(df.columns))
        for split, df in pred_sets.items()
        if reserved_output_columns.intersection(df.columns)
    }
    if collisions:
        raise ValueError(f"Input tables already contain reserved calibration output columns: {collisions}")
    predictions_out = {name: df.copy() for name, df in pred_sets.items()}

    for model_name in MODEL_ORDER:
        features = list(MODEL_FEATURES[model_name])
        if model_name in DEVICE_AWARE_MODELS:
            features.extend(device_features)
            all_for_prediction = device_sets
        else:
            all_for_prediction = pred_sets
        train_for_model = all_for_prediction["train"]
        _require_finite_columns(
            train_for_model,
            [*features, CO_REF_COL],
            context=f"Model {model_name} shared training cohort",
        )

        if model_name in PATIENT_HUBER_MODELS:
            best_alpha, best_epsilon, cv_rows = select_patient_huber_by_group_cv(
                train_for_model,
                features,
                huber_alphas,
                huber_epsilons,
                int(args.cv_folds),
            )
            model: RidgeModel | PatientHuberModel = fit_patient_huber(
                train_for_model,
                features,
                best_alpha,
                best_epsilon,
            )
        else:
            best_alpha, cv_rows = select_alpha_by_group_cv(
                train_for_model,
                features,
                alphas,
                int(args.cv_folds),
            )
            model = fit_ridge(train_for_model, features, best_alpha)
        model_info[model_name] = {
            "description": MODEL_DESCRIPTIONS[model_name],
            "model": _jsonify_model(model),
            "cv": cv_rows,
            "n_train_rows": int(len(train_for_model)),
            "n_train_subjects": int(train_for_model["subject_id"].nunique()),
        }

        for split, df in all_for_prediction.items():
            pred_col = f"pred_model_{model_name}"
            prediction = np.asarray(model.predict(df), dtype=float)
            if prediction.shape != (len(df),) or not bool(np.isfinite(prediction).all()):
                raise RuntimeError(
                    f"Model {model_name} produced invalid predictions for shared cohort split={split}: "
                    f"shape={prediction.shape}, expected={(len(df),)}, "
                    f"nonfinite={int((~np.isfinite(prediction)).sum())}."
                )
            output_keys = predictions_out[split].loc[:, list(KEY_COLUMNS)].reset_index(drop=True)
            model_keys = df.loc[:, list(KEY_COLUMNS)].reset_index(drop=True)
            if not output_keys.equals(model_keys):
                raise RuntimeError(
                    f"Model {model_name} changed the shared cohort keys or row order for split={split}."
                )
            predictions_out[split][pred_col] = prediction
            eval_df = df.copy()
            eval_df[pred_col] = prediction
            metric_rows.extend(
                _evaluate_predictions(
                    eval_df,
                    pred_col,
                    split,
                    model_name,
                    subgroup_edges,
                    device_column,
                )
            )

    for split, frame in predictions_out.items():
        _require_finite_columns(
            frame,
            sorted(prediction_columns),
            context=f"Completed manuscript A--E predictions split={split}",
        )
    prediction_payload_sha256 = {
        split: calibrated_prediction_payload_sha256(frame, device_column=device_column)
        for split, frame in predictions_out.items()
    }

    verified_input_artifacts = _collect_input_artifacts(
        train_csv=args.train_csv,
        eval_csv=eval_paths,
        ehr_csv=args.ehr_csv,
        device_map_csv=args.device_map_csv,
    )
    if verified_input_artifacts != input_artifacts:
        raise RuntimeError(
            "A calibration input file changed while the A--E models were being fit; "
            "refusing to assign an artifact identity to mixed input state."
        )

    calibrator_identity = {
        "co_calibration_protocol_id": CO_CALIBRATION_PROTOCOL_ID,
        "model_order": list(MODEL_ORDER),
        "model_features": {
            model_name: list(MODEL_FEATURES[model_name])
            for model_name in MODEL_ORDER
        },
        "device_aware_models": sorted(DEVICE_AWARE_MODELS),
        "patient_huber_models": sorted(PATIENT_HUBER_MODELS),
        "device_encoding": {
            "column": device_column,
            "levels": device_levels,
            "reference_level": device_levels[0],
            "dummy_features": device_features,
        },
        "shared_cohort": {
            "required_numeric_features": list(SHARED_COHORT_FEATURES),
            "device_column": device_column,
            "split_counts": shared_cohort_counts,
        },
        "matched_hr_audit": matched_hr_audit,
        "fit_configuration": {
            "ridge_alphas": alphas,
            "huber_alphas": huber_alphas,
            "huber_epsilons": huber_epsilons,
            "cv_folds": int(args.cv_folds),
            "min_train_rows": int(args.min_train_rows),
            "min_eval_rows": int(args.min_eval_rows),
            "min_co_l_min": float(args.min_co_l_min),
            "max_co_l_min": float(args.max_co_l_min),
            "co_subgroup_edges_l_min": subgroup_edges,
            "device_column": device_column,
        },
        "prediction_lineage": prediction_lineage,
        "input_sha256": _input_sha256_identity(input_artifacts),
        "prediction_payload_sha256": prediction_payload_sha256,
        "model_info": model_info,
    }
    co_calibrator_artifact_id = _canonical_identity_sha256(calibrator_identity)
    for split in EXPECTED_SOURCE_SPLIT:
        predictions_out[split][CO_CALIBRATION_PROTOCOL_COLUMN] = CO_CALIBRATION_PROTOCOL_ID
        predictions_out[split][CO_CALIBRATOR_ARTIFACT_ID_COLUMN] = co_calibrator_artifact_id

    metrics = pd.DataFrame(metric_rows)
    metrics_path = out_dir / "metrics_long.csv"
    metrics.to_csv(metrics_path, index=False)
    metrics_output = _file_artifact(metrics_path)
    print(f"[saved] {metrics_path}")

    calibrated_prediction_outputs: dict[str, dict[str, Any]] = {}
    for split in EXPECTED_SOURCE_SPLIT:
        df = predictions_out[split]
        path = out_dir / f"{split}_calibrated_window_predictions.csv"
        df.to_csv(path, index=False)
        calibrated_prediction_outputs[split] = {
            **_file_artifact(path),
            "n_rows": int(len(df)),
        }
        print(f"[saved] {path} rows={len(df)}")

    summary = {
        "train_csv": args.train_csv,
        "eval_csv": eval_paths,
        "ehr_csv": args.ehr_csv,
        "feature_profile": "co_abcde",
        "model_order": list(MODEL_ORDER),
        "ridge_alphas": alphas,
        "huber_alphas": huber_alphas,
        "huber_epsilons": huber_epsilons,
        "cv_folds": int(args.cv_folds),
        "device_map_csv": args.device_map_csv,
        "device_column": device_column,
        "co_calibration_protocol_id": CO_CALIBRATION_PROTOCOL_ID,
        "co_calibrator_artifact_id": co_calibrator_artifact_id,
        "calibrator_identity": calibrator_identity,
        "input_artifacts": input_artifacts,
        "metrics_output": metrics_output,
        "calibrated_prediction_outputs": calibrated_prediction_outputs,
        "prediction_lineage": prediction_lineage,
        "shared_cohort": {
            "required_numeric_features": list(SHARED_COHORT_FEATURES),
            "device_column": device_column,
            "split_counts": shared_cohort_counts,
        },
        "matched_hr_audit": matched_hr_audit,
        "device_encoding": calibrator_identity["device_encoding"],
        "prediction_payload_sha256": prediction_payload_sha256,
        "models": model_info,
        "metrics": metric_rows,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {summary_path}")


SUBGROUP_COLUMNS = {
    "device": "subgroup_device",
    "age": "subgroup_age",
    "bmi": "subgroup_bmi",
    "map": "subgroup_map",
}


def _age_group(age: Any) -> str:
    x = _to_float(age)
    if not np.isfinite(x):
        return "missing"
    return "<65" if x < 65.0 else ">=65"

def _bmi_group(bmi: Any) -> str:
    x = _to_float(bmi)
    if not np.isfinite(x):
        return "missing"
    if x < 18.5:
        return "underweight_<18.5"
    if x < 25.0:
        return "normal_18.5-24.9"
    if x < 30.0:
        return "overweight_25-29.9"
    return "obese_>=30"

def _map_group(map_value: Any) -> str:
    x = _to_float(map_value)
    if not np.isfinite(x):
        return "missing"
    if x < 65.0:
        return "hypotension_MAP<65"
    if x <= 100.0:
        return "normal_MAP_65-100"
    return "hypertension_MAP>100"

def _co_group(co: Any) -> str:
    x = _to_float(co)
    if not np.isfinite(x):
        return "missing"
    if x < 4.0:
        return "low_CO<4"
    if x <= 8.0:
        return "normal_CO_4-8"
    return "high_CO>8"

def _sex_group(sex: Any) -> str:
    s = str(sex).strip()
    if not s or s.lower() in {"nan", "none", "missing"}:
        return "missing"
    return s

def _to_float(value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")

def _prepare_df(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    required = [args.ref_col, args.valid_col, args.subject_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Prediction CSV missing required columns: {missing}")
    out = df.copy()
    valid = out[args.valid_col].astype(bool) & np.isfinite(pd.to_numeric(out[args.ref_col], errors="coerce"))
    out = out.loc[valid].copy()
    out["subgroup_device"] = out[args.device_col].astype("string").fillna("missing") if args.device_col in out else "missing"
    out["subgroup_age"] = out["age_years"].map(_age_group) if "age_years" in out else "missing"
    bmi_col = "bmi_kg_m2" if "bmi_kg_m2" in out else "bmi_from_height_weight_kg_m2"
    out["subgroup_bmi"] = out[bmi_col].map(_bmi_group) if bmi_col in out else "missing"
    out["subgroup_sex"] = out["sex"].map(_sex_group) if "sex" in out else "missing"
    map_col = "true_map" if "true_map" in out else "map_pred_for_calibrator"
    out["subgroup_map"] = out[map_col].map(_map_group) if map_col in out else "missing"
    out["subgroup_co_ref"] = out[args.ref_col].map(_co_group)
    return out

def _trend_pairs(split: str, df: pd.DataFrame, model_cols: dict[str, str], args: argparse.Namespace) -> pd.DataFrame:
    required = [args.subject_col, args.ref_col, args.order_col, args.time_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Trend analysis missing required columns: {missing}")
    record_col = args.record_col if args.record_col in df.columns else None
    sort_cols = [args.subject_col] + ([record_col] if record_col else []) + [args.time_col, args.order_col]
    work = df.copy()
    work[args.time_col] = pd.to_numeric(work[args.time_col], errors="coerce")
    work[args.order_col] = pd.to_numeric(work[args.order_col], errors="coerce")
    group_cols = [args.subject_col] + ([record_col] if record_col else [])
    rows: list[dict[str, Any]] = []
    for group_key, group in work.sort_values(sort_cols).groupby(group_cols, sort=False, dropna=False):
        group = group.reset_index(drop=True)
        if len(group) < 2:
            continue
        for i in range(1, len(group)):
            prev = group.iloc[i - 1]
            cur = group.iloc[i]
            order_gap = _to_float(cur[args.order_col]) - _to_float(prev[args.order_col])
            time_gap = _to_float(cur[args.time_col]) - _to_float(prev[args.time_col])
            if not (np.isfinite(order_gap) and np.isfinite(time_gap)):
                continue
            if order_gap <= 0 or time_gap <= 0:
                continue
            if order_gap > float(args.trend_max_order_gap):
                continue
            if time_gap > float(args.trend_max_time_gap_sec):
                continue
            base = {
                "split": split,
                "subject_id": cur[args.subject_col],
                "record_id": cur[record_col] if record_col else "",
                "prev_start": float(prev[args.time_col]),
                "start": float(cur[args.time_col]),
                "time_gap_sec": float(time_gap),
                "order_gap": float(order_gap),
                "device": str(cur.get("subgroup_device", "missing")),
                "age_group": str(cur.get("subgroup_age", "missing")),
                "bmi_group": str(cur.get("subgroup_bmi", "missing")),
                "map_group": str(cur.get("subgroup_map", "missing")),
                "delta_ref": _to_float(cur[args.ref_col]) - _to_float(prev[args.ref_col]),
            }
            if not np.isfinite(base["delta_ref"]):
                continue
            for model, pred_col in model_cols.items():
                delta_pred = _to_float(cur[pred_col]) - _to_float(prev[pred_col])
                if not np.isfinite(delta_pred):
                    continue
                rows.append({**base, "model": model, "delta_pred": float(delta_pred)})
    return pd.DataFrame(rows)


def _csv_tokens(value: str, *, allowed: set[str] | None = None) -> list[str]:
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    if not tokens or len(tokens) != len(set(tokens)):
        raise ValueError(f"Expected unique comma-separated values, got {value!r}.")
    if allowed is not None:
        invalid = sorted(set(tokens).difference(allowed))
        if invalid:
            raise ValueError(f"Unsupported values {invalid}; allowed={sorted(allowed)}")
    return tokens

def _validate_args(args: argparse.Namespace) -> None:
    if args.n_resamples != 2000:
        raise ValueError("--n_resamples must be exactly 2000 for this protocol.")
    if not 0.0 < float(args.ci) < 100.0:
        raise ValueError("--ci must be between 0 and 100.")
    for value, label, allow_zero in (
        (args.trend_exclusion_l_min, "trend_exclusion_l_min", True),
        (args.map_change_exclusion_mmhg, "map_change_exclusion_mmhg", True),
        (args.trend_max_order_gap, "trend_max_order_gap", False),
        (args.trend_max_time_gap_sec, "trend_max_time_gap_sec", False),
    ):
        value = float(value)
        invalid = not np.isfinite(value) or value < 0.0 or (not allow_zero and value == 0.0)
        if invalid:
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"--{label} must be finite and {qualifier}.")

def _analysis_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        ref_col=args.ref_col,
        valid_col=args.valid_col,
        subject_col=args.subject_col,
        record_col=args.record_col,
        device_col=args.device_col,
        order_col=args.order_col,
        time_col=args.time_col,
        trend_max_order_gap=args.trend_max_order_gap,
        trend_max_time_gap_sec=args.trend_max_time_gap_sec,
    )

def _prepare(args: argparse.Namespace, models: list[str]) -> pd.DataFrame:
    if not args.prediction_csv.is_file():
        raise FileNotFoundError(args.prediction_csv)
    frame = pd.read_csv(args.prediction_csv)
    if "split" in frame.columns:
        frame = frame.loc[frame["split"].astype(str) == args.split].copy()
    if frame.empty:
        raise ValueError(
            f"No rows for split={args.split!r} in {args.prediction_csv}."
        )
    prediction_columns = [f"pred_model_{model}" for model in models]
    missing = sorted(
        set([args.ref_col, args.valid_col, args.subject_col, *prediction_columns])
        .difference(frame.columns)
    )
    if missing:
        raise ValueError(f"Prediction CSV is missing required columns: {missing}")
    prepared = _prepare_df(frame, _analysis_args(args))
    numeric = prepared[[args.ref_col, *prediction_columns]].apply(
        pd.to_numeric, errors="coerce"
    )
    common = np.isfinite(numeric.to_numpy(float)).all(axis=1)
    common &= numeric[args.ref_col].to_numpy(float) > 0.0
    prepared = prepared.loc[common].copy()
    if prepared.empty:
        raise ValueError("No common finite CO evaluation cohort remains.")
    return prepared

def _run_agreement(
    frame: pd.DataFrame,
    *,
    model: str,
    subgroup_type: str,
    subgroup: str,
    args: argparse.Namespace,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = patient_pair_groups(
        frame,
        subject_col=args.subject_col,
        prediction_col=f"pred_model_{model}",
        reference_col=args.ref_col,
        source=(
            f"CO Model {model}, subgroup {subgroup_type}={subgroup}: "
            f"{args.prediction_csv}"
        ),
        require_positive_reference=True,
    )
    summary, replicates = bootstrap_agreement(
        groups,
        n_resamples=args.n_resamples,
        seed=seed,
        ci=args.ci,
        mape=True,
        percentage_error=True,
    )
    for output in (summary, replicates):
        output.insert(0, "model", model)
        output.insert(1, "subgroup_type", subgroup_type)
        output.insert(2, "subgroup", str(subgroup))
    return summary, replicates

def _run_trend_group(
    frame: pd.DataFrame,
    *,
    model: str,
    subgroup_type: str,
    subgroup: str,
    args: argparse.Namespace,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = patient_trend_groups(
        frame,
        subject_col="subject_id",
        reference_col="delta_ref",
        prediction_col="delta_pred",
        source=f"CO trend Model {model}, {subgroup_type}={subgroup}",
    )
    summary, replicates = bootstrap_trend(
        groups,
        exclusion=args.trend_exclusion_l_min,
        n_resamples=args.n_resamples,
        seed=seed,
        ci=args.ci,
    )
    for output in (summary, replicates):
        output.insert(0, "model", model)
        output.insert(1, "subgroup_type", subgroup_type)
        output.insert(2, "subgroup", str(subgroup))
    return summary, replicates

def _groups_for(
    frame: pd.DataFrame, subgroup_types: list[str]
) -> list[tuple[str, str, pd.DataFrame]]:
    groups: list[tuple[str, str, pd.DataFrame]] = []
    for subgroup_type in subgroup_types:
        if subgroup_type == "all":
            groups.append(("all", "all", frame))
            continue
        column = SUBGROUP_COLUMNS[subgroup_type]
        for subgroup, subset in frame.groupby(column, sort=True, dropna=False):
            groups.append((subgroup_type, str(subgroup), subset.copy()))
    return groups

def _require_requested_subgroup_data(
    frame: pd.DataFrame,
    subgroup_types: list[str],
) -> None:
    for subgroup_type in subgroup_types:
        if subgroup_type == "all":
            continue
        column = SUBGROUP_COLUMNS[subgroup_type]
        values = frame[column].astype("string").str.strip().str.lower()
        observed = values.notna() & values.ne("") & values.ne("missing")
        if not bool(observed.any()):
            raise ValueError(
                f"Requested CO subgroup {subgroup_type!r} has no observed values in "
                f"column {column!r}; refusing to emit a missing-only subgroup analysis."
            )

def _merge_map_changes(
    trend_pairs: pd.DataFrame,
    prepared: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    if not {"true_map", "pred_map"}.issubset(prepared.columns):
        return pd.DataFrame()
    map_pairs = adjacent_pairs(
        prepared,
        subject_col=args.subject_col,
        record_col=args.record_col,
        order_col=args.order_col,
        time_col=args.time_col,
        reference_col="true_map",
        prediction_col="pred_map",
        max_order_gap=args.trend_max_order_gap,
        max_time_gap_sec=args.trend_max_time_gap_sec,
        source="CO-cohort ABP MAP changes",
    )
    if map_pairs.empty:
        return map_pairs
    keys_left = ["subject_id", "record_id", "prev_start", "start"]
    keys_right = ["subject_id", "record_id", "previous_time", "time"]
    unique_co_pairs = trend_pairs.loc[:, keys_left].drop_duplicates().copy()
    map_pairs = map_pairs.copy()
    for column in ("subject_id", "record_id"):
        left = unique_co_pairs[column].astype("string").str.strip()
        right = map_pairs[column].astype("string").str.strip()
        if bool((left.isna() | left.eq("")).any()):
            raise ValueError(f"CO trend pairs contain invalid {column} keys.")
        if bool((right.isna() | right.eq("")).any()):
            raise ValueError(f"MAP trend pairs contain invalid {column} keys.")
        unique_co_pairs[column] = left.astype(str)
        map_pairs[column] = right.astype(str)
    merged = unique_co_pairs.merge(
        map_pairs,
        left_on=keys_left,
        right_on=keys_right,
        how="inner",
        validate="one_to_one",
    )
    return merged

def _assert_outputs_absent(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"Bootstrap outputs already exist: {existing}")

def _run_co_bootstrap(args: argparse.Namespace) -> None:
    _validate_args(args)
    models = _csv_tokens(args.models)
    subgroup_models = _csv_tokens(args.subgroup_models)
    trend_models = _csv_tokens(args.trend_models)
    subgroup_types = _csv_tokens(
        args.subgroups, allowed={"all", *SUBGROUP_COLUMNS}
    )
    requested = set(subgroup_models) | set(trend_models)
    missing_requested = sorted(requested.difference(models))
    if missing_requested:
        raise ValueError(
            f"Subgroup/trend models must be included in --models: {missing_requested}"
        )

    prepared = _prepare(args, models)
    _require_requested_subgroup_data(prepared, subgroup_types)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "agreement_summary": args.out_dir / "co_models_agreement_bootstrap.csv",
        "agreement_replicates": args.out_dir
        / "co_models_agreement_bootstrap_replicates.csv",
        "trend_summary": args.out_dir / "co_models_trend_bootstrap.csv",
        "trend_replicates": args.out_dir
        / "co_models_trend_bootstrap_replicates.csv",
        "trend_pairs": args.out_dir / "co_models_adjacent_trend_pairs.csv",
        "map_summary": args.out_dir / "co_cohort_map_change_bootstrap.csv",
        "map_replicates": args.out_dir
        / "co_cohort_map_change_bootstrap_replicates.csv",
        "map_pairs": args.out_dir / "co_cohort_map_adjacent_pairs.csv",
        "manifest": args.out_dir / "co_models_bootstrap_manifest.json",
    }
    _assert_outputs_absent(list(paths.values()))

    agreement_summaries = []
    agreement_replicates = []
    seed_offset = 0
    for model in models:
        summary, replicates = _run_agreement(
            prepared,
            model=model,
            subgroup_type="all",
            subgroup="all",
            args=args,
            seed=args.seed + seed_offset,
        )
        seed_offset += 1
        agreement_summaries.append(summary)
        if not replicates.empty:
            agreement_replicates.append(replicates)

    subgroup_groups = _groups_for(
        prepared, [value for value in subgroup_types if value != "all"]
    )
    for model in subgroup_models:
        for subgroup_type, subgroup, subset in subgroup_groups:
            summary, replicates = _run_agreement(
                subset,
                model=model,
                subgroup_type=subgroup_type,
                subgroup=subgroup,
                args=args,
                seed=args.seed + seed_offset,
            )
            seed_offset += 1
            agreement_summaries.append(summary)
            if not replicates.empty:
                agreement_replicates.append(replicates)

    agreement_summary = pd.concat(agreement_summaries, ignore_index=True)
    agreement_samples = pd.concat(agreement_replicates, ignore_index=True)
    agreement_summary.insert(0, "split", args.split)
    agreement_samples.insert(0, "split", args.split)
    agreement_summary.to_csv(paths["agreement_summary"], index=False)
    agreement_samples.to_csv(paths["agreement_replicates"], index=False)

    model_columns = {model: f"pred_model_{model}" for model in trend_models}
    trend_pairs = _trend_pairs(args.split, prepared, model_columns, _analysis_args(args))
    if trend_pairs.empty:
        raise ValueError("No eligible adjacent CO trend pairs were constructed.")
    trend_pairs.to_csv(paths["trend_pairs"], index=False)

    trend_summaries = []
    trend_samples = []
    trend_subgroup_columns = {
        "device": "device",
        "age": "age_group",
        "bmi": "bmi_group",
        "map": "map_group",
    }
    for model in trend_models:
        model_pairs = trend_pairs.loc[trend_pairs["model"].astype(str) == model]
        trend_group_specs: list[tuple[str, str, pd.DataFrame]] = [
            ("all", "all", model_pairs)
        ]
        for subgroup_type in subgroup_types:
            if subgroup_type == "all":
                continue
            column = trend_subgroup_columns[subgroup_type]
            for subgroup, subset in model_pairs.groupby(column, sort=True, dropna=False):
                trend_group_specs.append(
                    (subgroup_type, str(subgroup), subset.copy())
                )
        for subgroup_type, subgroup, subset in trend_group_specs:
            summary, replicates = _run_trend_group(
                subset,
                model=model,
                subgroup_type=subgroup_type,
                subgroup=subgroup,
                args=args,
                seed=args.seed + seed_offset,
            )
            seed_offset += 1
            trend_summaries.append(summary)
            if not replicates.empty:
                trend_samples.append(replicates)

    trend_summary = pd.concat(trend_summaries, ignore_index=True)
    trend_replicates = pd.concat(trend_samples, ignore_index=True)
    trend_summary.insert(0, "split", args.split)
    trend_replicates.insert(0, "split", args.split)
    trend_summary.to_csv(paths["trend_summary"], index=False)
    trend_replicates.to_csv(paths["trend_replicates"], index=False)

    map_pairs = _merge_map_changes(trend_pairs, prepared, args)
    map_outputs_written = False
    if not map_pairs.empty:
        map_pairs.to_csv(paths["map_pairs"], index=False)
        map_groups = patient_trend_groups(
            map_pairs,
            subject_col="subject_id",
            reference_col="delta_reference",
            prediction_col="delta_prediction",
            source="CO-cohort ABP MAP adjacent pairs",
        )
        map_summary, map_replicates = bootstrap_trend(
            map_groups,
            exclusion=args.map_change_exclusion_mmhg,
            n_resamples=args.n_resamples,
            seed=args.seed + seed_offset,
            ci=args.ci,
        )
        map_summary.insert(0, "split", args.split)
        map_summary.insert(1, "endpoint", "delta_MAP")
        map_replicates.insert(0, "split", args.split)
        map_replicates.insert(1, "endpoint", "delta_MAP")
        map_summary.to_csv(paths["map_summary"], index=False)
        map_replicates.to_csv(paths["map_replicates"], index=False)
        map_outputs_written = True

    manifest: dict[str, Any] = {
        "protocol": "nonparametric patient-cluster bootstrap",
        "input": str(args.prediction_csv.resolve()),
        "split": args.split,
        "models": models,
        "subgroup_models": subgroup_models,
        "subgroups": subgroup_types,
        "n_common_windows": len(prepared),
        "n_common_patients": int(prepared[args.subject_col].astype(str).nunique()),
        "common_cohort": (
            "Reference CO and every requested model prediction are finite; reference CO is positive."
        ),
        "n_resamples": args.n_resamples,
        "ci": f"{args.ci:g}% percentile interval",
        "seed": args.seed,
        "draw_rule": "draw N patient IDs with replacement from N eligible patients",
        "duplication_rule": (
            "A patient drawn k times contributes all eligible windows or adjacent pairs k times."
        ),
        "estimands": {
            "window": "metrics over all duplicated windows",
            "patient_mean": (
                "mean prediction and reference within patient, then metrics across patients"
            ),
        },
        "subgroup_definitions": {
            "age": "<65 vs >=65 years",
            "bmi": "<18.5, 18.5-24.9, 25-29.9, >=30 kg/m2, or missing",
            "map": (
                "window true MAP <65, 65-100 inclusive, or >100 mmHg; this is a "
                "window stratum, not persistent patient hypotension/hypertension"
            ),
            "device": f"exact category in {args.device_col}",
        },
        "small_subgroups": (
            "Point estimates are retained, but bootstrap intervals are not run when fewer "
            "than three patients are eligible."
        ),
        "bland_altman": {
            "ordinary": "bias +/- 1.96 times sample SD of window differences",
            "repeated_measures": (
                "one-way random-effects within/between-patient variance decomposition"
            ),
        },
        "percentage_error": (
            "1.96 times SD of differences divided by absolute pair mean, times 100"
        ),
        "trend": {
            "scope": "adjacent windows within patient and record",
            "max_order_gap": args.trend_max_order_gap,
            "max_time_gap_sec": args.trend_max_time_gap_sec,
            "reference_CO_change_exclusion_l_min": args.trend_exclusion_l_min,
        },
        "map_change_output_written": map_outputs_written,
        "outputs": {
            name: str(path.resolve())
            for name, path in paths.items()
            if path.exists() or name == "manifest"
        },
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for path in paths.values():
        if path.exists():
            print(f"[saved] {path}")


def _device_mask(source: pd.Series, device_token: str) -> pd.Series:
    wanted = device_token.strip().casefold()
    if not wanted:
        raise ValueError("Device token cannot be empty.")

    def contains(value: Any) -> bool:
        if pd.isna(value):
            return False
        tokens = [token.strip().casefold() for token in str(value).split("|")]
        return wanted in tokens

    return source.map(contains).astype(bool)


def _oracle_delay_matches(
    windows: pd.DataFrame,
    *,
    delay_sec: float,
    time_column: str,
    device_name: str,
    prediction_columns: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose the minimum-error reference within [0, delay] for each prediction.

    This deliberately uses the observed reference in the matching rule.  It is
    therefore an optimistic oracle sensitivity analysis, not prospective model
    performance.  Non-negative lag means the device observation occurs at or
    after the HIPNO prediction time, as required by a device-delay hypothesis.
    """
    if not np.isfinite(delay_sec) or delay_sec < 0.0:
        raise ValueError(f"{device_name} delay must be finite and non-negative.")
    if prediction_columns is None:
        prediction_columns = {model: f"pred_{model}" for model in MODEL_ORDER}
    if not prediction_columns:
        raise ValueError("At least one prediction column is required for delay matching.")
    missing_predictions = sorted(set(prediction_columns.values()).difference(windows.columns))
    if missing_predictions:
        raise ValueError(
            f"{device_name} delay input is missing prediction columns: {missing_predictions}."
        )
    output = windows.copy()
    match_rows: list[dict[str, Any]] = []
    for (_, _), group in output.groupby(
        ["subject_id", "record_id"], sort=False, dropna=False
    ):
        indices = group.index.to_numpy()
        times = pd.to_numeric(group[time_column], errors="raise").to_numpy(float)
        references = pd.to_numeric(group[CO_REF_COL], errors="raise").to_numpy(float)
        orders = pd.to_numeric(group["clean_window_order"], errors="raise").to_numpy(float)
        for local_index, row_index in enumerate(indices):
            lag = times - times[local_index]
            candidates = np.flatnonzero(
                (lag >= -1e-12) & (lag <= float(delay_sec) + 1e-12)
            )
            if candidates.size == 0:
                raise RuntimeError(
                    f"No {device_name} reference candidate was found within the delay window."
                )
            for model, prediction_column in prediction_columns.items():
                prediction = float(output.at[row_index, prediction_column])
                error = np.abs(references[candidates] - prediction)
                candidate_lag = lag[candidates]
                # Deterministic tie order: numeric error, lag, time, clean order.
                ordering = np.lexsort(
                    (
                        orders[candidates],
                        times[candidates],
                        candidate_lag,
                        error,
                    )
                )
                chosen = int(candidates[int(ordering[0])])
                output.at[row_index, f"oracle_ref_{model}"] = references[chosen]
                output.at[row_index, f"oracle_lag_sec_{model}"] = lag[chosen]
                output.at[row_index, f"oracle_ref_start_{model}"] = times[chosen]
                match_rows.append(
                    {
                        "subject_id": output.at[row_index, "subject_id"],
                        "record_id": output.at[row_index, "record_id"],
                        "calibration_split": output.at[row_index, "calibration_split"],
                        "clean_window_order": output.at[row_index, "clean_window_order"],
                        "prediction_start": times[local_index],
                        "model": model,
                        "prediction_l_min": prediction,
                        "contemporaneous_ref_l_min": references[local_index],
                        "matched_ref_l_min": references[chosen],
                        "matched_ref_start": times[chosen],
                        "lag_sec": lag[chosen],
                        "absolute_error_l_min": error[int(ordering[0])],
                    }
                )
    return output, pd.DataFrame(match_rows)


def _device_csv_tokens(value: str, *, name: str) -> list[str]:
    tokens = [token.strip() for token in str(value).split(",") if token.strip()]
    if not tokens or len(tokens) != len(set(tokens)):
        raise ValueError(f"{name} must contain unique, non-empty comma-separated values.")
    return tokens

def _device_delay_specs(value: str) -> list[tuple[str, float]]:
    specs: list[tuple[str, float]] = []
    for item in _device_csv_tokens(value, name="--device_delays"):
        if "=" not in item:
            raise ValueError(
                f"Device delay {item!r} must use DEVICE_TOKEN=SECONDS syntax."
            )
        token, raw_delay = item.rsplit("=", 1)
        token = token.strip()
        delay = float(raw_delay)
        if not token or not np.isfinite(delay) or delay < 0.0:
            raise ValueError(f"Invalid device delay specification: {item!r}.")
        specs.append((token, delay))
    tokens = [token.casefold() for token, _ in specs]
    if len(tokens) != len(set(tokens)):
        raise ValueError("--device_delays contains duplicate device tokens.")
    return specs

def _require_columns(frame: pd.DataFrame, columns: list[str], source: Path) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}.")

def _write_new_csv(frame: pd.DataFrame, path: Path) -> None:
    if path.exists():
        raise FileExistsError(path)
    frame.to_csv(path, index=False)
    print(f"[saved] {path} rows={len(frame)}")


def run_co_calibration(args: argparse.Namespace) -> None:
    _validate_bootstrap_protocol(args)
    root = args.out_dir.expanduser().resolve()
    calibration_dir = root / "calibration"
    bootstrap_dir = root / "patient_cluster_bootstrap"
    stage = str(args.stage)
    if stage in {"all", "analysis"}:
        _run_calibration(
            argparse.Namespace(
                train_csv=str(args.train_csv),
                eval_csv=[
                    f"validation={args.validation_csv}",
                    f"test={args.test_csv}",
                ],
                ehr_csv=str(args.ehr_csv),
                device_map_csv=str(args.device_map_csv),
                device_column=str(args.device_column),
                out_dir=str(calibration_dir),
                reuse_existing=bool(args.reuse_calibration),
                alphas=str(args.alphas),
                huber_alphas=str(args.huber_alphas),
                huber_epsilons=str(args.huber_epsilons),
                cv_folds=int(args.cv_folds),
                min_train_rows=int(args.min_train_rows),
                min_eval_rows=int(args.min_eval_rows),
                min_co_l_min=float(args.min_co_l_min),
                max_co_l_min=float(args.max_co_l_min),
                co_subgroup_edges=str(args.co_subgroup_edges),
            )
        )
    if stage in {"all", "bootstrap"}:
        _run_co_bootstrap(
            argparse.Namespace(
                prediction_csv=calibration_dir / "test_calibrated_window_predictions.csv",
                out_dir=bootstrap_dir,
                split="test",
                models="A,B,C,D,E",
                subgroup_models="D,E",
                subgroups="all,device,age,bmi,map",
                trend_models="D,E",
                subject_col="subject_id",
                record_col="record_id",
                ref_col="co_ref_l_min",
                valid_col="co_valid_eval",
                device_col=str(args.device_column),
                order_col="clean_window_order",
                time_col="start",
                n_resamples=int(args.n_resamples),
                ci=float(args.ci),
                seed=int(args.seed),
                trend_exclusion_l_min=float(args.trend_exclusion_l_min),
                trend_max_order_gap=1.0,
                trend_max_time_gap_sec=60.0,
                map_change_exclusion_mmhg=0.0,
            )
        )


def _load_calibrated_device_frames(
    args: argparse.Namespace,
) -> tuple[dict[str, pd.DataFrame], dict[str, Path], str]:
    split_paths = {
        "training": Path(args.calibrated_train_csv).expanduser().resolve(strict=True),
        "validation": Path(args.calibrated_validation_csv)
        .expanduser()
        .resolve(strict=True),
        "test": Path(args.calibrated_test_csv).expanduser().resolve(strict=True),
    }
    required = [
        "subject_id",
        "record_id",
        "clean_window_order",
        "start",
        str(args.device_column),
        CO_VALID_COL,
        CO_REF_COL,
        CO_CALIBRATION_PROTOCOL_COLUMN,
        CO_CALIBRATOR_ARTIFACT_ID_COLUMN,
        *DEVICE_HOLDOUT_FEATURES,
        *(f"pred_model_{model}" for model in DEVICE_HOLDOUT_MODELS),
    ]
    numeric_columns = [
        "clean_window_order",
        "start",
        CO_REF_COL,
        *DEVICE_HOLDOUT_FEATURES,
        *(f"pred_model_{model}" for model in DEVICE_HOLDOUT_MODELS),
    ]
    frames: dict[str, pd.DataFrame] = {}
    artifact_ids: dict[str, str] = {}
    split_subjects: dict[str, set[str]] = {}
    for split, source_path in split_paths.items():
        frame = pd.read_csv(source_path)
        _require_columns(frame, required, source_path)
        if "split" in frame.columns:
            observed_splits = sorted(frame["split"].astype(str).unique().tolist())
            if observed_splits != [split]:
                raise ValueError(
                    f"{source_path} has split values {observed_splits}, expected {[split]}."
                )
        protocol_id = _required_single_lineage_value(
            frame, str(source_path), CO_CALIBRATION_PROTOCOL_COLUMN
        )
        if protocol_id != CO_CALIBRATION_PROTOCOL_ID:
            raise ValueError(
                f"{source_path} was produced by CO protocol {protocol_id!r}, expected "
                f"{CO_CALIBRATION_PROTOCOL_ID!r}."
            )
        artifact_ids[split] = _required_single_lineage_value(
            frame, str(source_path), CO_CALIBRATOR_ARTIFACT_ID_COLUMN
        )
        numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
        valid = as_bool(frame[CO_VALID_COL])
        valid &= np.isfinite(numeric.to_numpy(float)).all(axis=1)
        valid &= numeric[CO_REF_COL].to_numpy(float) > 0.0
        frame = frame.loc[valid].copy()
        if frame.empty:
            raise ValueError(f"{source_path} contains no valid calibrated CO windows.")
        frame[numeric_columns] = numeric.loc[valid].to_numpy(float)
        subject_ids = frame["subject_id"].astype("string").str.strip()
        record_ids = frame["record_id"].astype("string").str.strip()
        invalid_id = (
            subject_ids.isna()
            | record_ids.isna()
            | subject_ids.eq("")
            | record_ids.eq("")
        )
        if bool(invalid_id.any()):
            raise ValueError(f"{source_path} contains empty patient or record identifiers.")
        frame["subject_id"] = subject_ids.astype(str)
        frame["record_id"] = record_ids.astype(str)
        frame["calibration_split"] = split
        frame["source_split"] = split
        split_subjects[split] = set(frame["subject_id"])
        for previous_split, previous_subjects in split_subjects.items():
            if previous_split == split:
                continue
            overlap = sorted(split_subjects[split].intersection(previous_subjects))
            if overlap:
                raise ValueError(
                    f"Calibrated split patient overlap between {previous_split} and "
                    f"{split}: {overlap[:10]}."
                )
        frames[split] = frame.reset_index(drop=True)

    if len(set(artifact_ids.values())) != 1:
        raise ValueError(
            "Device analysis inputs do not share one main A--E calibrator artifact: "
            f"{artifact_ids}."
        )
    return frames, split_paths, artifact_ids["training"]


def _fit_device_holdout_models(
    calibration_train: pd.DataFrame,
    evaluation: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if tuple(MODEL_FEATURES["E"]) != DEVICE_HOLDOUT_FEATURES:
        raise RuntimeError("Device-held-out D and E must use the same continuous features.")
    if len(calibration_train) < int(args.min_train_rows):
        raise RuntimeError(
            "Device-held-out calibration has only "
            f"{len(calibration_train)} rows; min_train_rows={args.min_train_rows}."
        )
    features = list(DEVICE_HOLDOUT_FEATURES)
    _require_finite_columns(
        calibration_train,
        [*features, CO_REF_COL],
        context="Device-held-out calibration training cohort",
    )
    _require_finite_columns(
        evaluation,
        features,
        context="Combined held-out device evaluation cohort",
    )
    alphas = _csv_floats(args.alphas)
    huber_alphas = _csv_floats(args.huber_alphas)
    huber_epsilons = _csv_floats(args.huber_epsilons)
    if any(not np.isfinite(value) or value < 0.0 for value in alphas):
        raise ValueError("--alphas must contain finite non-negative values.")
    if any(not np.isfinite(value) or value <= 0.0 for value in huber_alphas):
        raise ValueError("--huber_alphas must contain finite positive values.")
    if any(not np.isfinite(value) or value <= 0.0 for value in huber_epsilons):
        raise ValueError("--huber_epsilons must contain finite positive values.")
    if int(args.cv_folds) < 2:
        raise ValueError("--cv_folds must be at least two.")

    predicted = evaluation.copy()
    model_info: dict[str, Any] = {}
    best_alpha, cv_rows = select_alpha_by_group_cv(
        calibration_train, features, alphas, int(args.cv_folds)
    )
    ridge = fit_ridge(calibration_train, features, best_alpha)
    predicted["pred_device_D"] = ridge.predict(predicted)
    model_info["D"] = {
        "description": (
            "Patient-balanced window-level ridge refit after removing all held-out-device "
            "patients from calibration training; no device/source indicators."
        ),
        "features": features,
        "device_indicator_features_used": False,
        "model": _jsonify_model(ridge),
        "cv": cv_rows,
    }

    best_alpha, best_epsilon, cv_rows = select_patient_huber_by_group_cv(
        calibration_train,
        features,
        huber_alphas,
        huber_epsilons,
        int(args.cv_folds),
    )
    huber = fit_patient_huber(
        calibration_train, features, best_alpha, best_epsilon
    )
    predicted["pred_device_E"] = huber.predict(predicted)
    model_info["E"] = {
        "description": (
            "Patient-median Huber refit after removing all held-out-device patients "
            "from calibration training; no device/source indicators."
        ),
        "features": features,
        "device_indicator_features_used": False,
        "model": _jsonify_model(huber),
        "cv": cv_rows,
    }
    _require_finite_columns(
        predicted,
        ["pred_device_D", "pred_device_E"],
        context="Completed device-held-out D/E predictions",
    )
    return predicted, model_info


def _window_only_agreement_bootstrap(
    groups: list[Any],
    *,
    args: argparse.Namespace,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary, replicates = bootstrap_agreement(
        groups,
        n_resamples=int(args.n_resamples),
        seed=int(seed),
        ci=float(args.ci),
        mape=True,
        percentage_error=True,
    )
    summary = summary.loc[summary["estimand_level"].eq("window")].copy()
    if len(summary) != 1:
        raise RuntimeError("Device agreement must produce exactly one window estimand row.")
    if not replicates.empty:
        replicates = replicates.loc[
            replicates["estimand_level"].eq("window")
        ].copy()
        expected = int(summary.iloc[0]["n_resamples"])
        if len(replicates) != expected:
            raise RuntimeError(
                "Device agreement window bootstrap replicate count mismatch: "
                f"expected={expected}, observed={len(replicates)}."
            )
    return summary.reset_index(drop=True), replicates.reset_index(drop=True)


def run_co_device_delay(args: argparse.Namespace) -> None:
    """Run the prespecified forward-delay device validation protocol."""

    _validate_bootstrap_protocol(args)
    if str(args.stage) != "all":
        raise ValueError("CO device-delay mode currently requires --stage all.")

    root = args.out_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "matched": root / "device_delay_matched_predictions.csv",
        "matches": root / "device_delay_matches.csv",
        "summary": root / "device_delay_bootstrap_summary.csv",
        "replicates": root / "device_delay_bootstrap_replicates.csv",
        "manifest": root / "device_delay_manifest.json",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"CO device-delay outputs already exist: {existing}")

    models = _device_csv_tokens(args.delay_models, name="--delay_models")
    if tuple(models) != DEVICE_HOLDOUT_MODELS:
        raise ValueError(
            "The paper device protocol requires --delay_models D,E in that order."
        )
    device_specs = _device_delay_specs(args.device_delays)
    combined_holdout_devices = _device_csv_tokens(
        args.combined_holdout_devices, name="--combined_holdout_devices"
    )
    configured_devices = {token.casefold(): token for token, _ in device_specs}
    unknown_holdout = sorted(
        token
        for token in combined_holdout_devices
        if token.casefold() not in configured_devices
    )
    if unknown_holdout:
        raise ValueError(
            "--combined_holdout_devices contains devices absent from --device_delays: "
            f"{unknown_holdout}."
        )
    combined_holdout_keys = {
        token.casefold() for token in combined_holdout_devices
    }
    frames_by_split, split_paths, main_calibrator_artifact_id = (
        _load_calibrated_device_frames(args)
    )

    matched_frames: list[pd.DataFrame] = []
    match_frames: list[pd.DataFrame] = []
    summary_frames: list[pd.DataFrame] = []
    replicate_frames: list[pd.DataFrame] = []
    cohort_counts: dict[str, dict[str, dict[str, int]]] = {}
    analysis_info: dict[str, Any] = {}
    prediction_columns = {
        model: f"pred_device_{model}" for model in DEVICE_HOLDOUT_MODELS
    }

    for device_index, (device_token, delay_sec) in enumerate(device_specs):
        selected_by_split = {
            split: frame.loc[
                _device_mask(frame[str(args.device_column)], device_token)
            ].copy()
            for split, frame in frames_by_split.items()
        }
        cohort_counts[device_token] = {
            split: {
                "n_windows": int(len(selected)),
                "n_patients": int(selected["subject_id"].nunique()),
                "n_records": int(selected["record_id"].nunique()),
            }
            for split, selected in selected_by_split.items()
        }
        if not any(not selected.empty for selected in selected_by_split.values()):
            raise ValueError(f"No eligible rows match configured device {device_token!r}.")

        device_analysis_info: dict[str, Any] = {
            "counts_by_source_split": cohort_counts[device_token]
        }
        if device_token.casefold() in combined_holdout_keys:
            combined = pd.concat(selected_by_split.values(), ignore_index=True)
            heldout_subjects = set(combined["subject_id"].astype(str))
            training_subjects = set(
                frames_by_split["training"]["subject_id"].astype(str)
            )
            removed_training_subjects = sorted(
                heldout_subjects.intersection(training_subjects)
            )
            remove_mask = frames_by_split["training"]["subject_id"].astype(str).isin(
                heldout_subjects
            )
            calibration_train = frames_by_split["training"].loc[~remove_mask].copy()
            if set(calibration_train["subject_id"].astype(str)).intersection(
                heldout_subjects
            ):
                raise RuntimeError(
                    f"Held-out {device_token} patients leaked into calibration training."
                )
            predicted, model_info = _fit_device_holdout_models(
                calibration_train, combined, args
            )
            predicted["device_calibration_protocol"] = "device_patient_holdout_refit"
            analysis_cohorts = [
                (
                    "combined_device_cohort",
                    predicted,
                    "device_patient_holdout_refit",
                )
            ]
            device_analysis_info.update(
                {
                    "cohort_rule": (
                        "combine all matching train/validation/test device windows into one "
                        "device cohort before evaluation"
                    ),
                    "n_combined_windows": int(len(combined)),
                    "n_combined_patients": int(len(heldout_subjects)),
                    "combined_patient_ids": sorted(heldout_subjects),
                    "training_holdout_rule": (
                        "remove every training row belonging to any patient in the combined "
                        "device cohort"
                    ),
                    "n_removed_training_patients": int(len(removed_training_subjects)),
                    "removed_training_patient_ids": removed_training_subjects,
                    "n_calibration_training_windows": int(len(calibration_train)),
                    "n_calibration_training_patients": int(
                        calibration_train["subject_id"].nunique()
                    ),
                    "device_indicator_features_used": False,
                    "models": model_info,
                }
            )
        else:
            analysis_cohorts = []
            for split, selected in selected_by_split.items():
                if selected.empty:
                    continue
                selected = selected.copy()
                for model in DEVICE_HOLDOUT_MODELS:
                    selected[f"pred_device_{model}"] = selected[f"pred_model_{model}"]
                selected["device_calibration_protocol"] = "main_abcde_calibrator"
                analysis_cohorts.append(
                    (split, selected, "main_abcde_calibrator")
                )
            device_analysis_info.update(
                {
                    "cohort_rule": "evaluate each source split separately",
                    "main_calibrator_artifact_id": main_calibrator_artifact_id,
                    "holdout_refit": False,
                }
            )
        analysis_info[device_token] = device_analysis_info

        for cohort_index, (
            analysis_cohort,
            selected,
            calibration_protocol,
        ) in enumerate(analysis_cohorts):
            matched, matches = _oracle_delay_matches(
                selected,
                delay_sec=delay_sec,
                time_column="start",
                device_name=device_token,
                prediction_columns=prediction_columns,
            )
            for output in (matched, matches):
                output["device"] = device_token
                output["delay_sec"] = float(delay_sec)
                output["analysis_cohort"] = analysis_cohort
                output["device_calibration_protocol"] = calibration_protocol
            matched_frames.append(matched)
            match_frames.append(matches)

            modes = {
                "contemporaneous": {
                    model: CO_REF_COL for model in DEVICE_HOLDOUT_MODELS
                },
                f"oracle_min_abs_error_forward_{delay_sec:g}s": {
                    model: f"oracle_ref_{model}" for model in DEVICE_HOLDOUT_MODELS
                },
            }
            bootstrap_seed = int(args.seed) + 100 * device_index + cohort_index
            source_splits = "|".join(
                sorted(selected["source_split"].astype(str).unique().tolist())
            )
            for evaluation_mode, reference_columns in modes.items():
                for model in DEVICE_HOLDOUT_MODELS:
                    groups = patient_pair_groups(
                        matched,
                        subject_col="subject_id",
                        prediction_col=prediction_columns[model],
                        reference_col=reference_columns[model],
                        source=(
                            f"CO Model {model}, device={device_token}, "
                            f"cohort={analysis_cohort}, mode={evaluation_mode}"
                        ),
                        require_positive_reference=True,
                    )
                    summary, replicates = _window_only_agreement_bootstrap(
                        groups, args=args, seed=bootstrap_seed
                    )
                    for output in (summary, replicates):
                        output.insert(0, "device", device_token)
                        output.insert(1, "delay_sec", float(delay_sec))
                        output.insert(2, "analysis_cohort", analysis_cohort)
                        output.insert(3, "source_splits", source_splits)
                        output.insert(
                            4, "device_calibration_protocol", calibration_protocol
                        )
                        output.insert(5, "evaluation_mode", evaluation_mode)
                        output.insert(6, "model", model)
                    summary_frames.append(summary)
                    if not replicates.empty:
                        replicate_frames.append(replicates)

    if not matched_frames:
        raise ValueError("No eligible rows matched any requested device token.")
    matched_table = pd.concat(matched_frames, ignore_index=True)
    match_table = pd.concat(match_frames, ignore_index=True)
    summary_table = pd.concat(summary_frames, ignore_index=True)
    if set(summary_table["estimand_level"].astype(str)) != {"window"}:
        raise RuntimeError("Device summary contains a non-window estimand.")
    replicate_table = (
        pd.concat(replicate_frames, ignore_index=True)
        if replicate_frames
        else pd.DataFrame(
            columns=[
                "device",
                "delay_sec",
                "analysis_cohort",
                "source_splits",
                "device_calibration_protocol",
                "evaluation_mode",
                "model",
                "replicate",
                "estimand_level",
            ]
        )
    )
    if not replicate_table.empty and set(
        replicate_table["estimand_level"].astype(str)
    ) != {"window"}:
        raise RuntimeError("Device bootstrap replicates contain a non-window estimand.")
    _write_new_csv(matched_table, paths["matched"])
    _write_new_csv(match_table, paths["matches"])
    _write_new_csv(summary_table, paths["summary"])
    _write_new_csv(replicate_table, paths["replicates"])

    manifest = {
        "protocol": "device-specific CO validation with forward-delay oracle sensitivity",
        "inputs": {
            split: {"path": str(path), "sha256": _sha256_file(path)}
            for split, path in split_paths.items()
        },
        "main_calibrator_artifact_id": main_calibrator_artifact_id,
        "models": list(DEVICE_HOLDOUT_MODELS),
        "devices": [
            {"token": token, "delay_sec": delay} for token, delay in device_specs
        ],
        "combined_holdout_devices": combined_holdout_devices,
        "splitwise_main_calibrator_devices": [
            token
            for token, _ in device_specs
            if token.casefold() not in combined_holdout_keys
        ],
        "cohorts": cohort_counts,
        "analyses": analysis_info,
        "matching": {
            "scope": "same patient and record",
            "lag_definition_sec": "device_reference_time - HIPNO_prediction_time",
            "eligible_lag": "0 <= lag <= configured device delay",
            "selection": (
                "minimum absolute CO error separately for each model, then minimum "
                "non-negative lag, then earliest time/order"
            ),
            "interpretation": (
                "optimistic oracle sensitivity because observed CO participates in matching"
            ),
        },
        "bootstrap": {
            "method": "nonparametric patient-cluster bootstrap",
            "n_resamples": int(args.n_resamples),
            "ci": f"{float(args.ci):g}% percentile interval",
            "seed": int(args.seed),
            "draw_rule": "draw N patient IDs with replacement from N eligible patients",
            "duplication_rule": (
                "a patient drawn k times contributes all eligible windows k times"
            ),
            "estimand": "metrics over all duplicated windows",
            "patient_aggregation_before_metrics": False,
        },
        "outputs": {
            name: str(path) for name, path in paths.items() if name != "manifest"
        },
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {paths['manifest']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("calibration", "device-delay"),
        default="calibration",
    )
    parser.add_argument("--train_csv", default="")
    parser.add_argument("--validation_csv", default="")
    parser.add_argument("--test_csv", default="")
    parser.add_argument("--ehr_csv", default="")
    parser.add_argument("--calibrated_train_csv", default="")
    parser.add_argument("--calibrated_validation_csv", default="")
    parser.add_argument("--calibrated_test_csv", default="")
    parser.add_argument(
        "--device_delays",
        default="CardioQ/CO=1,EV1000/CO=20,Vigilance/CO=420",
    )
    parser.add_argument("--delay_models", default="D,E")
    parser.add_argument(
        "--combined_holdout_devices",
        default="CardioQ/CO,Vigilance/CO",
        help=(
            "Devices evaluated as one combined train/validation/test cohort after "
            "device-patient-held-out D/E refitting. Other configured devices use the "
            "main D/E calibrator and remain split-specific."
        ),
    )
    parser.add_argument("--device_map_csv", default="")
    parser.add_argument("--device_column", default="co_label_source")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--reuse_calibration", action="store_true")
    parser.add_argument("--alphas", default="0,0.001,0.01,0.1,1,10,100")
    parser.add_argument("--huber_alphas", default="0.001,0.01,0.1,1,10,100")
    parser.add_argument("--huber_epsilons", default="1.35,1.5,2.0")
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--min_train_rows", type=int, default=50)
    parser.add_argument("--min_eval_rows", type=int, default=20)
    parser.add_argument("--min_co_l_min", type=float, default=1.0)
    parser.add_argument("--max_co_l_min", type=float, default=15.0)
    parser.add_argument("--co_subgroup_edges", default="4,8")
    parser.add_argument("--trend_exclusion_l_min", type=float, default=0.5)
    add_stage_argument(parser)
    add_bootstrap_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "calibration":
        required = {
            "--train_csv": args.train_csv,
            "--validation_csv": args.validation_csv,
            "--test_csv": args.test_csv,
            "--ehr_csv": args.ehr_csv,
        }
        missing = [name for name, value in required.items() if not str(value).strip()]
        if missing:
            raise ValueError(f"Calibration mode requires: {missing}")
        run_co_calibration(args)
        return

    required = {
        "--calibrated_train_csv": args.calibrated_train_csv,
        "--calibrated_validation_csv": args.calibrated_validation_csv,
        "--calibrated_test_csv": args.calibrated_test_csv,
    }
    missing = [name for name, value in required.items() if not str(value).strip()]
    if missing:
        raise ValueError(f"Device-delay mode requires: {missing}")
    run_co_device_delay(args)


if __name__ == "__main__":
    main()
