#!/usr/bin/env python3
"""Train and evaluate the manuscript cardiac-output calibrators A--E.

The ordered, pre-specified model family is:

  A: log MAP, log pulse pressure, log heart rate, and log tau
  B: A plus age, sex, and log body-surface area
  C: B plus monitor/device source indicators
  D: C plus the single latent-flow feature log(U_mean)
  E: patient-median Huber regression using the same features as D

Models A--D are patient-balanced window-level log-CO ridge regressions.
Model E is fit to one median row per training subject. Hyperparameters are
selected by deterministic subject-grouped cross-validation on the training
split. The primary target is monitor-derived cardiac output in L/min.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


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

# Retained in calibrated prediction tables for prespecified subgroup analyses.
# These variables are not calibration features unless they also appear above.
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


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train_csv", required=True, help="Training window prediction CSV.")
    p.add_argument(
        "--eval_csv",
        action="append",
        required=True,
        help="Evaluation CSV as NAME=PATH. May be repeated, e.g. validation=... test=...",
    )
    p.add_argument("--ehr_csv", required=True, help="Patient-level EHR covariate CSV keyed by subject_id.")
    p.add_argument(
        "--device_map_csv",
        default="",
        help="Optional device/source table. Must contain the selected device column plus subject_id and/or caseid/record_id.",
    )
    p.add_argument(
        "--device_column",
        default="co_label_source",
        help="Monitor/device source column used by Models C--E.",
    )
    p.add_argument("--out_dir", required=True, help="Output directory.")
    p.add_argument(
        "--reuse_existing",
        action="store_true",
        help=(
            "Verify and reuse a complete calibration artifact already present in out_dir. "
            "Partial, modified, or differently configured artifacts are rejected."
        ),
    )
    p.add_argument("--alphas", default="0,0.001,0.01,0.1,1,10,100", help="Ridge alpha grid.")
    p.add_argument(
        "--huber_alphas",
        default="0.001,0.01,0.1,1,10,100",
        help="Positive penalty grid for Model E's patient-level Huber regression.",
    )
    p.add_argument(
        "--huber_epsilons",
        default="1.35,1.5,2.0",
        help="Huber transition-point grid for Model E.",
    )
    p.add_argument("--cv_folds", type=int, default=5, help="Subject-grouped CV folds for alpha selection.")
    p.add_argument("--min_train_rows", type=int, default=50)
    p.add_argument("--min_eval_rows", type=int, default=20)
    p.add_argument("--min_co_l_min", type=float, default=1.0)
    p.add_argument("--max_co_l_min", type=float, default=15.0)
    p.add_argument(
        "--co_subgroup_edges",
        default="4,8",
        help="CO subgroup edges in L/min. Default produces low <4, normal 4-8, high >=8.",
    )
    return p.parse_args()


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


def run(args: argparse.Namespace) -> None:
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


def main() -> None:
    run(_parse_args())


if __name__ == "__main__":
    main()
