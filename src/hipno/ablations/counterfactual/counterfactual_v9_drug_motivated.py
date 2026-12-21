#!/usr/bin/env python3
"""Run the fixed 13-scenario paper protocol with a strict v9A tau checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from hipno.models import training_v9_core as v9c
from hipno.models import training_v9_tauA as v9a
from hipno.calibration.paper_co_calibration import (
    calibrated_prediction_payload_sha256 as _calibrated_prediction_payload_sha256,
    CO_CALIBRATION_PROTOCOL_ID,
    CROSS_SPLIT_LINEAGE_COLUMNS as CO_CROSS_SPLIT_LINEAGE_COLUMNS,
    DEVICE_AWARE_MODELS as CO_DEVICE_AWARE_MODELS,
    EXPECTED_SOURCE_SPLIT as CO_EXPECTED_SOURCE_SPLIT,
    MODEL_DESCRIPTIONS as CO_MODEL_DESCRIPTIONS,
    MODEL_FEATURES as CO_MODEL_FEATURES,
    MODEL_ORDER as CO_MODEL_ORDER,
    MATCHED_HR_METHOD_ID as CO_MATCHED_HR_METHOD_ID,
    PATIENT_HUBER_MODELS as CO_PATIENT_HUBER_MODELS,
    SHARED_COHORT_FEATURES as CO_SHARED_COHORT_FEATURES,
)
from hipno.counterfactual.counterfactual_v9_protocol import (
    EXPECTED_DIRECTION_COLUMNS,
    PAPER_CO_PRED_COLUMN,
    PAPER_SCENARIO_COUNT,
    PAPER_SPLIT,
    PROTOCOL_ID,
    paper_scenarios as _paper_scenarios,
)
from hipno.data.dataset_vitaldb4 import MaterializedVitalDBWaveformDataset
from hipno.evaluation.v9a_inference import (
    TAU_CHECKPOINT_ARCHITECTURE as _TAU_CHECKPOINT_ARCHITECTURE,
    TAU_CHECKPOINT_VARIANT as _TAU_CHECKPOINT_VARIANT,
    as_list as _as_list,
    load_checkpoint_state as _load_checkpoint_state,
    nibp_valid_mask as _nibp_valid_mask,
    resolve_device as _resolve_device,
    select_batch_rows as _select_batch_rows,
    sha256_file as _sha256_file,
    validate_v9a_checkpoint as _validate_v9a_checkpoint,
)


KEY_COLUMNS = ("subject_id", "record_id", "clean_window_order")
PRIMARY_DELTA_COLUMNS = EXPECTED_DIRECTION_COLUMNS

BASELINE_IQR_PAIRS = {
    "dMAP_physics_mmHg": "MAP_physics_mmHg_base",
    "dDBP_physics_mmHg": "DBP_physics_mmHg_base",
    "dPP_physics_mmHg": "PP_physics_mmHg_base",
    "dCO_cal_L_min": "CO_cal_L_min_base",
    "dlog_tau": "log_tau_base",
    "dPv_mmHg": "Pv_mmHg_base",
}

_CO_CALIBRATOR_IDENTITY_FIELDS = frozenset(
    {
        "co_calibration_protocol_id",
        "model_order",
        "model_features",
        "device_aware_models",
        "patient_huber_models",
        "device_encoding",
        "shared_cohort",
        "matched_hr_audit",
        "fit_configuration",
        "prediction_lineage",
        "input_sha256",
        "prediction_payload_sha256",
        "model_info",
    }
)
_CO_MATCHED_HR_AUDIT_FIELDS = frozenset(
    {
        "hr_method_id",
        "n_windows",
        "raw_hr_mean_bpm",
        "raw_hr_median_bpm",
        "matched_hr_mean_bpm",
        "matched_hr_median_bpm",
        "raw_to_matched_hr_median_ratio",
        "matched_peak_fraction_median",
        "ecg_abp_lag_mean_sec",
        "ecg_abp_lag_cv_median",
    }
)
_CO_FIT_CONFIGURATION_FIELDS = frozenset(
    {
        "ridge_alphas",
        "huber_alphas",
        "huber_epsilons",
        "cv_folds",
        "min_train_rows",
        "min_eval_rows",
        "min_co_l_min",
        "max_co_l_min",
        "co_subgroup_edges_l_min",
        "device_column",
    }
)
_CO_PREDICTION_LINEAGE_FIELDS = frozenset(
    {
        *CO_CROSS_SPLIT_LINEAGE_COLUMNS,
        "checkpoint_by_calibration_split",
        "meta_csv_by_calibration_split",
        "source_split_by_calibration_split",
    }
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run the fixed 13-scenario paper protocol with a training_v9_tauA "
            "checkpoint on identifiable tau, compliance-normalized flow drive U, "
            "and Pv axes. Physical CO uses paper calibrator Model D."
        )
    )
    p.add_argument("--ckpt", required=True)
    p.add_argument("--meta_csv", required=True)
    p.add_argument("--calibrated_co_csv", required=True)
    p.add_argument("--co_calibration_summary_json", required=True)
    p.add_argument("--state", choices=["ema", "model"], default="ema")
    p.add_argument("--out_dir", default="counterfactual_v9_drug_motivated")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    p.add_argument(
        "--dt_units",
        choices=["seconds", "hz"],
        default="seconds",
        help="Units represented by batch['dt'].",
    )
    p.add_argument("--grid_points", type=int, default=250)
    p.add_argument("--chunk_duration", type=float, default=10.0)
    p.add_argument("--nx", type=int, default=16)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--latent_dim", type=int, default=64)
    p.add_argument("--encoder_temporal_stride", type=int, default=1)
    p.add_argument("--amp", type=int, choices=[0, 1], default=1)
    p.add_argument("--arrow_use_threads", type=int, choices=[0, 1], default=0)
    p.add_argument("--make_plots", type=int, choices=[0, 1], default=1)
    p.add_argument("--dpi", type=int, default=180)
    p.add_argument("--progress_every", type=int, default=10)
    return p.parse_args()


def _semantic_int(value: Any, name: str) -> int:
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        value = value.strip()
    out = pd.to_numeric(pd.Series([value]), errors="raise").iloc[0]
    numeric = float(out)
    if not np.isfinite(numeric):
        raise ValueError(f"{name} is not finite: {value!r}")
    if not numeric.is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(numeric)


def _key_tuple(subject_id: Any, record_id: Any, clean_window_order: Any) -> tuple[int, str, int]:
    record = str(record_id).strip()
    if not record or record.lower() in {"nan", "none", "null"}:
        raise ValueError(f"record_id must be a non-empty identifier, got {record_id!r}")
    return (
        _semantic_int(subject_id, "subject_id"),
        record,
        _semantic_int(clean_window_order, "clean_window_order"),
    )


def _normalize_key_columns(df: pd.DataFrame, source: str) -> pd.DataFrame:
    missing = [c for c in KEY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing key columns: {missing}")
    out = df.copy()
    out["subject_id"] = pd.to_numeric(out["subject_id"], errors="raise").astype("Int64")
    out["record_id"] = out["record_id"].astype(str).str.strip()
    out["clean_window_order"] = pd.to_numeric(out["clean_window_order"], errors="raise").astype("Int64")
    if out.loc[:, list(KEY_COLUMNS)].isna().any(axis=None):
        bad = out[out.loc[:, list(KEY_COLUMNS)].isna().any(axis=1)].head(5)
        raise ValueError(f"{source} contains non-finite join keys; examples:\n{bad.loc[:, list(KEY_COLUMNS)]}")
    invalid_record = out["record_id"].eq("") | out["record_id"].str.lower().isin({"nan", "none", "null"})
    if bool(invalid_record.any()):
        bad = out.loc[invalid_record, list(KEY_COLUMNS)].head(5)
        raise ValueError(f"{source} contains invalid record_id values; examples:\n{bad}")
    return out


def _require_lineage_value(
    frame: pd.DataFrame,
    column: str,
    expected: str,
    *,
    source: Path,
) -> None:
    if column not in frame.columns:
        raise ValueError(f"{source} is missing required lineage column {column!r}.")
    if frame[column].isna().any():
        raise ValueError(f"{source} contains missing values in lineage column {column!r}.")
    raw_values = frame[column].astype(str)
    values = raw_values.str.strip()
    if bool(raw_values.ne(values).any()):
        raise ValueError(
            f"{source} contains values with surrounding whitespace in lineage column {column!r}."
        )
    observed = set(values)
    if len(observed) != 1:
        raise ValueError(
            f"{source} lineage column {column!r} must contain exactly one value; "
            f"observed={sorted(observed)}"
        )
    observed_value = next(iter(observed))
    if observed_value != str(expected):
        raise ValueError(
            f"{source} lineage mismatch for {column!r}: expected {str(expected)!r}, "
            f"observed={observed_value!r}"
        )


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be exactly 64 lowercase hexadecimal characters.")
    return value


def _require_exact_object_fields(value: Any, expected: frozenset[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object.")
    observed = set(value)
    if observed != set(expected):
        raise ValueError(
            f"{name} fields do not match the current co_calibration schema: "
            f"missing={sorted(set(expected) - observed)}, "
            f"unexpected={sorted(observed - set(expected))}."
        )
    return value


def _require_finite_json_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite JSON number, got {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return numeric


def _require_numeric_grid(
    value: Any,
    name: str,
    *,
    strictly_positive: bool,
) -> list[float]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty JSON array.")
    grid = [
        _require_finite_json_number(item, f"{name}[{index}]")
        for index, item in enumerate(value)
    ]
    if len(grid) != len(set(grid)):
        raise ValueError(f"{name} contains duplicate values: {grid!r}.")
    invalid = (
        [item for item in grid if item <= 0.0]
        if strictly_positive
        else [item for item in grid if item < 0.0]
    )
    if invalid:
        qualifier = "positive" if strictly_positive else "non-negative"
        raise ValueError(f"{name} must contain only finite {qualifier} values; invalid={invalid}.")
    return grid


def _require_positive_json_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


def _validate_co_input_sha256_identity(value: Any) -> dict[str, Any]:
    identity = _require_exact_object_fields(
        value,
        frozenset({"window_predictions_by_calibration_split", "ehr_csv", "device_map_csv"}),
        "calibrator_identity.input_sha256",
    )
    split_hashes = _require_exact_object_fields(
        identity["window_predictions_by_calibration_split"],
        frozenset(CO_EXPECTED_SOURCE_SPLIT),
        "calibrator_identity.input_sha256.window_predictions_by_calibration_split",
    )
    for split in CO_EXPECTED_SOURCE_SPLIT:
        _require_sha256(
            split_hashes[split],
            f"calibrator_identity.input_sha256.window_predictions_by_calibration_split[{split!r}]",
        )
    _require_sha256(identity["ehr_csv"], "calibrator_identity.input_sha256.ehr_csv")
    device_map_sha256 = identity["device_map_csv"]
    if device_map_sha256 is not None:
        _require_sha256(
            device_map_sha256,
            "calibrator_identity.input_sha256.device_map_csv",
        )
    return identity


def _require_absolute_artifact(value: Any, name: str) -> dict[str, str]:
    artifact = _require_exact_object_fields(value, frozenset({"path", "sha256"}), name)
    path_value = artifact["path"]
    if not isinstance(path_value, str) or not path_value or path_value != path_value.strip():
        raise ValueError(f"{name}.path must be a non-empty stripped absolute path.")
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{name}.path must be absolute, got {path_value!r}.")
    return {
        "path": str(path),
        "sha256": _require_sha256(artifact["sha256"], f"{name}.sha256"),
    }


def _validate_co_input_artifact_mirrors(
    summary: dict[str, Any],
    input_sha256: dict[str, Any],
) -> None:
    artifacts = _require_exact_object_fields(
        summary.get("input_artifacts"),
        frozenset({"window_predictions_by_calibration_split", "ehr_csv", "device_map_csv"}),
        "CO calibration summary input_artifacts",
    )
    prediction_artifacts = _require_exact_object_fields(
        artifacts["window_predictions_by_calibration_split"],
        frozenset(CO_EXPECTED_SOURCE_SPLIT),
        "CO calibration summary input window predictions",
    )
    for split in CO_EXPECTED_SOURCE_SPLIT:
        artifact = _require_absolute_artifact(
            prediction_artifacts[split],
            f"CO calibration input artifact {split}",
        )
        expected = input_sha256["window_predictions_by_calibration_split"][split]
        if artifact["sha256"] != expected:
            raise ValueError(f"CO calibration input hash mirror mismatch for split={split!r}.")

    ehr_artifact = _require_absolute_artifact(artifacts["ehr_csv"], "CO calibration EHR artifact")
    if ehr_artifact["sha256"] != input_sha256["ehr_csv"]:
        raise ValueError("CO calibration EHR hash does not match calibrator_identity.input_sha256.")

    device_artifact = artifacts["device_map_csv"]
    expected_device_sha256 = input_sha256["device_map_csv"]
    if device_artifact is None:
        if expected_device_sha256 is not None:
            raise ValueError("CO calibration device-map artifact/hash mirror is inconsistent.")
    else:
        validated_device = _require_absolute_artifact(
            device_artifact,
            "CO calibration device-map artifact",
        )
        if validated_device["sha256"] != expected_device_sha256:
            raise ValueError("CO calibration device-map hash does not match its identity.")


def _validate_co_fit_configuration(summary: dict[str, Any], value: Any) -> dict[str, Any]:
    configuration = _require_exact_object_fields(
        value,
        _CO_FIT_CONFIGURATION_FIELDS,
        "calibrator_identity.fit_configuration",
    )
    ridge_alphas = _require_numeric_grid(
        configuration["ridge_alphas"],
        "calibrator_identity.fit_configuration.ridge_alphas",
        strictly_positive=False,
    )
    huber_alphas = _require_numeric_grid(
        configuration["huber_alphas"],
        "calibrator_identity.fit_configuration.huber_alphas",
        strictly_positive=True,
    )
    huber_epsilons = _require_numeric_grid(
        configuration["huber_epsilons"],
        "calibrator_identity.fit_configuration.huber_epsilons",
        strictly_positive=True,
    )
    cv_folds = _require_positive_json_int(
        configuration["cv_folds"],
        "calibrator_identity.fit_configuration.cv_folds",
        minimum=2,
    )
    min_train_rows = _require_positive_json_int(
        configuration["min_train_rows"],
        "calibrator_identity.fit_configuration.min_train_rows",
    )
    min_eval_rows = _require_positive_json_int(
        configuration["min_eval_rows"],
        "calibrator_identity.fit_configuration.min_eval_rows",
    )
    min_co = _require_finite_json_number(
        configuration["min_co_l_min"],
        "calibrator_identity.fit_configuration.min_co_l_min",
    )
    max_co = _require_finite_json_number(
        configuration["max_co_l_min"],
        "calibrator_identity.fit_configuration.max_co_l_min",
    )
    if not min_co < max_co:
        raise ValueError("CO calibration min_co_l_min must be smaller than max_co_l_min.")
    subgroup_edges = configuration["co_subgroup_edges_l_min"]
    if not isinstance(subgroup_edges, list) or len(subgroup_edges) != 2:
        raise ValueError("CO calibration co_subgroup_edges_l_min must contain exactly two values.")
    subgroup_edges_numeric = [
        _require_finite_json_number(item, f"co_subgroup_edges_l_min[{index}]")
        for index, item in enumerate(subgroup_edges)
    ]
    if not subgroup_edges_numeric[0] < subgroup_edges_numeric[1]:
        raise ValueError("CO calibration subgroup edges must be strictly increasing.")
    device_column = configuration["device_column"]
    if (
        not isinstance(device_column, str)
        or not device_column
        or device_column != device_column.strip()
    ):
        raise ValueError("CO calibration device_column must be a non-empty stripped string.")

    summary_mirrors = {
        "ridge_alphas": configuration["ridge_alphas"],
        "huber_alphas": configuration["huber_alphas"],
        "huber_epsilons": configuration["huber_epsilons"],
        "cv_folds": cv_folds,
        "device_column": device_column,
    }
    for field, expected in summary_mirrors.items():
        if summary.get(field) != expected:
            raise ValueError(
                f"CO calibration summary {field!r} does not match "
                "calibrator_identity.fit_configuration."
            )
    return {
        "ridge_alphas": ridge_alphas,
        "huber_alphas": huber_alphas,
        "huber_epsilons": huber_epsilons,
        "cv_folds": cv_folds,
        "min_train_rows": min_train_rows,
        "min_eval_rows": min_eval_rows,
        "device_column": device_column,
    }


def _require_feature_list(value: Any, name: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
        or len(value) != len(set(value))
    ):
        raise ValueError(f"{name} must be a non-empty list of unique feature names.")
    return list(value)


def _validate_co_shared_cohort(
    summary: dict[str, Any],
    value: Any,
    fit_configuration: dict[str, Any],
) -> dict[str, dict[str, int]]:
    shared = _require_exact_object_fields(
        value,
        frozenset({"required_numeric_features", "device_column", "split_counts"}),
        "calibrator_identity.shared_cohort",
    )
    if summary.get("shared_cohort") != shared:
        raise ValueError("CO calibration summary shared_cohort does not match its identity.")
    if shared["required_numeric_features"] != list(CO_SHARED_COHORT_FEATURES):
        raise ValueError("CO calibration shared cohort features are not canonical.")
    if shared["device_column"] != fit_configuration["device_column"]:
        raise ValueError("CO calibration shared cohort device_column does not match fit configuration.")
    split_counts = _require_exact_object_fields(
        shared["split_counts"],
        frozenset(CO_EXPECTED_SOURCE_SPLIT),
        "calibrator_identity.shared_cohort.split_counts",
    )
    validated: dict[str, dict[str, int]] = {}
    for split in CO_EXPECTED_SOURCE_SPLIT:
        counts = _require_exact_object_fields(
            split_counts[split],
            frozenset({"n_rows", "n_subjects"}),
            f"calibrator_identity.shared_cohort.split_counts[{split!r}]",
        )
        n_rows = _require_positive_json_int(counts["n_rows"], f"{split} shared cohort n_rows")
        n_subjects = _require_positive_json_int(
            counts["n_subjects"],
            f"{split} shared cohort n_subjects",
            minimum=2 if split == "train" else 1,
        )
        if n_subjects > n_rows:
            raise ValueError(f"CO calibration {split} shared cohort has more subjects than rows.")
        minimum = (
            fit_configuration["min_train_rows"]
            if split == "train"
            else fit_configuration["min_eval_rows"]
        )
        if n_rows < minimum:
            raise ValueError(
                f"CO calibration {split} shared cohort is smaller than its configured minimum."
            )
        validated[split] = {"n_rows": n_rows, "n_subjects": n_subjects}
    return validated


def _validate_co_matched_hr_audit(
    summary: dict[str, Any],
    value: Any,
    shared_cohort_counts: dict[str, dict[str, int]],
) -> None:
    audit = _require_exact_object_fields(
        value,
        frozenset(CO_EXPECTED_SOURCE_SPLIT),
        "calibrator_identity.matched_hr_audit",
    )
    if summary.get("matched_hr_audit") != audit:
        raise ValueError("CO calibration summary matched_hr_audit does not match its identity.")

    positive_fields = (
        "raw_hr_mean_bpm",
        "raw_hr_median_bpm",
        "matched_hr_mean_bpm",
        "matched_hr_median_bpm",
        "raw_to_matched_hr_median_ratio",
    )
    for split in CO_EXPECTED_SOURCE_SPLIT:
        split_audit = _require_exact_object_fields(
            audit[split],
            _CO_MATCHED_HR_AUDIT_FIELDS,
            f"calibrator_identity.matched_hr_audit[{split!r}]",
        )
        if split_audit["hr_method_id"] != CO_MATCHED_HR_METHOD_ID:
            raise ValueError(
                f"CO calibration split={split!r} does not use the canonical matched-HR method."
            )
        n_windows = _require_positive_json_int(
            split_audit["n_windows"],
            f"calibrator_identity.matched_hr_audit[{split!r}].n_windows",
        )
        if n_windows != shared_cohort_counts[split]["n_rows"]:
            raise ValueError(
                f"CO calibration split={split!r} matched-HR window count does not match "
                "the shared calibration cohort."
            )
        numbers = {
            field: _require_finite_json_number(
                split_audit[field],
                f"calibrator_identity.matched_hr_audit[{split!r}].{field}",
            )
            for field in _CO_MATCHED_HR_AUDIT_FIELDS
            if field not in {"hr_method_id", "n_windows"}
        }
        if any(numbers[field] <= 0.0 for field in positive_fields):
            raise ValueError(f"CO calibration split={split!r} has non-positive HR audit values.")
        for field in ("matched_hr_mean_bpm", "matched_hr_median_bpm"):
            if not 45.0 <= numbers[field] <= 180.0:
                raise ValueError(
                    f"CO calibration split={split!r} {field} is outside [45, 180] bpm."
                )
        if not 0.75 <= numbers["matched_peak_fraction_median"] <= 1.0:
            raise ValueError(
                f"CO calibration split={split!r} matched peak fraction is outside [0.75, 1]."
            )
        if numbers["ecg_abp_lag_cv_median"] < 0.0:
            raise ValueError(f"CO calibration split={split!r} has negative ECG-ABP lag CV.")


def _validate_co_device_encoding(
    summary: dict[str, Any],
    value: Any,
    fit_configuration: dict[str, Any],
) -> dict[str, Any]:
    encoding = _require_exact_object_fields(
        value,
        frozenset({"column", "levels", "reference_level", "dummy_features"}),
        "calibrator_identity.device_encoding",
    )
    if summary.get("device_encoding") != encoding:
        raise ValueError("CO calibration summary device_encoding does not match its identity.")
    column = encoding["column"]
    if column != fit_configuration["device_column"]:
        raise ValueError("CO calibration device encoding column does not match fit configuration.")
    levels = _require_feature_list(encoding["levels"], "CO calibration device levels")
    if len(levels) < 2 or levels != sorted(levels) or any(level != level.strip() for level in levels):
        raise ValueError("CO calibration device levels must be sorted canonical strings with at least two levels.")
    if encoding["reference_level"] != levels[0]:
        raise ValueError("CO calibration reference device must be the first sorted training level.")
    expected_dummies = [f"device__{level}" for level in levels[1:]]
    if encoding["dummy_features"] != expected_dummies:
        raise ValueError("CO calibration device dummy mapping is not canonical.")
    return {
        "column": column,
        "levels": levels,
        "reference_level": levels[0],
        "dummy_features": expected_dummies,
    }


def _validate_prediction_payload_hashes(summary: dict[str, Any], value: Any) -> dict[str, str]:
    hashes = _require_exact_object_fields(
        value,
        frozenset(CO_EXPECTED_SOURCE_SPLIT),
        "calibrator_identity.prediction_payload_sha256",
    )
    validated = {
        split: _require_sha256(
            hashes[split],
            f"calibrator_identity.prediction_payload_sha256[{split!r}]",
        )
        for split in CO_EXPECTED_SOURCE_SPLIT
    }
    if summary.get("prediction_payload_sha256") != validated:
        raise ValueError("CO calibration prediction payload hashes do not match their identity.")
    return validated


def _validate_co_model_info(
    summary: dict[str, Any],
    value: Any,
    fit_grids: dict[str, Any],
    shared_cohort_counts: dict[str, dict[str, int]],
    expected_device_features: list[str],
) -> None:
    model_info = _require_exact_object_fields(
        value,
        frozenset(CO_MODEL_ORDER),
        "calibrator_identity.model_info",
    )
    if summary.get("models") != model_info:
        raise ValueError("CO calibration summary models do not match calibrator_identity.model_info.")

    for model_name in CO_MODEL_ORDER:
        info = _require_exact_object_fields(
            model_info[model_name],
            frozenset({"description", "model", "cv", "n_train_rows", "n_train_subjects"}),
            f"calibrator_identity.model_info[{model_name!r}]",
        )
        if info["description"] != CO_MODEL_DESCRIPTIONS[model_name]:
            raise ValueError(f"CO Model {model_name} description is not canonical.")
        n_train_rows = _require_positive_json_int(
            info["n_train_rows"], f"CO Model {model_name} n_train_rows"
        )
        n_train_subjects = _require_positive_json_int(
            info["n_train_subjects"], f"CO Model {model_name} n_train_subjects", minimum=2
        )
        if {
            "n_rows": n_train_rows,
            "n_subjects": n_train_subjects,
        } != shared_cohort_counts["train"]:
            raise ValueError(
                f"CO Model {model_name} training counts do not match the shared cohort."
            )

        expected_huber = model_name in CO_PATIENT_HUBER_MODELS
        model_fields = {
            "features",
            "alpha",
            "target",
            "intercept",
            "coef",
            "feature_mean",
            "feature_scale",
            "inactive_features",
            "estimator",
        }
        if expected_huber:
            model_fields.update({"epsilon", "residual_scale", "n_fit_subjects", "n_iterations"})
        fitted = _require_exact_object_fields(
            info["model"],
            frozenset(model_fields),
            f"calibrator_identity.model_info[{model_name!r}].model",
        )

        features = _require_feature_list(fitted["features"], f"CO Model {model_name} features")
        static_features = list(CO_MODEL_FEATURES[model_name])
        if features[: len(static_features)] != static_features:
            raise ValueError(
                f"CO Model {model_name} features do not begin with its canonical features."
            )
        device_features = features[len(static_features) :]
        if model_name in CO_DEVICE_AWARE_MODELS:
            if device_features != expected_device_features:
                raise ValueError(
                    f"CO Model {model_name} device features do not match the bound encoding."
                )
        elif device_features:
            raise ValueError(f"CO Model {model_name} must not contain device dummy features.")

        expected_estimator = "patient_level_huber" if expected_huber else "ridge"
        expected_target = "patient_median_log_co_l_min" if expected_huber else "log_co_l_min"
        if fitted["estimator"] != expected_estimator or fitted["target"] != expected_target:
            raise ValueError(f"CO Model {model_name} estimator or target is not canonical.")

        alpha = _require_finite_json_number(fitted["alpha"], f"CO Model {model_name} alpha")
        alpha_grid = fit_grids["huber_alphas" if expected_huber else "ridge_alphas"]
        if alpha not in alpha_grid:
            raise ValueError(f"CO Model {model_name} selected alpha is absent from its fit grid.")
        _require_finite_json_number(fitted["intercept"], f"CO Model {model_name} intercept")
        for field in ("coef", "feature_mean", "feature_scale"):
            mapping = fitted[field]
            if not isinstance(mapping, dict) or set(mapping) != set(features):
                raise ValueError(
                    f"CO Model {model_name} {field} keys must exactly match the fitted features."
                )
            numeric_values = [
                _require_finite_json_number(item, f"CO Model {model_name} {field}[{feature!r}]")
                for feature, item in mapping.items()
            ]
            if field == "feature_scale" and any(item <= 0.0 for item in numeric_values):
                raise ValueError(f"CO Model {model_name} feature scales must be positive.")

        inactive_features = fitted["inactive_features"]
        if (
            not isinstance(inactive_features, list)
            or any(not isinstance(feature, str) or not feature for feature in inactive_features)
            or len(inactive_features) != len(set(inactive_features))
        ):
            raise ValueError(
                f"CO Model {model_name} inactive_features must be a list of unique feature names."
            )
        unknown_inactive = sorted(set(inactive_features) - set(features))
        if unknown_inactive:
            raise ValueError(
                f"CO Model {model_name} inactive_features are absent from its fitted features: "
                f"{unknown_inactive}."
            )
        invalid_inactive_scale = [
            feature
            for feature in inactive_features
            if float(fitted["feature_scale"][feature]) != 1.0
        ]
        if invalid_inactive_scale:
            raise ValueError(
                f"CO Model {model_name} inactive features must use unit scale: "
                f"{invalid_inactive_scale}."
            )

        if expected_huber:
            epsilon = _require_finite_json_number(fitted["epsilon"], "CO Model E epsilon")
            if epsilon not in fit_grids["huber_epsilons"]:
                raise ValueError("CO Model E selected epsilon is absent from its fit grid.")
            residual_scale = _require_finite_json_number(
                fitted["residual_scale"], "CO Model E residual_scale"
            )
            if residual_scale <= 0.0:
                raise ValueError("CO Model E residual_scale must be positive.")
            if _require_positive_json_int(
                fitted["n_fit_subjects"], "CO Model E n_fit_subjects", minimum=2
            ) != n_train_subjects:
                raise ValueError("CO Model E n_fit_subjects must equal n_train_subjects.")
            if (
                isinstance(fitted["n_iterations"], bool)
                or not isinstance(fitted["n_iterations"], int)
                or fitted["n_iterations"] < 0
            ):
                raise ValueError("CO Model E n_iterations must be a non-negative integer.")

        cv_rows = info["cv"]
        if not isinstance(cv_rows, list) or not cv_rows:
            raise ValueError(f"CO Model {model_name} must contain non-empty grouped-CV results.")
        expected_n_folds = min(int(fit_grids["cv_folds"]), n_train_subjects)
        expected_cv_fields = (
            frozenset({"alpha", "epsilon", "cv_patient_mae", "n_folds"})
            if expected_huber
            else frozenset({"alpha", "cv_patient_mae", "n_folds"})
        )
        validated_cv: list[dict[str, float]] = []
        for index, row in enumerate(cv_rows):
            row = _require_exact_object_fields(
                row,
                expected_cv_fields,
                f"CO Model {model_name} cv[{index}]",
            )
            row_alpha = _require_finite_json_number(
                row["alpha"], f"CO Model {model_name} cv[{index}].alpha"
            )
            score = _require_finite_json_number(
                row["cv_patient_mae"], f"CO Model {model_name} cv[{index}].cv_patient_mae"
            )
            if score < 0.0:
                raise ValueError(f"CO Model {model_name} CV MAE must be non-negative.")
            if _require_positive_json_int(
                row["n_folds"], f"CO Model {model_name} cv[{index}].n_folds", minimum=2
            ) != expected_n_folds:
                raise ValueError(f"CO Model {model_name} CV fold count is not canonical.")
            validated_row = {"alpha": row_alpha, "score": score}
            if expected_huber:
                validated_row["epsilon"] = _require_finite_json_number(
                    row["epsilon"], f"CO Model {model_name} cv[{index}].epsilon"
                )
            validated_cv.append(validated_row)

        if expected_huber:
            expected_candidates = [
                (grid_alpha, grid_epsilon)
                for grid_epsilon in fit_grids["huber_epsilons"]
                for grid_alpha in fit_grids["huber_alphas"]
            ]
            observed_candidates = [
                (row["alpha"], row["epsilon"]) for row in validated_cv
            ]
            if observed_candidates != expected_candidates:
                raise ValueError("CO Model E CV rows do not exactly cover its ordered alpha/epsilon grid.")
            best = min(
                validated_cv,
                key=lambda row: (row["score"], row["alpha"], row["epsilon"]),
            )
            if fitted["alpha"] != best["alpha"] or fitted["epsilon"] != best["epsilon"]:
                raise ValueError("CO Model E hyperparameters do not match deterministic CV selection.")
        else:
            observed_candidates = [row["alpha"] for row in validated_cv]
            if observed_candidates != fit_grids["ridge_alphas"]:
                raise ValueError(
                    f"CO Model {model_name} CV rows do not exactly cover its ordered alpha grid."
                )
            best = min(validated_cv, key=lambda row: (row["score"], row["alpha"]))
            if fitted["alpha"] != best["alpha"]:
                raise ValueError(
                    f"CO Model {model_name} alpha does not match deterministic CV selection."
                )


def _validate_co_calibrator_identity(
    summary: dict[str, Any],
    calibrator_identity: dict[str, Any],
    protocol_id: str,
) -> tuple[dict[str, dict[str, int]], dict[str, Any], dict[str, str]]:
    _require_exact_object_fields(
        calibrator_identity,
        _CO_CALIBRATOR_IDENTITY_FIELDS,
        "calibrator_identity",
    )
    if calibrator_identity["co_calibration_protocol_id"] != protocol_id:
        raise ValueError(
            "calibrator_identity co_calibration_protocol_id does not match the summary."
        )
    if calibrator_identity["model_order"] != list(CO_MODEL_ORDER):
        raise ValueError(
            f"calibrator_identity model_order must be exactly {list(CO_MODEL_ORDER)!r}."
        )
    expected_features = {
        model_name: list(CO_MODEL_FEATURES[model_name]) for model_name in CO_MODEL_ORDER
    }
    if calibrator_identity["model_features"] != expected_features:
        raise ValueError("CO calibrator model_features do not match the current A--E definitions.")
    if calibrator_identity["device_aware_models"] != sorted(CO_DEVICE_AWARE_MODELS):
        raise ValueError("CO calibrator device_aware_models do not match Models C--E.")
    if calibrator_identity["patient_huber_models"] != sorted(CO_PATIENT_HUBER_MODELS):
        raise ValueError("CO calibrator patient_huber_models must identify exactly Model E.")
    fit_grids = _validate_co_fit_configuration(summary, calibrator_identity["fit_configuration"])
    device_encoding = _validate_co_device_encoding(
        summary,
        calibrator_identity["device_encoding"],
        fit_grids,
    )
    shared_cohort_counts = _validate_co_shared_cohort(
        summary,
        calibrator_identity["shared_cohort"],
        fit_grids,
    )
    _validate_co_matched_hr_audit(
        summary,
        calibrator_identity["matched_hr_audit"],
        shared_cohort_counts,
    )
    input_sha256 = _validate_co_input_sha256_identity(calibrator_identity["input_sha256"])
    _validate_co_input_artifact_mirrors(summary, input_sha256)
    prediction_payload_sha256 = _validate_prediction_payload_hashes(
        summary,
        calibrator_identity["prediction_payload_sha256"],
    )
    _validate_co_model_info(
        summary,
        calibrator_identity["model_info"],
        fit_grids,
        shared_cohort_counts,
        device_encoding["dummy_features"],
    )

    prediction_lineage = _require_exact_object_fields(
        calibrator_identity["prediction_lineage"],
        _CO_PREDICTION_LINEAGE_FIELDS,
        "calibrator_identity.prediction_lineage",
    )
    for field in (
        "checkpoint_by_calibration_split",
        "meta_csv_by_calibration_split",
        "source_split_by_calibration_split",
    ):
        split_values = _require_exact_object_fields(
            prediction_lineage[field],
            frozenset(CO_EXPECTED_SOURCE_SPLIT),
            f"calibrator_identity.prediction_lineage.{field}",
        )
        if field == "source_split_by_calibration_split":
            if split_values != CO_EXPECTED_SOURCE_SPLIT:
                raise ValueError("CO calibration source split mapping is not canonical.")
        elif any(not isinstance(item, str) or not item.strip() for item in split_values.values()):
            raise ValueError(f"CO calibration {field} must contain non-empty paths.")
    return shared_cohort_counts, device_encoding, prediction_payload_sha256


def _load_co_calibration_binding(
    summary_path: Path,
    calibrated_co_csv: Path,
    *,
    checkpoint_sha256: str,
    checkpoint_state: str,
    architecture: str,
) -> dict[str, Any]:
    summary_path = summary_path.expanduser().resolve()
    calibrated_co_csv = calibrated_co_csv.expanduser().resolve()
    if not summary_path.exists():
        raise FileNotFoundError(f"CO calibration summary JSON not found: {summary_path}")
    if not calibrated_co_csv.exists():
        raise FileNotFoundError(f"Calibrated CO CSV not found: {calibrated_co_csv}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid CO calibration summary JSON: {summary_path}") from error
    if not isinstance(summary, dict):
        raise ValueError(f"CO calibration summary must contain a JSON object: {summary_path}")

    protocol_id = summary.get("co_calibration_protocol_id")
    if protocol_id != CO_CALIBRATION_PROTOCOL_ID:
        raise ValueError(
            "CO calibration protocol mismatch: "
            f"expected {CO_CALIBRATION_PROTOCOL_ID!r}, observed={protocol_id!r}."
        )
    if summary.get("model_order") != list(CO_MODEL_ORDER):
        raise ValueError(
            f"CO calibration model_order must be exactly {list(CO_MODEL_ORDER)!r}; "
            f"observed={summary.get('model_order')!r}."
        )
    if summary.get("feature_profile") != "co_abcde":
        raise ValueError("CO calibration feature_profile must be exactly 'co_abcde'.")
    artifact_id = _require_sha256(
        summary.get("co_calibrator_artifact_id"),
        "co_calibrator_artifact_id",
    )
    calibrator_identity = summary.get("calibrator_identity")
    if not isinstance(calibrator_identity, dict):
        raise ValueError("CO calibration summary is missing object-valued calibrator_identity.")
    shared_cohort_counts, device_encoding, prediction_payload_sha256 = _validate_co_calibrator_identity(
        summary,
        calibrator_identity,
        protocol_id,
    )
    try:
        identity_bytes = json.dumps(
            calibrator_identity,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("CO calibrator_identity must be finite canonical JSON.") from error
    computed_artifact_id = hashlib.sha256(identity_bytes).hexdigest()
    if computed_artifact_id != artifact_id:
        raise ValueError(
            "CO calibrator artifact identity mismatch: "
            f"summary={artifact_id}, recomputed={computed_artifact_id}."
        )

    outputs = _require_exact_object_fields(
        summary.get("calibrated_prediction_outputs"),
        frozenset(CO_EXPECTED_SOURCE_SPLIT),
        "CO calibration summary calibrated_prediction_outputs",
    )
    validated_outputs: dict[str, dict[str, Any]] = {}
    for split in CO_EXPECTED_SOURCE_SPLIT:
        output = _require_exact_object_fields(
            outputs[split],
            frozenset({"path", "sha256", "n_rows"}),
            f"calibrated_prediction_outputs[{split!r}]",
        )
        artifact = _require_absolute_artifact(
            {"path": output["path"], "sha256": output["sha256"]},
            f"calibrated_prediction_outputs[{split!r}]",
        )
        n_rows = _require_positive_json_int(
            output["n_rows"],
            f"calibrated_prediction_outputs[{split!r}].n_rows",
        )
        if n_rows != shared_cohort_counts[split]["n_rows"]:
            raise ValueError(
                f"CO calibration output row count for split={split!r} does not match "
                "the shared A--E cohort."
            )
        validated_outputs[split] = {**artifact, "n_rows": n_rows}
    test_output = validated_outputs[PAPER_SPLIT]
    reported_output_path = Path(test_output["path"]).expanduser()
    if reported_output_path.resolve() != calibrated_co_csv:
        raise ValueError(
            "CO calibration test output path does not match --calibrated_co_csv: "
            f"summary={reported_output_path.resolve()}, argument={calibrated_co_csv}."
        )
    expected_csv_sha256 = test_output["sha256"]
    actual_csv_sha256 = _sha256_file(calibrated_co_csv)
    if actual_csv_sha256 != expected_csv_sha256:
        raise ValueError(
            "Calibrated CO CSV SHA256 mismatch: "
            f"summary={expected_csv_sha256}, actual={actual_csv_sha256}."
        )

    prediction_lineage = summary.get("prediction_lineage")
    if not isinstance(prediction_lineage, dict):
        raise ValueError("CO calibration summary is missing object-valued prediction_lineage.")
    if calibrator_identity.get("prediction_lineage") != prediction_lineage:
        raise ValueError(
            "calibrator_identity prediction_lineage does not match the summary prediction_lineage."
        )
    expected_lineage = {
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_state": checkpoint_state,
        "architecture": architecture,
    }
    for key, expected in expected_lineage.items():
        observed = prediction_lineage.get(key)
        if observed != expected:
            raise ValueError(
                f"CO calibration summary prediction_lineage mismatch for {key!r}: "
                f"expected {expected!r}, observed={observed!r}."
            )
    meta_by_split = prediction_lineage.get("meta_csv_by_calibration_split")
    if not isinstance(meta_by_split, dict) or PAPER_SPLIT not in meta_by_split:
        raise ValueError(
            "CO calibration prediction_lineage must contain "
            "meta_csv_by_calibration_split['test']."
        )
    test_meta_value = meta_by_split[PAPER_SPLIT]
    if not isinstance(test_meta_value, str) or not test_meta_value.strip():
        raise ValueError("CO calibration test meta_csv lineage must be a non-empty path.")

    return {
        "co_calibration_protocol_id": protocol_id,
        "co_calibrator_artifact_id": artifact_id,
        "co_calibration_summary_json": str(summary_path),
        "co_calibration_summary_sha256": _sha256_file(summary_path),
        "calibrated_co_csv_sha256": actual_csv_sha256,
        "calibrated_co_expected_rows": test_output["n_rows"],
        "co_calibration_meta_csv_lineage": test_meta_value,
        "_co_model_info": calibrator_identity["model_info"],
        "_co_device_encoding": device_encoding,
        "_co_prediction_payload_sha256": prediction_payload_sha256[PAPER_SPLIT],
    }


def _validate_saved_abcde_predictions(
    df: pd.DataFrame,
    *,
    model_info: dict[str, Any],
    device_column: str,
    allowed_device_levels: list[str],
    source: Path,
) -> None:
    if device_column not in df.columns:
        raise ValueError(f"{source} is missing the bound device column {device_column!r}.")
    raw_device = df[device_column].astype("string")
    device = raw_device.str.strip()
    if bool((device.isna() | device.eq("") | raw_device.ne(device).fillna(False)).any()):
        raise ValueError(f"{source} contains missing or noncanonical device values.")
    unknown_device = sorted(set(device.tolist()) - set(allowed_device_levels))
    if unknown_device:
        raise ValueError(
            f"{source} contains device levels absent from the bound training encoding: "
            f"{unknown_device}."
        )

    for model_name in CO_MODEL_ORDER:
        fitted = model_info[model_name]["model"]
        features = list(fitted["features"])
        feature_arrays: list[np.ndarray] = []
        for feature in features:
            if feature.startswith("device__"):
                level = feature.removeprefix("device__")
                feature_arrays.append(device.eq(level).to_numpy(dtype=float))
            else:
                if feature not in df.columns:
                    raise ValueError(
                        f"{source} is missing Model {model_name} feature column {feature!r}."
                    )
                values = pd.to_numeric(df[feature], errors="raise").to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"{source} contains non-finite Model {model_name} feature {feature!r}."
                    )
                feature_arrays.append(values)
        design = np.column_stack(feature_arrays)
        mean = np.asarray([fitted["feature_mean"][feature] for feature in features], dtype=float)
        scale = np.asarray([fitted["feature_scale"][feature] for feature in features], dtype=float)
        coefficients = np.asarray([fitted["coef"][feature] for feature in features], dtype=float)
        intercept = float(fitted["intercept"])
        recomputed = np.exp(intercept + ((design - mean) / scale) @ coefficients)
        observed_column = f"pred_model_{model_name}"
        observed = pd.to_numeric(df[observed_column], errors="raise").to_numpy(dtype=float)
        if not np.allclose(recomputed, observed, rtol=1e-12, atol=1e-12):
            difference = np.abs(recomputed - observed)
            bad = np.flatnonzero(
                difference > (1e-12 + 1e-12 * np.abs(recomputed))
            )[:8].tolist()
            raise ValueError(
                f"{source} {observed_column} does not equal the prediction recomputed from "
                f"the bound Model {model_name}; bad rows={bad}, "
                f"max_abs_error={float(difference.max())}."
            )


def _load_calibrated_co(
    path: str,
    pred_col: str,
    *,
    co_calibration_summary_json: Path,
    checkpoint_sha256: str,
    checkpoint_state: str,
    architecture: str,
    meta_csv: Path,
) -> tuple[dict[tuple[int, str, int], dict[str, Any]], dict[str, Any]]:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Calibrated CO CSV not found: {p}")
    try:
        current_meta_csv = meta_csv.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Evaluation metadata CSV must exist: {exc}") from exc
    if not current_meta_csv.is_file():
        raise ValueError(f"Evaluation metadata CSV is not a regular file: {current_meta_csv}")
    binding = _load_co_calibration_binding(
        co_calibration_summary_json,
        p,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_state=checkpoint_state,
        architecture=architecture,
    )
    model_info = binding.pop("_co_model_info")
    device_encoding = binding.pop("_co_device_encoding")
    expected_payload_sha256 = str(binding.pop("_co_prediction_payload_sha256"))
    device_column = str(device_encoding["column"])
    df = pd.read_csv(p, float_precision="round_trip")
    expected_rows = int(binding["calibrated_co_expected_rows"])
    if len(df) != expected_rows:
        raise ValueError(
            f"{p} has {len(df)} rows, but the bound shared A--E test cohort has "
            f"{expected_rows} rows."
        )
    all_prediction_columns = [f"pred_model_{model_name}" for model_name in CO_MODEL_ORDER]
    missing_prediction_columns = [
        column for column in all_prediction_columns if column not in df.columns
    ]
    if missing_prediction_columns:
        raise ValueError(
            f"{p} is not a complete A--E calibration artifact; missing "
            f"{missing_prediction_columns}."
        )
    for column in all_prediction_columns:
        values = pd.to_numeric(df[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or bool((values <= 0.0).any()):
            raise ValueError(
                f"{p} contains non-finite or non-positive values in required {column!r}."
            )
    observed_payload_sha256 = _calibrated_prediction_payload_sha256(
        df,
        device_column=device_column,
    )
    if observed_payload_sha256 != expected_payload_sha256:
        raise ValueError(
            f"{p} canonical A--E prediction payload SHA256 does not match the bound identity: "
            f"expected={expected_payload_sha256}, observed={observed_payload_sha256}."
        )
    _validate_saved_abcde_predictions(
        df,
        model_info=model_info,
        device_column=device_column,
        allowed_device_levels=device_encoding["levels"],
        source=p,
    )
    if pred_col not in df.columns:
        raise ValueError(f"{p} is missing requested calibrated CO column {pred_col!r}.")
    lineage = {
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_state": checkpoint_state,
        "architecture": architecture,
        "split": PAPER_SPLIT,
    }
    for column, expected in lineage.items():
        _require_lineage_value(df, column, expected, source=p)
    _require_lineage_value(
        df,
        "meta_csv",
        binding["co_calibration_meta_csv_lineage"],
        source=p,
    )
    _require_lineage_value(
        df,
        "co_calibration_protocol_id",
        binding["co_calibration_protocol_id"],
        source=p,
    )
    _require_lineage_value(
        df,
        "co_calibrator_artifact_id",
        binding["co_calibrator_artifact_id"],
        source=p,
    )
    if "checkpoint" not in df.columns or df["checkpoint"].isna().any():
        raise ValueError(f"{p} must contain a complete checkpoint lineage column.")
    checkpoint_values = set(df["checkpoint"].astype(str).str.strip())
    if len(checkpoint_values) != 1 or "" in checkpoint_values:
        raise ValueError(f"{p} must reference exactly one non-empty source checkpoint.")
    df = _normalize_key_columns(df, str(p))
    df[pred_col] = pd.to_numeric(df[pred_col], errors="raise").astype(float)
    if not np.isfinite(df[pred_col].to_numpy(float)).all():
        raise ValueError(f"{pred_col} contains non-finite values in {p}.")
    if not bool((df[pred_col] > 0.0).all()):
        bad = df.loc[df[pred_col] <= 0.0, list(KEY_COLUMNS) + [pred_col]].head(5)
        raise ValueError(f"{pred_col} must be positive to define C_cal; examples:\n{bad}")
    if df.duplicated(list(KEY_COLUMNS)).any():
        dup = df.loc[df.duplicated(list(KEY_COLUMNS), keep=False), list(KEY_COLUMNS)].head(10)
        raise ValueError(f"Calibrated CO CSV contains duplicate keys; examples:\n{dup}")

    include_cols = list(KEY_COLUMNS) + [pred_col]
    out: dict[tuple[int, str, int], dict[str, Any]] = {}
    for row in df.loc[:, include_cols].itertuples(index=False):
        data = row._asdict()
        key = _key_tuple(data["subject_id"], data["record_id"], data["clean_window_order"])
        out[key] = data
    return out, binding


def _clone_wk(wk: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in wk.items()}


def _apply_scenario(
    wk_base: dict[str, torch.Tensor],
    U_base: torch.Tensor,
    scenario: pd.Series,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    wk = _clone_wk(wk_base)
    required_wk = ("R1", "rho1", "R2", "tau", "Pv", "C", "C_gauge", "R_total")
    missing = [key for key in required_wk if key not in wk]
    if missing:
        raise KeyError(f"v9A Windkessel state is missing required counterfactual keys: {missing}")
    tau_scale = math.exp(float(scenario["delta_log_tau"]))
    U_scale = math.exp(float(scenario["delta_log_U"]))
    tau = wk["tau"] * tau_scale
    wk["tau"] = tau
    wk["R2"] = tau
    wk["C"] = torch.ones_like(tau)
    wk["C_gauge"] = wk["C"]
    wk["R_total"] = wk["R1"] + wk["R2"]
    wk["rho1"] = wk["R1"]
    wk["Pv"] = wk["Pv"] + wk["Pv"].new_tensor(float(scenario["delta_Pv_mmHg"]))
    return wk, U_base * U_scale


def _pressure_stats(abp_bt: torch.Tensor, mask_bool: torch.Tensor) -> dict[str, torch.Tensor]:
    if abp_bt.shape != mask_bool.shape:
        raise RuntimeError(
            f"Pressure and mask shapes differ: {tuple(abp_bt.shape)} versus {tuple(mask_bool.shape)}."
        )
    if not bool(torch.isfinite(abp_bt[mask_bool]).all().item()):
        bad = torch.nonzero(mask_bool & ~torch.isfinite(abp_bt), as_tuple=False)[:8].detach().cpu().tolist()
        raise RuntimeError(f"Pressure contains non-finite values at valid samples; examples={bad}")
    w = mask_bool.float()
    denom = w.sum(dim=1)
    if bool((denom < 6.0).any().item()):
        bad = torch.nonzero(denom < 6.0, as_tuple=False).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"At least 6 valid pressure samples are required per row; bad rows={bad}")
    sbp = abp_bt.masked_fill(~mask_bool, float("-inf")).max(dim=1).values
    dbp = abp_bt.masked_fill(~mask_bool, float("inf")).min(dim=1).values
    masked_abp = torch.where(mask_bool, abp_bt, torch.zeros_like(abp_bt))
    map_p = (masked_abp * w).sum(dim=1) / denom
    return {
        "SBP_mmHg": sbp.float(),
        "DBP_mmHg": dbp.float(),
        "MAP_mmHg": map_p.float(),
        "PP_mmHg": (sbp - dbp).float(),
    }


def _mean_flow_strict(
    U_bt: torch.Tensor,
    dt_bt: torch.Tensor,
    mask_bool: torch.Tensor,
) -> torch.Tensor:
    if U_bt.shape != dt_bt.shape or U_bt.shape != mask_bool.shape:
        raise RuntimeError(
            "Flow, sample-interval, and mask shapes must match; "
            f"got U={tuple(U_bt.shape)}, dt={tuple(dt_bt.shape)}, mask={tuple(mask_bool.shape)}."
        )
    invalid_flow = mask_bool & ~torch.isfinite(U_bt)
    invalid_dt = mask_bool & (~torch.isfinite(dt_bt) | (dt_bt <= 0.0))
    if bool(invalid_flow.any().item()):
        bad = torch.nonzero(invalid_flow, as_tuple=False)[:8].detach().cpu().tolist()
        raise RuntimeError(f"Flow contains non-finite values at valid samples; examples={bad}")
    if bool(invalid_dt.any().item()):
        bad = torch.nonzero(invalid_dt, as_tuple=False)[:8].detach().cpu().tolist()
        raise RuntimeError(f"Sample intervals must be positive and finite; examples={bad}")
    weights = torch.where(mask_bool, dt_bt, torch.zeros_like(dt_bt))
    denominator = weights.sum(dim=1)
    if bool((~torch.isfinite(denominator) | (denominator <= 0.0)).any().item()):
        bad = torch.nonzero(
            ~torch.isfinite(denominator) | (denominator <= 0.0),
            as_tuple=False,
        ).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"Integrated valid duration must be positive and finite; bad rows={bad}")
    masked_flow = torch.where(mask_bool, U_bt, torch.zeros_like(U_bt))
    mean = (masked_flow * weights).sum(dim=1) / denominator
    if bool((~torch.isfinite(mean)).any().item()):
        bad = torch.nonzero(~torch.isfinite(mean), as_tuple=False).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"Mean flow must be finite; bad rows={bad}")
    return mean


def _state_stats(
    U_bt: torch.Tensor,
    wk: dict[str, torch.Tensor],
    dt_bt: torch.Tensor,
    mask_bool: torch.Tensor,
    C_cal_ml_per_mmHg: torch.Tensor,
) -> dict[str, torch.Tensor]:
    tau = wk["tau"].view(-1).float()
    Pv = wk["Pv"].view(-1).float()
    if bool((~torch.isfinite(tau) | (tau <= 0.0)).any().item()):
        bad = torch.nonzero(~torch.isfinite(tau) | (tau <= 0.0), as_tuple=False).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"Counterfactual tau must be positive and finite; bad rows={bad}")
    if bool((~torch.isfinite(Pv)).any().item()):
        bad = torch.nonzero(~torch.isfinite(Pv), as_tuple=False).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"Counterfactual Pv must be finite; bad rows={bad}")
    if bool((~torch.isfinite(C_cal_ml_per_mmHg) | (C_cal_ml_per_mmHg <= 0.0)).any().item()):
        bad = torch.nonzero(
            ~torch.isfinite(C_cal_ml_per_mmHg) | (C_cal_ml_per_mmHg <= 0.0),
            as_tuple=False,
        ).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"C_cal must be positive and finite; bad rows={bad}")
    U_mean = _mean_flow_strict(U_bt.float(), dt_bt.float(), mask_bool)
    if bool((~torch.isfinite(U_mean) | (U_mean <= 0.0)).any().item()):
        bad = torch.nonzero(~torch.isfinite(U_mean) | (U_mean <= 0.0), as_tuple=False).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"Mean flow must be positive and finite; bad rows={bad}")
    CO = C_cal_ml_per_mmHg * U_mean * 60.0 / 1000.0
    if bool((~torch.isfinite(CO)).any().item()):
        bad = torch.nonzero(~torch.isfinite(CO), as_tuple=False).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"Counterfactual calibrated CO is non-finite; bad rows={bad}")
    return {
        "log_tau": torch.log(tau),
        "Pv_mmHg": Pv,
        "CO_cal_L_min": CO.float(),
    }


def _bt_like(x: torch.Tensor, y_bt: torch.Tensor, mask_bt: torch.Tensor) -> torch.Tensor:
    x_bt = v9c._to_bt2d(x).float()
    x_bt, _, _ = v9c._align_bt(x_bt, y_bt, mask_bt)
    return x_bt


def _scalar(x: torch.Tensor, idx: int) -> float:
    return float(x[idx].detach().cpu())


def _finite_iqr(values: pd.Series, name: str) -> float:
    x = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(x).all():
        bad = np.flatnonzero(~np.isfinite(x))[:8].tolist()
        raise RuntimeError(f"Cannot compute baseline IQR for {name}: non-finite rows={bad}.")
    if x.size < 2:
        raise RuntimeError(f"Cannot compute baseline IQR for {name}: fewer than two values.")
    q75, q25 = np.percentile(x, [75.0, 25.0])
    iqr = float(q75 - q25)
    if not np.isfinite(iqr) or iqr <= 0.0:
        raise RuntimeError(f"Cannot compute standardized response for {name}: baseline IQR is {iqr}.")
    return iqr


def _summarize_rows(window_df: pd.DataFrame, scenarios: pd.DataFrame) -> pd.DataFrame:
    if window_df.empty:
        raise ValueError("Cannot summarize an empty counterfactual response table.")
    window_id_cols = ["subject_id", "record_id", "clean_window_order"]
    scenario_names = scenarios["scenario"].astype(str).tolist()
    if len(scenario_names) != PAPER_SCENARIO_COUNT or len(set(scenario_names)) != PAPER_SCENARIO_COUNT:
        raise RuntimeError(
            f"The paper protocol must contain exactly {PAPER_SCENARIO_COUNT} unique scenarios, "
            f"got {scenario_names}."
        )
    required_columns = [
        *window_id_cols,
        "scenario",
        *PRIMARY_DELTA_COLUMNS,
        *BASELINE_IQR_PAIRS.values(),
    ]
    missing = [column for column in required_columns if column not in window_df.columns]
    if missing:
        raise ValueError(f"Counterfactual response table is missing required columns: {missing}")
    duplicated = window_df.duplicated([*window_id_cols, "scenario"], keep=False)
    if bool(duplicated.any()):
        examples = window_df.loc[duplicated, [*window_id_cols, "scenario"]].head(8)
        raise RuntimeError(f"Counterfactual response keys are duplicated; examples:\n{examples}")
    observed_scenarios = set(window_df["scenario"].astype(str))
    if observed_scenarios != set(scenario_names):
        raise RuntimeError(
            "Counterfactual response scenarios differ from the fixed protocol; "
            f"missing={sorted(set(scenario_names) - observed_scenarios)}, "
            f"unexpected={sorted(observed_scenarios - set(scenario_names))}."
        )
    rows_per_window = window_df.groupby(window_id_cols, sort=False, dropna=False).size()
    if not bool((rows_per_window == len(scenario_names)).all()):
        bad = rows_per_window[rows_per_window != len(scenario_names)].head(8).to_dict()
        raise RuntimeError(
            f"Every evaluated window must have all {PAPER_SCENARIO_COUNT} scenarios exactly once; "
            f"examples={bad}"
        )
    for column in [*PRIMARY_DELTA_COLUMNS, *BASELINE_IQR_PAIRS.values()]:
        values = pd.to_numeric(window_df[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            bad = np.flatnonzero(~np.isfinite(values))[:8].tolist()
            raise RuntimeError(f"Counterfactual column {column!r} contains non-finite rows={bad}.")
    baseline_consistency = window_df.groupby(window_id_cols, sort=False, dropna=False)[
        list(BASELINE_IQR_PAIRS.values())
    ].nunique(dropna=False)
    inconsistent = baseline_consistency.ne(1).any(axis=1)
    if bool(inconsistent.any()):
        examples = baseline_consistency.loc[inconsistent].head(8)
        raise RuntimeError(f"Baseline values changed across scenarios; examples:\n{examples}")
    baseline_df = window_df.drop_duplicates(window_id_cols)
    baseline_iqr = {
        delta_col: _finite_iqr(baseline_df[base_col], base_col)
        for delta_col, base_col in BASELINE_IQR_PAIRS.items()
    }

    scenario_columns = [
        "scenario",
        "drug_motivation",
        "axis_class",
        "dose",
        "delta_log_tau",
        "delta_log_U",
        "delta_Pv_mmHg",
    ]
    scenario_expect = scenarios.set_index("scenario")[[f"expect_{c}" for c in EXPECTED_DIRECTION_COLUMNS]]
    rows: list[dict[str, Any]] = []
    for scenario_name, group in window_df.groupby("scenario", sort=False):
        row: dict[str, Any] = {"scenario": str(scenario_name)}
        row["n_windows"] = int(len(group))
        for col in PRIMARY_DELTA_COLUMNS:
            values = pd.to_numeric(group[col], errors="raise")
            row[f"{col}_median"] = float(values.median())
            row[f"{col}_p25"] = float(values.quantile(0.25))
            row[f"{col}_p75"] = float(values.quantile(0.75))
            if col in baseline_iqr:
                row[f"{col}_baseline_iqr"] = baseline_iqr[col]
                row[f"{col}_per_iqr_median"] = row[f"{col}_median"] / baseline_iqr[col]

        expected_signs = scenario_expect.loc[str(scenario_name)]
        pass_masks = []
        for col in EXPECTED_DIRECTION_COLUMNS:
            sign_value = expected_signs[f"expect_{col}"]
            if pd.isna(sign_value):
                continue
            expected = int(sign_value)
            observed = np.sign(pd.to_numeric(group[col], errors="raise").to_numpy(dtype=float))
            passed = observed == expected
            row[f"{col}_expected_direction"] = expected
            row[f"{col}_direction_pass_rate"] = float(np.mean(passed))
            pass_masks.append(passed)
        if pass_masks:
            all_pass = np.logical_and.reduce(pass_masks)
            row["all_expected_direction_pass_rate"] = float(np.mean(all_pass))
            row["n_expected_direction_outcomes"] = int(len(pass_masks))
        else:
            raise RuntimeError(f"Scenario {scenario_name!r} has no prespecified expected directions.")
        rows.append(row)
    summary = pd.DataFrame(rows)
    return scenarios.loc[:, scenario_columns].merge(summary, on="scenario", how="left", validate="one_to_one")


def _plot_heatmap(summary_df: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    if summary_df.empty:
        raise ValueError("Cannot plot an empty counterfactual summary table.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [
        ("dMAP_physics_mmHg_per_iqr_median", "MAP"),
        ("dDBP_physics_mmHg_per_iqr_median", "DBP"),
        ("dPP_physics_mmHg_per_iqr_median", "PP"),
        ("dCO_cal_L_min_per_iqr_median", "CO"),
        ("dlog_tau_per_iqr_median", "log tau"),
        ("dPv_mmHg_per_iqr_median", "Pv"),
    ]
    missing = [column for column, _ in cols if column not in summary_df.columns]
    if missing:
        raise ValueError(f"Counterfactual summary is missing heatmap response columns: {missing}")
    mat = summary_df[[column for column, _ in cols]].to_numpy(dtype=float)
    if not np.isfinite(mat).all():
        raise RuntimeError("Counterfactual heatmap responses must all be finite.")
    vmax = float(np.max(np.abs(mat)))
    if vmax <= 0.0:
        raise RuntimeError("Counterfactual heatmap has only zero-valued responses.")
    labels = summary_df["scenario"].astype(str).tolist()
    fig_h = max(5.0, 0.36 * len(labels) + 1.5)
    fig, ax = plt.subplots(figsize=(8.0, fig_h))
    im = ax.imshow(mat, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_xticks(np.arange(len(cols)), labels=[label for _, label in cols], rotation=30, ha="right")
    ax.set_title("v9_A_tau drug-motivated counterfactual response")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("median change / baseline IQR")
    fig.tight_layout()
    out = out_dir / "drug_motivated_response_heatmap.png"
    fig.savefig(out, dpi=int(dpi))
    plt.close(fig)
    return out


def run(args: argparse.Namespace) -> None:
    positive_args = {
        "batch_size": args.batch_size,
        "grid_points": args.grid_points,
        "chunk_duration": args.chunk_duration,
        "nx": args.nx,
        "hidden_dim": args.hidden_dim,
        "latent_dim": args.latent_dim,
        "encoder_temporal_stride": args.encoder_temporal_stride,
        "dpi": args.dpi,
    }
    invalid_positive = {name: value for name, value in positive_args.items() if float(value) <= 0.0}
    if invalid_positive:
        raise ValueError(f"These arguments must be positive: {invalid_positive}")
    if int(args.grid_points) < 6:
        raise ValueError("grid_points must be at least 6 for pressure statistics.")
    if int(args.num_workers) < 0 or int(args.max_steps) < 0 or int(args.progress_every) < 0:
        raise ValueError("num_workers, max_steps, and progress_every must be non-negative.")
    ckpt_path = Path(args.ckpt).expanduser().resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    source_meta_csv = Path(args.meta_csv).expanduser().resolve()
    if not source_meta_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {source_meta_csv}")
    source_meta_csv_sha256 = _sha256_file(source_meta_csv)
    dt_units = str(args.dt_units)
    os.environ["PINN_DT_UNITS"] = dt_units

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    window_csv = out_dir / "counterfactual_window_responses.csv"
    summary_csv = out_dir / "counterfactual_summary.csv"
    scenario_csv = out_dir / "counterfactual_scenarios.csv"
    summary_json = out_dir / "counterfactual_summary.json"
    output_paths = [window_csv, summary_csv, scenario_csv, summary_json]
    if bool(args.make_plots):
        output_paths.append(out_dir / "drug_motivated_response_heatmap.png")
    existing_outputs = [str(path) for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(f"Counterfactual outputs already exist: {existing_outputs}")
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".matplotlib_cache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(out_dir / ".cache"))

    calibrated_co_csv = Path(args.calibrated_co_csv).expanduser().resolve()
    co_calibration_summary_json = Path(args.co_calibration_summary_json).expanduser().resolve()
    scenarios = _paper_scenarios()
    device = _resolve_device(args.device)
    if bool(args.amp) and device.type != "cuda":
        raise ValueError("--amp=1 is supported only with --device=cuda; set --amp=0 for CPU or MPS.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(ckpt)!r}")
    model = v9a.DirectWaveformDeepONet1DFlowPINN(
        hidden_dim=int(args.hidden_dim),
        latent_dim=int(args.latent_dim),
        nx=int(args.nx),
        encoder_temporal_stride=int(args.encoder_temporal_stride),
    )
    state = _load_checkpoint_state(
        ckpt,
        args.state,
        parameter_names=dict(model.named_parameters()),
    )
    _validate_v9a_checkpoint(ckpt, state)
    model.load_state_dict(state, strict=True)
    checkpoint_sha256 = _sha256_file(ckpt_path)
    co_by_key, co_calibration_binding = _load_calibrated_co(
        str(calibrated_co_csv),
        PAPER_CO_PRED_COLUMN,
        co_calibration_summary_json=co_calibration_summary_json,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_state=args.state,
        architecture=_TAU_CHECKPOINT_ARCHITECTURE,
        meta_csv=source_meta_csv,
    )
    print(
        "[cohort] "
        f"calibrated_co_windows={len(co_by_key)} "
        "filter=complete_calibrated_co_test_cohort_with_valid_nibp"
    )
    model.to(device)
    model.eval()

    ds = MaterializedVitalDBWaveformDataset(
        metadata_csv=str(source_meta_csv),
        input_signals=["II", "PLETH"],
        output_signals=["ABP"],
        meta_fields=("subject_id", "record_id", "hadm_id"),
        chunk_duration=float(args.chunk_duration),
        forecast_duration=0.0,
        M=int(args.grid_points),
        normalize_t=True,
        shuffle=False,
        buffer_size=1,
        emit_t=False,
        emit_x_locs=False,
        emit_coords=False,
        emit_phase_targets=False,
        emit_beat_bounds=False,
        emit_tau_targets=False,
        arrow_use_threads=bool(args.arrow_use_threads),
    )
    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        collate_fn=ds.collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    use_amp = bool(args.amp) and device.type == "cuda"
    amp_dtype = v9c.resolve_amp_dtype(device) if use_amp else torch.float32
    iterator = islice(dl, int(args.max_steps)) if int(args.max_steps) > 0 else dl

    rows: list[dict[str, Any]] = []
    n_input_windows = 0
    n_excluded_invalid_nibp = 0
    n_excluded_no_calibrated_co = 0
    used_calibrated_co_keys: set[tuple[int, str, int]] = set()

    with torch.no_grad():
        for batch_idx, batch in enumerate(iterator):
            raw_B = int(batch["input"].shape[0])
            n_input_windows += raw_B
            nibp_valid_cpu = _nibp_valid_mask(batch, raw_B)
            n_keep = int(nibp_valid_cpu.sum().item())
            n_excluded_invalid_nibp += raw_B - n_keep
            if n_keep == 0:
                continue
            batch = _select_batch_rows(batch, nibp_valid_cpu, raw_B)

            B_before_co = int(batch["input"].shape[0])
            subject_ids_before_co = _as_list(batch.get("subject_id"), B_before_co, key="subject_id")
            record_ids_before_co = _as_list(batch.get("record_id"), B_before_co, key="record_id")
            clean_orders_before_co = _as_list(
                batch.get("clean_window_order"),
                B_before_co,
                key="clean_window_order",
            )
            co_keep_values: list[bool] = []
            co_rows: list[dict[str, Any]] = []
            for b in range(B_before_co):
                key = _key_tuple(subject_ids_before_co[b], record_ids_before_co[b], clean_orders_before_co[b])
                info = co_by_key.get(key)
                keep = info is not None
                co_keep_values.append(keep)
                if keep:
                    if key in used_calibrated_co_keys:
                        raise RuntimeError(
                            f"The evaluation dataset emitted calibrated CO key {key!r} more than once."
                        )
                    used_calibrated_co_keys.add(key)
                    co_rows.append(info)
            n_co_keep = len(co_rows)
            n_excluded_no_calibrated_co += B_before_co - n_co_keep
            if n_co_keep == 0:
                continue
            if n_co_keep != B_before_co:
                co_keep_cpu = torch.tensor(co_keep_values, dtype=torch.bool)
                batch = _select_batch_rows(batch, co_keep_cpu, B_before_co)

            x = batch["input"].to(device)
            y = batch["output"].to(device)
            mask = batch["output_mask"].to(device)
            B, source_T = x.shape[:2]
            if len(co_rows) != B:
                raise RuntimeError(f"CO row alignment failed: kept_co={len(co_rows)} batch_size={B}")
            raw_dt_b = v9c._broadcast_dt(batch["dt"], B, source_T, x.device, x.dtype)
            raw_dt_b = v9c._calibrate_dt(raw_dt_b)
            x, y, mask, dt_b = v9c._resample_to_operator_grid(x, y, mask, raw_dt_b, int(args.grid_points))

            nibp_features = v9a._nibp_features_from_batch(
                batch,
                device=x.device,
                dtype=x.dtype,
                require_all_valid=True,
            )

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, fields, aux = model(x, dt_seconds=dt_b, nibp_features=nibp_features)
            else:
                _, fields, aux = model(x, dt_seconds=dt_b, nibp_features=nibp_features)

            for key in ("U_L", "wk", "global_latent"):
                if key not in aux:
                    raise KeyError(f"Model aux output is missing required key {key!r}.")
            global_latent = aux["global_latent"].float()
            if not bool(torch.isfinite(global_latent).all().item()):
                raise RuntimeError(f"Batch {batch_idx} produced a non-finite global latent state.")

            y_bt = v9c._to_bt2d(y).float()
            base_physics = v9c._to_bt2d(fields["abp_physics"]).float()
            base_physics, y_bt, mask_bt = v9c._align_bt(base_physics, y_bt, mask)
            mask_bool = mask_bt.bool()
            p_excess = _bt_like(fields["P_excess"], y_bt, mask_bt)
            U_base = _bt_like(aux["U_L"], y_bt, mask_bt)
            dt_bt = v9c._to_bt2d(dt_b).float()
            dt_bt, _, _ = v9c._align_bt(dt_bt, y_bt, mask_bt)

            wk_base = {k: v.view(-1).float() for k, v in aux["wk"].items()}
            physics_base_pressure = _pressure_stats(base_physics, mask_bool)
            U_mean_base = _mean_flow_strict(U_base, dt_bt, mask_bool)

            subject_ids = _as_list(batch.get("subject_id"), B, key="subject_id")
            record_ids = _as_list(batch.get("record_id"), B, key="record_id")
            hadm_ids = _as_list(batch.get("hadm_id"), B, key="hadm_id")
            clean_orders = _as_list(batch.get("clean_window_order"), B, key="clean_window_order")
            start_values = _as_list(batch.get("start"), B, key="start")
            end_values = _as_list(batch.get("end"), B, key="end")

            co_base = torch.tensor(
                [float(row[PAPER_CO_PRED_COLUMN]) for row in co_rows],
                device=device,
                dtype=U_mean_base.dtype,
            )
            if bool((~torch.isfinite(U_mean_base) | (U_mean_base <= 0.0)).any().item()):
                bad = torch.nonzero(~torch.isfinite(U_mean_base) | (U_mean_base <= 0.0), as_tuple=False).view(-1).detach().cpu().tolist()
                raise RuntimeError(f"Baseline U_mean must be positive to define C_cal; bad rows={bad}")
            C_cal = co_base * 1000.0 / (U_mean_base * 60.0)
            if bool((~torch.isfinite(C_cal) | (C_cal <= 0.0)).any().item()):
                bad = torch.nonzero(~torch.isfinite(C_cal) | (C_cal <= 0.0), as_tuple=False).view(-1).detach().cpu().tolist()
                raise RuntimeError(f"C_cal must be positive and finite; bad rows={bad}")

            state_base = _state_stats(U_base, wk_base, dt_bt, mask_bool, C_cal)

            for _, scenario in scenarios.iterrows():
                wk_cf, U_cf = _apply_scenario(wk_base, U_base, scenario)
                pc0_cf = model.predict_Pc0(global_latent, wk=wk_cf).float()
                p_wk_cf, _ = model.windkessel_forward(U_cf.float(), dt_bt.float(), wk=wk_cf, Pc0=pc0_cf)
                physics_cf = (p_wk_cf + model.excess_gain.float() * p_excess).float()
                physics_cf_pressure = _pressure_stats(physics_cf, mask_bool)
                state_cf = _state_stats(U_cf, wk_cf, dt_bt, mask_bool, C_cal)

                for b in range(B):
                    row: dict[str, Any] = {
                        "subject_id": str(subject_ids[b]),
                        "record_id": str(record_ids[b]),
                        "hadm_id": str(hadm_ids[b]),
                        "start": start_values[b],
                        "end": end_values[b],
                        "clean_window_order": clean_orders[b],
                        "scenario": str(scenario["scenario"]),
                        "C_cal_ml_per_mmHg": _scalar(C_cal, b),
                        "tau_s_base": _scalar(wk_base["tau"], b),
                        "tau_s_cf": _scalar(wk_cf["tau"], b),
                    }
                    for metric in ("MAP_mmHg", "DBP_mmHg", "PP_mmHg"):
                        row[f"{metric.replace('_mmHg', '')}_physics_mmHg_base"] = _scalar(physics_base_pressure[metric], b)
                        row[f"{metric.replace('_mmHg', '')}_physics_mmHg_cf"] = _scalar(physics_cf_pressure[metric], b)
                    for metric in ("log_tau", "Pv_mmHg", "CO_cal_L_min"):
                        row[f"{metric}_base"] = _scalar(state_base[metric], b)
                        row[f"{metric}_cf"] = _scalar(state_cf[metric], b)

                    row["dMAP_physics_mmHg"] = row["MAP_physics_mmHg_cf"] - row["MAP_physics_mmHg_base"]
                    row["dDBP_physics_mmHg"] = row["DBP_physics_mmHg_cf"] - row["DBP_physics_mmHg_base"]
                    row["dPP_physics_mmHg"] = row["PP_physics_mmHg_cf"] - row["PP_physics_mmHg_base"]
                    row["dCO_cal_L_min"] = row["CO_cal_L_min_cf"] - row["CO_cal_L_min_base"]
                    row["dlog_tau"] = row["log_tau_cf"] - row["log_tau_base"]
                    row["dPv_mmHg"] = row["Pv_mmHg_cf"] - row["Pv_mmHg_base"]
                    rows.append(row)

            if int(args.progress_every) > 0 and batch_idx % int(args.progress_every) == 0:
                print(f"[counterfactual_v9] batch={batch_idx} rows={len(rows)}")

    unused_calibrated_co_keys = set(co_by_key) - used_calibrated_co_keys
    complete_calibrated_co_cohort = not unused_calibrated_co_keys
    if int(args.max_steps) == 0 and not complete_calibrated_co_cohort:
        examples = sorted(unused_calibrated_co_keys)[:8]
        raise RuntimeError(
            "Full counterfactual evaluation did not consume every calibrated A--E test-cohort "
            f"window; unused={len(unused_calibrated_co_keys)}, examples={examples}."
        )

    window_df = pd.DataFrame(rows)
    if window_df.empty:
        raise RuntimeError("Counterfactual evaluation produced zero rows.")
    summary_df = _summarize_rows(window_df, scenarios)

    immutable_inputs = {
        "checkpoint": (ckpt_path, checkpoint_sha256),
        "metadata CSV": (source_meta_csv, source_meta_csv_sha256),
        "CO calibration summary": (
            co_calibration_summary_json,
            co_calibration_binding["co_calibration_summary_sha256"],
        ),
        "calibrated CO CSV": (
            calibrated_co_csv,
            co_calibration_binding["calibrated_co_csv_sha256"],
        ),
    }
    for input_label, (input_path, expected_digest) in immutable_inputs.items():
        observed_digest = _sha256_file(input_path)
        if observed_digest != expected_digest:
            raise RuntimeError(
                f"{input_label} changed during counterfactual evaluation: "
                f"expected SHA256 {expected_digest}, observed {observed_digest}."
            )

    window_df.to_csv(window_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    scenarios.to_csv(scenario_csv, index=False)
    heatmap_path = _plot_heatmap(summary_df, out_dir, int(args.dpi)) if bool(args.make_plots) else None
    output_sha256 = {
        "window_csv": _sha256_file(window_csv),
        "summary_csv": _sha256_file(summary_csv),
        "scenario_csv": _sha256_file(scenario_csv),
        "heatmap": _sha256_file(heatmap_path) if heatmap_path is not None else None,
    }

    payload = {
        "protocol_id": PROTOCOL_ID,
        "scenario_selection": "fixed_before_evaluation",
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_state": args.state,
        "architecture": _TAU_CHECKPOINT_ARCHITECTURE,
        "training_variant": _TAU_CHECKPOINT_VARIANT,
        "source_meta_csv": str(source_meta_csv),
        "source_meta_csv_sha256": source_meta_csv_sha256,
        "split": PAPER_SPLIT,
        "dt_units": dt_units,
        "calibrated_co_csv": str(calibrated_co_csv),
        **co_calibration_binding,
        "co_pred_column": PAPER_CO_PRED_COLUMN,
        "cohort_filter": "complete_calibrated_co_test_cohort_with_valid_nibp",
        "n_calibrated_co_csv_windows": int(len(co_by_key)),
        "n_calibrated_co_keys_used": int(len(used_calibrated_co_keys)),
        "n_unused_calibrated_co_keys": int(len(unused_calibrated_co_keys)),
        "complete_calibrated_co_cohort": bool(complete_calibrated_co_cohort),
        "max_steps": int(args.max_steps),
        "full_dataset_evaluation": int(args.max_steps) == 0,
        "protocol": (
            "13 fixed drug-motivated parameter-level counterfactuals on identifiable v9 axes "
            "tau, compliance-normalized flow drive U, and Pv; no medication timestamps "
            "or drug-class inference are used"
        ),
        "co_readout": "C_cal is inferred per baseline window from supplied calibrated CO and baseline U_mean; C_cal is held fixed under each counterfactual.",
        "gauge_guardrail": "Internal C is a unit gauge and internal R2 equals tau; neither is interpreted as physical compliance or resistance.",
        "n_input_windows": int(n_input_windows),
        "n_excluded_invalid_nibp": int(n_excluded_invalid_nibp),
        "n_excluded_no_calibrated_co": int(n_excluded_no_calibrated_co),
        "n_scenarios": int(len(scenarios)),
        "n_response_rows": int(len(window_df)),
        "n_summary_rows": int(len(summary_df)),
        "outputs": {
            "window_csv": str(window_csv),
            "summary_csv": str(summary_csv),
            "scenario_csv": str(scenario_csv),
            "heatmap": str(heatmap_path) if heatmap_path is not None else None,
        },
        "output_sha256": output_sha256,
        "claim_guardrail": (
            "Use wording such as 'drug-motivated' or 'drug-like hemodynamic counterfactual'; "
            "do not claim observed medication response or medication-class identification."
        ),
    }
    summary_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[saved] {window_csv}")
    print(f"[saved] {summary_csv}")
    print(f"[saved] {scenario_csv}")
    if heatmap_path is not None:
        print(f"[saved] {heatmap_path}")
    print(f"[saved] {summary_json}")
    print(json.dumps(payload, indent=2, allow_nan=False))


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
