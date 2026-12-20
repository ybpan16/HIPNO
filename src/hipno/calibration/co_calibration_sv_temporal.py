#!/usr/bin/env python3
"""Fit stroke-volume cardiac-output calibration Models F and G.

Model F predicts log stroke volume with patient-balanced ridge regression and
recovers cardiac output through the identity CO = HR * SV. Current heart rate
is excluded from the free regression features, so its log-CO coefficient is
fixed at one.

Model G adds causal changes from the most recent earlier waveform window in
the same patient and record. It is fit with a joint absolute/change ridge
objective. No evaluation labels, patient anchors, or future windows are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from hipno.calibration.co_calibration import (
    CO_REF_COL,
    KEY_COLUMNS,
    MATCHED_HR_METHOD_ID,
    _add_transformed_features,
    _assert_subject_disjoint,
    _co_valid_mask,
    _extract_prediction_lineage,
    _merge_device_map,
    _merge_ehr,
    _one_hot_device,
    _patient_balanced_weights,
    _require_finite_columns,
    _subject_fold,
    _standardize_training_design,
    _validate_cross_split_lineage,
    agreement_metrics,
)


PROTOCOL_ID = "co_sv_temporal_fg_v1"
LOG_SV_COL = "log_sv_ref_ml_per_beat"
G_VALID_COL = "model_g_temporal_valid"

F_BASE_FEATURES = (
    "log_map_pred",
    "log_pp_pred",
    "log_tau_pred",
    "age_years",
    "sex_male",
    "log_bsa_m2",
    "log_U_mean",
)

TEMPORAL_STATE_FEATURES = (
    "log_map_pred",
    "log_pp_pred",
    "log_hr_bpm",
    "log_tau_pred",
    "log_U_mean",
)

HR_AUDIT_COLUMNS = (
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--eval_csv", action="append", required=True)
    parser.add_argument("--ehr_csv", required=True)
    parser.add_argument("--device_map_csv", default="")
    parser.add_argument("--device_column", default="co_label_source")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--alphas", default="0,0.0001,0.001,0.01,0.1,1,10")
    parser.add_argument("--delta_weights", default="0.25,0.5,1,2,4")
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--cv_delta_weight", type=float, default=1.0)
    parser.add_argument("--temporal_max_gap_sec", type=float, default=60.0)
    parser.add_argument("--trend_max_order_gap", type=float, default=1.0)
    parser.add_argument("--min_co_l_min", type=float, default=1.0)
    parser.add_argument("--max_co_l_min", type=float, default=15.0)
    parser.add_argument("--min_train_rows", type=int, default=50)
    parser.add_argument("--min_eval_rows", type=int, default=20)
    return parser.parse_args()


def _csv_floats(text: str) -> list[float]:
    values = [float(value.strip()) for value in str(text).split(",") if value.strip()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"Expected a non-empty unique numeric grid, got {text!r}.")
    if not np.isfinite(values).all():
        raise ValueError(f"Numeric grid contains non-finite values: {text!r}.")
    return values


def _parse_eval_csv(items: list[str]) -> dict[str, str]:
    output: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--eval_csv requires NAME=PATH, got {item!r}.")
        name, path = (part.strip() for part in item.split("=", 1))
        if not name or not path or name in output or name == "train":
            raise ValueError(f"Invalid or duplicate --eval_csv entry: {item!r}.")
        output[name] = path
    if set(output) != {"validation", "test"}:
        raise ValueError("--eval_csv must provide exactly validation and test.")
    return output


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_full_window_csv(
    path: str,
    split: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, str]]:
    frame = pd.read_csv(path)
    lineage = _extract_prediction_lineage(frame, path, split)
    missing = [column for column in KEY_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"{path} is missing key columns: {missing}.")
    frame = frame.copy()
    subject = pd.to_numeric(frame["subject_id"], errors="coerce")
    order = pd.to_numeric(frame["clean_window_order"], errors="coerce")
    record = frame["record_id"].astype("string").str.strip()
    invalid = subject.isna() | order.isna() | record.isna() | record.eq("")
    if bool(invalid.any()):
        raise ValueError(f"{path} contains {int(invalid.sum())} invalid window keys.")
    frame["subject_id"] = subject.astype("Int64")
    frame["clean_window_order"] = order.astype("Int64")
    frame["record_id"] = record.astype(str)
    frame["dataset"] = split
    if bool(frame.duplicated(list(KEY_COLUMNS), keep=False).any()):
        raise ValueError(f"{path} contains duplicate window keys.")
    frame["_co_protocol_valid"] = _co_valid_mask(
        frame,
        min_co=float(args.min_co_l_min),
        max_co=float(args.max_co_l_min),
    )
    return frame.reset_index(drop=True), lineage


def _validate_hr_provenance(frame: pd.DataFrame, split: str) -> dict[str, Any]:
    if "hr_method_id" not in frame.columns:
        raise ValueError(
            f"Split {split!r} lacks hr_method_id. Re-run attach_vitaldb_co_labels.py."
        )
    methods = frame["hr_method_id"].astype("string").str.strip().unique().tolist()
    if methods != [MATCHED_HR_METHOD_ID]:
        raise ValueError(f"Split {split!r} has unsupported HR methods: {methods}.")
    missing = [column for column in HR_AUDIT_COLUMNS if column not in frame]
    if missing:
        raise ValueError(
            f"Split {split!r} lacks matched-HR audit columns {missing}. "
            "Re-run attach_vitaldb_co_labels.py before F/G calibration."
        )
    valid = frame.loc[frame["_co_protocol_valid"].astype(bool)].copy()
    _require_finite_columns(
        valid,
        HR_AUDIT_COLUMNS,
        context=f"Matched ECG-ABP HR audit split={split}",
    )
    raw_count = valid["n_ecg_peaks_raw"].to_numpy(float)
    matched_count = valid["n_ecg_peaks_matched"].to_numpy(float)
    abp_count = valid["n_abp_peaks_for_hr"].to_numpy(float)
    fraction = valid["ecg_abp_hr_match_fraction"].to_numpy(float)
    lag_valid = valid["ecg_abp_lag_valid"].to_numpy(bool)
    if bool((matched_count > raw_count).any()) or bool((matched_count > abp_count).any()):
        raise ValueError(f"Split {split!r} has impossible matched ECG-ABP peak counts.")
    if bool((matched_count < 3).any()) or bool((fraction < 0.75).any()):
        raise ValueError(f"Split {split!r} contains CO-valid windows without qualified matched HR.")
    if not bool(lag_valid.all()):
        raise ValueError(f"Split {split!r} contains invalid ECG-ABP lag sequences.")

    raw_hr = valid["hr_ecg_raw_bpm"].to_numpy(float)
    matched_hr = valid["hr_ecg_bpm"].to_numpy(float)
    ratio = raw_hr / matched_hr

    def quantiles(values: np.ndarray) -> dict[str, float]:
        keys = ("min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max")
        probs = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
        return {
            key: float(value)
            for key, value in zip(keys, np.quantile(values, probs), strict=True)
        }

    return {
        "hr_method_id": MATCHED_HR_METHOD_ID,
        "n_co_valid_windows": int(len(valid)),
        "raw_hr_bpm": quantiles(raw_hr),
        "matched_hr_bpm": quantiles(matched_hr),
        "raw_to_matched_hr_ratio": quantiles(ratio),
        "matched_peak_fraction": quantiles(fraction),
        "ecg_abp_lag_mean_sec": quantiles(valid["ecg_abp_lag_mean_sec"].to_numpy(float)),
        "ecg_abp_lag_cv": quantiles(valid["ecg_abp_lag_cv"].to_numpy(float)),
    }


def _add_sv_target(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    co = pd.to_numeric(output[CO_REF_COL], errors="coerce").to_numpy(float)
    hr = pd.to_numeric(output["hr_ecg_bpm"], errors="coerce").to_numpy(float)
    target = np.full(len(output), np.nan, dtype=float)
    valid = output["_co_protocol_valid"].to_numpy(dtype=bool, copy=True)
    valid = valid & np.isfinite(co) & (co > 0.0) & np.isfinite(hr) & (hr > 0.0)
    target[valid] = np.log(co[valid] * 1000.0 / hr[valid])
    output[LOG_SV_COL] = target
    return output


def _add_temporal_features(frame: pd.DataFrame, max_gap_sec: float) -> pd.DataFrame:
    required = ["subject_id", "record_id", "start", *TEMPORAL_STATE_FEATURES]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Temporal feature construction is missing columns: {missing}.")
    output = frame.copy()
    output["start"] = pd.to_numeric(output["start"], errors="coerce")
    output = output.sort_values(
        ["subject_id", "record_id", "start", "clean_window_order"],
        kind="mergesort",
    ).reset_index(drop=True)
    group = output.groupby(["subject_id", "record_id"], sort=False, dropna=False)
    previous_start = group["start"].shift(1)
    gap = output["start"] - previous_start
    output["temporal_gap_sec"] = gap
    output["log_temporal_gap_sec"] = np.log(gap.where(gap > 0.0))
    temporal_valid = gap.gt(0.0) & gap.le(float(max_gap_sec))
    for feature in TEMPORAL_STATE_FEATURES:
        values = pd.to_numeric(output[feature], errors="coerce")
        previous = group[feature].shift(1)
        delta_column = f"delta_{feature}"
        output[delta_column] = values - pd.to_numeric(previous, errors="coerce")
        temporal_valid &= np.isfinite(values) & np.isfinite(previous)
    temporal_valid &= np.isfinite(output["log_temporal_gap_sec"])
    output[G_VALID_COL] = temporal_valid.astype(bool)
    return output


def _valid_cohort(frame: pd.DataFrame, features: Iterable[str], context: str) -> pd.DataFrame:
    output = frame.loc[frame["_co_protocol_valid"].astype(bool)].copy()
    _require_finite_columns(
        output,
        [*features, LOG_SV_COL, CO_REF_COL, "hr_ecg_bpm"],
        context=context,
    )
    if output.empty:
        raise ValueError(f"{context} is empty.")
    return output.reset_index(drop=True)


@dataclass
class SVRidgeModel:
    features: list[str]
    alpha: float
    mean_: np.ndarray
    scale_: np.ndarray
    coef_: np.ndarray
    intercept_: float
    delta_weight: float = 0.0
    inactive_features: tuple[str, ...] = ()

    def predict_log_sv(self, frame: pd.DataFrame) -> np.ndarray:
        _require_finite_columns(frame, self.features, context="SV model prediction cohort")
        x = frame.loc[:, self.features].to_numpy(float)
        prediction = self.intercept_ + (x - self.mean_) / self.scale_ @ self.coef_
        if not np.isfinite(prediction).all():
            raise RuntimeError("SV model produced non-finite log-SV predictions.")
        return prediction

    def predict_co(self, frame: pd.DataFrame) -> np.ndarray:
        hr = pd.to_numeric(frame["hr_ecg_bpm"], errors="coerce").to_numpy(float)
        if not np.isfinite(hr).all() or bool((hr <= 0.0).any()):
            raise ValueError("CO reconstruction requires finite positive matched ECG HR.")
        prediction = hr * np.exp(self.predict_log_sv(frame)) / 1000.0
        if not np.isfinite(prediction).all():
            raise RuntimeError("SV model produced non-finite CO predictions.")
        return prediction


def _ridge_inputs(frame: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    _require_finite_columns(
        frame,
        [*features, LOG_SV_COL],
        context="SV ridge training cohort",
    )
    x = frame.loc[:, features].to_numpy(float)
    y = frame[LOG_SV_COL].to_numpy(float)
    return x, y


def fit_sv_ridge(frame: pd.DataFrame, features: list[str], alpha: float) -> SVRidgeModel:
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("Ridge alpha must be finite and non-negative.")
    x, y = _ridge_inputs(frame, features)
    mean, scale, z, inactive = _standardize_training_design(
        x,
        features,
        context="SV ridge",
    )
    weights = _patient_balanced_weights(frame["subject_id"])
    weights /= weights.sum()
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    lhs = (design.T * weights) @ design + float(alpha) * penalty
    rhs = (design.T * weights) @ y
    beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return SVRidgeModel(
        features=list(features),
        alpha=float(alpha),
        mean_=mean,
        scale_=scale,
        coef_=beta[1:],
        intercept_=float(beta[0]),
        inactive_features=inactive,
    )


def _build_pairs(
    frame: pd.DataFrame,
    max_time_gap_sec: float,
    max_order_gap: float,
) -> pd.DataFrame:
    required = ["subject_id", "record_id", "start", "clean_window_order", LOG_SV_COL]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Temporal pair construction is missing columns: {missing}.")
    work = frame.copy().reset_index(drop=True)
    work["_model_row"] = np.arange(len(work), dtype=int)
    rows: list[dict[str, Any]] = []
    for (subject, record), patient_record in work.sort_values(
        ["subject_id", "record_id", "start", "clean_window_order"],
        kind="mergesort",
    ).groupby(["subject_id", "record_id"], sort=False, dropna=False):
        patient_record = patient_record.reset_index(drop=True)
        for index in range(1, len(patient_record)):
            previous = patient_record.iloc[index - 1]
            current = patient_record.iloc[index]
            time_gap = float(current["start"] - previous["start"])
            order_gap = float(current["clean_window_order"] - previous["clean_window_order"])
            if not (0.0 < time_gap <= float(max_time_gap_sec)):
                continue
            if not (0.0 < order_gap <= float(max_order_gap)):
                continue
            rows.append(
                {
                    "subject_id": subject,
                    "record_id": record,
                    "previous_row": int(previous["_model_row"]),
                    "current_row": int(current["_model_row"]),
                    "previous_start": float(previous["start"]),
                    "start": float(current["start"]),
                    "time_gap_sec": time_gap,
                    "order_gap": order_gap,
                }
            )
    return pd.DataFrame(rows)


def fit_temporal_sv_ridge(
    frame: pd.DataFrame,
    pairs: pd.DataFrame,
    features: list[str],
    alpha: float,
    delta_weight: float,
) -> SVRidgeModel:
    if not np.isfinite(delta_weight) or delta_weight < 0.0:
        raise ValueError("Delta weight must be finite and non-negative.")
    if pairs.empty:
        raise ValueError("Temporal SV ridge requires at least one qualified change pair.")
    x, y = _ridge_inputs(frame, features)
    mean, scale, z, inactive = _standardize_training_design(
        x,
        features,
        context="Temporal SV ridge",
    )
    design = np.column_stack([np.ones(len(z)), z])
    weights = _patient_balanced_weights(frame["subject_id"])
    weights /= weights.sum()

    previous = pairs["previous_row"].to_numpy(int)
    current = pairs["current_row"].to_numpy(int)
    delta_design = np.column_stack(
        [np.zeros(len(pairs), dtype=float), z[current] - z[previous]]
    )
    delta_target = y[current] - y[previous]
    delta_weights = _patient_balanced_weights(pairs["subject_id"])
    delta_weights /= delta_weights.sum()

    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    lhs = (design.T * weights) @ design
    rhs = (design.T * weights) @ y
    if delta_weight > 0.0:
        lhs += float(delta_weight) * (delta_design.T * delta_weights) @ delta_design
        rhs += float(delta_weight) * (delta_design.T * delta_weights) @ delta_target
    lhs += float(alpha) * penalty
    beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return SVRidgeModel(
        features=list(features),
        alpha=float(alpha),
        mean_=mean,
        scale_=scale,
        coef_=beta[1:],
        intercept_=float(beta[0]),
        delta_weight=float(delta_weight),
        inactive_features=inactive,
    )


def _patient_median_co_mae(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    work = frame.loc[:, ["subject_id", CO_REF_COL]].copy()
    work["prediction"] = prediction
    patient = work.groupby("subject_id", sort=True, as_index=False).median(numeric_only=True)
    return float(np.mean(np.abs(patient["prediction"] - patient[CO_REF_COL])))


def _patient_balanced_log_error(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    error = np.abs(np.log(prediction) - np.log(frame[CO_REF_COL].to_numpy(float)))
    work = pd.DataFrame({"subject_id": frame["subject_id"].to_numpy(), "error": error})
    return float(work.groupby("subject_id", sort=True)["error"].mean().mean())


def _patient_balanced_delta_log_error(
    frame: pd.DataFrame,
    pairs: pd.DataFrame,
    prediction: np.ndarray,
) -> float:
    if pairs.empty:
        return float("nan")
    log_prediction = np.log(prediction)
    log_reference = np.log(frame[CO_REF_COL].to_numpy(float))
    previous = pairs["previous_row"].to_numpy(int)
    current = pairs["current_row"].to_numpy(int)
    error = np.abs(
        (log_prediction[current] - log_prediction[previous])
        - (log_reference[current] - log_reference[previous])
    )
    work = pd.DataFrame({"subject_id": pairs["subject_id"].to_numpy(), "error": error})
    return float(work.groupby("subject_id", sort=True)["error"].mean().mean())


def select_f_alpha(
    frame: pd.DataFrame,
    features: list[str],
    alphas: list[float],
    folds: int,
) -> tuple[float, list[dict[str, Any]]]:
    work = frame.copy()
    work["_fold"] = work["subject_id"].map(lambda value: _subject_fold(value, folds))
    rows: list[dict[str, Any]] = []
    for alpha in alphas:
        scores: list[float] = []
        for fold in range(folds):
            training = work.loc[work["_fold"] != fold]
            validation = work.loc[work["_fold"] == fold]
            model = fit_sv_ridge(training, features, alpha)
            scores.append(_patient_median_co_mae(validation, model.predict_co(validation)))
        rows.append(
            {
                "alpha": float(alpha),
                "cv_patient_median_co_mae_l_min": float(np.mean(scores)),
                "n_folds": int(len(scores)),
            }
        )
    best = min(rows, key=lambda row: (row["cv_patient_median_co_mae_l_min"], row["alpha"]))
    return float(best["alpha"]), rows


def select_g_hyperparameters(
    frame: pd.DataFrame,
    features: list[str],
    alphas: list[float],
    delta_weights: list[float],
    folds: int,
    cv_delta_weight: float,
    max_gap_sec: float,
    max_order_gap: float,
) -> tuple[float, float, list[dict[str, Any]]]:
    work = frame.copy()
    work["_fold"] = work["subject_id"].map(lambda value: _subject_fold(value, folds))
    rows: list[dict[str, Any]] = []
    for delta_weight in delta_weights:
        for alpha in alphas:
            absolute_scores: list[float] = []
            delta_scores: list[float] = []
            patient_mae_scores: list[float] = []
            for fold in range(folds):
                training = work.loc[work["_fold"] != fold].drop(columns="_fold").reset_index(drop=True)
                validation = work.loc[work["_fold"] == fold].drop(columns="_fold").reset_index(drop=True)
                training_pairs = _build_pairs(training, max_gap_sec, max_order_gap)
                validation_pairs = _build_pairs(validation, max_gap_sec, max_order_gap)
                model = fit_temporal_sv_ridge(
                    training,
                    training_pairs,
                    features,
                    alpha,
                    delta_weight,
                )
                prediction = model.predict_co(validation)
                absolute_scores.append(_patient_balanced_log_error(validation, prediction))
                delta_score = _patient_balanced_delta_log_error(
                    validation,
                    validation_pairs,
                    prediction,
                )
                if not np.isfinite(delta_score):
                    raise RuntimeError(f"Validation fold {fold} has no qualified temporal pairs.")
                delta_scores.append(delta_score)
                patient_mae_scores.append(_patient_median_co_mae(validation, prediction))
            absolute_score = float(np.mean(absolute_scores))
            delta_score = float(np.mean(delta_scores))
            rows.append(
                {
                    "alpha": float(alpha),
                    "delta_weight": float(delta_weight),
                    "cv_patient_balanced_abs_log_co_error": absolute_score,
                    "cv_patient_balanced_delta_log_co_error": delta_score,
                    "cv_joint_score": absolute_score + float(cv_delta_weight) * delta_score,
                    "cv_patient_median_co_mae_l_min": float(np.mean(patient_mae_scores)),
                    "n_folds": int(len(absolute_scores)),
                }
            )
    best = min(
        rows,
        key=lambda row: (row["cv_joint_score"], row["alpha"], row["delta_weight"]),
    )
    return float(best["alpha"]), float(best["delta_weight"]), rows


def _model_dict(model: SVRidgeModel) -> dict[str, Any]:
    return {
        "features": list(model.features),
        "target": LOG_SV_COL,
        "co_reconstruction": "hr_ecg_bpm * exp(predicted_log_sv) / 1000",
        "alpha": float(model.alpha),
        "delta_weight": float(model.delta_weight),
        "inactive_features": list(model.inactive_features),
        "intercept": float(model.intercept_),
        "coef_standardized": {
            feature: float(value)
            for feature, value in zip(model.features, model.coef_, strict=True)
        },
        "feature_mean": {
            feature: float(value)
            for feature, value in zip(model.features, model.mean_, strict=True)
        },
        "feature_scale": {
            feature: float(value)
            for feature, value in zip(model.features, model.scale_, strict=True)
        },
    }


def _metric_levels(
    frame: pd.DataFrame,
    prediction_column: str,
    split: str,
    model: str,
    cohort: str,
) -> list[dict[str, Any]]:
    rows = [
        {
            "split": split,
            "model": model,
            "cohort": cohort,
            "level": "window",
            **agreement_metrics(
                frame[prediction_column].to_numpy(float),
                frame[CO_REF_COL].to_numpy(float),
            ),
        }
    ]
    for level, aggregation in (("patient_mean", "mean"), ("patient_median", "median")):
        grouped = frame.groupby("subject_id", sort=True)[[prediction_column, CO_REF_COL]]
        patient = getattr(grouped, aggregation)().reset_index()
        rows.append(
            {
                "split": split,
                "model": model,
                "cohort": cohort,
                "level": level,
                **agreement_metrics(
                    patient[prediction_column].to_numpy(float),
                    patient[CO_REF_COL].to_numpy(float),
                ),
            }
        )
    return rows


def _prediction_trend_pairs(
    frame: pd.DataFrame,
    max_gap_sec: float,
    max_order_gap: float,
) -> pd.DataFrame:
    work = frame.loc[frame[G_VALID_COL].astype(bool)].copy().reset_index(drop=True)
    pairs = _build_pairs(work, max_gap_sec, max_order_gap)
    rows: list[dict[str, Any]] = []
    for pair in pairs.itertuples(index=False):
        previous = work.iloc[int(pair.previous_row)]
        current = work.iloc[int(pair.current_row)]
        delta_reference = float(current[CO_REF_COL] - previous[CO_REF_COL])
        for model in ("F", "G"):
            prediction_column = f"pred_model_{model}"
            rows.append(
                {
                    "split": str(current["dataset"]),
                    "subject_id": current["subject_id"],
                    "record_id": current["record_id"],
                    "previous_start": float(previous["start"]),
                    "start": float(current["start"]),
                    "time_gap_sec": float(pair.time_gap_sec),
                    "order_gap": float(pair.order_gap),
                    "model": model,
                    "delta_ref": delta_reference,
                    "delta_pred": float(current[prediction_column] - previous[prediction_column]),
                }
            )
    return pd.DataFrame(rows)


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


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    output_paths = [
        out_dir / "summary.json",
        out_dir / "metrics_long.csv",
        out_dir / "co_trend_pairs.csv",
        *[
            out_dir / f"{split}_sv_temporal_predictions.csv"
            for split in ("train", "validation", "test")
        ],
    ]
    existing = [str(path) for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(f"F/G calibration outputs already exist: {existing}.")
    out_dir.mkdir(parents=True, exist_ok=True)

    alphas = _csv_floats(args.alphas)
    delta_weights = _csv_floats(args.delta_weights)
    if any(value < 0.0 for value in [*alphas, *delta_weights]):
        raise ValueError("Alpha and delta-weight grids must be non-negative.")
    if args.cv_folds < 2:
        raise ValueError("--cv_folds must be at least two.")
    if not np.isfinite(args.cv_delta_weight) or args.cv_delta_weight < 0.0:
        raise ValueError("--cv_delta_weight must be finite and non-negative.")
    if not np.isfinite(args.temporal_max_gap_sec) or args.temporal_max_gap_sec <= 0.0:
        raise ValueError("--temporal_max_gap_sec must be finite and positive.")

    eval_paths = _parse_eval_csv(args.eval_csv)
    loaded = {
        "train": _read_full_window_csv(args.train_csv, "train", args),
        **{
            split: _read_full_window_csv(path, split, args)
            for split, path in eval_paths.items()
        },
    }
    full_sets = {split: item[0] for split, item in loaded.items()}
    lineage = _validate_cross_split_lineage({split: item[1] for split, item in loaded.items()})
    _assert_subject_disjoint(full_sets)
    full_sets = {split: _merge_ehr(frame, args.ehr_csv) for split, frame in full_sets.items()}
    if args.device_map_csv:
        full_sets = {
            split: _merge_device_map(frame, args.device_map_csv, args.device_column)
            for split, frame in full_sets.items()
        }
    full_sets = {
        split: _add_temporal_features(
            _add_sv_target(_add_transformed_features(frame)),
            float(args.temporal_max_gap_sec),
        )
        for split, frame in full_sets.items()
    }
    hr_audit = {
        split: _validate_hr_provenance(frame, split)
        for split, frame in full_sets.items()
    }

    delta_features = [f"delta_{feature}" for feature in TEMPORAL_STATE_FEATURES]
    preliminary_features = [*F_BASE_FEATURES, *delta_features]
    valid_sets = {
        split: _valid_cohort(
            frame,
            F_BASE_FEATURES,
            context=f"Model F valid cohort split={split}",
        )
        for split, frame in full_sets.items()
    }
    device_train, device_eval, device_features = _one_hot_device(
        valid_sets["train"],
        {split: valid_sets[split] for split in ("validation", "test")},
        args.device_column,
    )
    valid_sets = {"train": device_train, **device_eval}
    f_features = [*F_BASE_FEATURES, *device_features]
    g_features = [*preliminary_features, *device_features]
    for split, frame in valid_sets.items():
        _require_finite_columns(
            frame,
            [*f_features, LOG_SV_COL, CO_REF_COL, "hr_ecg_bpm"],
            context=f"Model F shared cohort split={split}",
        )
        if len(frame) < (args.min_train_rows if split == "train" else args.min_eval_rows):
            raise RuntimeError(f"Model F split={split} has too few rows: {len(frame)}.")

    g_sets: dict[str, pd.DataFrame] = {}
    for split, frame in valid_sets.items():
        temporal = frame.loc[frame[G_VALID_COL].astype(bool)].copy().reset_index(drop=True)
        _require_finite_columns(
            temporal,
            [*g_features, LOG_SV_COL, CO_REF_COL, "hr_ecg_bpm"],
            context=f"Model G temporal cohort split={split}",
        )
        if len(temporal) < (args.min_train_rows if split == "train" else args.min_eval_rows):
            raise RuntimeError(f"Model G split={split} has too few temporal rows: {len(temporal)}.")
        g_sets[split] = temporal

    folds = min(int(args.cv_folds), int(valid_sets["train"]["subject_id"].nunique()))
    best_f_alpha, f_cv = select_f_alpha(valid_sets["train"], f_features, alphas, folds)
    model_f = fit_sv_ridge(valid_sets["train"], f_features, best_f_alpha)

    g_folds = min(int(args.cv_folds), int(g_sets["train"]["subject_id"].nunique()))
    best_g_alpha, best_delta_weight, g_cv = select_g_hyperparameters(
        g_sets["train"],
        g_features,
        alphas,
        delta_weights,
        g_folds,
        float(args.cv_delta_weight),
        float(args.temporal_max_gap_sec),
        float(args.trend_max_order_gap),
    )
    train_pairs = _build_pairs(
        g_sets["train"],
        float(args.temporal_max_gap_sec),
        float(args.trend_max_order_gap),
    )
    model_g = fit_temporal_sv_ridge(
        g_sets["train"],
        train_pairs,
        g_features,
        best_g_alpha,
        best_delta_weight,
    )

    metric_rows: list[dict[str, Any]] = []
    prediction_outputs: dict[str, pd.DataFrame] = {}
    trend_frames: list[pd.DataFrame] = []
    cohort_counts: dict[str, Any] = {}
    for split, frame in valid_sets.items():
        output = frame.copy()
        output["pred_model_F"] = model_f.predict_co(output)
        output["pred_model_G"] = np.nan
        temporal_mask = output[G_VALID_COL].astype(bool).to_numpy()
        temporal_rows = output.loc[temporal_mask].copy()
        output.loc[temporal_mask, "pred_model_G"] = model_g.predict_co(temporal_rows)
        output["co_calibration_protocol_id"] = PROTOCOL_ID
        prediction_outputs[split] = output

        metric_rows.extend(_metric_levels(output, "pred_model_F", split, "F", "all_valid"))
        common = output.loc[temporal_mask].copy()
        metric_rows.extend(
            _metric_levels(common, "pred_model_F", split, "F", "temporal_common")
        )
        metric_rows.extend(
            _metric_levels(common, "pred_model_G", split, "G", "temporal_common")
        )
        trends = _prediction_trend_pairs(
            output,
            float(args.temporal_max_gap_sec),
            float(args.trend_max_order_gap),
        )
        trend_frames.append(trends)
        cohort_counts[split] = {
            "all_valid_windows": int(len(output)),
            "all_valid_patients": int(output["subject_id"].nunique()),
            "temporal_common_windows": int(temporal_mask.sum()),
            "temporal_common_patients": int(common["subject_id"].nunique()),
            "temporal_coverage_fraction": float(temporal_mask.mean()),
            "trend_pairs_per_model": int(len(trends) // 2),
        }

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out_dir / "metrics_long.csv", index=False)
    trend_pairs = pd.concat(trend_frames, ignore_index=True)
    trend_pairs.to_csv(out_dir / "co_trend_pairs.csv", index=False)
    for split, output in prediction_outputs.items():
        output.to_csv(out_dir / f"{split}_sv_temporal_predictions.csv", index=False)

    input_paths = {"train": args.train_csv, **eval_paths}
    summary = {
        "protocol_id": PROTOCOL_ID,
        "definitions": {
            "model_F": (
                "Patient-balanced device-aware log-SV ridge. Current log HR is excluded "
                "from free features; CO=HR*SV fixes its direct log-CO coefficient at one."
            ),
            "model_G": (
                "Model F plus causal current-minus-previous state features, "
                "fit with a joint absolute/change log-SV objective."
            ),
            "temporal_history": (
                "Most recent earlier available waveform window in the same patient and record; "
                f"positive gap <= {float(args.temporal_max_gap_sec):g} seconds. Gap is an "
                "eligibility variable, not a regression feature on the fixed-time grid."
            ),
            "missing_temporal_history": (
                "No Model G prediction is emitted. Model F is not substituted. F-versus-G "
                "comparisons use temporal_common only."
            ),
        },
        "input_paths": input_paths,
        "input_sha256": {split: _sha256(path) for split, path in input_paths.items()},
        "ehr_csv": args.ehr_csv,
        "ehr_sha256": _sha256(args.ehr_csv),
        "prediction_lineage": lineage,
        "hr_audit": hr_audit,
        "cohort_counts": cohort_counts,
        "fit_configuration": {
            "alphas": alphas,
            "delta_weights": delta_weights,
            "cv_folds": int(args.cv_folds),
            "cv_delta_weight": float(args.cv_delta_weight),
            "temporal_max_gap_sec": float(args.temporal_max_gap_sec),
            "trend_max_order_gap": float(args.trend_max_order_gap),
        },
        "model_F": {"model": _model_dict(model_f), "cv": f_cv},
        "model_G": {"model": _model_dict(model_g), "cv": g_cv},
        "outputs": {
            "metrics": str((out_dir / "metrics_long.csv").resolve()),
            "trend_pairs": str((out_dir / "co_trend_pairs.csv").resolve()),
            "predictions": {
                split: str((out_dir / f"{split}_sv_temporal_predictions.csv").resolve())
                for split in ("train", "validation", "test")
            },
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(_json_clean(summary), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for path in output_paths:
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
