#!/usr/bin/env python3
"""Device-held-out CO calibration for Vigilance and CardioQ.

Each experiment removes every training patient who has at least one window
labelled by the held-out device.  The calibrators are then fitted on the
remaining training patients without device/source indicator features:

  D-minus-device: patient-balanced window-level log-CO ridge regression.
  E-minus-device: patient-median log-CO Huber regression.

The held-out evaluation contains only windows whose source token explicitly
contains the held-out device.  Uncertainty uses exactly 2,000 patient-cluster
bootstrap replicates.  Both devices report contemporaneous performance and an
explicitly labelled, optimistic sensitivity analysis that pairs each model
prediction with the reference CO having the smallest absolute error within
the same patient and record and a forward-only delay window from the prediction
time through the configured maximum device delay.  CardioQ
additionally reports trend metrics using contemporaneous adjacent windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from hipno.calibration.co_calibration import (
    BASE_FEATURES,
    CO_REF_COL,
    EHR_FEATURES,
    LATENT_FLOW_FEATURES,
    _add_transformed_features,
    _assert_subject_disjoint,
    _merge_ehr,
    _require_finite_columns,
    _require_matched_hr_provenance,
    fit_patient_huber,
    fit_ridge,
    select_alpha_by_group_cv,
    select_patient_huber_by_group_cv,
)


PROTOCOL_ID = "co_device_patient_holdout_matched_hr_v3"
FEATURES = (*BASE_FEATURES, *EHR_FEATURES, *LATENT_FLOW_FEATURES)
MODEL_ORDER = ("D_minus_device", "E_minus_device")
DEVICE_SPECS = (
    ("vigilance", "Vigilance/CO"),
    ("cardioq", "CardioQ/CO"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--validation_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--ehr_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--device_column", default="co_label_source")
    parser.add_argument("--subject_column", default="subject_id")
    parser.add_argument("--record_column", default="record_id")
    parser.add_argument("--time_column", default="start")
    parser.add_argument("--order_column", default="clean_window_order")
    parser.add_argument("--observed_map_column", default="true_map")
    parser.add_argument("--predicted_map_column", default="pred_map")
    parser.add_argument("--min_co_l_min", type=float, default=1.0)
    parser.add_argument("--max_co_l_min", type=float, default=15.0)
    parser.add_argument("--alphas", default="0,0.001,0.01,0.1,1,10,100")
    parser.add_argument("--huber_alphas", default="0.001,0.01,0.1,1,10,100")
    parser.add_argument("--huber_epsilons", default="1.35,1.5,2.0")
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--ci", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--vigilance_delay_sec", type=float, default=420.0)
    parser.add_argument("--cardioq_delay_sec", type=float, default=420.0)
    parser.add_argument("--trend_exclusion_l_min", type=float, default=0.5)
    parser.add_argument("--trend_max_order_gap", type=float, default=1.0)
    parser.add_argument("--trend_max_time_gap_sec", type=float, default=60.0)
    parser.add_argument(
        "--expect_vigilance_patients",
        default="",
        help="Optional fail-fast split counts, e.g. train=3,validation=0,test=0.",
    )
    parser.add_argument(
        "--expect_cardioq_patients",
        default="",
        help="Optional fail-fast split counts, e.g. train=16,validation=2,test=3.",
    )
    return parser.parse_args()


def _csv_floats(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"Expected unique numeric values, got {value!r}.")
    if not np.isfinite(values).all():
        raise ValueError(f"Numeric grid contains non-finite values: {value!r}.")
    return values


def _expected_counts(value: str) -> dict[str, int]:
    if not value.strip():
        return {}
    result: dict[str, int] = {}
    for item in value.split(","):
        if "=" not in item:
            raise ValueError(f"Expected split=count, got {item!r}.")
        split, count = item.split("=", 1)
        split = split.strip()
        if split not in {"train", "validation", "test"} or split in result:
            raise ValueError(f"Invalid or duplicate expected split {split!r}.")
        parsed = int(count)
        if parsed < 0:
            raise ValueError("Expected patient counts must be non-negative.")
        result[split] = parsed
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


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


def _strict_bool(series: pd.Series, *, column: str, split: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(bool)
    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": True,
        "1": True,
        "t": True,
        "yes": True,
        "false": False,
        "0": False,
        "f": False,
        "no": False,
    }
    unknown = normalized.isna() | ~normalized.isin(mapping)
    if bool(unknown.any()):
        examples = sorted(normalized.loc[unknown].dropna().unique().tolist())[:8]
        raise ValueError(
            f"Split {split!r} has non-boolean {column!r} values: {examples}."
        )
    return normalized.map(mapping).astype(bool)


def _read_input_csv(
    path: str,
    split: str,
    *,
    min_co_l_min: float,
    max_co_l_min: float,
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = [
        "subject_id",
        "record_id",
        "clean_window_order",
        "co_ref_l_min",
        "co_valid_eval",
        "split",
    ]
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}.")
    expected_source_split = {
        "train": "training",
        "validation": "validation",
        "test": "test",
    }[split]
    source_split = frame["split"].astype("string").str.strip()
    observed_source_splits = sorted(source_split.dropna().unique().tolist())
    if observed_source_splits != [expected_source_split]:
        raise ValueError(
            f"{path} must contain source split {expected_source_split!r}; "
            f"observed={observed_source_splits}."
        )

    subject = pd.to_numeric(frame["subject_id"], errors="coerce")
    order = pd.to_numeric(frame["clean_window_order"], errors="coerce")
    record = frame["record_id"].astype("string").str.strip()
    invalid_key = (
        subject.isna()
        | order.isna()
        | record.isna()
        | record.eq("")
        | (subject != np.floor(subject))
        | (order != np.floor(order))
    )
    if bool(invalid_key.any()):
        raise ValueError(f"{path} contains {int(invalid_key.sum())} invalid window keys.")
    frame = frame.copy()
    frame["subject_id"] = subject.astype("Int64")
    frame["record_id"] = record.astype(str)
    frame["clean_window_order"] = order.astype("Int64")
    duplicated = frame.duplicated(
        ["subject_id", "record_id", "clean_window_order"], keep=False
    )
    if bool(duplicated.any()):
        raise ValueError(f"{path} contains {int(duplicated.sum())} duplicate window keys.")

    reference = pd.to_numeric(frame["co_ref_l_min"], errors="coerce")
    declared_valid = _strict_bool(
        frame["co_valid_eval"], column="co_valid_eval", split=split
    )
    invalid_declared = declared_valid & ~np.isfinite(reference)
    if bool(invalid_declared.any()):
        raise ValueError(
            f"{path} declares {int(invalid_declared.sum())} non-finite CO labels valid."
        )
    valid = (
        declared_valid
        & np.isfinite(reference)
        & (reference >= float(min_co_l_min))
        & (reference <= float(max_co_l_min))
    )
    frame = frame.loc[valid].copy()
    if frame.empty:
        raise ValueError(f"{path} has no valid CO windows in the requested support.")
    frame["co_ref_l_min"] = reference.loc[valid].to_numpy(float)
    frame["co_valid_eval"] = True
    return frame.reset_index(drop=True)


def _load_splits(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    paths = {
        "train": args.train_csv,
        "validation": args.validation_csv,
        "test": args.test_csv,
    }
    loaded = {
        split: _read_input_csv(
            path,
            split,
            min_co_l_min=float(args.min_co_l_min),
            max_co_l_min=float(args.max_co_l_min),
        )
        for split, path in paths.items()
    }
    _assert_subject_disjoint(loaded)
    output: dict[str, pd.DataFrame] = {}
    required = [
        args.subject_column,
        args.record_column,
        args.time_column,
        args.order_column,
        args.device_column,
        args.observed_map_column,
        args.predicted_map_column,
        CO_REF_COL,
    ]
    for split, frame in loaded.items():
        frame = _merge_ehr(frame, args.ehr_csv)
        frame = _add_transformed_features(frame)
        missing = sorted(set(required).difference(frame.columns))
        if missing:
            raise ValueError(f"Split {split!r} is missing required columns: {missing}.")
        _require_finite_columns(
            frame,
            [*FEATURES, args.time_column, args.order_column, CO_REF_COL],
            context=f"Device holdout split={split}",
        )
        if bool((pd.to_numeric(frame[CO_REF_COL], errors="raise") <= 0.0).any()):
            raise ValueError(f"Split {split!r} contains non-positive reference CO.")
        source = frame[args.device_column].astype("string").str.strip()
        if bool((source.isna() | source.eq("")).any()):
            raise ValueError(f"Split {split!r} contains missing device labels.")
        frame = frame.copy()
        frame["calibration_split"] = split
        output[split] = frame.reset_index(drop=True)
    _require_matched_hr_provenance(output)
    return output


def _device_patient_counts(
    splits: dict[str, pd.DataFrame], device_column: str, device_token: str
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for split, frame in splits.items():
        selected = frame.loc[_device_mask(frame[device_column], device_token)]
        result[split] = {
            "n_windows": int(len(selected)),
            "n_patients": int(selected["subject_id"].nunique()),
            "n_records": int(selected["record_id"].nunique()),
        }
    return result


def _check_expected_counts(
    observed: dict[str, dict[str, int]], expected: dict[str, int], device_token: str
) -> None:
    for split, count in expected.items():
        actual = int(observed[split]["n_patients"])
        if actual != count:
            raise RuntimeError(
                f"{device_token} patient count mismatch for {split}: "
                f"expected={count}, observed={actual}."
            )


def _model_dict(model: Any) -> dict[str, Any]:
    result = {
        "features": list(model.features),
        "inactive_features": list(model.inactive_features),
        "target": str(model.target),
        "alpha": float(model.alpha),
        "intercept": float(model.intercept_),
        "coefficients": {
            feature: float(coefficient)
            for feature, coefficient in zip(model.features, model.coef_)
        },
        "standardization_mean": {
            feature: float(value) for feature, value in zip(model.features, model.mean_)
        },
        "standardization_scale": {
            feature: float(value) for feature, value in zip(model.features, model.scale_)
        },
    }
    for attribute in ("epsilon", "residual_scale_", "n_fit_subjects", "n_iterations"):
        if hasattr(model, attribute):
            result[attribute.rstrip("_")] = _json_value(getattr(model, attribute))
    return result


def _fit_models(
    calibration_train: pd.DataFrame,
    eval_windows: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    features = list(FEATURES)
    alphas = _csv_floats(args.alphas)
    huber_alphas = _csv_floats(args.huber_alphas)
    huber_epsilons = _csv_floats(args.huber_epsilons)
    if any(value < 0.0 for value in alphas):
        raise ValueError("Ridge alphas must be non-negative.")
    if any(value <= 0.0 for value in huber_alphas + huber_epsilons):
        raise ValueError("Huber alphas and epsilons must be positive.")
    if int(args.cv_folds) < 2:
        raise ValueError("--cv_folds must be at least two.")

    predicted = eval_windows.copy()
    info: dict[str, Any] = {}

    best_alpha, ridge_cv = select_alpha_by_group_cv(
        calibration_train, features, alphas, int(args.cv_folds)
    )
    ridge = fit_ridge(calibration_train, features, best_alpha)
    predicted["pred_D_minus_device"] = ridge.predict(predicted)
    info["D_minus_device"] = {
        "description": "Patient-balanced window-level ridge; Model D continuous features without device indicators.",
        "cross_validation": ridge_cv,
        "model": _model_dict(ridge),
    }

    best_alpha, best_epsilon, huber_cv = select_patient_huber_by_group_cv(
        calibration_train,
        features,
        huber_alphas,
        huber_epsilons,
        int(args.cv_folds),
    )
    huber = fit_patient_huber(calibration_train, features, best_alpha, best_epsilon)
    predicted["pred_E_minus_device"] = huber.predict(predicted)
    info["E_minus_device"] = {
        "description": "Patient-median Huber; Model E continuous features without device indicators.",
        "cross_validation": huber_cv,
        "model": _model_dict(huber),
    }

    _require_finite_columns(
        predicted,
        [f"pred_{model}" for model in MODEL_ORDER],
        context="Held-out device predictions",
    )
    return predicted, info


def _agreement(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float | int]:
    prediction = np.asarray(prediction, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if prediction.shape != reference.shape or prediction.size == 0:
        raise ValueError("Agreement requires equally shaped, non-empty arrays.")
    if not (np.isfinite(prediction).all() and np.isfinite(reference).all()):
        raise ValueError("Agreement arrays must be finite.")
    difference = prediction - reference
    sd = float(np.std(difference, ddof=1)) if len(difference) > 1 else float("nan")
    bias = float(np.mean(difference))
    pred_centered = prediction - np.mean(prediction)
    ref_centered = reference - np.mean(reference)
    pearson_denominator = float(
        np.sqrt(np.sum(pred_centered * pred_centered) * np.sum(ref_centered * ref_centered))
    )
    pearson = (
        float(np.sum(pred_centered * ref_centered) / pearson_denominator)
        if pearson_denominator > 0.0
        else float("nan")
    )
    pred_rank = rankdata(prediction, method="average")
    ref_rank = rankdata(reference, method="average")
    rank_pred_centered = pred_rank - np.mean(pred_rank)
    rank_ref_centered = ref_rank - np.mean(ref_rank)
    spearman_denominator = float(
        np.sqrt(
            np.sum(rank_pred_centered * rank_pred_centered)
            * np.sum(rank_ref_centered * rank_ref_centered)
        )
    )
    spearman = (
        float(
            np.sum(rank_pred_centered * rank_ref_centered) / spearman_denominator
        )
        if spearman_denominator > 0.0
        else float("nan")
    )
    pair_mean = float((np.mean(prediction) + np.mean(reference)) / 2.0)
    percentage_error = (
        float(1.96 * sd / abs(pair_mean) * 100.0)
        if np.isfinite(sd) and pair_mean != 0.0
        else float("nan")
    )
    return {
        "n_windows": int(len(difference)),
        "mae_l_min": float(np.mean(np.abs(difference))),
        "rmse_l_min": float(np.sqrt(np.mean(difference * difference))),
        "mape_pct": float(np.mean(np.abs(difference / reference)) * 100.0),
        "bias_l_min": bias,
        "sd_difference_l_min": sd,
        "lower_loa_l_min": bias - 1.96 * sd,
        "upper_loa_l_min": bias + 1.96 * sd,
        "percentage_error_pct": percentage_error,
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "mean_pred_l_min": float(np.mean(prediction)),
        "mean_ref_l_min": float(np.mean(reference)),
        "pair_mean_l_min": pair_mean,
    }


def _point_metrics(
    windows: pd.DataFrame,
    reference_columns: dict[str, str],
    evaluation_mode: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups: list[tuple[str, pd.DataFrame]] = [("all", windows)]
    groups.extend(
        (str(split), group)
        for split, group in windows.groupby("calibration_split", sort=True)
    )
    for split, group in groups:
        for model in MODEL_ORDER:
            pred_col = f"pred_{model}"
            ref_col = reference_columns[model]
            metrics = _agreement(
                group[pred_col].to_numpy(float), group[ref_col].to_numpy(float)
            )
            subjects = sorted(group["subject_id"].astype(str).unique().tolist())
            grouped = _agreement_sufficient(group, pred_col, ref_col)
            repeated = _agreement_statistics(
                np.ones((1, len(subjects)), dtype=np.int16), grouped, subjects
            )
            for metric in (
                "ba_repeated_within_variance_l_min2",
                "ba_repeated_between_variance_l_min2",
                "ba_repeated_sd_difference_l_min",
                "ba_repeated_lower_loa_l_min",
                "ba_repeated_upper_loa_l_min",
                "ba_repeated_percentage_error_pct",
            ):
                metrics[metric] = float(repeated[metric][0])
            rows.append(
                {
                    "split": split,
                    "evaluation_mode": evaluation_mode,
                    "model": model,
                    "n_patients": int(group["subject_id"].nunique()),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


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


def _vigilance_oracle_delay_matches(
    windows: pd.DataFrame,
    *,
    delay_sec: float,
    time_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backward-compatible wrapper for the original Vigilance analysis."""
    return _oracle_delay_matches(
        windows,
        delay_sec=delay_sec,
        time_column=time_column,
        device_name="Vigilance",
    )


def _build_trend_pairs(windows: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    sort_columns = [
        "calibration_split",
        args.subject_column,
        args.record_column,
        args.time_column,
        args.order_column,
    ]
    group_columns = [
        "calibration_split",
        args.subject_column,
        args.record_column,
    ]
    ordered = windows.sort_values(sort_columns, kind="mergesort")
    for (split, subject, record), group in ordered.groupby(
        group_columns, sort=False, dropna=False
    ):
        group = group.reset_index(drop=True)
        for index in range(1, len(group)):
            previous = group.iloc[index - 1]
            current = group.iloc[index]
            order_gap = float(current[args.order_column]) - float(previous[args.order_column])
            time_gap = float(current[args.time_column]) - float(previous[args.time_column])
            if order_gap <= 0.0 or time_gap <= 0.0:
                continue
            if order_gap > float(args.trend_max_order_gap):
                continue
            if time_gap > float(args.trend_max_time_gap_sec):
                continue
            common = {
                "calibration_split": split,
                "subject_id": subject,
                "record_id": record,
                "previous_start": float(previous[args.time_column]),
                "start": float(current[args.time_column]),
                "time_gap_sec": time_gap,
                "order_gap": order_gap,
                "delta_ref_co_l_min": float(current[CO_REF_COL] - previous[CO_REF_COL]),
                "delta_observed_map_mmHg": float(
                    current[args.observed_map_column] - previous[args.observed_map_column]
                ),
                "delta_predicted_map_mmHg": float(
                    current[args.predicted_map_column] - previous[args.predicted_map_column]
                ),
            }
            if not np.isfinite(list(common.values())[-3:]).all():
                continue
            for model in MODEL_ORDER:
                rows.append(
                    {
                        **common,
                        "model": model,
                        "delta_pred_co_l_min": float(
                            current[f"pred_{model}"] - previous[f"pred_{model}"]
                        ),
                    }
                )
    columns = [
        "calibration_split",
        "subject_id",
        "record_id",
        "previous_start",
        "start",
        "time_gap_sec",
        "order_gap",
        "delta_ref_co_l_min",
        "delta_observed_map_mmHg",
        "delta_predicted_map_mmHg",
        "model",
        "delta_pred_co_l_min",
    ]
    return pd.DataFrame(rows, columns=columns)


def _bootstrap_draws(
    subjects: list[str], n_resamples: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if n_resamples != 2000:
        raise ValueError("This protocol requires exactly 2,000 bootstrap replicates.")
    if not subjects:
        raise ValueError("Patient-cluster bootstrap requires at least one patient.")
    rng = np.random.default_rng(seed)
    n_patients = len(subjects)
    draws = rng.integers(0, n_patients, size=(n_resamples, n_patients))
    weights = np.zeros((n_resamples, n_patients), dtype=np.int16)
    for replicate, selected in enumerate(draws):
        np.add.at(weights[replicate], selected, 1)
    if not bool((weights.sum(axis=1) == n_patients).all()):
        raise RuntimeError("Every bootstrap replicate must contain exactly N patient draws.")
    return weights, np.asarray([len(np.unique(row)) for row in draws], dtype=int)


def _patient_vector(
    grouped: pd.DataFrame,
    subjects: list[str],
    column: str,
    *,
    fill_value: float | None = None,
) -> np.ndarray:
    indexed = grouped.copy()
    indexed["subject_key"] = indexed["subject_id"].astype(str)
    indexed = indexed.set_index("subject_key")
    values = indexed.reindex(subjects)[column]
    if fill_value is not None:
        values = values.fillna(fill_value)
    array = values.to_numpy(float)
    if not np.isfinite(array).all():
        missing = [subjects[index] for index in np.flatnonzero(~np.isfinite(array))[:8]]
        raise ValueError(f"Non-finite patient statistic {column!r}; patients={missing}.")
    return array


def _agreement_sufficient(
    windows: pd.DataFrame, prediction_column: str, reference_column: str
) -> pd.DataFrame:
    values = windows.loc[:, ["subject_id", prediction_column, reference_column]].copy()
    difference = values[prediction_column] - values[reference_column]
    values["absolute_difference"] = np.abs(difference)
    values["absolute_percentage_difference"] = np.abs(
        difference / values[reference_column]
    )
    values["difference"] = difference
    values["squared_difference"] = difference * difference
    values["squared_prediction"] = values[prediction_column] ** 2
    values["squared_reference"] = values[reference_column] ** 2
    values["prediction_reference"] = (
        values[prediction_column] * values[reference_column]
    )
    return values.groupby("subject_id", as_index=False).agg(
        n_windows=("difference", "size"),
        sum_absolute_difference=("absolute_difference", "sum"),
        sum_absolute_percentage_difference=(
            "absolute_percentage_difference",
            "sum",
        ),
        sum_difference=("difference", "sum"),
        sum_squared_difference=("squared_difference", "sum"),
        sum_prediction=(prediction_column, "sum"),
        sum_reference=(reference_column, "sum"),
        sum_squared_prediction=("squared_prediction", "sum"),
        sum_squared_reference=("squared_reference", "sum"),
        sum_prediction_reference=("prediction_reference", "sum"),
    )


def _expanded_spearman_statistics(
    cluster_weights: np.ndarray,
    windows: pd.DataFrame,
    prediction_column: str,
    reference_column: str,
    subjects: list[str],
) -> np.ndarray:
    """Spearman correlation after exact integer patient-cluster duplication."""
    subject_index = {subject: index for index, subject in enumerate(subjects)}
    row_subject = windows["subject_id"].astype(str).map(subject_index)
    if bool(row_subject.isna().any()):
        raise ValueError("A correlation row could not be mapped to a bootstrap patient.")
    row_subject_index = row_subject.to_numpy(int)
    prediction = windows[prediction_column].to_numpy(float)
    reference = windows[reference_column].to_numpy(float)
    output = np.full(cluster_weights.shape[0], np.nan, dtype=float)
    for replicate, patient_weights in enumerate(cluster_weights):
        row_weights = patient_weights[row_subject_index]
        selected = row_weights > 0
        expanded_prediction = np.repeat(prediction[selected], row_weights[selected])
        expanded_reference = np.repeat(reference[selected], row_weights[selected])
        if expanded_prediction.size < 2:
            continue
        pred_rank = rankdata(expanded_prediction, method="average")
        ref_rank = rankdata(expanded_reference, method="average")
        pred_rank -= np.mean(pred_rank)
        ref_rank -= np.mean(ref_rank)
        denominator = float(
            np.sqrt(np.sum(pred_rank * pred_rank) * np.sum(ref_rank * ref_rank))
        )
        if denominator > 0.0:
            output[replicate] = float(np.sum(pred_rank * ref_rank) / denominator)
    return output


def _agreement_statistics(
    cluster_weights: np.ndarray,
    grouped: pd.DataFrame,
    subjects: list[str],
) -> dict[str, np.ndarray]:
    n_windows = cluster_weights @ _patient_vector(grouped, subjects, "n_windows")
    sum_abs = cluster_weights @ _patient_vector(
        grouped, subjects, "sum_absolute_difference"
    )
    sum_abs_pct = cluster_weights @ _patient_vector(
        grouped, subjects, "sum_absolute_percentage_difference"
    )
    sum_diff = cluster_weights @ _patient_vector(grouped, subjects, "sum_difference")
    sum_diff_sq = cluster_weights @ _patient_vector(
        grouped, subjects, "sum_squared_difference"
    )
    sum_pred = cluster_weights @ _patient_vector(grouped, subjects, "sum_prediction")
    sum_ref = cluster_weights @ _patient_vector(grouped, subjects, "sum_reference")
    sum_pred_sq = cluster_weights @ _patient_vector(
        grouped, subjects, "sum_squared_prediction"
    )
    sum_ref_sq = cluster_weights @ _patient_vector(
        grouped, subjects, "sum_squared_reference"
    )
    sum_pred_ref = cluster_weights @ _patient_vector(
        grouped, subjects, "sum_prediction_reference"
    )
    bias = sum_diff / n_windows
    variance = np.maximum(
        (sum_diff_sq - n_windows * bias * bias) / (n_windows - 1.0), 0.0
    )
    sd = np.sqrt(variance)
    mean_pred = sum_pred / n_windows
    mean_ref = sum_ref / n_windows
    pair_mean = (mean_pred + mean_ref) / 2.0
    pearson_numerator = sum_pred_ref - sum_pred * sum_ref / n_windows
    pearson_denominator = np.sqrt(
        np.maximum(sum_pred_sq - sum_pred * sum_pred / n_windows, 0.0)
        * np.maximum(sum_ref_sq - sum_ref * sum_ref / n_windows, 0.0)
    )
    pearson = np.divide(
        pearson_numerator,
        pearson_denominator,
        out=np.full(pearson_denominator.shape, np.nan),
        where=pearson_denominator > 0.0,
    )

    patient_n = _patient_vector(grouped, subjects, "n_windows")
    patient_sum_diff = _patient_vector(grouped, subjects, "sum_difference")
    patient_sum_diff_sq = _patient_vector(
        grouped, subjects, "sum_squared_difference"
    )
    n_cluster_draws = cluster_weights.sum(axis=1).astype(float)
    within_sse = cluster_weights @ (
        patient_sum_diff_sq - patient_sum_diff * patient_sum_diff / patient_n
    )
    within_df = n_windows - n_cluster_draws
    within_variance = np.divide(
        within_sse,
        within_df,
        out=np.full(within_sse.shape, np.nan),
        where=within_df > 0.0,
    )
    between_ss = (
        cluster_weights @ (patient_sum_diff * patient_sum_diff / patient_n)
        - n_windows * bias * bias
    )
    between_df = n_cluster_draws - 1.0
    between_ms = np.divide(
        between_ss,
        between_df,
        out=np.full(between_ss.shape, np.nan),
        where=between_df > 0.0,
    )
    effective_cluster_size = np.divide(
        n_windows - (cluster_weights @ (patient_n * patient_n)) / n_windows,
        between_df,
        out=np.full(n_windows.shape, np.nan),
        where=between_df > 0.0,
    )
    between_variance = np.divide(
        between_ms - within_variance,
        effective_cluster_size,
        out=np.full(between_ms.shape, np.nan),
        where=effective_cluster_size > 0.0,
    )
    between_variance = np.maximum(between_variance, 0.0)
    repeated_sd = np.sqrt(within_variance + between_variance)
    return {
        "n_window_rows": n_windows,
        "mae_l_min": sum_abs / n_windows,
        "rmse_l_min": np.sqrt(sum_diff_sq / n_windows),
        "mape_pct": sum_abs_pct / n_windows * 100.0,
        "bias_l_min": bias,
        "sd_difference_l_min": sd,
        "lower_loa_l_min": bias - 1.96 * sd,
        "upper_loa_l_min": bias + 1.96 * sd,
        "percentage_error_pct": 1.96 * sd / np.abs(pair_mean) * 100.0,
        "pearson_r": pearson,
        "ba_repeated_within_variance_l_min2": within_variance,
        "ba_repeated_between_variance_l_min2": between_variance,
        "ba_repeated_sd_difference_l_min": repeated_sd,
        "ba_repeated_lower_loa_l_min": bias - 1.96 * repeated_sd,
        "ba_repeated_upper_loa_l_min": bias + 1.96 * repeated_sd,
        "ba_repeated_percentage_error_pct": (
            1.96 * repeated_sd / np.abs(pair_mean) * 100.0
        ),
        "mean_pred_l_min": mean_pred,
        "mean_ref_l_min": mean_ref,
        "pair_mean_l_min": pair_mean,
    }


def _trend_sufficient(pairs: pd.DataFrame, exclusion: float) -> pd.DataFrame:
    values = pairs.copy()
    same = np.sign(values["delta_ref_co_l_min"]) == np.sign(
        values["delta_pred_co_l_min"]
    )
    eligible = np.abs(values["delta_ref_co_l_min"]) >= float(exclusion)
    values["same_all"] = same.astype(int)
    values["eligible_ref"] = eligible.astype(int)
    values["same_ref"] = (same & eligible).astype(int)
    values["absolute_observed_map_change"] = np.abs(
        values["delta_observed_map_mmHg"]
    )
    values["absolute_predicted_map_change"] = np.abs(
        values["delta_predicted_map_mmHg"]
    )
    values["eligible_observed_map_change"] = (
        values["delta_observed_map_mmHg"] * values["eligible_ref"]
    )
    values["eligible_abs_observed_map_change"] = (
        values["absolute_observed_map_change"] * values["eligible_ref"]
    )
    return values.groupby("subject_id", as_index=False).agg(
        n_pairs_all=("same_all", "size"),
        n_same_all=("same_all", "sum"),
        n_pairs_ref_exclusion=("eligible_ref", "sum"),
        n_same_ref_exclusion=("same_ref", "sum"),
        sum_observed_dmap_mmHg=("delta_observed_map_mmHg", "sum"),
        sum_abs_observed_dmap_mmHg=("absolute_observed_map_change", "sum"),
        sum_predicted_dmap_mmHg=("delta_predicted_map_mmHg", "sum"),
        sum_abs_predicted_dmap_mmHg=("absolute_predicted_map_change", "sum"),
        sum_observed_dmap_ref_exclusion_mmHg=(
            "eligible_observed_map_change",
            "sum",
        ),
        sum_abs_observed_dmap_ref_exclusion_mmHg=(
            "eligible_abs_observed_map_change",
            "sum",
        ),
    )


def _trend_statistics(
    cluster_weights: np.ndarray,
    grouped: pd.DataFrame,
    subjects: list[str],
) -> dict[str, np.ndarray]:
    vector = lambda column: _patient_vector(
        grouped, subjects, column, fill_value=0.0
    )
    n_all = cluster_weights @ vector("n_pairs_all")
    same_all = cluster_weights @ vector("n_same_all")
    n_ref = cluster_weights @ vector("n_pairs_ref_exclusion")
    same_ref = cluster_weights @ vector("n_same_ref_exclusion")
    output = {
        "n_pairs_all": n_all,
        "directional_consistency_all_pct": np.divide(
            100.0 * same_all,
            n_all,
            out=np.full(n_all.shape, np.nan),
            where=n_all > 0,
        ),
        "n_pairs_ref_exclusion": n_ref,
        "directional_consistency_ref_exclusion_pct": np.divide(
            100.0 * same_ref,
            n_ref,
            out=np.full(n_ref.shape, np.nan),
            where=n_ref > 0,
        ),
    }
    for source, output_name in (
        ("sum_observed_dmap_mmHg", "mean_observed_dmap_mmHg"),
        ("sum_abs_observed_dmap_mmHg", "mean_abs_observed_dmap_mmHg"),
        ("sum_predicted_dmap_mmHg", "mean_predicted_dmap_mmHg"),
        ("sum_abs_predicted_dmap_mmHg", "mean_abs_predicted_dmap_mmHg"),
    ):
        numerator = cluster_weights @ vector(source)
        output[output_name] = np.divide(
            numerator,
            n_all,
            out=np.full(n_all.shape, np.nan),
            where=n_all > 0,
        )
    for source, output_name in (
        (
            "sum_observed_dmap_ref_exclusion_mmHg",
            "mean_observed_dmap_ref_exclusion_mmHg",
        ),
        (
            "sum_abs_observed_dmap_ref_exclusion_mmHg",
            "mean_abs_observed_dmap_ref_exclusion_mmHg",
        ),
    ):
        numerator = cluster_weights @ vector(source)
        output[output_name] = np.divide(
            numerator,
            n_ref,
            out=np.full(n_ref.shape, np.nan),
            where=n_ref > 0,
        )
    return output


def _interval(values: np.ndarray, ci: float) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan")
    alpha = (100.0 - float(ci)) / 2.0
    low, high = np.percentile(finite, [alpha, 100.0 - alpha])
    return float(low), float(high)


def _cluster_bootstrap(
    windows: pd.DataFrame,
    reference_columns: dict[str, str],
    pairs: pd.DataFrame | None,
    *,
    evaluation_mode: str,
    args: argparse.Namespace,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    subjects = sorted(windows["subject_id"].astype(str).unique().tolist())
    weights, unique_counts = _bootstrap_draws(subjects, int(args.n_resamples), seed)
    point_weights = np.ones((1, len(subjects)), dtype=np.int16)
    summary_rows: list[dict[str, Any]] = []
    replicate_frames: list[pd.DataFrame] = []
    agreement_metrics = (
        "mae_l_min",
        "rmse_l_min",
        "mape_pct",
        "bias_l_min",
        "sd_difference_l_min",
        "lower_loa_l_min",
        "upper_loa_l_min",
        "percentage_error_pct",
        "pearson_r",
        "spearman_rho",
        "ba_repeated_within_variance_l_min2",
        "ba_repeated_between_variance_l_min2",
        "ba_repeated_sd_difference_l_min",
        "ba_repeated_lower_loa_l_min",
        "ba_repeated_upper_loa_l_min",
        "ba_repeated_percentage_error_pct",
        "mean_pred_l_min",
        "mean_ref_l_min",
        "pair_mean_l_min",
    )
    trend_metrics = (
        "directional_consistency_all_pct",
        "directional_consistency_ref_exclusion_pct",
        "mean_observed_dmap_mmHg",
        "mean_abs_observed_dmap_mmHg",
        "mean_predicted_dmap_mmHg",
        "mean_abs_predicted_dmap_mmHg",
        "mean_observed_dmap_ref_exclusion_mmHg",
        "mean_abs_observed_dmap_ref_exclusion_mmHg",
    )
    for model in MODEL_ORDER:
        grouped = _agreement_sufficient(
            windows, f"pred_{model}", reference_columns[model]
        )
        point = _agreement_statistics(point_weights, grouped, subjects)
        sampled = _agreement_statistics(weights, grouped, subjects)
        point["spearman_rho"] = _expanded_spearman_statistics(
            point_weights,
            windows,
            f"pred_{model}",
            reference_columns[model],
            subjects,
        )
        sampled["spearman_rho"] = _expanded_spearman_statistics(
            weights,
            windows,
            f"pred_{model}",
            reference_columns[model],
            subjects,
        )
        replicate_data: dict[str, Any] = {
            "replicate": np.arange(1, int(args.n_resamples) + 1),
            "model": model,
            "evaluation_mode": evaluation_mode,
            "n_patient_draws": len(subjects),
            "n_unique_patients": unique_counts,
            **sampled,
        }
        point_trend: dict[str, np.ndarray] = {}
        if pairs is not None:
            model_pairs = pairs.loc[pairs["model"] == model].copy()
            trend_grouped = _trend_sufficient(
                model_pairs, float(args.trend_exclusion_l_min)
            )
            point_trend = _trend_statistics(point_weights, trend_grouped, subjects)
            sampled_trend = _trend_statistics(weights, trend_grouped, subjects)
            replicate_data.update(sampled_trend)

        replicates = pd.DataFrame(replicate_data)
        row: dict[str, Any] = {
            "model": model,
            "evaluation_mode": evaluation_mode,
            "n_patients": len(subjects),
            "n_windows": int(point["n_window_rows"][0]),
            "n_resamples": int(args.n_resamples),
            "bootstrap_cluster": "patient",
        }
        for metric in agreement_metrics:
            row[metric] = float(point[metric][0])
            low, high = _interval(replicates[metric].to_numpy(float), float(args.ci))
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        if point_trend:
            row["n_pairs_all"] = int(point_trend["n_pairs_all"][0])
            row["n_pairs_ref_exclusion"] = int(
                point_trend["n_pairs_ref_exclusion"][0]
            )
            row["trend_exclusion_l_min"] = float(args.trend_exclusion_l_min)
            for metric in trend_metrics:
                row[metric] = float(point_trend[metric][0])
                low, high = _interval(
                    replicates[metric].to_numpy(float), float(args.ci)
                )
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
        summary_rows.append(row)
        replicate_frames.append(replicates)

    draw_info = {
        "n_patients": len(subjects),
        "draws_per_replicate": len(subjects),
        "with_replacement": True,
        "n_resamples": int(args.n_resamples),
        "seed": int(seed),
        "unique_patients_per_replicate": {
            "min": int(unique_counts.min()),
            "median": float(np.median(unique_counts)),
            "max": int(unique_counts.max()),
        },
    }
    return (
        pd.DataFrame(summary_rows),
        pd.concat(replicate_frames, ignore_index=True),
        draw_info,
    )


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    if path.exists():
        raise FileExistsError(path)
    frame.to_csv(path, index=False)
    print(f"[saved] {path} rows={len(frame)}")


def _run_device_experiment(
    name: str,
    device_token: str,
    splits: dict[str, pd.DataFrame],
    expected: dict[str, int],
    args: argparse.Namespace,
    experiment_seed: int,
) -> dict[str, Any]:
    out_dir = Path(args.out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")

    counts = _device_patient_counts(splits, args.device_column, device_token)
    _check_expected_counts(counts, expected, device_token)

    train_device = _device_mask(splits["train"][args.device_column], device_token)
    heldout_train_subjects = set(
        splits["train"].loc[train_device, args.subject_column].astype(str)
    )
    calibration_train = splits["train"].loc[
        ~splits["train"][args.subject_column].astype(str).isin(heldout_train_subjects)
    ].copy()
    if calibration_train.empty:
        raise RuntimeError(f"No training rows remain after holding out {device_token}.")
    if heldout_train_subjects.intersection(
        calibration_train[args.subject_column].astype(str)
    ):
        raise RuntimeError("Held-out patients leaked into calibration training data.")

    heldout_parts = []
    for split, frame in splits.items():
        selected = frame.loc[_device_mask(frame[args.device_column], device_token)].copy()
        selected["calibration_split"] = split
        heldout_parts.append(selected)
    heldout = pd.concat(heldout_parts, ignore_index=True)
    if heldout.empty:
        raise RuntimeError(f"No held-out evaluation windows exist for {device_token}.")

    predicted, model_info = _fit_models(calibration_train, heldout, args)
    prediction_path = out_dir / "heldout_window_predictions.csv"
    _write_csv(predicted, prediction_path)

    point = _point_metrics(
        predicted,
        {model: CO_REF_COL for model in MODEL_ORDER},
        "contemporaneous",
    )
    point_path = out_dir / "point_metrics_by_split.csv"

    pairs: pd.DataFrame | None = None
    contemporaneous_reference = {model: CO_REF_COL for model in MODEL_ORDER}
    bootstrap_jobs: list[
        tuple[pd.DataFrame, dict[str, str], pd.DataFrame | None, str]
    ] = [(predicted, contemporaneous_reference, None, "contemporaneous")]
    extra_outputs: dict[str, str] = {}
    if name == "cardioq":
        pairs = _build_trend_pairs(predicted, args)
        pair_path = out_dir / "heldout_adjacent_trend_pairs.csv"
        _write_csv(pairs, pair_path)
        bootstrap_jobs[0] = (
            predicted,
            contemporaneous_reference,
            pairs,
            "contemporaneous",
        )
        extra_outputs["trend_pairs"] = str(pair_path)

    delay_sec = (
        float(args.vigilance_delay_sec)
        if name == "vigilance"
        else float(args.cardioq_delay_sec)
    )
    matched, matches = _oracle_delay_matches(
        predicted,
        delay_sec=delay_sec,
        time_column=args.time_column,
        device_name=device_token,
    )
    oracle_reference = {model: f"oracle_ref_{model}" for model in MODEL_ORDER}
    oracle_mode = f"oracle_min_abs_error_forward_{delay_sec:g}s"
    oracle_point = _point_metrics(matched, oracle_reference, oracle_mode)
    point = pd.concat([point, oracle_point], ignore_index=True)
    bootstrap_jobs.append((matched, oracle_reference, None, oracle_mode))
    match_path = out_dir / f"{name}_oracle_delay_matches.csv"
    _write_csv(matches, match_path)
    matched_path = out_dir / "heldout_window_predictions_with_oracle_refs.csv"
    _write_csv(matched, matched_path)
    extra_outputs.update(
        {
            "oracle_matches": str(match_path),
            "oracle_window_predictions": str(matched_path),
        }
    )

    _write_csv(point, point_path)
    summary_frames: list[pd.DataFrame] = []
    replicate_frames: list[pd.DataFrame] = []
    draw_info: dict[str, Any] | None = None
    for job_windows, reference_columns, job_pairs, evaluation_mode in bootstrap_jobs:
        summary, replicates, job_draw_info = _cluster_bootstrap(
            job_windows,
            reference_columns,
            job_pairs,
            evaluation_mode=evaluation_mode,
            args=args,
            seed=experiment_seed,
        )
        summary_frames.append(summary)
        replicate_frames.append(replicates)
        if draw_info is None:
            draw_info = job_draw_info
    bootstrap_summary = pd.concat(summary_frames, ignore_index=True)
    bootstrap_replicates = pd.concat(replicate_frames, ignore_index=True)
    if draw_info is None:
        raise RuntimeError("No patient-cluster bootstrap analysis was configured.")
    summary_path = out_dir / "patient_cluster_bootstrap_summary.csv"
    replicates_path = out_dir / "patient_cluster_bootstrap_replicates.csv"
    _write_csv(bootstrap_summary, summary_path)
    _write_csv(bootstrap_replicates, replicates_path)

    return {
        "device_token": device_token,
        "source_match_rule": "exact case-insensitive token after splitting co_label_source on '|'",
        "device_counts_by_split": counts,
        "heldout_training_patient_ids": sorted(heldout_train_subjects),
        "n_heldout_training_patients": len(heldout_train_subjects),
        "calibration_train": {
            "n_windows": int(len(calibration_train)),
            "n_patients": int(calibration_train[args.subject_column].nunique()),
            "heldout_rule": "remove every training row from any patient with at least one held-out-device window",
        },
        "evaluation": {
            "n_windows": int(len(heldout)),
            "n_patients": int(heldout[args.subject_column].nunique()),
            "window_rule": "only rows whose source tokens include the held-out device",
        },
        "models": model_info,
        "bootstrap": draw_info,
        "outputs": {
            "heldout_predictions": str(prediction_path),
            "point_metrics": str(point_path),
            "bootstrap_summary": str(summary_path),
            "bootstrap_replicates": str(replicates_path),
            **extra_outputs,
        },
    }


def _validate_args(args: argparse.Namespace) -> None:
    if int(args.n_resamples) != 2000:
        raise ValueError("--n_resamples must be exactly 2000 for this protocol.")
    if not 0.0 < float(args.ci) < 100.0:
        raise ValueError("--ci must be between 0 and 100.")
    if not 0.0 < float(args.min_co_l_min) < float(args.max_co_l_min):
        raise ValueError("CO support bounds are invalid.")
    for value, label in (
        (args.vigilance_delay_sec, "vigilance delay"),
        (args.cardioq_delay_sec, "CardioQ delay"),
        (args.trend_exclusion_l_min, "trend exclusion"),
        (args.trend_max_order_gap, "trend order gap"),
        (args.trend_max_time_gap_sec, "trend time gap"),
    ):
        if not np.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(f"{label} must be finite and non-negative.")
    if float(args.trend_max_order_gap) <= 0.0 or float(args.trend_max_time_gap_sec) <= 0.0:
        raise ValueError("Trend gap limits must be positive.")


def main() -> None:
    args = parse_args()
    _validate_args(args)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)

    input_paths = {
        "train_csv": Path(args.train_csv).expanduser().resolve(strict=True),
        "validation_csv": Path(args.validation_csv).expanduser().resolve(strict=True),
        "test_csv": Path(args.test_csv).expanduser().resolve(strict=True),
        "ehr_csv": Path(args.ehr_csv).expanduser().resolve(strict=True),
    }
    splits = _load_splits(args)
    expected = {
        "vigilance": _expected_counts(args.expect_vigilance_patients),
        "cardioq": _expected_counts(args.expect_cardioq_patients),
    }
    experiments: dict[str, Any] = {}
    for offset, (name, token) in enumerate(DEVICE_SPECS):
        experiments[name] = _run_device_experiment(
            name,
            token,
            splits,
            expected[name],
            args,
            int(args.seed) + offset,
        )

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "calibration_target": "log monitor-derived CO in L/min",
        "calibration_features": list(FEATURES),
        "device_indicator_features_used": False,
        "cross_validation": "deterministic subject-grouped CV on retained training patients only",
        "models": list(MODEL_ORDER),
        "patient_holdout_definition": (
            "For each device experiment, any training patient with at least one source token "
            "matching the held-out device is wholly removed before model fitting and CV."
        ),
        "evaluation_window_definition": (
            "Across train, validation, and test, retain only windows whose source token "
            "matches the held-out device."
        ),
        "device_delay_analyses": {
            "vigilance_delay_sec": float(args.vigilance_delay_sec),
            "cardioq_delay_sec": float(args.cardioq_delay_sec),
            "direction": "forward_only_nonnegative_lag",
            "scope": "same patient and record",
            "selection": (
                "minimum absolute CO error separately for each model, then minimum "
                "non-negative lag, then earliest time/order"
            ),
            "interpretation": (
                "Optimistic oracle sensitivity analyses because observed CO participates "
                "in the matching rule; not prospective contemporaneous performance."
            ),
        },
        "cardioq_trend_pair_definition": {
            "scope": "consecutive held-out-device windows within split, patient, and record",
            "max_clean_window_order_gap": float(args.trend_max_order_gap),
            "max_time_gap_sec": float(args.trend_max_time_gap_sec),
            "reference_change_exclusion_l_min": float(args.trend_exclusion_l_min),
            "map_change": (
                f"current minus previous {args.observed_map_column} and "
                f"{args.predicted_map_column} over the same adjacent pairs"
            ),
        },
        "bootstrap": {
            "method": "nonparametric patient-cluster bootstrap",
            "n_resamples": int(args.n_resamples),
            "ci": f"{float(args.ci):g}% percentile interval",
            "draw_rule": "draw N patient IDs with replacement from N eligible patients",
            "duplication_rule": (
                "If a patient is drawn k times, all of that patient's eligible windows and "
                "adjacent pairs enter the replicate k times."
            ),
            "patient_aggregation_before_metrics": False,
            "bland_altman": "bias +/- 1.96 sample SD of pooled window differences",
            "percentage_error": (
                "1.96 * sample SD(window differences) / "
                "abs((mean predicted CO + mean reference CO) / 2) * 100"
            ),
            "repeated_measures_bland_altman": (
                "One-way random-intercept method-of-moments variance decomposition "
                "of paired window differences into between-patient and within-patient "
                "components; corrected LoA = bias +/- 1.96 * "
                "sqrt(between variance + within variance)."
            ),
            "repeated_measures_percentage_error": (
                "1.96 * sqrt(between variance + within variance) / "
                "abs((mean predicted CO + mean reference CO) / 2) * 100"
            ),
            "mape": "mean(abs(predicted CO - reference CO) / reference CO) * 100",
            "correlations": (
                "Pearson r and Spearman rho are recomputed on all duplicated window "
                "rows within each patient-cluster bootstrap replicate."
            ),
        },
        "inputs": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in input_paths.items()
        },
        "experiments": experiments,
    }
    manifest_path.write_text(
        json.dumps(_json_value(manifest), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {manifest_path}")


if __name__ == "__main__":
    main()
