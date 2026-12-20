#!/usr/bin/env python3
"""Shared paper-evaluation statistics for exact patient-cluster bootstrap.

Each replicate draws N patient IDs with replacement from the N eligible
patients. If a patient is selected k times, all paired observations from that
patient are included k times. The module reports both a window-level estimand
and an equal-patient-weight estimand based on within-patient means.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


AGREEMENT_METRICS = (
    "mae",
    "rmse",
    "mape_pct",
    "bias",
    "sd_difference",
    "lower_loa",
    "upper_loa",
    "percentage_error_pct",
    "pearson_r",
    "spearman_rho",
    "mean_prediction",
    "mean_reference",
    "pair_mean",
    "repeated_within_variance",
    "repeated_between_variance",
    "repeated_sd_difference",
    "repeated_lower_loa",
    "repeated_upper_loa",
    "repeated_percentage_error_pct",
)

TREND_METRICS = (
    "mean_reference_change",
    "mean_prediction_change",
    "mae_change",
    "rmse_change",
    "bias_change",
    "sd_difference_change",
    "lower_loa_change",
    "upper_loa_change",
    "pearson_r_change",
    "spearman_rho_change",
    "directional_consistency_all_pct",
    "directional_consistency_exclusion_pct",
)


@dataclass(frozen=True)
class PatientPairs:
    subject_id: str
    prediction: np.ndarray
    reference: np.ndarray


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(bool)
    return series.astype("string").str.strip().str.lower().isin(
        {"1", "true", "t", "yes", "y"}
    )


def require_columns(
    frame: pd.DataFrame, columns: Iterable[str], source: str
) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def clean_subjects(series: pd.Series, source: str) -> pd.Series:
    subjects = series.astype("string").str.strip()
    invalid = subjects.isna() | subjects.eq("")
    if bool(invalid.any()):
        raise ValueError(f"{source} contains missing patient identifiers.")
    return subjects.astype(str)


def percentile_interval(values: np.ndarray, ci: float) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan")
    alpha = (100.0 - float(ci)) / 2.0
    low, high = np.percentile(finite, [alpha, 100.0 - alpha])
    return float(low), float(high)


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 3 or y.size != x.size:
        return float("nan")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan")
    if float(np.std(x)) <= 0.0 or float(np.std(y)) <= 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 3 or y.size != x.size:
        return float("nan")
    rank_x = pd.Series(x).rank(method="average").to_numpy(float)
    rank_y = pd.Series(y).rank(method="average").to_numpy(float)
    return correlation(rank_x, rank_y)


def repeated_measures_components(
    difference_groups: list[np.ndarray],
) -> tuple[float, float, float]:
    """One-way random-effects variance components for paired differences."""

    if len(difference_groups) < 2:
        return float("nan"), float("nan"), float("nan")
    sizes = np.asarray([values.size for values in difference_groups], dtype=float)
    if bool((sizes <= 0.0).any()):
        raise ValueError("Repeated-measures patient groups must be non-empty.")
    n_total = int(sizes.sum())
    n_groups = len(difference_groups)
    if n_total <= n_groups:
        return float("nan"), float("nan"), float("nan")

    means = np.asarray([float(np.mean(values)) for values in difference_groups])
    grand_mean = float(np.sum(sizes * means) / sizes.sum())
    ss_within = float(
        sum(
            np.sum((values - float(np.mean(values))) ** 2)
            for values in difference_groups
        )
    )
    within_variance = ss_within / float(n_total - n_groups)
    ss_between = float(np.sum(sizes * (means - grand_mean) ** 2))
    between_mean_square = ss_between / float(n_groups - 1)
    effective_cluster_size = float(
        (sizes.sum() - np.sum(sizes * sizes) / sizes.sum()) / (n_groups - 1)
    )
    if not np.isfinite(effective_cluster_size) or effective_cluster_size <= 0.0:
        return within_variance, float("nan"), float("nan")
    between_variance = max(
        (between_mean_square - within_variance) / effective_cluster_size, 0.0
    )
    total_sd = float(np.sqrt(within_variance + between_variance))
    return float(within_variance), float(between_variance), total_sd


def patient_pair_groups(
    frame: pd.DataFrame,
    *,
    subject_col: str,
    prediction_col: str,
    reference_col: str,
    source: str,
    require_positive_reference: bool,
) -> list[PatientPairs]:
    require_columns(
        frame, (subject_col, prediction_col, reference_col), source
    )
    work = frame.loc[:, [subject_col, prediction_col, reference_col]].copy()
    work[subject_col] = clean_subjects(work[subject_col], source)
    work[prediction_col] = pd.to_numeric(work[prediction_col], errors="coerce")
    work[reference_col] = pd.to_numeric(work[reference_col], errors="coerce")
    finite = np.isfinite(
        work[[prediction_col, reference_col]].to_numpy(float)
    ).all(axis=1)
    work = work.loc[finite].copy()
    if require_positive_reference:
        work = work.loc[work[reference_col] > 0.0].copy()
    if work.empty:
        raise ValueError(f"No eligible paired observations remain in {source}.")

    groups: list[PatientPairs] = []
    for subject, patient in work.groupby(subject_col, sort=True):
        groups.append(
            PatientPairs(
                subject_id=str(subject),
                prediction=patient[prediction_col].to_numpy(float),
                reference=patient[reference_col].to_numpy(float),
            )
        )
    return groups


def _pe(sd: float, denominator: float, enabled: bool) -> float:
    if not enabled:
        return float("nan")
    if not np.isfinite(sd) or not np.isfinite(denominator) or denominator == 0.0:
        return float("nan")
    return float(1.96 * sd / abs(denominator) * 100.0)


def _agreement_arrays(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    mape: bool,
    percentage_error: bool,
) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=float)
    reference = np.asarray(reference, dtype=float)
    difference = prediction - reference
    if prediction.size == 0 or reference.size != prediction.size:
        raise ValueError("Agreement arrays must be non-empty and have equal lengths.")
    if not (
        np.isfinite(prediction).all()
        and np.isfinite(reference).all()
        and np.isfinite(difference).all()
    ):
        raise ValueError("Agreement arrays must be finite.")
    if mape and bool((reference <= 0.0).any()):
        raise ValueError("MAPE requires strictly positive reference values.")

    bias = float(np.mean(difference))
    sd = float(np.std(difference, ddof=1)) if difference.size >= 2 else float("nan")
    mean_prediction = float(np.mean(prediction))
    mean_reference = float(np.mean(reference))
    pair_mean = (mean_prediction + mean_reference) / 2.0
    return {
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "mape_pct": (
            float(np.mean(np.abs(difference) / reference) * 100.0)
            if mape
            else float("nan")
        ),
        "bias": bias,
        "sd_difference": sd,
        "lower_loa": bias - 1.96 * sd,
        "upper_loa": bias + 1.96 * sd,
        "percentage_error_pct": _pe(sd, pair_mean, percentage_error),
        "pearson_r": correlation(prediction, reference),
        "spearman_rho": spearman_correlation(prediction, reference),
        "mean_prediction": mean_prediction,
        "mean_reference": mean_reference,
        "pair_mean": pair_mean,
    }


def agreement_statistics(
    groups: list[PatientPairs],
    selected: np.ndarray | None = None,
    *,
    mape: bool,
    percentage_error: bool,
) -> dict[str, dict[str, float]]:
    if not groups:
        raise ValueError("Agreement requires at least one patient.")
    chosen = groups if selected is None else [groups[int(index)] for index in selected]
    prediction_groups = [group.prediction for group in chosen]
    reference_groups = [group.reference for group in chosen]
    difference_groups = [
        prediction - reference
        for prediction, reference in zip(
            prediction_groups, reference_groups, strict=True
        )
    ]

    prediction = np.concatenate(prediction_groups)
    reference = np.concatenate(reference_groups)
    window = _agreement_arrays(
        prediction,
        reference,
        mape=mape,
        percentage_error=percentage_error,
    )
    within, between, repeated_sd = repeated_measures_components(difference_groups)
    window.update(
        {
            "repeated_within_variance": within,
            "repeated_between_variance": between,
            "repeated_sd_difference": repeated_sd,
            "repeated_lower_loa": window["bias"] - 1.96 * repeated_sd,
            "repeated_upper_loa": window["bias"] + 1.96 * repeated_sd,
            "repeated_percentage_error_pct": _pe(
                repeated_sd, window["pair_mean"], percentage_error
            ),
            "n_observations": float(prediction.size),
            "n_patient_draws": float(len(chosen)),
            "n_unique_patients": float(
                len({group.subject_id for group in chosen})
            ),
        }
    )

    patient_prediction = np.asarray(
        [float(np.mean(values)) for values in prediction_groups], dtype=float
    )
    patient_reference = np.asarray(
        [float(np.mean(values)) for values in reference_groups], dtype=float
    )
    patient = _agreement_arrays(
        patient_prediction,
        patient_reference,
        mape=mape,
        percentage_error=percentage_error,
    )
    patient.update(
        {
            "repeated_within_variance": float("nan"),
            "repeated_between_variance": float("nan"),
            "repeated_sd_difference": float("nan"),
            "repeated_lower_loa": float("nan"),
            "repeated_upper_loa": float("nan"),
            "repeated_percentage_error_pct": float("nan"),
            "n_observations": float(patient_prediction.size),
            "n_patient_draws": float(len(chosen)),
            "n_unique_patients": float(
                len({group.subject_id for group in chosen})
            ),
        }
    )
    return {"window": window, "patient_mean": patient}


def bootstrap_agreement(
    groups: list[PatientPairs],
    *,
    n_resamples: int,
    seed: int,
    ci: float,
    mape: bool,
    percentage_error: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_patients = len(groups)
    point = agreement_statistics(
        groups, mape=mape, percentage_error=percentage_error
    )
    if n_patients < 3:
        summary_rows = []
        for level, stats in point.items():
            row: dict[str, Any] = {
                "estimand_level": level,
                "n_patients": n_patients,
                "n_observations": int(stats["n_observations"]),
                "n_resamples": 0,
                "bootstrap_status": "not_run_n_patients_lt_3",
            }
            for metric in AGREEMENT_METRICS:
                row[metric] = stats[metric]
                row[f"{metric}_ci_low"] = float("nan")
                row[f"{metric}_ci_high"] = float("nan")
            summary_rows.append(row)
        return pd.DataFrame(summary_rows), pd.DataFrame()

    rng = np.random.default_rng(int(seed))
    draws = rng.integers(
        0, n_patients, size=(int(n_resamples), n_patients), endpoint=False
    )
    replicate_rows: list[dict[str, Any]] = []
    for replicate, selected in enumerate(draws, start=1):
        stats_by_level = agreement_statistics(
            groups,
            selected,
            mape=mape,
            percentage_error=percentage_error,
        )
        for level, stats in stats_by_level.items():
            replicate_rows.append(
                {"replicate": replicate, "estimand_level": level, **stats}
            )
    replicates = pd.DataFrame(replicate_rows)

    summary_rows = []
    for level, stats in point.items():
        level_samples = replicates.loc[replicates["estimand_level"] == level]
        row = {
            "estimand_level": level,
            "n_patients": n_patients,
            "n_observations": int(stats["n_observations"]),
            "n_resamples": int(n_resamples),
            "bootstrap_status": "complete",
        }
        for metric in AGREEMENT_METRICS:
            row[metric] = stats[metric]
            low, high = percentile_interval(
                level_samples[metric].to_numpy(float), ci
            )
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        summary_rows.append(row)
    return pd.DataFrame(summary_rows), replicates


def trend_statistics(
    groups: list[pd.DataFrame],
    *,
    exclusion: float,
    selected: np.ndarray | None = None,
) -> dict[str, float]:
    if not groups:
        raise ValueError("Trend analysis requires at least one patient.")
    chosen = groups if selected is None else [groups[int(index)] for index in selected]
    reference = np.concatenate(
        [group["delta_reference"].to_numpy(float) for group in chosen]
    )
    prediction = np.concatenate(
        [group["delta_prediction"].to_numpy(float) for group in chosen]
    )
    finite = np.isfinite(reference) & np.isfinite(prediction)
    reference = reference[finite]
    prediction = prediction[finite]
    difference = prediction - reference
    eligible = np.abs(reference) >= float(exclusion)
    same = np.sign(reference) == np.sign(prediction)
    bias = float(np.mean(difference))
    sd = float(np.std(difference, ddof=1)) if difference.size >= 2 else float("nan")
    return {
        "n_pairs_all": float(reference.size),
        "n_pairs_exclusion": float(eligible.sum()),
        "n_patient_draws": float(len(chosen)),
        "n_unique_patients": float(
            len({str(group.attrs["subject_id"]) for group in chosen})
        ),
        "mean_reference_change": float(np.mean(reference)),
        "mean_prediction_change": float(np.mean(prediction)),
        "mae_change": float(np.mean(np.abs(difference))),
        "rmse_change": float(np.sqrt(np.mean(difference * difference))),
        "bias_change": bias,
        "sd_difference_change": sd,
        "lower_loa_change": bias - 1.96 * sd,
        "upper_loa_change": bias + 1.96 * sd,
        "pearson_r_change": correlation(prediction, reference),
        "spearman_rho_change": spearman_correlation(prediction, reference),
        "directional_consistency_all_pct": float(np.mean(same) * 100.0),
        "directional_consistency_exclusion_pct": (
            float(np.mean(same[eligible]) * 100.0)
            if bool(eligible.any())
            else float("nan")
        ),
    }


def patient_trend_groups(
    frame: pd.DataFrame,
    *,
    subject_col: str,
    reference_col: str,
    prediction_col: str,
    source: str,
) -> list[pd.DataFrame]:
    require_columns(frame, (subject_col, reference_col, prediction_col), source)
    work = frame.loc[:, [subject_col, reference_col, prediction_col]].copy()
    work[subject_col] = clean_subjects(work[subject_col], source)
    work[reference_col] = pd.to_numeric(work[reference_col], errors="coerce")
    work[prediction_col] = pd.to_numeric(work[prediction_col], errors="coerce")
    finite = np.isfinite(
        work[[reference_col, prediction_col]].to_numpy(float)
    ).all(axis=1)
    work = work.loc[finite].rename(
        columns={
            reference_col: "delta_reference",
            prediction_col: "delta_prediction",
        }
    )
    groups: list[pd.DataFrame] = []
    for subject, patient in work.groupby(subject_col, sort=True):
        group = patient.reset_index(drop=True)
        group.attrs["subject_id"] = str(subject)
        groups.append(group)
    return groups


def bootstrap_trend(
    groups: list[pd.DataFrame],
    *,
    exclusion: float,
    n_resamples: int,
    seed: int,
    ci: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    point = trend_statistics(groups, exclusion=exclusion)
    n_patients = len(groups)
    if n_patients < 3:
        row: dict[str, Any] = {
            "n_patients": n_patients,
            "n_pairs_all": int(point["n_pairs_all"]),
            "n_pairs_exclusion": int(point["n_pairs_exclusion"]),
            "n_resamples": 0,
            "bootstrap_status": "not_run_n_patients_lt_3",
        }
        for metric in TREND_METRICS:
            row[metric] = point[metric]
            row[f"{metric}_ci_low"] = float("nan")
            row[f"{metric}_ci_high"] = float("nan")
        return pd.DataFrame([row]), pd.DataFrame()

    rng = np.random.default_rng(int(seed))
    draws = rng.integers(
        0, n_patients, size=(int(n_resamples), n_patients), endpoint=False
    )
    rows = []
    for replicate, selected in enumerate(draws, start=1):
        rows.append(
            {
                "replicate": replicate,
                **trend_statistics(groups, exclusion=exclusion, selected=selected),
            }
        )
    replicates = pd.DataFrame(rows)
    row = {
        "n_patients": n_patients,
        "n_pairs_all": int(point["n_pairs_all"]),
        "n_pairs_exclusion": int(point["n_pairs_exclusion"]),
        "n_resamples": int(n_resamples),
        "bootstrap_status": "complete",
    }
    for metric in TREND_METRICS:
        row[metric] = point[metric]
        low, high = percentile_interval(replicates[metric].to_numpy(float), ci)
        row[f"{metric}_ci_low"] = low
        row[f"{metric}_ci_high"] = high
    return pd.DataFrame([row]), replicates


def adjacent_pairs(
    frame: pd.DataFrame,
    *,
    subject_col: str,
    record_col: str,
    order_col: str,
    time_col: str,
    reference_col: str,
    prediction_col: str,
    max_order_gap: float,
    max_time_gap_sec: float,
    source: str,
) -> pd.DataFrame:
    required = (
        subject_col,
        order_col,
        time_col,
        reference_col,
        prediction_col,
    )
    require_columns(frame, required, source)
    work = frame.copy()
    work[subject_col] = clean_subjects(work[subject_col], source)
    has_record = record_col in work.columns
    if not has_record:
        work[record_col] = ""
    numeric = (order_col, time_col, reference_col, prediction_col)
    for column in numeric:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    finite = np.isfinite(work[list(numeric)].to_numpy(float)).all(axis=1)
    work = work.loc[finite].copy()
    sort_columns = [subject_col, record_col, time_col, order_col]
    rows: list[dict[str, Any]] = []
    for (subject, record), patient in work.sort_values(sort_columns).groupby(
        [subject_col, record_col], sort=False, dropna=False
    ):
        patient = patient.reset_index(drop=True)
        for index in range(1, len(patient)):
            previous = patient.iloc[index - 1]
            current = patient.iloc[index]
            order_gap = float(current[order_col] - previous[order_col])
            time_gap = float(current[time_col] - previous[time_col])
            if order_gap <= 0.0 or time_gap <= 0.0:
                continue
            if order_gap > float(max_order_gap) or time_gap > float(max_time_gap_sec):
                continue
            rows.append(
                {
                    "subject_id": str(subject),
                    "record_id": str(record),
                    "previous_time": float(previous[time_col]),
                    "time": float(current[time_col]),
                    "order_gap": order_gap,
                    "time_gap_sec": time_gap,
                    "delta_reference": float(
                        current[reference_col] - previous[reference_col]
                    ),
                    "delta_prediction": float(
                        current[prediction_col] - previous[prediction_col]
                    ),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_cluster_means(
    frame: pd.DataFrame,
    *,
    subject_col: str,
    value_columns: list[str],
    n_resamples: int,
    seed: int,
    ci: float,
    source: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(frame, [subject_col, *value_columns], source)
    work = frame.loc[:, [subject_col, *value_columns]].copy()
    work[subject_col] = clean_subjects(work[subject_col], source)
    for column in value_columns:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    finite = np.isfinite(work[value_columns].to_numpy(float)).all(axis=1)
    work = work.loc[finite].copy()
    if work.empty:
        raise ValueError(f"No finite values remain in {source}.")
    groups = [patient.reset_index(drop=True) for _, patient in work.groupby(subject_col, sort=True)]
    subjects = [str(patient[subject_col].iloc[0]) for patient in groups]

    def calculate(selected: np.ndarray | None) -> dict[str, float]:
        chosen = groups if selected is None else [groups[int(index)] for index in selected]
        output: dict[str, float] = {
            "n_window_rows": float(sum(len(patient) for patient in chosen)),
            "n_patient_draws": float(len(chosen)),
            "n_unique_patients": float(
                len({str(patient[subject_col].iloc[0]) for patient in chosen})
            ),
        }
        for column in value_columns:
            window_values = np.concatenate(
                [patient[column].to_numpy(float) for patient in chosen]
            )
            patient_values = np.asarray(
                [float(patient[column].mean()) for patient in chosen]
            )
            output[f"window_mean__{column}"] = float(np.mean(window_values))
            output[f"patient_balanced_mean__{column}"] = float(
                np.mean(patient_values)
            )
        return output

    point = calculate(None)
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(
        0, len(groups), size=(int(n_resamples), len(groups)), endpoint=False
    )
    replicates = pd.DataFrame(
        [
            {"replicate": replicate, **calculate(selected)}
            for replicate, selected in enumerate(draws, start=1)
        ]
    )
    rows = []
    for column in value_columns:
        for level in ("window_mean", "patient_balanced_mean"):
            metric = f"{level}__{column}"
            low, high = percentile_interval(replicates[metric].to_numpy(float), ci)
            rows.append(
                {
                    "metric": column,
                    "estimand_level": level,
                    "estimate": point[metric],
                    "ci_low": low,
                    "ci_high": high,
                    "n_patients": len(subjects),
                    "n_windows": len(work),
                    "n_resamples": int(n_resamples),
                }
            )
    return pd.DataFrame(rows), replicates


BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_CI = 95.0
BOOTSTRAP_SEED = 20260720
PIPELINE_STAGES = ("all", "analysis", "bootstrap")


def add_stage_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--stage",
        choices=PIPELINE_STAGES,
        default="all",
        help=(
            "Run the complete pipeline, only the model analysis/calibration, "
            "or only bootstrap existing outputs under --out_dir."
        ),
    )


def add_v9_inference_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_split: str,
) -> None:
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--meta_csv", required=True)
    parser.add_argument("--split", default=default_split)
    parser.add_argument("--state", choices=("ema", "model"), default="ema")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--dt_units", choices=("seconds", "hz"), default="seconds")
    parser.add_argument("--grid_points", type=int, default=250)
    parser.add_argument("--chunk_duration", type=float, default=10.0)
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--encoder_temporal_stride", type=int, default=1)
    parser.add_argument(
        "--nibp_mode",
        choices=("valid_subset", "required", "disabled"),
        default="valid_subset",
    )
    parser.add_argument("--amp", type=int, choices=(0, 1), default=1)
    parser.add_argument("--arrow_use_threads", type=int, choices=(0, 1), default=0)
    add_stage_argument(parser)
    add_bootstrap_arguments(parser)


def add_bootstrap_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n_resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--ci", type=float, default=BOOTSTRAP_CI)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)


def _validate_bootstrap_protocol(args: argparse.Namespace) -> None:
    if int(args.n_resamples) != BOOTSTRAP_RESAMPLES:
        raise ValueError(
            f"The paper protocol requires exactly {BOOTSTRAP_RESAMPLES} bootstrap resamples."
        )
    if float(args.ci) != BOOTSTRAP_CI:
        raise ValueError(f"The paper protocol requires a {BOOTSTRAP_CI:g}% interval.")


def _evaluation_namespace(
    args: argparse.Namespace,
    *,
    metrics_dir: Path,
    require_tau_targets: bool,
) -> argparse.Namespace:
    return argparse.Namespace(
        ckpt=str(Path(args.ckpt).expanduser()),
        meta_csv=str(Path(args.meta_csv).expanduser()),
        split=str(args.split),
        state=str(args.state),
        out_dir=str(metrics_dir),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        max_steps=int(args.max_steps),
        device=str(args.device),
        dt_units=str(args.dt_units),
        grid_points=int(args.grid_points),
        chunk_duration=float(args.chunk_duration),
        nx=int(args.nx),
        hidden_dim=int(args.hidden_dim),
        latent_dim=int(args.latent_dim),
        encoder_temporal_stride=int(args.encoder_temporal_stride),
        abp_endpoint="blend",
        nibp_mode=str(args.nibp_mode),
        require_tau_targets=int(require_tau_targets),
        amp=int(args.amp),
        arrow_use_threads=int(args.arrow_use_threads),
    )


def run_abp_reconstruction(args: argparse.Namespace) -> None:
    from hipno.evaluation import bootstrap_abp_tau_metrics
    from hipno.evaluation import evaluate_v9_tau

    _validate_bootstrap_protocol(args)
    root = args.out_dir.expanduser().resolve()
    metrics_dir = root / "metrics"
    bootstrap_dir = root / "patient_cluster_bootstrap"
    stage = str(args.stage)
    if stage in {"all", "analysis"}:
        evaluate_v9_tau.run(
            _evaluation_namespace(args, metrics_dir=metrics_dir, require_tau_targets=False)
        )
    if stage in {"all", "bootstrap"}:
        bootstrap_abp_tau_metrics.run(
            argparse.Namespace(
                evaluation_csv=metrics_dir / "window_metrics.csv",
                out_dir=bootstrap_dir,
                analysis="abp",
                split=str(args.split),
                subject_col="subject_id",
                record_col="record_id",
                order_col="clean_window_order",
                time_col="start",
                n_resamples=int(args.n_resamples),
                ci=float(args.ci),
                seed=int(args.seed),
                trend_max_order_gap=1.0,
                trend_max_time_gap_sec=60.0,
                map_change_exclusion_mmhg=0.0,
            )
        )


def run_tau_validation(args: argparse.Namespace) -> None:
    from hipno.evaluation import bootstrap_abp_tau_metrics
    from hipno.evaluation import evaluate_v9_tau

    _validate_bootstrap_protocol(args)
    root = args.out_dir.expanduser().resolve()
    metrics_dir = root / "metrics"
    bootstrap_dir = root / "patient_cluster_bootstrap"
    stage = str(args.stage)
    if stage in {"all", "analysis"}:
        evaluate_v9_tau.run(
            _evaluation_namespace(args, metrics_dir=metrics_dir, require_tau_targets=True)
        )
    if stage in {"all", "bootstrap"}:
        bootstrap_abp_tau_metrics.run(
            argparse.Namespace(
                evaluation_csv=metrics_dir / "window_metrics.csv",
                out_dir=bootstrap_dir,
                analysis="tau",
                split=str(args.split),
                subject_col="subject_id",
                record_col="record_id",
                order_col="clean_window_order",
                time_col="start",
                n_resamples=int(args.n_resamples),
                ci=float(args.ci),
                seed=int(args.seed),
                trend_max_order_gap=1.0,
                trend_max_time_gap_sec=60.0,
                map_change_exclusion_mmhg=0.0,
            )
        )


def run_counterfactual(args: argparse.Namespace) -> None:
    from hipno.counterfactual import bootstrap_counterfactual_metrics
    from hipno.counterfactual import counterfactual_v9_drug_motivated

    _validate_bootstrap_protocol(args)
    root = args.out_dir.expanduser().resolve()
    response_dir = root / "responses"
    bootstrap_dir = root / "patient_cluster_bootstrap"
    stage = str(args.stage)
    if stage in {"all", "analysis"}:
        counterfactual_v9_drug_motivated.run(
            argparse.Namespace(
                ckpt=str(args.ckpt),
                meta_csv=str(args.meta_csv),
                calibrated_co_csv=str(args.calibrated_co_csv),
                co_calibration_summary_json=str(args.co_calibration_summary_json),
                state=str(args.state),
                out_dir=str(response_dir),
                batch_size=int(args.batch_size),
                num_workers=int(args.num_workers),
                max_steps=int(args.max_steps),
                device=str(args.device),
                dt_units=str(args.dt_units),
                grid_points=int(args.grid_points),
                chunk_duration=float(args.chunk_duration),
                nx=int(args.nx),
                hidden_dim=int(args.hidden_dim),
                latent_dim=int(args.latent_dim),
                encoder_temporal_stride=int(args.encoder_temporal_stride),
                amp=int(args.amp),
                arrow_use_threads=int(args.arrow_use_threads),
                make_plots=int(args.make_plots),
                dpi=int(args.dpi),
                progress_every=int(args.progress_every),
            )
        )
    if stage in {"all", "bootstrap"}:
        bootstrap_counterfactual_metrics.run(
            argparse.Namespace(
                counterfactual_windows=response_dir / "counterfactual_window_responses.csv",
                counterfactual_scenarios=response_dir / "counterfactual_scenarios.csv",
                out_dir=bootstrap_dir,
                split="test",
                subject_col="subject_id",
                n_resamples=int(args.n_resamples),
                ci=float(args.ci),
                seed=int(args.seed),
            )
        )
