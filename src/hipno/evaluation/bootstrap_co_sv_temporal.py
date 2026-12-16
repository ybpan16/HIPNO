#!/usr/bin/env python3
"""Patient-clustered bootstrap for matched-HR CO Models F and G."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


WINDOW_METRICS = (
    "mae_l_min",
    "rmse_l_min",
    "mape_pct",
    "bias_l_min",
    "pearson_r",
    "spearman_rho",
    "repeated_lower_loa_l_min",
    "repeated_upper_loa_l_min",
    "repeated_pe_pair_mean_pct",
)
PATIENT_METRICS = (
    "patient_mean_mae_l_min",
    "patient_mean_rmse_l_min",
    "patient_mean_mape_pct",
    "patient_mean_bias_l_min",
    "patient_mean_pearson_r",
    "patient_mean_spearman_rho",
)
TREND_METRICS = (
    "directional_consistency_all_pct",
    "directional_consistency_exclusion_pct",
    "delta_pearson_r",
    "delta_spearman_rho",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction_csv", type=Path, required=True)
    parser.add_argument("--trend_pairs_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--ci", type=float, default=95.0)
    parser.add_argument("--trend_exclusion_l_min", type=float, default=0.5)
    return parser.parse_args()


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(bool)
    return series.astype("string").str.strip().str.lower().isin(
        {"1", "true", "t", "yes", "y"}
    )


def _rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    return _correlation(
        pd.Series(x).rank(method="average").to_numpy(float),
        pd.Series(y).rank(method="average").to_numpy(float),
    )


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.std(x) <= 0.0 or np.std(y) <= 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _repeated_measures_sd(diff_groups: list[np.ndarray]) -> float:
    if len(diff_groups) < 2:
        return float("nan")
    sizes = np.asarray([len(values) for values in diff_groups], dtype=float)
    n_total = int(sizes.sum())
    n_groups = len(diff_groups)
    if np.any(sizes <= 0.0) or n_total <= n_groups:
        return float("nan")
    means = np.asarray([float(np.mean(values)) for values in diff_groups])
    grand_mean = float(np.sum(sizes * means) / sizes.sum())
    ss_within = float(
        sum(np.sum((values - float(np.mean(values))) ** 2) for values in diff_groups)
    )
    ms_within = ss_within / float(n_total - n_groups)
    ss_between = float(np.sum(sizes * (means - grand_mean) ** 2))
    ms_between = ss_between / float(n_groups - 1)
    n0 = float((sizes.sum() - np.sum(sizes * sizes) / sizes.sum()) / (n_groups - 1))
    if not np.isfinite(n0) or n0 <= 0.0:
        return float("nan")
    variance_between = max((ms_between - ms_within) / n0, 0.0)
    return float(np.sqrt(variance_between + ms_within))


def _agreement(groups: list[pd.DataFrame], selected: np.ndarray | None = None) -> dict[str, float]:
    chosen = groups if selected is None else [groups[int(index)] for index in selected]
    pred_groups = [group["pred"].to_numpy(float) for group in chosen]
    ref_groups = [group["ref"].to_numpy(float) for group in chosen]
    pred = np.concatenate(pred_groups)
    ref = np.concatenate(ref_groups)
    diff_groups = [pred_values - ref_values for pred_values, ref_values in zip(pred_groups, ref_groups, strict=True)]
    diff = pred - ref
    repeated_sd = _repeated_measures_sd(diff_groups)
    denominator = float((np.mean(pred) + np.mean(ref)) / 2.0)

    patient_pred = np.asarray([np.mean(values) for values in pred_groups], dtype=float)
    patient_ref = np.asarray([np.mean(values) for values in ref_groups], dtype=float)
    patient_diff = patient_pred - patient_ref
    return {
        "mae_l_min": float(np.mean(np.abs(diff))),
        "rmse_l_min": float(np.sqrt(np.mean(diff * diff))),
        "mape_pct": float(np.mean(np.abs(diff) / ref) * 100.0),
        "bias_l_min": float(np.mean(diff)),
        "pearson_r": _correlation(pred, ref),
        "spearman_rho": _rank_correlation(pred, ref),
        "repeated_lower_loa_l_min": float(np.mean(diff) - 1.96 * repeated_sd),
        "repeated_upper_loa_l_min": float(np.mean(diff) + 1.96 * repeated_sd),
        "repeated_pe_pair_mean_pct": float(1.96 * repeated_sd / denominator * 100.0),
        "patient_mean_mae_l_min": float(np.mean(np.abs(patient_diff))),
        "patient_mean_rmse_l_min": float(np.sqrt(np.mean(patient_diff * patient_diff))),
        "patient_mean_mape_pct": float(np.mean(np.abs(patient_diff) / patient_ref) * 100.0),
        "patient_mean_bias_l_min": float(np.mean(patient_diff)),
        "patient_mean_pearson_r": _correlation(patient_pred, patient_ref),
        "patient_mean_spearman_rho": _rank_correlation(patient_pred, patient_ref),
    }


def _trend(groups: list[pd.DataFrame], exclusion: float, selected: np.ndarray | None = None) -> dict[str, float]:
    chosen = groups if selected is None else [groups[int(index)] for index in selected]
    delta_ref = np.concatenate([group["delta_ref"].to_numpy(float) for group in chosen])
    delta_pred = np.concatenate([group["delta_pred"].to_numpy(float) for group in chosen])

    def consistency(mask: np.ndarray) -> float:
        if not bool(mask.any()):
            return float("nan")
        return float(np.mean(np.sign(delta_ref[mask]) == np.sign(delta_pred[mask])) * 100.0)

    finite = np.isfinite(delta_ref) & np.isfinite(delta_pred)
    eligible = finite & (np.abs(delta_ref) >= float(exclusion))
    return {
        "directional_consistency_all_pct": consistency(finite),
        "directional_consistency_exclusion_pct": consistency(eligible),
        "delta_pearson_r": _correlation(delta_pred[finite], delta_ref[finite]),
        "delta_spearman_rho": _rank_correlation(delta_pred[finite], delta_ref[finite]),
    }


def _groups(frame: pd.DataFrame, pred_column: str) -> list[pd.DataFrame]:
    work = frame.loc[:, ["subject_id", pred_column, "co_ref_l_min"]].copy()
    work.columns = ["subject_id", "pred", "ref"]
    numeric = work[["pred", "ref"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(float)).all() or bool((numeric["ref"] <= 0.0).any()):
        raise ValueError(f"Non-finite or non-positive agreement values for {pred_column}.")
    output = [patient.reset_index(drop=True) for _, patient in work.groupby("subject_id", sort=True)]
    if len(output) < 3:
        raise ValueError("Patient-cluster bootstrap requires at least three patients.")
    return output


def _trend_groups(frame: pd.DataFrame, model: str) -> list[pd.DataFrame]:
    work = frame.loc[frame["model"].astype(str).eq(model), ["subject_id", "delta_ref", "delta_pred"]].copy()
    numeric = work[["delta_ref", "delta_pred"]].apply(pd.to_numeric, errors="coerce")
    if work.empty or not np.isfinite(numeric.to_numpy(float)).all():
        raise ValueError(f"Invalid trend pairs for Model {model}.")
    output = [patient.reset_index(drop=True) for _, patient in work.groupby("subject_id", sort=True)]
    if len(output) < 3:
        raise ValueError("Trend bootstrap requires at least three patients.")
    return output


def _interval(values: np.ndarray, ci: float) -> tuple[float, float]:
    alpha = (100.0 - float(ci)) / 2.0
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    low, high = np.percentile(finite, [alpha, 100.0 - alpha])
    return float(low), float(high)


def _bootstrap_agreement(
    frame: pd.DataFrame,
    specifications: list[tuple[str, str, str]],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    grouped_by_estimand = {
        estimand: _groups(frame, prediction_column)
        for estimand, _, prediction_column in specifications
    }
    subject_orders = {
        estimand: tuple(str(group["subject_id"].iloc[0]) for group in groups)
        for estimand, groups in grouped_by_estimand.items()
    }
    if len(set(subject_orders.values())) != 1:
        raise RuntimeError("A paired agreement bootstrap requires identical patient ordering.")
    n_groups = len(next(iter(grouped_by_estimand.values())))
    draws = rng.integers(0, n_groups, size=(args.n_resamples, n_groups), endpoint=False)
    for estimand, model, _ in specifications:
        groups = grouped_by_estimand[estimand]
        point = _agreement(groups)
        distributions = {metric: np.empty(args.n_resamples) for metric in (*WINDOW_METRICS, *PATIENT_METRICS)}
        for replicate, selected in enumerate(draws):
            stat = _agreement(groups, selected)
            record: dict[str, Any] = {
                "estimand": estimand,
                "model": model,
                "replicate": replicate + 1,
                "n_patient_draws": len(groups),
                "n_unique_patients": int(np.unique(selected).size),
            }
            for metric in distributions:
                distributions[metric][replicate] = stat[metric]
                record[metric] = stat[metric]
            samples.append(record)
        summary: dict[str, Any] = {
            "estimand": estimand,
            "model": model,
            "n_windows": int(sum(len(group) for group in groups)),
            "n_patients": int(len(groups)),
            "n_resamples": int(args.n_resamples),
        }
        for metric, values in distributions.items():
            low, high = _interval(values, args.ci)
            summary[metric] = point[metric]
            summary[f"{metric}_ci_low"] = low
            summary[f"{metric}_ci_high"] = high
        summaries.append(summary)
    return summaries, samples


def _bootstrap_trend(
    frame: pd.DataFrame,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    for model in ("F", "G"):
        groups = _trend_groups(frame, model)
        point = _trend(groups, args.trend_exclusion_l_min)
        draws = rng.integers(0, len(groups), size=(args.n_resamples, len(groups)), endpoint=False)
        distributions = {metric: np.empty(args.n_resamples) for metric in TREND_METRICS}
        for replicate, selected in enumerate(draws):
            stat = _trend(groups, args.trend_exclusion_l_min, selected)
            record: dict[str, Any] = {
                "model": model,
                "replicate": replicate + 1,
                "n_patient_draws": len(groups),
                "n_unique_patients": int(np.unique(selected).size),
            }
            for metric in TREND_METRICS:
                distributions[metric][replicate] = stat[metric]
                record[metric] = stat[metric]
            samples.append(record)
        summary: dict[str, Any] = {
            "model": model,
            "n_pairs": int(sum(len(group) for group in groups)),
            "n_patients": int(len(groups)),
            "n_resamples": int(args.n_resamples),
            "exclusion_l_min": float(args.trend_exclusion_l_min),
        }
        for metric, values in distributions.items():
            low, high = _interval(values, args.ci)
            summary[metric] = point[metric]
            summary[f"{metric}_ci_low"] = low
            summary[f"{metric}_ci_high"] = high
        summaries.append(summary)
    return summaries, samples


def main() -> None:
    args = parse_args()
    if args.n_resamples < 1 or not 0.0 < args.ci < 100.0:
        raise ValueError("Bootstrap resamples must be positive and CI must be in (0, 100).")
    output_paths = [
        args.out_dir / "co_fg_agreement_bootstrap.csv",
        args.out_dir / "co_fg_agreement_bootstrap_samples.csv",
        args.out_dir / "co_fg_trend_bootstrap.csv",
        args.out_dir / "co_fg_trend_bootstrap_samples.csv",
        args.out_dir / "bootstrap_manifest.json",
    ]
    existing = [str(path) for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(f"Bootstrap outputs already exist: {existing}.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(args.prediction_csv)
    required = {"subject_id", "co_ref_l_min", "pred_model_F", "pred_model_G", "model_g_temporal_valid"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"{args.prediction_csv} is missing columns: {missing}.")
    common = predictions.loc[_as_bool(predictions["model_g_temporal_valid"])].copy()
    rng = np.random.default_rng(args.seed)
    agreement_summary, agreement_samples = _bootstrap_agreement(
        predictions,
        [("F_all_valid", "F", "pred_model_F")],
        args,
        rng,
    )
    common_summary, common_samples = _bootstrap_agreement(
        common,
        [
            ("F_temporal_common", "F", "pred_model_F"),
            ("G_temporal_common", "G", "pred_model_G"),
        ],
        args,
        rng,
    )
    agreement_summary.extend(common_summary)
    agreement_samples.extend(common_samples)

    trend_pairs = pd.read_csv(args.trend_pairs_csv)
    trend_summary, trend_samples = _bootstrap_trend(trend_pairs, args, rng)
    pd.DataFrame(agreement_summary).to_csv(output_paths[0], index=False)
    pd.DataFrame(agreement_samples).to_csv(output_paths[1], index=False)
    pd.DataFrame(trend_summary).to_csv(output_paths[2], index=False)
    pd.DataFrame(trend_samples).to_csv(output_paths[3], index=False)
    manifest = {
        "bootstrap_unit": "patient",
        "sampling": "N patient draws with replacement from N observed patients; all windows or pairs from each sampled patient occurrence are retained",
        "interval": f"percentile {args.ci:g}% interval",
        "n_resamples": int(args.n_resamples),
        "seed": int(args.seed),
        "primary_loa": "repeated-measures variance-component LoA",
        "primary_pe_denominator": "mean of predicted and reference CO",
        "patient_estimand": "first average predicted and reference CO within each sampled patient occurrence, then summarize across patient occurrences",
        "trend_exclusion_l_min": float(args.trend_exclusion_l_min),
    }
    output_paths[4].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in output_paths:
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
