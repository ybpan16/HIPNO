#!/usr/bin/env python3
"""Patient-cluster bootstrap for ABP reconstruction and tau consistency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .paper_eval_shared import (
    adjacent_pairs,
    as_bool,
    bootstrap_agreement,
    bootstrap_cluster_means,
    bootstrap_trend,
    patient_pair_groups,
    patient_trend_groups,
    require_columns,
)


ABP_ENDPOINTS = (
    ("SBP", "pred_sbp", "true_sbp", "mmHg"),
    ("DBP", "pred_dbp", "true_dbp", "mmHg"),
    ("MAP", "pred_map", "true_map", "mmHg"),
    ("PP", "pred_pp", "true_pp", "mmHg"),
)

TAU_ENDPOINTS = (
    ("tau", "tau_pred", "tau_obs", "s", True, True),
    ("log_tau", "log_tau_pred", "tau_obs_log", "log_s", False, False),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument(
        "--analysis", choices=("abp", "tau", "both"), default="both"
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--subject_col", default="subject_id")
    parser.add_argument("--record_col", default="record_id")
    parser.add_argument("--order_col", default="clean_window_order")
    parser.add_argument("--time_col", default="start")
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--ci", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--trend_max_order_gap", type=float, default=1.0)
    parser.add_argument("--trend_max_time_gap_sec", type=float, default=60.0)
    parser.add_argument("--map_change_exclusion_mmhg", type=float, default=0.0)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.n_resamples != 2000:
        raise ValueError("--n_resamples must be exactly 2000 for this protocol.")
    if not 0.0 < float(args.ci) < 100.0:
        raise ValueError("--ci must be between 0 and 100.")
    for value, label in (
        (args.trend_max_order_gap, "trend_max_order_gap"),
        (args.trend_max_time_gap_sec, "trend_max_time_gap_sec"),
    ):
        if not np.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"--{label} must be finite and positive.")
    if (
        not np.isfinite(float(args.map_change_exclusion_mmhg))
        or float(args.map_change_exclusion_mmhg) < 0.0
    ):
        raise ValueError("--map_change_exclusion_mmhg must be finite and non-negative.")


def _prepare_input(args: argparse.Namespace) -> pd.DataFrame:
    if not args.evaluation_csv.is_file():
        raise FileNotFoundError(args.evaluation_csv)
    frame = pd.read_csv(args.evaluation_csv)
    if "split" in frame.columns:
        frame = frame.loc[frame["split"].astype(str) == args.split].copy()
    if frame.empty:
        raise ValueError(
            f"No rows for split={args.split!r} in {args.evaluation_csv}."
        )
    return frame


def _assert_outputs_absent(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"Bootstrap outputs already exist: {existing}")


def _run_abp(
    frame: pd.DataFrame, args: argparse.Namespace
) -> dict[str, str]:
    summary_frames = []
    replicate_frames = []
    for offset, (endpoint, prediction, reference, unit) in enumerate(ABP_ENDPOINTS):
        groups = patient_pair_groups(
            frame,
            subject_col=args.subject_col,
            prediction_col=prediction,
            reference_col=reference,
            source=f"ABP {endpoint}: {args.evaluation_csv}",
            require_positive_reference=True,
        )
        summary, replicates = bootstrap_agreement(
            groups,
            n_resamples=args.n_resamples,
            seed=args.seed + offset,
            ci=args.ci,
            mape=True,
            percentage_error=True,
        )
        summary.insert(0, "endpoint", endpoint)
        summary.insert(1, "unit", unit)
        replicates.insert(0, "endpoint", endpoint)
        replicate_frames.append(replicates)
        summary_frames.append(summary)

    agreement_summary = pd.concat(summary_frames, ignore_index=True)
    agreement_replicates = pd.concat(replicate_frames, ignore_index=True)

    waveform_columns = ["abp_mae", "abp_rmse", "abp_corr"]
    require_columns(frame, waveform_columns, str(args.evaluation_csv))
    waveform_summary, waveform_replicates = bootstrap_cluster_means(
        frame,
        subject_col=args.subject_col,
        value_columns=waveform_columns,
        n_resamples=args.n_resamples,
        seed=args.seed + 10,
        ci=args.ci,
        source=f"ABP window summaries: {args.evaluation_csv}",
    )

    map_pairs = adjacent_pairs(
        frame,
        subject_col=args.subject_col,
        record_col=args.record_col,
        order_col=args.order_col,
        time_col=args.time_col,
        reference_col="true_map",
        prediction_col="pred_map",
        max_order_gap=args.trend_max_order_gap,
        max_time_gap_sec=args.trend_max_time_gap_sec,
        source=f"ABP MAP trend: {args.evaluation_csv}",
    )
    if map_pairs.empty:
        raise ValueError("No eligible adjacent ABP MAP pairs were constructed.")
    trend_groups = patient_trend_groups(
        map_pairs,
        subject_col="subject_id",
        reference_col="delta_reference",
        prediction_col="delta_prediction",
        source="ABP MAP adjacent pairs",
    )
    trend_summary, trend_replicates = bootstrap_trend(
        trend_groups,
        exclusion=args.map_change_exclusion_mmhg,
        n_resamples=args.n_resamples,
        seed=args.seed + 11,
        ci=args.ci,
    )
    trend_summary.insert(0, "endpoint", "delta_MAP")
    trend_summary.insert(1, "unit", "mmHg")

    outputs = {
        "abp_agreement_summary": args.out_dir / "abp_endpoint_agreement_bootstrap.csv",
        "abp_agreement_replicates": args.out_dir
        / "abp_endpoint_agreement_bootstrap_replicates.csv",
        "abp_waveform_summary": args.out_dir / "abp_waveform_summary_bootstrap.csv",
        "abp_waveform_replicates": args.out_dir
        / "abp_waveform_summary_bootstrap_replicates.csv",
        "abp_map_trend_summary": args.out_dir / "abp_map_change_bootstrap.csv",
        "abp_map_trend_replicates": args.out_dir
        / "abp_map_change_bootstrap_replicates.csv",
        "abp_map_pairs": args.out_dir / "abp_map_adjacent_pairs.csv",
    }
    _assert_outputs_absent(list(outputs.values()))
    agreement_summary.to_csv(outputs["abp_agreement_summary"], index=False)
    agreement_replicates.to_csv(outputs["abp_agreement_replicates"], index=False)
    waveform_summary.to_csv(outputs["abp_waveform_summary"], index=False)
    waveform_replicates.to_csv(outputs["abp_waveform_replicates"], index=False)
    trend_summary.to_csv(outputs["abp_map_trend_summary"], index=False)
    trend_replicates.to_csv(outputs["abp_map_trend_replicates"], index=False)
    map_pairs.to_csv(outputs["abp_map_pairs"], index=False)
    return {name: str(path.resolve()) for name, path in outputs.items()}


def _run_tau(
    frame: pd.DataFrame, args: argparse.Namespace
) -> dict[str, str]:
    require_columns(frame, ("tau_valid_eval",), str(args.evaluation_csv))
    valid = as_bool(frame["tau_valid_eval"]).to_numpy(bool, copy=True)
    tau_frame = frame.loc[valid].copy()
    if tau_frame.empty:
        raise ValueError("No tau-valid evaluation windows are available.")

    summary_frames = []
    replicate_frames = []
    for offset, (endpoint, prediction, reference, unit, mape, pe) in enumerate(
        TAU_ENDPOINTS
    ):
        groups = patient_pair_groups(
            tau_frame,
            subject_col=args.subject_col,
            prediction_col=prediction,
            reference_col=reference,
            source=f"tau {endpoint}: {args.evaluation_csv}",
            require_positive_reference=mape,
        )
        summary, replicates = bootstrap_agreement(
            groups,
            n_resamples=args.n_resamples,
            seed=args.seed + 20 + offset,
            ci=args.ci,
            mape=mape,
            percentage_error=pe,
        )
        summary.insert(0, "endpoint", endpoint)
        summary.insert(1, "unit", unit)
        summary.insert(
            2,
            "relative_metrics_status",
            "defined" if mape else "not_applicable_for_log_scale",
        )
        replicates.insert(0, "endpoint", endpoint)
        summary_frames.append(summary)
        replicate_frames.append(replicates)

    outputs = {
        "tau_summary": args.out_dir / "tau_agreement_bootstrap.csv",
        "tau_replicates": args.out_dir / "tau_agreement_bootstrap_replicates.csv",
    }
    _assert_outputs_absent(list(outputs.values()))
    pd.concat(summary_frames, ignore_index=True).to_csv(
        outputs["tau_summary"], index=False
    )
    pd.concat(replicate_frames, ignore_index=True).to_csv(
        outputs["tau_replicates"], index=False
    )
    return {name: str(path.resolve()) for name, path in outputs.items()}


def run(args: argparse.Namespace) -> None:
    _validate_args(args)
    frame = _prepare_input(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "abp_tau_bootstrap_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)

    outputs: dict[str, str] = {}
    if args.analysis in {"abp", "both"}:
        outputs.update(_run_abp(frame, args))
    if args.analysis in {"tau", "both"}:
        outputs.update(_run_tau(frame, args))

    manifest: dict[str, Any] = {
        "protocol": "nonparametric patient-cluster bootstrap",
        "input": str(args.evaluation_csv.resolve()),
        "split": args.split,
        "analysis": args.analysis,
        "n_resamples": args.n_resamples,
        "ci": f"{args.ci:g}% percentile interval",
        "seed": args.seed,
        "draw_rule": "draw N patient IDs with replacement from N eligible patients",
        "duplication_rule": (
            "A patient drawn k times contributes every eligible paired observation k times."
        ),
        "estimands": {
            "window": "metrics over all duplicated eligible windows",
            "patient_mean": (
                "first average prediction and reference within each selected patient "
                "occurrence, then calculate metrics across patient occurrences"
            ),
        },
        "bland_altman": {
            "ordinary": "bias +/- 1.96 times sample SD of paired differences",
            "repeated_measures": (
                "one-way random-effects method-of-moments decomposition of "
                "within- and between-patient difference variance"
            ),
        },
        "percentage_error": (
            "1.96 times SD of differences divided by the absolute pair mean, times 100"
        ),
        "tau_log_relative_metrics": (
            "MAPE and percentage error are not reported for log(tau), whose reference "
            "can be zero or negative."
        ),
        "abp_waveform_limitation": (
            "abp_mae, abp_rmse, and abp_corr are precomputed window summaries. "
            "They are cluster-bootstrapped as means; time-sample Bland-Altman cannot "
            "be reconstructed from these summary columns."
        ),
        "map_trend": {
            "scope": "adjacent windows within patient and record",
            "max_order_gap": args.trend_max_order_gap,
            "max_time_gap_sec": args.trend_max_time_gap_sec,
            "reference_change_exclusion_mmHg": args.map_change_exclusion_mmhg,
        },
        "outputs": outputs,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for path in [*outputs.values(), str(manifest_path.resolve())]:
        print(f"[saved] {path}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
