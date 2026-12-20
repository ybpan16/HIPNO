#!/usr/bin/env python3
"""Patient-cluster bootstrap for calibrated CO models and prespecified subgroups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from hipno.calibration.analyze_co_validation_robustness_trend import _prepare_df, _trend_pairs
from hipno.evaluation.patient_cluster_bootstrap_metrics import (
    adjacent_pairs,
    bootstrap_agreement,
    bootstrap_trend,
    patient_pair_groups,
    patient_trend_groups,
)


SUBGROUP_COLUMNS = {
    "device": "subgroup_device",
    "age": "subgroup_age",
    "bmi": "subgroup_bmi",
    "map": "subgroup_map",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--models", default="A,B,C,D,E")
    parser.add_argument("--subgroup_models", default="D,E")
    parser.add_argument("--subgroups", default="all,device,age,bmi,map")
    parser.add_argument("--trend_models", default="D,E")
    parser.add_argument("--subject_col", default="subject_id")
    parser.add_argument("--record_col", default="record_id")
    parser.add_argument("--ref_col", default="co_ref_l_min")
    parser.add_argument("--valid_col", default="co_valid_eval")
    parser.add_argument("--device_col", default="co_label_source")
    parser.add_argument("--order_col", default="clean_window_order")
    parser.add_argument("--time_col", default="start")
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--ci", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--trend_exclusion_l_min", type=float, default=0.5)
    parser.add_argument("--trend_max_order_gap", type=float, default=1.0)
    parser.add_argument("--trend_max_time_gap_sec", type=float, default=60.0)
    parser.add_argument("--map_change_exclusion_mmhg", type=float, default=0.0)
    return parser.parse_args()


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
    unique_co_pairs = trend_pairs.loc[:, keys_left].drop_duplicates()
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


def run(args: argparse.Namespace) -> None:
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


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
