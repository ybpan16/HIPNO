#!/usr/bin/env python3
"""Build CO manuscript tables from the canonical bootstrap summaries.

This module is reporting-only. It does not fit a calibrator, recompute a
prediction, or rerun a bootstrap. The input CSV files must be outputs of
``hipno.calibration.paper_co_calibration``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from hipno.calibration.paper_co_calibration import (
    MODEL_DESCRIPTIONS,
    MODEL_ORDER,
)
from hipno.evaluation.paper_eval_shared import require_columns


BOOTSTRAP_RESAMPLES = 2000
MAIN_MODELS = tuple(MODEL_ORDER)
DE_MODELS = ("D", "E")
SUBGROUP_TYPES = ("device", "age", "bmi", "map")

AGREEMENT_ID_COLUMNS = (
    "split",
    "model",
    "subgroup_type",
    "subgroup",
    "estimand_level",
)

CORE_AGREEMENT_METRICS = (
    "mae",
    "rmse",
    "mape_pct",
    "bias",
    "lower_loa",
    "upper_loa",
    "percentage_error_pct",
    "pearson_r",
    "spearman_rho",
)

REPEATED_METRICS = (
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
    "lower_loa_change",
    "upper_loa_change",
    "pearson_r_change",
    "spearman_rho_change",
    "directional_consistency_all_pct",
    "directional_consistency_exclusion_pct",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agreement_csv", type=Path, required=True)
    parser.add_argument("--trend_csv", type=Path, required=True)
    parser.add_argument("--device_delay_csv", type=Path)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--split", default="test")
    return parser.parse_args()


def _metric_columns(metrics: Iterable[str]) -> list[str]:
    columns: list[str] = []
    for metric in metrics:
        columns.extend((metric, f"{metric}_ci_low", f"{metric}_ci_high"))
    return columns


def _read_csv(path: Path, *, required: Iterable[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    require_columns(frame, required, str(path))
    return frame


def _assert_unique(frame: pd.DataFrame, columns: list[str], source: str) -> None:
    duplicated = frame.duplicated(columns, keep=False)
    if bool(duplicated.any()):
        examples = frame.loc[duplicated, columns].head(10).to_dict("records")
        raise ValueError(f"{source} contains duplicate table rows: {examples}")


def _require_complete_bootstrap(frame: pd.DataFrame, source: str) -> None:
    if frame.empty:
        raise ValueError(f"{source} is empty.")
    status = frame["bootstrap_status"].astype(str)
    if bool(status.ne("complete").any()):
        bad = sorted(status.loc[status.ne("complete")].unique().tolist())
        raise ValueError(f"{source} contains incomplete bootstrap rows: {bad}")
    resamples = pd.to_numeric(frame["n_resamples"], errors="coerce")
    if bool(resamples.ne(BOOTSTRAP_RESAMPLES).any()):
        values = sorted(resamples.dropna().unique().tolist())
        raise ValueError(
            f"{source} must contain exactly {BOOTSTRAP_RESAMPLES} resamples; got {values}."
        )


def _require_models(
    frame: pd.DataFrame, expected: tuple[str, ...], source: str
) -> pd.DataFrame:
    observed = frame["model"].astype(str).tolist()
    if set(observed) != set(expected) or len(observed) != len(expected):
        raise ValueError(
            f"{source} requires models {list(expected)} exactly once; got {observed}."
        )
    order = {model: index for index, model in enumerate(expected)}
    return frame.assign(
        _model_order=frame["model"].astype(str).map(order)
    ).sort_values("_model_order").drop(columns="_model_order").reset_index(drop=True)


def _add_model_description(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output.insert(
        output.columns.get_loc("model") + 1,
        "model_definition",
        output["model"].astype(str).map(MODEL_DESCRIPTIONS),
    )
    if bool(output["model_definition"].isna().any()):
        raise ValueError("Unknown CO model encountered while adding descriptions.")
    return output


def _write_table(frame: pd.DataFrame, stem: Path) -> dict[str, str]:
    csv_path = stem.with_suffix(".csv")
    tex_path = stem.with_suffix(".tex")
    frame.to_csv(csv_path, index=False)
    tex_path.write_text(
        frame.to_latex(index=False, escape=True, float_format="%.4f"),
        encoding="utf-8",
    )
    return {"csv": str(csv_path.resolve()), "tex": str(tex_path.resolve())}


def _main_model_table(agreement: pd.DataFrame, split: str) -> pd.DataFrame:
    selected = agreement.loc[
        agreement["split"].astype(str).eq(split)
        & agreement["subgroup_type"].astype(str).eq("all")
        & agreement["subgroup"].astype(str).eq("all")
        & agreement["estimand_level"].astype(str).eq("patient_mean")
        & agreement["model"].astype(str).isin(MAIN_MODELS)
    ].copy()
    _assert_unique(selected, list(AGREEMENT_ID_COLUMNS), "CO main model table")
    selected = _require_models(selected, MAIN_MODELS, "CO main model table")
    _require_complete_bootstrap(selected, "CO main model table")
    columns = [
        "split",
        "model",
        "n_patients",
        "n_observations",
        *_metric_columns(CORE_AGREEMENT_METRICS),
    ]
    return _add_model_description(selected.loc[:, columns])


def _repeated_agreement_table(
    agreement: pd.DataFrame, split: str
) -> pd.DataFrame:
    selected = agreement.loc[
        agreement["split"].astype(str).eq(split)
        & agreement["subgroup_type"].astype(str).eq("all")
        & agreement["subgroup"].astype(str).eq("all")
        & agreement["estimand_level"].astype(str).eq("window")
        & agreement["model"].astype(str).isin(DE_MODELS)
    ].copy()
    _assert_unique(selected, list(AGREEMENT_ID_COLUMNS), "CO repeated agreement table")
    selected = _require_models(selected, DE_MODELS, "CO repeated agreement table")
    _require_complete_bootstrap(selected, "CO repeated agreement table")
    columns = [
        "split",
        "model",
        "n_patients",
        "n_observations",
        *_metric_columns(
            (
                "mae",
                "rmse",
                "mape_pct",
                "bias",
                *REPEATED_METRICS,
                "pearson_r",
                "spearman_rho",
            )
        ),
    ]
    return _add_model_description(selected.loc[:, columns])


def _subgroup_table(agreement: pd.DataFrame, split: str) -> pd.DataFrame:
    selected = agreement.loc[
        agreement["split"].astype(str).eq(split)
        & agreement["model"].astype(str).isin(DE_MODELS)
        & agreement["subgroup_type"].astype(str).isin(SUBGROUP_TYPES)
        & agreement["estimand_level"].astype(str).eq("patient_mean")
    ].copy()
    if selected.empty:
        raise ValueError("CO subgroup table has no eligible rows.")
    missing_types = sorted(
        set(SUBGROUP_TYPES).difference(selected["subgroup_type"].astype(str).unique())
    )
    if missing_types:
        raise ValueError(f"CO subgroup table is missing subgroup types: {missing_types}")
    _assert_unique(selected, list(AGREEMENT_ID_COLUMNS), "CO subgroup table")
    selected["_model_order"] = selected["model"].astype(str).map(
        {model: index for index, model in enumerate(DE_MODELS)}
    )
    selected["_subgroup_order"] = selected["subgroup_type"].astype(str).map(
        {name: index for index, name in enumerate(SUBGROUP_TYPES)}
    )
    selected = selected.sort_values(
        ["_model_order", "_subgroup_order", "subgroup"]
    ).drop(columns=["_model_order", "_subgroup_order"])
    columns = [
        "split",
        "model",
        "subgroup_type",
        "subgroup",
        "n_patients",
        "n_observations",
        "n_resamples",
        "bootstrap_status",
        *_metric_columns(CORE_AGREEMENT_METRICS),
    ]
    return _add_model_description(selected.loc[:, columns].reset_index(drop=True))


def _trend_table(trend: pd.DataFrame, split: str) -> pd.DataFrame:
    selected = trend.loc[
        trend["split"].astype(str).eq(split)
        & trend["subgroup_type"].astype(str).eq("all")
        & trend["subgroup"].astype(str).eq("all")
        & trend["model"].astype(str).isin(DE_MODELS)
    ].copy()
    _assert_unique(
        selected,
        ["split", "model", "subgroup_type", "subgroup"],
        "CO trend table",
    )
    selected = _require_models(selected, DE_MODELS, "CO trend table")
    _require_complete_bootstrap(selected, "CO trend table")
    columns = [
        "split",
        "model",
        "n_patients",
        "n_pairs_all",
        "n_pairs_exclusion",
        *_metric_columns(TREND_METRICS),
    ]
    return _add_model_description(selected.loc[:, columns])


def run(args: argparse.Namespace) -> None:
    agreement_required = [
        *AGREEMENT_ID_COLUMNS,
        "n_patients",
        "n_observations",
        "n_resamples",
        "bootstrap_status",
        *_metric_columns((*CORE_AGREEMENT_METRICS, *REPEATED_METRICS)),
    ]
    trend_required = [
        "split",
        "model",
        "subgroup_type",
        "subgroup",
        "n_patients",
        "n_pairs_all",
        "n_pairs_exclusion",
        "n_resamples",
        "bootstrap_status",
        *_metric_columns(TREND_METRICS),
    ]
    agreement = _read_csv(args.agreement_csv, required=agreement_required)
    trend = _read_csv(args.trend_csv, required=trend_required)
    _assert_unique(agreement, list(AGREEMENT_ID_COLUMNS), str(args.agreement_csv))
    _assert_unique(
        trend,
        ["split", "model", "subgroup_type", "subgroup"],
        str(args.trend_csv),
    )

    args.out_dir.mkdir(parents=True, exist_ok=False)
    outputs: dict[str, object] = {}
    outputs["main_models"] = _write_table(
        _main_model_table(agreement, args.split),
        args.out_dir / "co_main_models",
    )
    outputs["repeated_agreement"] = _write_table(
        _repeated_agreement_table(agreement, args.split),
        args.out_dir / "co_repeated_agreement",
    )
    outputs["subgroups"] = _write_table(
        _subgroup_table(agreement, args.split),
        args.out_dir / "co_appendix_subgroups",
    )
    outputs["trend"] = _write_table(
        _trend_table(trend, args.split),
        args.out_dir / "co_appendix_trend",
    )

    if args.device_delay_csv is not None:
        device_required = (
            "device",
            "delay_sec",
            "analysis_cohort",
            "model",
            "estimand_level",
            "n_patients",
            "n_observations",
            "n_resamples",
            "bootstrap_status",
            *_metric_columns(
                (
                    "mae",
                    "rmse",
                    "mape_pct",
                    "bias",
                    "repeated_lower_loa",
                    "repeated_upper_loa",
                    "repeated_percentage_error_pct",
                    "pearson_r",
                    "spearman_rho",
                )
            ),
        )
        device = _read_csv(args.device_delay_csv, required=device_required)
        device = device.loc[device["model"].astype(str).isin(DE_MODELS)].copy()
        if device.empty:
            raise ValueError("Device-delay table contains no Model D/E rows.")
        _assert_unique(
            device,
            [
                "device",
                "delay_sec",
                "analysis_cohort",
                "model",
                "estimand_level",
            ],
            "CO device-delay table",
        )
        outputs["device_delay"] = _write_table(
            device.reset_index(drop=True),
            args.out_dir / "co_appendix_device_delay",
        )

    manifest = {
        "reporting_only": True,
        "split": args.split,
        "bootstrap_resamples_required_for_main_tables": BOOTSTRAP_RESAMPLES,
        "agreement_input": str(args.agreement_csv.resolve()),
        "trend_input": str(args.trend_csv.resolve()),
        "device_delay_input": (
            str(args.device_delay_csv.resolve())
            if args.device_delay_csv is not None
            else None
        ),
        "outputs": outputs,
    }
    manifest_path = args.out_dir / "co_tables_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {manifest_path}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
