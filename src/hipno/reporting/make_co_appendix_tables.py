#!/usr/bin/env python3
"""Format CO subgroup robustness and within-patient trendability appendix tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SUBGROUP_ORDER = ("bmi", "map", "age", "device")
MODELS = ("D", "E")
SUBGROUP_VALUE_ORDER = {
    "bmi": {
        "underweight_<18.5": 0,
        "normal_18.5-24.9": 1,
        "overweight_25-29.9": 2,
        "obese_>=30": 3,
    },
    "map": {
        "hypotension_MAP<65": 0,
        "normal_MAP_65-100": 1,
        "hypertension_MAP>100": 2,
    },
    "age": {"<65": 0, ">=65": 1},
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robustness_csv", type=Path, required=True)
    parser.add_argument("--trendability_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--models", default="D,E")
    parser.add_argument("--trend_exclusion_l_min", type=float, default=0.5)
    return parser.parse_args()


def _models(text: str) -> tuple[str, ...]:
    values = tuple(value.strip() for value in text.split(",") if value.strip())
    if not values:
        raise ValueError("--models must select at least one model.")
    return values


def _fmt(value: object, digits: int = 3, signed: bool = False) -> str:
    number = float(value)
    if not np.isfinite(number):
        return "--"
    return f"{number:{'+' if signed else ''}.{digits}f}"


def _subgroup_label(kind: str, value: str) -> str:
    labels = {
        "underweight_<18.5": "<18.5",
        "normal_18.5-24.9": "18.5-24.9",
        "overweight_25-29.9": "25.0-29.9",
        "obese_>=30": ">=30.0",
        "hypotension_MAP<65": "Window MAP <65",
        "normal_MAP_65-100": "Window MAP 65-100",
        "hypertension_MAP>100": "Window MAP >100",
    }
    return labels.get(value, value)


def _subgroup_table(frame: pd.DataFrame, *, split: str, models: tuple[str, ...]) -> pd.DataFrame:
    required = {
        "split",
        "model",
        "level",
        "subgroup_type",
        "subgroup",
        "n",
        "mae",
        "rmse",
        "bias",
        "percentage_error",
        "pearson",
        "spearman",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Robustness CSV is missing columns: {missing}")
    table = frame.loc[
        frame["split"].astype(str).eq(split)
        & frame["model"].isin(models)
        & frame["level"].astype(str).eq("patient")
        & frame["subgroup_type"].isin(SUBGROUP_ORDER)
        & ~frame["subgroup"].astype(str).str.lower().eq("missing")
    ].copy()
    if table.empty:
        raise ValueError("No requested patient-level subgroup rows were found.")
    model_order = {model: index for index, model in enumerate(models)}
    subgroup_order = {name: index for index, name in enumerate(SUBGROUP_ORDER)}
    table["_model"] = table["model"].map(model_order)
    table["_type"] = table["subgroup_type"].map(subgroup_order)
    table["_value"] = [
        SUBGROUP_VALUE_ORDER.get(str(kind), {}).get(str(value), str(value))
        for kind, value in zip(table["subgroup_type"], table["subgroup"])
    ]
    table = table.sort_values(["_model", "_type", "_value", "subgroup"]).drop(
        columns=["_model", "_type", "_value"]
    )
    table["subgroup_label"] = [
        _subgroup_label(str(kind), str(value))
        for kind, value in zip(table["subgroup_type"], table["subgroup"])
    ]
    return table


def _trend_table(frame: pd.DataFrame, *, split: str, models: tuple[str, ...]) -> pd.DataFrame:
    required = {
        "split",
        "model",
        "subgroup_type",
        "subgroup",
        "n_pairs_all",
        "n_pairs_ref_exclusion",
        "concordance_ref_exclusion",
        "delta_ref_mean_abs_ref_exclusion",
        "delta_pred_mean_abs_ref_exclusion",
        "pearson_delta_ref_exclusion",
        "spearman_delta_ref_exclusion",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Trendability CSV is missing columns: {missing}")
    table = frame.loc[
        frame["split"].astype(str).eq(split)
        & frame["model"].isin(models)
        & frame["subgroup_type"].astype(str).eq("all")
        & frame["subgroup"].astype(str).eq("all")
    ].copy()
    if len(table) != len(models):
        raise ValueError(f"Expected one overall trendability row per model, got {len(table)}")
    model_order = {model: index for index, model in enumerate(models)}
    table["_model"] = table["model"].map(model_order)
    return table.sort_values("_model").drop(columns="_model")


def _subgroup_markdown(table: pd.DataFrame) -> str:
    lines = [
        "| Model | Subgroup | Category | Patients | MAE | RMSE | Bias | PE, % | r | rho |\n",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.model),
                    str(row.subgroup_type).upper(),
                    str(row.subgroup_label).replace("|", r"\|"),
                    f"{int(row.n):,}",
                    _fmt(row.mae),
                    _fmt(row.rmse),
                    _fmt(row.bias, signed=True),
                    _fmt(row.percentage_error, digits=1),
                    _fmt(row.pearson),
                    _fmt(row.spearman),
                ]
            )
            + " |\n"
        )
    lines.append(
        "\nMAP strata are assigned at the window level using observed invasive ABP MAP. "
        "Patient-level metrics within a MAP stratum aggregate only that patient's windows in "
        "the stratum. A patient may therefore enter more than one MAP stratum; MAP <65 does not "
        "mean persistent hypotension or a clinical hypotension diagnosis. Correlations are not "
        "reported for device groups with fewer than three patients.\n"
    )
    return "".join(lines)


def _trend_markdown(table: pd.DataFrame, exclusion: float) -> str:
    lines = [
        f"| Model | All adjacent pairs | Pairs with abs(delta CO ref) >= {exclusion:g} L/min | Concordance, % | Mean abs(delta CO ref) | Mean abs(delta CO pred) | Pearson delta | Spearman delta |\n",
        "|---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.model),
                    f"{int(row.n_pairs_all):,}",
                    f"{int(row.n_pairs_ref_exclusion):,}",
                    _fmt(row.concordance_ref_exclusion, digits=1),
                    _fmt(row.delta_ref_mean_abs_ref_exclusion),
                    _fmt(row.delta_pred_mean_abs_ref_exclusion),
                    _fmt(row.pearson_delta_ref_exclusion),
                    _fmt(row.spearman_delta_ref_exclusion),
                ]
            )
            + " |\n"
        )
    return "".join(lines)


def _write_subgroup_latex(table: pd.DataFrame, path: Path, split: str) -> None:
    lines = [
        r"% Requires \usepackage{booktabs,graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        (
            rf"\caption{{Patient-level CO robustness across prespecified subgroups on the {split} set. "
            r"MAP strata are assigned at the window level using observed invasive ABP MAP. "
            r"Within each MAP stratum, patient-level estimates aggregate only that patient's "
            r"windows in the stratum. Patients may contribute to multiple MAP strata; MAP $<65$ "
            r"does not denote persistent hypotension or a clinical diagnosis. Correlations are "
            r"omitted for device groups with fewer than three patients.}}"
        ),
        r"\label{tab:co_subgroup_robustness}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrrr}",
        r"\toprule",
        r"Model & Subgroup & Category & Patients & MAE & RMSE & Bias & PE (\%) & $r$ & $\rho$ \\",
        r"\midrule",
    ]
    for row in table.itertuples(index=False):
        values = [
            str(row.model),
            str(row.subgroup_type).upper(),
            str(row.subgroup_label).replace(">=", r"$\geq$").replace("<", r"$<$").replace(">", r"$>$"),
            f"{int(row.n):,}",
            _fmt(row.mae),
            _fmt(row.rmse),
            _fmt(row.bias, signed=True),
            _fmt(row.percentage_error, digits=1),
            _fmt(row.pearson),
            _fmt(row.spearman),
        ]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_trend_latex(table: pd.DataFrame, path: Path, split: str, exclusion: float) -> None:
    lines = [
        r"% Requires \usepackage{booktabs}",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        (
            rf"\caption{{Within-patient CO trendability on the {split} set. "
            rf"Concordance retains pairs with $|\Delta CO_{{ref}}| \geq {exclusion:g}$ L/min.}}"
        ),
        r"\label{tab:co_trendability}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Model & All pairs & Eligible pairs & Concordance (\%) & $|\Delta CO_{ref}|$ & $|\Delta CO_{pred}|$ & $r_\Delta$ & $\rho_\Delta$ \\",
        r"\midrule",
    ]
    for row in table.itertuples(index=False):
        values = [
            str(row.model),
            f"{int(row.n_pairs_all):,}",
            f"{int(row.n_pairs_ref_exclusion):,}",
            _fmt(row.concordance_ref_exclusion, digits=1),
            _fmt(row.delta_ref_mean_abs_ref_exclusion),
            _fmt(row.delta_pred_mean_abs_ref_exclusion),
            _fmt(row.pearson_delta_ref_exclusion),
            _fmt(row.spearman_delta_ref_exclusion),
        ]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    models = _models(args.models)
    robustness = pd.read_csv(args.robustness_csv)
    trendability = pd.read_csv(args.trendability_csv)
    subgroup = _subgroup_table(robustness, split=str(args.split), models=models)
    trend = _trend_table(trendability, split=str(args.split), models=models)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "subgroup_csv": args.out_dir / "co_appendix_subgroup_robustness.csv",
        "subgroup_md": args.out_dir / "co_appendix_subgroup_robustness.md",
        "subgroup_tex": args.out_dir / "co_appendix_subgroup_robustness.tex",
        "trend_csv": args.out_dir / "co_appendix_trendability.csv",
        "trend_md": args.out_dir / "co_appendix_trendability.md",
        "trend_tex": args.out_dir / "co_appendix_trendability.tex",
    }
    subgroup.to_csv(paths["subgroup_csv"], index=False)
    paths["subgroup_md"].write_text(_subgroup_markdown(subgroup), encoding="utf-8")
    _write_subgroup_latex(subgroup, paths["subgroup_tex"], str(args.split))
    trend.to_csv(paths["trend_csv"], index=False)
    paths["trend_md"].write_text(
        _trend_markdown(trend, float(args.trend_exclusion_l_min)), encoding="utf-8"
    )
    _write_trend_latex(
        trend,
        paths["trend_tex"],
        str(args.split),
        float(args.trend_exclusion_l_min),
    )
    manifest = {
        "split": str(args.split),
        "models": list(models),
        "subgroup_level": "patient median within subgroup",
        "map_definition": "window-level observed invasive ABP MAP when true_map is available",
        "map_patient_interpretation": (
            "patient medians use only windows in the selected MAP stratum; patients may appear in "
            "multiple strata, and MAP <65 is not persistent hypotension or a diagnosis"
        ),
        "trend_exclusion_l_min": float(args.trend_exclusion_l_min),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    manifest_path = args.out_dir / "co_appendix_tables_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in [*paths.values(), manifest_path]:
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
