#!/usr/bin/env python3
"""Build the manuscript validation/test tables for the ordered CO A-E models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_ORDER = ("A", "B", "C", "D", "E")
MODEL_LABELS = {
    "A": "Core (no U)",
    "B": "+ EHR/body size",
    "C": "+ device/source",
    "D": "+ mean latent U",
    "E": "Patient-level Huber (D features)",
}
MODEL_ESTIMATORS = {
    "A": "Window-level ridge",
    "B": "Window-level ridge",
    "C": "Window-level ridge",
    "D": "Window-level ridge",
    "E": "Patient-median Huber",
}
MODEL_FEATURES = {
    "A": "MAP, PP, HR, tau",
    "B": "A + age, sex, BSA",
    "C": "B + device/source",
    "D": "C + log(U_mean)",
    "E": "Same as D",
}
METRICS = ("n", "mae", "rmse", "bias", "percentage_error", "pearson", "spearman")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def _primary_patient_rows(metrics: pd.DataFrame) -> pd.DataFrame:
    required = {"split", "model", "level", "subgroup", *METRICS}
    missing = sorted(required.difference(metrics.columns))
    if missing:
        raise ValueError(f"Metrics CSV is missing columns: {missing}")

    primary = metrics.loc[
        metrics["model"].isin(MODEL_ORDER)
        & metrics["split"].isin(("validation", "test"))
        & metrics["level"].eq("patient")
        & metrics["subgroup"].astype(str).str.strip().eq("all")
    ].copy()
    counts = primary.groupby(["split", "model"]).size()
    expected = pd.MultiIndex.from_product(
        [("validation", "test"), MODEL_ORDER], names=("split", "model")
    )
    invalid = {key: int(counts.get(key, 0)) for key in expected if int(counts.get(key, 0)) != 1}
    if invalid:
        raise ValueError(f"Expected exactly one primary patient row per split/model, got {invalid}")
    return primary


def _selected_multilevel_rows(metrics: pd.DataFrame) -> pd.DataFrame:
    required = {"split", "model", "level", "subgroup", *METRICS}
    missing = sorted(required.difference(metrics.columns))
    if missing:
        raise ValueError(f"Metrics CSV is missing columns: {missing}")
    selected = metrics.loc[
        metrics["model"].isin(("D", "E"))
        & metrics["split"].isin(("validation", "test"))
        & metrics["level"].isin(("window", "patient"))
        & metrics["subgroup"].astype(str).str.strip().eq("all")
    ].copy()
    expected = pd.MultiIndex.from_product(
        [("validation", "test"), ("D", "E"), ("window", "patient")],
        names=("split", "model", "level"),
    )
    counts = selected.groupby(["split", "model", "level"]).size()
    invalid = {key: int(counts.get(key, 0)) for key in expected if int(counts.get(key, 0)) != 1}
    if invalid:
        raise ValueError(f"Expected one selected-model row per split/model/level, got {invalid}")
    order = {"validation": 0, "test": 1, "D": 0, "E": 1, "window": 0, "patient": 1}
    selected["_split_order"] = selected["split"].map(order)
    selected["_model_order"] = selected["model"].map(order)
    selected["_level_order"] = selected["level"].map(order)
    return selected.sort_values(["_split_order", "_model_order", "_level_order"]).drop(
        columns=["_split_order", "_model_order", "_level_order"]
    )


def _wide_table(primary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model in MODEL_ORDER:
        row: dict[str, object] = {
            "model": model,
            "label": MODEL_LABELS[model],
            "features": MODEL_FEATURES[model],
            "estimator": MODEL_ESTIMATORS[model],
        }
        for split in ("validation", "test"):
            values = primary.loc[(primary["model"] == model) & (primary["split"] == split)].iloc[0]
            for metric in METRICS:
                value = values[metric]
                row[f"{split}_{metric}"] = int(value) if metric == "n" else float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown(table: pd.DataFrame) -> str:
    header = (
        "| Model | Features | Estimator | Val n | Val MAE | Val RMSE | Val bias | Val r | Val rho | "
        "Test n | Test MAE | Test RMSE | Test bias | Test r | Test rho |\n"
    )
    rule = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    lines = [header, rule]
    for row in table.itertuples(index=False):
        values = (
            row.model,
            row.features,
            row.estimator,
            str(row.validation_n),
            f"{row.validation_mae:.3f}",
            f"{row.validation_rmse:.3f}",
            f"{row.validation_bias:+.3f}",
            f"{row.validation_pearson:.3f}",
            f"{row.validation_spearman:.3f}",
            str(row.test_n),
            f"{row.test_mae:.3f}",
            f"{row.test_rmse:.3f}",
            f"{row.test_bias:+.3f}",
            f"{row.test_pearson:.3f}",
            f"{row.test_spearman:.3f}",
        )
        lines.append("| " + " | ".join(values) + " |\n")
    return "".join(lines)


def _multilevel_markdown(table: pd.DataFrame) -> str:
    lines = [
        "| Model | Split | Level | n | MAE | RMSE | Bias | Percentage error, % | r | rho |\n",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.model),
                    str(row.split).capitalize(),
                    str(row.level).capitalize(),
                    f"{int(row.n):,}",
                    f"{float(row.mae):.3f}",
                    f"{float(row.rmse):.3f}",
                    f"{float(row.bias):+.3f}",
                    f"{float(row.percentage_error):.1f}",
                    f"{float(row.pearson):.3f}",
                    f"{float(row.spearman):.3f}",
                ]
            )
            + " |\n"
        )
    return "".join(lines)


def main() -> None:
    args = _parse_args()
    metrics_path = Path(args.metrics_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(metrics_path)
    primary = _primary_patient_rows(metrics)
    selected = _selected_multilevel_rows(metrics)
    table = _wide_table(primary)
    numeric_columns = [column for column in table.columns if column.endswith(tuple(METRICS))]
    if not np.isfinite(table[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("The A-E patient table contains non-finite metrics.")

    csv_path = out_dir / "co_calibration_abcde_patient_table.csv"
    md_path = out_dir / "co_calibration_abcde_patient_table.md"
    table.to_csv(csv_path, index=False)
    md_path.write_text(_markdown(table), encoding="utf-8")
    selected_csv_path = out_dir / "co_calibration_de_multilevel_table.csv"
    selected_md_path = out_dir / "co_calibration_de_multilevel_table.md"
    selected.loc[:, ["model", "split", "level", *METRICS]].to_csv(selected_csv_path, index=False)
    selected_md_path.write_text(_multilevel_markdown(selected), encoding="utf-8")
    print(f"[saved] {csv_path}")
    print(f"[saved] {md_path}")
    print(f"[saved] {selected_csv_path}")
    print(f"[saved] {selected_md_path}")


if __name__ == "__main__":
    main()
