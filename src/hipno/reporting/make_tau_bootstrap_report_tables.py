#!/usr/bin/env python3
"""Build revised manuscript tau tables or historical bootstrap reports."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata


SUPPORT_SUBSETS = (
    ("All", None, None),
    ("tau >= 0.32 s", 0.32, None),
    ("0.32 <= tau <= 2.20 s", 0.32, 2.20),
    ("0.35 <= tau <= 2.20 s", 0.35, 2.20),
    ("0.40 <= tau <= 1.50 s", 0.40, 1.50),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--historical-report", action="store_true",
                        help="Generate the historical diagnostic tables for the frozen paper run.")
    parser.add_argument("--prior_split", default="training")
    parser.add_argument("--splits", default="validation,test")
    parser.add_argument("--n_resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int,
                        help="Bootstrap seed (paper 20260741; historical report 20260717).")
    parser.add_argument("--ci", type=float, default=95.0)
    return parser.parse_args()


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "t", "yes", "y"})


def _load_window(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        usecols=["subject_id", "tau_valid_eval", "tau_pred", "log_tau_pred", "tau_obs", "tau_obs_log"],
    )
    frame = frame.loc[_as_bool(frame["tau_valid_eval"])].copy()
    numeric = ["tau_pred", "log_tau_pred", "tau_obs", "tau_obs_log"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    finite = np.isfinite(frame[numeric].to_numpy(dtype=float)).all(axis=1)
    return frame.loc[finite].reset_index(drop=True)


def _aggregate_valid_windows(window: pd.DataFrame, aggregation: str) -> pd.DataFrame:
    if aggregation not in {"mean", "median"}:
        raise ValueError(f"Unknown patient aggregation: {aggregation}")
    grouped = window.groupby("subject_id", as_index=False)
    if aggregation == "mean":
        patient = grouped.agg(
            tau_pred=("tau_pred", "mean"),
            tau_obs=("tau_obs", "mean"),
            log_tau_pred=("log_tau_pred", "mean"),
            tau_obs_log=("tau_obs_log", "mean"),
            n_windows=("tau_obs_log", "size"),
        )
    else:
        patient = grouped.agg(
            tau_pred=("tau_pred", "median"),
            tau_obs=("tau_obs", "median"),
            log_tau_pred=("log_tau_pred", "median"),
            tau_obs_log=("tau_obs_log", "median"),
            n_windows=("tau_obs_log", "size"),
        )
    return patient


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or float(np.std(x)) <= 0.0 or float(np.std(y)) <= 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    return _pearson(rankdata(x, method="average"), rankdata(y, method="average"))


def _bootstrap_indices(n: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    if n < 3:
        raise ValueError(f"At least three patients are required, got {n}.")
    return rng.integers(0, n, size=(int(n_resamples), n), endpoint=False)


def _bootstrap_pearson(x: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
    xb = x[indices]
    yb = y[indices]
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    numerator = np.sum(xc * yc, axis=1)
    denominator = np.sqrt(np.sum(xc * xc, axis=1) * np.sum(yc * yc, axis=1))
    return np.divide(
        numerator,
        denominator,
        out=np.full(indices.shape[0], np.nan, dtype=float),
        where=denominator > 0.0,
    )


def _bootstrap_spearman(x: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
    values = np.empty(indices.shape[0], dtype=float)
    for i, sample in enumerate(indices):
        values[i] = _spearman(x[sample], y[sample])
    return values


def _interval(values: np.ndarray, ci: float) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    alpha = (100.0 - float(ci)) / 2.0
    low, high = np.percentile(values, [alpha, 100.0 - alpha])
    return float(low), float(high)


def _summary(estimate: float, bootstrap: np.ndarray, ci: float) -> dict[str, float]:
    low, high = _interval(bootstrap, ci)
    return {"estimate": float(estimate), "ci_low": low, "ci_high": high}


def _log_metric_bundle(
    pred: np.ndarray,
    ref: np.ndarray,
    prior: float,
    indices: np.ndarray,
    ci: float,
) -> dict[str, dict[str, float]]:
    error = pred - ref
    prior_error = float(prior) - ref
    model_mae_boot = np.mean(np.abs(error)[indices], axis=1)
    prior_mae_boot = np.mean(np.abs(prior_error)[indices], axis=1)
    model_rmse_boot = np.sqrt(np.mean(np.square(error)[indices], axis=1))
    prior_rmse_boot = np.sqrt(np.mean(np.square(prior_error)[indices], axis=1))
    bias_boot = np.mean(error[indices], axis=1)
    pearson_boot = _bootstrap_pearson(pred, ref, indices)
    spearman_boot = _bootstrap_spearman(pred, ref, indices)
    delta_boot = model_mae_boot - prior_mae_boot
    reduction_boot = 100.0 * (1.0 - model_mae_boot / prior_mae_boot)
    model_mae = float(np.mean(np.abs(error)))
    prior_mae = float(np.mean(np.abs(prior_error)))
    return {
        "model_mae": _summary(model_mae, model_mae_boot, ci),
        "prior_mae": _summary(prior_mae, prior_mae_boot, ci),
        "model_rmse": _summary(float(np.sqrt(np.mean(np.square(error)))), model_rmse_boot, ci),
        "prior_rmse": _summary(float(np.sqrt(np.mean(np.square(prior_error)))), prior_rmse_boot, ci),
        "delta_mae": _summary(model_mae - prior_mae, delta_boot, ci),
        "reduction_pct": _summary(100.0 * (1.0 - model_mae / prior_mae), reduction_boot, ci),
        "bias": _summary(float(np.mean(error)), bias_boot, ci),
        "pearson": _summary(_pearson(pred, ref), pearson_boot, ci),
        "spearman": _summary(_spearman(pred, ref), spearman_boot, ci),
    }


def _raw_tau_metric_bundle(
    pred: np.ndarray,
    ref: np.ndarray,
    prior: float,
    indices: np.ndarray,
    ci: float,
) -> dict[str, dict[str, float]]:
    model_error = np.abs(pred - ref)
    prior_error = np.abs(float(prior) - ref)
    model_boot = np.mean(model_error[indices], axis=1)
    prior_boot = np.mean(prior_error[indices], axis=1)
    model_squared_error = np.square(pred - ref)
    prior_squared_error = np.square(float(prior) - ref)
    return {
        "model_mae": _summary(float(np.mean(model_error)), model_boot, ci),
        "prior_mae": _summary(float(np.mean(prior_error)), prior_boot, ci),
        "model_rmse": _summary(
            float(np.sqrt(np.mean(model_squared_error))),
            np.sqrt(np.mean(model_squared_error[indices], axis=1)),
            ci,
        ),
        "prior_rmse": _summary(
            float(np.sqrt(np.mean(prior_squared_error))),
            np.sqrt(np.mean(prior_squared_error[indices], axis=1)),
            ci,
        ),
    }


def _put_metric(row: dict[str, Any], prefix: str, values: dict[str, float]) -> None:
    row[prefix] = values["estimate"]
    row[f"{prefix}_ci_low"] = values["ci_low"]
    row[f"{prefix}_ci_high"] = values["ci_high"]


def _main_rows(
    eval_dir: Path,
    splits: list[str],
    patient_log_prior: float,
    n_resamples: int,
    rng: np.random.Generator,
    ci: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    prior_tau = float(np.exp(patient_log_prior))
    for split in splits:
        window = _load_window(eval_dir / split / "window_metrics.csv")
        patient = _aggregate_valid_windows(window, "mean")
        pred_log = patient["log_tau_pred"].to_numpy(float)
        ref_log = patient["tau_obs_log"].to_numpy(float)
        pred_tau = patient["tau_pred"].to_numpy(float)
        ref_tau = patient["tau_obs"].to_numpy(float)
        indices = _bootstrap_indices(len(patient), n_resamples, rng)
        log_metrics = _log_metric_bundle(pred_log, ref_log, patient_log_prior, indices, ci)
        raw_metrics = _raw_tau_metric_bundle(pred_tau, ref_tau, prior_tau, indices, ci)
        common = {
            "split": split,
            "n_windows": int(patient["n_windows"].sum()),
            "n_patients": int(len(patient)),
        }
        prior_row = {**common, "method": "Training median prior"}
        _put_metric(prior_row, "tau_mae_sec", raw_metrics["prior_mae"])
        _put_metric(prior_row, "tau_rmse_sec", raw_metrics["prior_rmse"])
        _put_metric(prior_row, "log_tau_mae", log_metrics["prior_mae"])
        _put_metric(prior_row, "log_tau_rmse", log_metrics["prior_rmse"])
        prior_row.update(
            {
                "delta_log_tau_mae": np.nan,
                "delta_log_tau_mae_ci_low": np.nan,
                "delta_log_tau_mae_ci_high": np.nan,
                "relative_reduction_pct": np.nan,
                "relative_reduction_pct_ci_low": np.nan,
                "relative_reduction_pct_ci_high": np.nan,
                "log_tau_bias": float(patient_log_prior - np.mean(ref_log)),
                "log_tau_bias_ci_low": _interval(np.mean((patient_log_prior - ref_log)[indices], axis=1), ci)[0],
                "log_tau_bias_ci_high": _interval(np.mean((patient_log_prior - ref_log)[indices], axis=1), ci)[1],
                "pearson_r": np.nan,
                "pearson_r_ci_low": np.nan,
                "pearson_r_ci_high": np.nan,
                "spearman_rho": np.nan,
                "spearman_rho_ci_low": np.nan,
                "spearman_rho_ci_high": np.nan,
            }
        )
        rows.append(prior_row)

        model_row = {**common, "method": "Ours"}
        _put_metric(model_row, "tau_mae_sec", raw_metrics["model_mae"])
        _put_metric(model_row, "tau_rmse_sec", raw_metrics["model_rmse"])
        _put_metric(model_row, "log_tau_mae", log_metrics["model_mae"])
        _put_metric(model_row, "log_tau_rmse", log_metrics["model_rmse"])
        _put_metric(model_row, "delta_log_tau_mae", log_metrics["delta_mae"])
        _put_metric(model_row, "relative_reduction_pct", log_metrics["reduction_pct"])
        _put_metric(model_row, "log_tau_bias", log_metrics["bias"])
        _put_metric(model_row, "pearson_r", log_metrics["pearson"])
        _put_metric(model_row, "spearman_rho", log_metrics["spearman"])
        rows.append(model_row)
    return pd.DataFrame(rows)


def _patient_subset(window: pd.DataFrame, lower: float | None, upper: float | None) -> pd.DataFrame:
    mask = np.ones(len(window), dtype=bool)
    tau = window["tau_obs"].to_numpy(float)
    if lower is not None:
        mask &= tau >= float(lower)
    if upper is not None:
        mask &= tau <= float(upper)
    subset = window.loc[mask].copy()
    return _aggregate_valid_windows(subset, "mean")


def _support_rows(
    eval_dir: Path,
    splits: list[str],
    patient_log_prior: float,
    n_resamples: int,
    rng: np.random.Generator,
    ci: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for split in splits:
        window = _load_window(eval_dir / split / "window_metrics.csv")
        for label, lower, upper in SUPPORT_SUBSETS:
            patient = _patient_subset(window, lower, upper)
            pred = patient["log_tau_pred"].to_numpy(float)
            ref = patient["tau_obs_log"].to_numpy(float)
            indices = _bootstrap_indices(len(patient), n_resamples, rng)
            metrics = _log_metric_bundle(pred, ref, patient_log_prior, indices, ci)
            row: dict[str, Any] = {
                "split": split,
                "subset": label,
                "n_windows": int(patient["n_windows"].sum()),
                "n_patients": int(len(patient)),
            }
            _put_metric(row, "prior_log_tau_mae", metrics["prior_mae"])
            _put_metric(row, "model_log_tau_mae", metrics["model_mae"])
            _put_metric(row, "delta_log_tau_mae", metrics["delta_mae"])
            _put_metric(row, "relative_reduction_pct", metrics["reduction_pct"])
            _put_metric(row, "log_tau_bias", metrics["bias"])
            _put_metric(row, "pearson_r", metrics["pearson"])
            _put_metric(row, "spearman_rho", metrics["spearman"])
            rows.append(row)
    return pd.DataFrame(rows)


def _aggregation_rows(
    eval_dir: Path,
    prior_window: pd.DataFrame,
    splits: list[str],
    n_resamples: int,
    rng: np.random.Generator,
    ci: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    specs = (("Patient mean", "mean"), ("Patient median", "median"))
    priors = {
        label: float(_aggregate_valid_windows(prior_window, aggregation)["tau_obs_log"].median())
        for label, aggregation in specs
    }
    rows: list[dict[str, Any]] = []
    for split in splits:
        window = _load_window(eval_dir / split / "window_metrics.csv")
        for label, aggregation in specs:
            patient = _aggregate_valid_windows(window, aggregation)
            pred = patient["log_tau_pred"].to_numpy(float)
            ref = patient["tau_obs_log"].to_numpy(float)
            indices = _bootstrap_indices(len(patient), n_resamples, rng)
            metrics = _log_metric_bundle(pred, ref, priors[label], indices, ci)
            row: dict[str, Any] = {
                "split": split,
                "aggregation": label,
                "n_windows": int(patient["n_windows"].sum()),
                "n_patients": int(len(patient)),
            }
            _put_metric(row, "prior_log_tau_mae", metrics["prior_mae"])
            _put_metric(row, "model_log_tau_mae", metrics["model_mae"])
            _put_metric(row, "delta_log_tau_mae", metrics["delta_mae"])
            _put_metric(row, "relative_reduction_pct", metrics["reduction_pct"])
            _put_metric(row, "pearson_r", metrics["pearson"])
            _put_metric(row, "spearman_rho", metrics["spearman"])
            rows.append(row)
    return pd.DataFrame(rows), priors


def _fmt_ci(row: pd.Series, name: str, digits: int = 3, signed: bool = False) -> str:
    value = row[name]
    if not np.isfinite(value):
        return "--"
    pattern = f"{{:{'+' if signed else ''}.{digits}f}}"
    return (
        f"{pattern.format(value)} "
        f"[{pattern.format(row[f'{name}_ci_low'])}, {pattern.format(row[f'{name}_ci_high'])}]"
    )


def _main_markdown(table: pd.DataFrame) -> str:
    lines = [
        "| Split | Method | Windows | Patients | Tau MAE, s (95% CI) | Tau RMSE, s (95% CI) | Log-tau MAE (95% CI) | Log-tau RMSE (95% CI) | Delta vs prior (95% CI) | Log-tau bias (95% CI) | r (95% CI) | rho (95% CI) |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["split"]).capitalize(),
                    str(row["method"]),
                    f"{int(row['n_windows']):,}",
                    f"{int(row['n_patients']):,}",
                    _fmt_ci(row, "tau_mae_sec"),
                    _fmt_ci(row, "tau_rmse_sec"),
                    _fmt_ci(row, "log_tau_mae"),
                    _fmt_ci(row, "log_tau_rmse"),
                    _fmt_ci(row, "delta_log_tau_mae", signed=True),
                    _fmt_ci(row, "log_tau_bias", signed=True),
                    _fmt_ci(row, "pearson_r"),
                    _fmt_ci(row, "spearman_rho"),
                ]
            )
            + " |\n"
        )
    return "".join(lines)


def _main_test_markdown(table: pd.DataFrame) -> str:
    lines = [
        "| Method | Tau MAE, s (95% CI) | Tau RMSE, s (95% CI) | Log-tau MAE (95% CI) | Log-tau RMSE (95% CI) | Delta vs prior (95% CI) | Log-tau bias (95% CI) | r (95% CI) | rho (95% CI) |\n",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    _fmt_ci(row, "tau_mae_sec"),
                    _fmt_ci(row, "tau_rmse_sec"),
                    _fmt_ci(row, "log_tau_mae"),
                    _fmt_ci(row, "log_tau_rmse"),
                    _fmt_ci(row, "delta_log_tau_mae", signed=True),
                    _fmt_ci(row, "log_tau_bias", signed=True),
                    _fmt_ci(row, "pearson_r"),
                    _fmt_ci(row, "spearman_rho"),
                ]
            )
            + " |\n"
        )
    return "".join(lines)


def _sensitivity_markdown(support: pd.DataFrame, aggregation: pd.DataFrame) -> str:
    lines = [
        "## A. Target support\n\n",
        "| Split | Subset | Windows | Patients | Prior log-MAE (95% CI) | Model log-MAE (95% CI) | Delta (95% CI) | Bias (95% CI) | r (95% CI) | rho (95% CI) |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for _, row in support.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["split"]).capitalize(),
                    str(row["subset"]),
                    f"{int(row['n_windows']):,}",
                    f"{int(row['n_patients']):,}",
                    _fmt_ci(row, "prior_log_tau_mae"),
                    _fmt_ci(row, "model_log_tau_mae"),
                    _fmt_ci(row, "delta_log_tau_mae", signed=True),
                    _fmt_ci(row, "log_tau_bias", signed=True),
                    _fmt_ci(row, "pearson_r"),
                    _fmt_ci(row, "spearman_rho"),
                ]
            )
            + " |\n"
        )
    lines.extend(
        [
            "\n## B. Patient aggregation\n\n",
            "| Split | Aggregation | Windows | Patients | Prior log-MAE (95% CI) | Model log-MAE (95% CI) | Delta (95% CI) | r (95% CI) | rho (95% CI) |\n",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|\n",
        ]
    )
    for _, row in aggregation.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["split"]).capitalize(),
                    str(row["aggregation"]),
                    f"{int(row['n_windows']):,}",
                    f"{int(row['n_patients']):,}",
                    _fmt_ci(row, "prior_log_tau_mae"),
                    _fmt_ci(row, "model_log_tau_mae"),
                    _fmt_ci(row, "delta_log_tau_mae", signed=True),
                    _fmt_ci(row, "pearson_r"),
                    _fmt_ci(row, "spearman_rho"),
                ]
            )
            + " |\n"
        )
    return "".join(lines)


def _write_latex_main(table: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    lines = [
        r"% Requires \usepackage{booktabs,graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrcccccccc}",
        r"\toprule",
        r"Split & Method & Windows & Patients & $\tau$ MAE (s) & $\tau$ RMSE (s) & $\log\tau$ MAE & $\log\tau$ RMSE & $\Delta$ vs prior & $\log\tau$ bias & $r$ & $\rho$ \\",
        r"\midrule",
    ]
    for _, row in table.iterrows():
        values = [
            str(row["split"]).capitalize(),
            str(row["method"]),
            f"{int(row['n_windows']):,}",
            f"{int(row['n_patients']):,}",
            _fmt_ci(row, "tau_mae_sec"),
            _fmt_ci(row, "tau_rmse_sec"),
            _fmt_ci(row, "log_tau_mae"),
            _fmt_ci(row, "log_tau_rmse"),
            _fmt_ci(row, "delta_log_tau_mae", signed=True),
            _fmt_ci(row, "log_tau_bias", signed=True),
            _fmt_ci(row, "pearson_r"),
            _fmt_ci(row, "spearman_rho"),
        ]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_latex_main_test(table: pd.DataFrame, path: Path) -> None:
    n_windows = int(table["n_windows"].iloc[0])
    n_patients = int(table["n_patients"].iloc[0])
    lines = [
        r"% Requires \usepackage{booktabs,graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Patient-level $\tau$ agreement on the independent test set "
            rf"({n_windows:,} valid windows; {n_patients:,} patients). The population prior is fixed "
            r"from the training split. Valid windows are averaged within patient before evaluation; "
            r"$r$ and $\rho$ are computed for $\log\tau$. Intervals are 95\% percentile "
            r"patient-bootstrap confidence intervals.}"
        ),
        r"\label{tab:tau_main_test_bootstrap}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & $\tau$ MAE (s) & $\tau$ RMSE (s) & $\log\tau$ MAE & $\log\tau$ RMSE & $\Delta$ vs prior & $\log\tau$ bias & $r$ & $\rho$ \\",
        r"\midrule",
    ]
    for _, row in table.iterrows():
        values = [
            str(row["method"]),
            _fmt_ci(row, "tau_mae_sec"),
            _fmt_ci(row, "tau_rmse_sec"),
            _fmt_ci(row, "log_tau_mae"),
            _fmt_ci(row, "log_tau_rmse"),
            _fmt_ci(row, "delta_log_tau_mae", signed=True),
            _fmt_ci(row, "log_tau_bias", signed=True),
            _fmt_ci(row, "pearson_r"),
            _fmt_ci(row, "spearman_rho"),
        ]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_latex_sensitivity(support: pd.DataFrame, aggregation: pd.DataFrame, path: Path) -> None:
    subset_labels = {
        "All": "All",
        "tau >= 0.32 s": r"$\tau \geq 0.32$ s",
        "0.32 <= tau <= 2.20 s": r"$0.32 \leq \tau \leq 2.20$ s",
        "0.35 <= tau <= 2.20 s": r"$0.35 \leq \tau \leq 2.20$ s",
        "0.40 <= tau <= 1.50 s": r"$0.40 \leq \tau \leq 1.50$ s",
    }
    lines = [
        r"% Requires \usepackage{booktabs,graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Sensitivity of patient-level $\tau$ agreement to target support and within-patient aggregation. Within each target subset, qualifying windows are aggregated within patient before evaluation; $r$ and $\rho$ are computed for $\log\tau$. Intervals are 95\% percentile patient-bootstrap confidence intervals.}",
        r"\label{tab:tau_sensitivity_bootstrap}",
        r"\textbf{A. Target support}\\[2pt]",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrcccccc}",
        r"\toprule",
        r"Split & Target subset & Windows & Patients & Prior $\log\tau$ MAE & Model $\log\tau$ MAE & $\Delta$ & Bias & $r$ & $\rho$ \\",
        r"\midrule",
    ]
    for _, row in support.iterrows():
        values = [
            str(row["split"]).capitalize(),
            subset_labels[str(row["subset"])],
            f"{int(row['n_windows']):,}",
            f"{int(row['n_patients']):,}",
            _fmt_ci(row, "prior_log_tau_mae"),
            _fmt_ci(row, "model_log_tau_mae"),
            _fmt_ci(row, "delta_log_tau_mae", signed=True),
            _fmt_ci(row, "log_tau_bias", signed=True),
            _fmt_ci(row, "pearson_r"),
            _fmt_ci(row, "spearman_rho"),
        ]
        lines.append(" & ".join(values) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{6pt}",
            r"\textbf{B. Within-patient aggregation}\\[2pt]",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llrrccccc}",
            r"\toprule",
            r"Split & Aggregation & Windows & Patients & Prior $\log\tau$ MAE & Model $\log\tau$ MAE & $\Delta$ & $r$ & $\rho$ \\",
            r"\midrule",
        ]
    )
    for _, row in aggregation.iterrows():
        values = [
            str(row["split"]).capitalize(),
            str(row["aggregation"]),
            f"{int(row['n_windows']):,}",
            f"{int(row['n_patients']):,}",
            _fmt_ci(row, "prior_log_tau_mae"),
            _fmt_ci(row, "model_log_tau_mae"),
            _fmt_ci(row, "delta_log_tau_mae", signed=True),
            _fmt_ci(row, "pearson_r"),
            _fmt_ci(row, "spearman_rho"),
        ]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    eval_dir = args.eval_dir.resolve()
    if eval_dir.name == "eval_v9_A_tau_rerun_seed42_best" and not args.historical_report:
        splits = [split.strip() for split in args.splits.split(",") if split.strip()]
        if (args.prior_split != "training" or set(splits) != {"validation", "test"}
                or args.n_resamples != 5000 or args.ci != 95 or args.seed not in (None, 20260741)):
            raise SystemExit("The manuscript tables use training as the prior split, validation and test, "
                             "95% intervals, seed 20260741, and 5000 full-cohort draws. "
                             "Use --historical-report for a custom diagnostic report.")
        generator = Path(__file__).resolve().with_name("make_tau_tables.py")
        output = args.out_dir if args.out_dir is not None else generator.parents[3] / "results" / "tables"
        subprocess.run([
            sys.executable, "-B", str(generator),
            "--training", str(eval_dir / "training/window_metrics.csv"),
            "--validation", str(eval_dir / "validation/window_metrics.csv"),
            "--test", str(eval_dir / "test/window_metrics.csv"),
            "--output-dir", str(output),
        ], check=True)
        return

    if args.seed is None:
        args.seed = 20260717
    if int(args.n_resamples) < 1000:
        raise ValueError("Use at least 1000 patient bootstrap resamples for report tables.")
    if not (0.0 < float(args.ci) < 100.0):
        raise ValueError("--ci must be between 0 and 100.")

    out_dir = args.out_dir.resolve() if args.out_dir is not None else eval_dir / "tau_bootstrap_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [value.strip() for value in str(args.splits).split(",") if value.strip()]
    prior_window = _load_window(eval_dir / str(args.prior_split) / "window_metrics.csv")
    prior_patient_mean = _aggregate_valid_windows(prior_window, "mean")
    patient_log_prior = float(prior_patient_mean["tau_obs_log"].median())
    rng = np.random.default_rng(int(args.seed))

    main_table = _main_rows(
        eval_dir,
        splits,
        patient_log_prior,
        int(args.n_resamples),
        rng,
        float(args.ci),
    )
    support_table = _support_rows(
        eval_dir,
        splits,
        patient_log_prior,
        int(args.n_resamples),
        rng,
        float(args.ci),
    )
    aggregation_table, aggregation_priors = _aggregation_rows(
        eval_dir,
        prior_window,
        splits,
        int(args.n_resamples),
        rng,
        float(args.ci),
    )

    main_csv = out_dir / "tau_main_bootstrap.csv"
    main_md = out_dir / "tau_main_bootstrap.md"
    main_tex = out_dir / "tau_main_bootstrap.tex"
    main_test_csv = out_dir / "tau_main_test_bootstrap.csv"
    main_test_md = out_dir / "tau_main_test_bootstrap.md"
    main_test_tex = out_dir / "tau_main_test_bootstrap.tex"
    support_csv = out_dir / "tau_support_sensitivity_bootstrap.csv"
    aggregation_csv = out_dir / "tau_aggregation_sensitivity_bootstrap.csv"
    sensitivity_md = out_dir / "tau_sensitivity_bootstrap.md"
    sensitivity_tex = out_dir / "tau_sensitivity_bootstrap.tex"
    manifest_path = out_dir / "manifest.json"

    main_table.to_csv(main_csv, index=False)
    support_table.to_csv(support_csv, index=False)
    aggregation_table.to_csv(aggregation_csv, index=False)
    main_md.write_text(_main_markdown(main_table), encoding="utf-8")
    sensitivity_md.write_text(_sensitivity_markdown(support_table, aggregation_table), encoding="utf-8")
    _write_latex_main(
        main_table,
        main_tex,
        (
            "Patient-level agreement of predicted and morphology-derived $\\tau$. The prior is fixed from "
            "the training split. Valid windows are averaged within patient before evaluation; $r$ and "
            "$\\rho$ are computed for $\\log\\tau$. Intervals are 95\\% percentile patient-bootstrap "
            "confidence intervals."
        ),
        "tab:tau_main_bootstrap",
    )
    test_table = main_table.loc[main_table["split"].eq("test")].copy()
    test_table.to_csv(main_test_csv, index=False)
    main_test_md.write_text(_main_test_markdown(test_table), encoding="utf-8")
    _write_latex_main_test(test_table, main_test_tex)
    _write_latex_sensitivity(support_table, aggregation_table, sensitivity_tex)

    manifest = {
        "eval_dir": str(eval_dir),
        "prior_split": str(args.prior_split),
        "patient_mean_prior_log_tau": patient_log_prior,
        "patient_mean_prior_tau_sec": float(np.exp(patient_log_prior)),
        "aggregation_priors_log_tau": aggregation_priors,
        "splits": splits,
        "n_resamples": int(args.n_resamples),
        "seed": int(args.seed),
        "ci": float(args.ci),
        "bootstrap_unit": "patient",
        "interval": "percentile",
        "support_analysis": "qualifying windows aggregated within patient before resampling",
        "outputs": [
            str(main_csv),
            str(main_md),
            str(main_tex),
            str(main_test_csv),
            str(main_test_md),
            str(main_test_tex),
            str(support_csv),
            str(aggregation_csv),
            str(sensitivity_md),
            str(sensitivity_tex),
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in (*manifest["outputs"], str(manifest_path)):
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
