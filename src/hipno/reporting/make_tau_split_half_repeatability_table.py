#!/usr/bin/env python3
"""Build the observed-ABP split-half tau repeatability reference table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata


METHOD = "Observed-ABP split-half"


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or float(np.std(x)) <= 0.0 or float(np.std(y)) <= 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    return _pearson(rankdata(x, method="average"), rankdata(y, method="average"))


def _metrics(tau_a: np.ndarray, tau_b: np.ndarray, log_a: np.ndarray, log_b: np.ndarray) -> dict[str, float]:
    tau_error = tau_a - tau_b
    log_error = log_a - log_b
    return {
        "tau_mae_sec": float(np.mean(np.abs(tau_error))),
        "log_tau_mae": float(np.mean(np.abs(log_error))),
        "log_tau_rmse": float(np.sqrt(np.mean(np.square(log_error)))),
        "log_tau_bias_a_minus_b": float(np.mean(log_error)),
        "pearson_r": _pearson(log_a, log_b),
        "spearman_rho": _spearman(log_a, log_b),
    }


def _finite_window_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "subject_id",
        "half_a_tau",
        "half_b_tau",
        "half_a_log_tau",
        "half_b_log_tau",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"{path} is missing columns: {sorted(missing)}")
    numeric = sorted(required - {"subject_id"})
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    finite = np.isfinite(frame[numeric].to_numpy(dtype=float)).all(axis=1)
    positive = (frame["half_a_tau"] > 0.0) & (frame["half_b_tau"] > 0.0)
    return frame.loc[finite & positive].copy().reset_index(drop=True)


def _patient_frame(window: pd.DataFrame) -> pd.DataFrame:
    return (
        window.groupby("subject_id", as_index=False, dropna=False)
        .agg(
            n_windows=("half_a_log_tau", "size"),
            half_a_tau=("half_a_tau", "mean"),
            half_b_tau=("half_b_tau", "mean"),
            half_a_log_tau=("half_a_log_tau", "mean"),
            half_b_log_tau=("half_b_log_tau", "mean"),
        )
        .reset_index(drop=True)
    )


def _bootstrap_patient_metrics(
    patient: pd.DataFrame,
    *,
    n_resamples: int,
    rng: np.random.Generator,
    ci: float,
) -> dict[str, dict[str, float]]:
    n = len(patient)
    if n < 3:
        raise RuntimeError(f"At least three patients are required, got {n}.")
    tau_a = patient["half_a_tau"].to_numpy(float)
    tau_b = patient["half_b_tau"].to_numpy(float)
    log_a = patient["half_a_log_tau"].to_numpy(float)
    log_b = patient["half_b_log_tau"].to_numpy(float)
    point = _metrics(tau_a, tau_b, log_a, log_b)
    indices = rng.integers(0, n, size=(int(n_resamples), n), endpoint=False)

    tau_error = tau_a - tau_b
    log_error = log_a - log_b
    samples: dict[str, np.ndarray] = {
        "tau_mae_sec": np.mean(np.abs(tau_error)[indices], axis=1),
        "log_tau_mae": np.mean(np.abs(log_error)[indices], axis=1),
        "log_tau_rmse": np.sqrt(np.mean(np.square(log_error)[indices], axis=1)),
        "log_tau_bias_a_minus_b": np.mean(log_error[indices], axis=1),
    }

    xa = log_a[indices]
    xb = log_b[indices]
    xa_centered = xa - xa.mean(axis=1, keepdims=True)
    xb_centered = xb - xb.mean(axis=1, keepdims=True)
    numerator = np.sum(xa_centered * xb_centered, axis=1)
    denominator = np.sqrt(
        np.sum(np.square(xa_centered), axis=1) * np.sum(np.square(xb_centered), axis=1)
    )
    samples["pearson_r"] = np.divide(
        numerator,
        denominator,
        out=np.full(int(n_resamples), np.nan, dtype=float),
        where=denominator > 0.0,
    )
    samples["spearman_rho"] = np.asarray(
        [_spearman(log_a[index], log_b[index]) for index in indices],
        dtype=float,
    )

    alpha = (100.0 - float(ci)) / 2.0
    result: dict[str, dict[str, float]] = {}
    for metric, estimate in point.items():
        values = samples[metric]
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise RuntimeError(f"Bootstrap produced no finite values for {metric}.")
        low, high = np.percentile(values, [alpha, 100.0 - alpha])
        result[metric] = {
            "estimate": float(estimate),
            "ci_low": float(low),
            "ci_high": float(high),
        }
    return result


def _put_interval(row: dict[str, Any], name: str, values: dict[str, float]) -> None:
    row[name] = values["estimate"]
    row[f"{name}_ci_low"] = values["ci_low"]
    row[f"{name}_ci_high"] = values["ci_high"]


def _format_interval(row: pd.Series, name: str, digits: int = 3) -> str:
    return (
        f"{float(row[name]):.{digits}f} "
        f"({float(row[f'{name}_ci_low']):.{digits}f}, "
        f"{float(row[f'{name}_ci_high']):.{digits}f})"
    )


def _formatted_table(numeric: pd.DataFrame, ci: float) -> pd.DataFrame:
    ci_label = f"{float(ci):g}% CI"
    rows = []
    for _, row in numeric.iterrows():
        rows.append(
            {
                "Data set": str(row["split"]).capitalize(),
                "Reference": METHOD,
                "Window n": f"{int(row['n_windows']):,}",
                "Window log tau MAE": f"{float(row['window_log_tau_mae']):.3f}",
                "Window r": f"{float(row['window_pearson_r']):.3f}",
                "Window rho": f"{float(row['window_spearman_rho']):.3f}",
                "Patient n": f"{int(row['n_patients']):,}",
                f"Patient tau MAE, s ({ci_label})": _format_interval(row, "patient_tau_mae_sec"),
                f"Patient log tau MAE ({ci_label})": _format_interval(row, "patient_log_tau_mae"),
                f"Patient r ({ci_label})": _format_interval(row, "patient_pearson_r"),
                f"Patient rho ({ci_label})": _format_interval(row, "patient_spearman_rho"),
            }
        )
    return pd.DataFrame(rows)


def _write_latex(table: pd.DataFrame, path: Path, ci: float) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"    \centering",
        r"    \small",
        r"    \setlength{\tabcolsep}{3pt}",
        rf"    \caption{{Observed-ABP split-half repeatability of the waveform-derived diastolic decay target. {float(ci):g}\% confidence intervals use patient-level bootstrap resampling.}}",
        r"    \label{tab:tau_split_half_repeatability}",
        r"    \begin{tabular}{@{}llrrrrrrrrr@{}}",
        r"        \toprule",
        r"        Data set & Reference & Window $n$ & Window MAE & Window $r$ & Window $\rho$ & Patient $n$ & Patient MAE (s) & Patient log-MAE & Patient $r$ & Patient $\rho$ \\",
        r"        \midrule",
    ]
    for _, row in table.iterrows():
        values = [str(value).replace("%", r"\%") for value in row.tolist()]
        lines.append("        " + " & ".join(values) + r" \\")
    lines.extend([r"        \bottomrule", r"    \end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split_half_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--splits", default="validation,test")
    parser.add_argument("--n_resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--ci", type=float, default=95.0)
    args = parser.parse_args()

    if int(args.n_resamples) < 1:
        raise ValueError("n_resamples must be positive.")
    if not (0.0 < float(args.ci) < 100.0):
        raise ValueError("ci must be strictly between 0 and 100.")

    split_half_dir = args.split_half_dir.expanduser().resolve()
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else split_half_dir / "tables"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [value.strip() for value in str(args.splits).split(",") if value.strip()]
    rng = np.random.default_rng(int(args.seed))

    rows: list[dict[str, Any]] = []
    for split in splits:
        path = split_half_dir / split / "split_half_window_metrics.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        window = _finite_window_frame(path)
        patient = _patient_frame(window)
        window_metrics = _metrics(
            window["half_a_tau"].to_numpy(float),
            window["half_b_tau"].to_numpy(float),
            window["half_a_log_tau"].to_numpy(float),
            window["half_b_log_tau"].to_numpy(float),
        )
        patient_metrics = _bootstrap_patient_metrics(
            patient,
            n_resamples=int(args.n_resamples),
            rng=rng,
            ci=float(args.ci),
        )
        row: dict[str, Any] = {
            "split": split,
            "method": METHOD,
            "n_windows": int(len(window)),
            "n_patients": int(len(patient)),
        }
        row.update({f"window_{name}": value for name, value in window_metrics.items()})
        for name, values in patient_metrics.items():
            _put_interval(row, f"patient_{name}", values)
        rows.append(row)

    numeric = pd.DataFrame(rows)
    formatted = _formatted_table(numeric, float(args.ci))
    numeric.to_csv(out_dir / "tau_split_half_repeatability.csv", index=False)
    formatted.to_markdown(out_dir / "tau_split_half_repeatability.md", index=False)
    _write_latex(formatted, out_dir / "tau_split_half_repeatability.tex", float(args.ci))
    manifest = {
        "split_half_dir": str(split_half_dir),
        "splits": splits,
        "method": METHOD,
        "n_resamples": int(args.n_resamples),
        "seed": int(args.seed),
        "ci": float(args.ci),
        "patient_aggregation": "arithmetic mean within patient, separately for A and B",
        "bootstrap_unit": "patient",
        "interpretation": "target repeatability reference; not a deployable predictive baseline",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(formatted.to_markdown(index=False))
    print(f"[saved] {out_dir}")


if __name__ == "__main__":
    main()
