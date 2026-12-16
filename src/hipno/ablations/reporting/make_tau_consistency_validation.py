#!/usr/bin/env python3
"""Create tau consistency figures and tables from evaluate_v9_tau outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_WINDOW_COLUMNS = {
    "tau_valid_eval",
    "tau_pred",
    "log_tau_pred",
    "tau_obs",
    "tau_obs_log",
}

REQUIRED_PATIENT_COLUMNS = {
    "n_tau",
    "tau_pred_mean",
    "log_tau_pred_mean",
    "tau_obs_mean",
    "tau_obs_log_mean",
    "tau_pred_median",
    "log_tau_pred_median",
    "tau_obs_median",
    "tau_obs_log_median",
}


def _require_finite_pair(df: pd.DataFrame, pred: str, ref: str) -> pd.DataFrame:
    mask = np.isfinite(df[pred].to_numpy(float)) & np.isfinite(df[ref].to_numpy(float))
    if not bool(mask.all()):
        raise ValueError(
            f"Columns {pred!r} and {ref!r} must be finite on every selected row; "
            "non-finite pairs are not discarded."
        )
    return df.copy()


def _strict_boolean(series: pd.Series, *, source: Path, column: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"{source}: {column!r} contains missing values.")
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    unexpected = sorted(set(normalized) - {"true", "false"})
    if unexpected:
        raise ValueError(
            f"{source}: {column!r} must contain only true/false values; "
            f"found {unexpected}."
        )
    return normalized.eq("true")


def _strict_numeric(series: pd.Series, *, source: Path, column: str) -> pd.Series:
    try:
        values = pd.to_numeric(series, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: {column!r} must be numeric.") from exc
    if not np.isfinite(values.to_numpy(float)).all():
        raise ValueError(f"{source}: {column!r} must be finite on every selected row.")
    return values


def _agreement(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if pred.shape != ref.shape:
        raise ValueError(f"Agreement inputs have different shapes: {pred.shape} and {ref.shape}.")
    if pred.size == 0 or not (np.isfinite(pred).all() and np.isfinite(ref).all()):
        raise ValueError("Agreement requires at least one finite prediction/reference pair.")
    diff = pred - ref
    return {
        "n": int(pred.size),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "bias": float(np.mean(diff)),
        "sd_diff": float(np.std(diff, ddof=1)) if pred.size > 1 else np.nan,
        "pearson": float(pd.Series(pred).corr(pd.Series(ref), method="pearson")),
        "spearman": float(pd.Series(pred).corr(pd.Series(ref), method="spearman")),
    }


def _load_summary(root: Path, split: str) -> dict:
    with (root / split / "summary.json").open() as f:
        return json.load(f)


def _load_window(root: Path, split: str) -> pd.DataFrame:
    source = root / split / "window_metrics.csv"
    df = pd.read_csv(source)
    missing = REQUIRED_WINDOW_COLUMNS.difference(df.columns)
    if missing:
        raise RuntimeError(f"{split}/window_metrics.csv missing columns: {sorted(missing)}")
    valid = _strict_boolean(df["tau_valid_eval"], source=source, column="tau_valid_eval")
    df = df.loc[valid].copy()
    for column in ("log_tau_pred", "tau_obs_log"):
        df[column] = _strict_numeric(df[column], source=source, column=column)
    return _require_finite_pair(df, "log_tau_pred", "tau_obs_log")


def _load_patient(root: Path, split: str) -> pd.DataFrame:
    source = root / split / "patient_metrics.csv"
    df = pd.read_csv(source)
    missing = REQUIRED_PATIENT_COLUMNS.difference(df.columns)
    if missing:
        raise RuntimeError(f"{split}/patient_metrics.csv missing columns: {sorted(missing)}")
    n_tau = _strict_numeric(df["n_tau"], source=source, column="n_tau")
    df = df.loc[n_tau > 0].copy()
    for column in ("log_tau_pred_mean", "tau_obs_log_mean"):
        df[column] = _strict_numeric(df[column], source=source, column=column)
    return _require_finite_pair(df, "log_tau_pred_mean", "tau_obs_log_mean")


def _set_equal_xy(ax, x: np.ndarray, y: np.ndarray) -> None:
    combined = np.r_[x, y]
    if not np.isfinite(combined).all():
        raise ValueError("Plot coordinates must be finite.")
    lo = float(np.min(combined))
    hi = float(np.max(combined))
    if hi <= lo:
        raise ValueError("Equal-axis plotting requires a non-zero data range.")
    pad = 0.04 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.25", lw=1.0)


def _stats_label(stats: dict[str, float]) -> str:
    return (
        f"n={stats['n']}\n"
        f"MAE={stats['mae']:.3f}\n"
        f"r={stats['pearson']:.2f}\n"
        f"rho={stats['spearman']:.2f}"
    )


def _plot_split(root: Path, split: str, out_dir: Path) -> None:
    window = _load_window(root, split)
    patient = _load_patient(root, split)

    wx = window["tau_obs_log"].to_numpy(float)
    wy = window["log_tau_pred"].to_numpy(float)
    px = patient["tau_obs_log_mean"].to_numpy(float)
    py = patient["log_tau_pred_mean"].to_numpy(float)

    w_stats = _agreement(wy, wx)
    p_stats = _agreement(py, px)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4))

    ax = axes[0, 0]
    ax.scatter(wx, wy, s=4, alpha=0.18, linewidths=0, color="#1f77b4", rasterized=True)
    _set_equal_xy(ax, wx, wy)
    ax.set_title("Window")
    ax.set_xlabel("Observed log tau")
    ax.set_ylabel("Predicted log tau")
    ax.text(0.04, 0.96, _stats_label(w_stats), transform=ax.transAxes, va="top", fontsize=8)

    ax = axes[0, 1]
    ax.scatter(px, py, s=16, alpha=0.75, linewidths=0, color="#1f77b4", rasterized=True)
    _set_equal_xy(ax, px, py)
    ax.set_title("Patient mean")
    ax.set_xlabel("Observed log tau")
    ax.set_ylabel("Predicted log tau")
    ax.text(0.04, 0.96, _stats_label(p_stats), transform=ax.transAxes, va="top", fontsize=8)

    ax = axes[1, 0]
    mean_log = 0.5 * (wx + wy)
    diff_log = wy - wx
    ba = _agreement(wy, wx)
    loa = 1.96 * ba["sd_diff"]
    ax.scatter(mean_log, diff_log, s=4, alpha=0.18, linewidths=0, color="#1f77b4", rasterized=True)
    ax.axhline(ba["bias"], color="0.15", lw=1.0)
    ax.axhline(ba["bias"] - loa, color="0.4", lw=0.9, ls="--")
    ax.axhline(ba["bias"] + loa, color="0.4", lw=0.9, ls="--")
    ax.set_title("Bland-Altman")
    ax.set_xlabel("Mean log tau")
    ax.set_ylabel("Predicted - observed")
    ax.text(
        0.04,
        0.96,
        f"bias={ba['bias']:.3f}\nLoA={ba['bias'] - loa:.3f}, {ba['bias'] + loa:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )

    ax = axes[1, 1]
    bins = np.linspace(float(np.min(np.r_[wx, wy])), float(np.max(np.r_[wx, wy])), 50)
    ax.hist(wx, bins=bins, density=True, histtype="step", lw=1.4, color="0.15", label="Observed")
    ax.hist(wy, bins=bins, density=True, histtype="step", lw=1.4, color="#1f77b4", label="Predicted")
    ax.set_title("Distribution")
    ax.set_xlabel("log tau")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=8)

    for ax in axes.ravel():
        ax.grid(True, color="0.9", lw=0.6)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_tau_consistency_{split}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _tau_bin_edges() -> np.ndarray:
    return np.asarray([0.30, 0.32, 0.35, 0.40, 0.60, 1.00, 1.50, 2.50], dtype=float)


def _format_tau_bin(interval) -> str:
    return f"[{interval.left:.2f}, {interval.right:.2f})"


def _bin_summary(window: pd.DataFrame, split: str) -> pd.DataFrame:
    df = window.copy()
    df["tau_bin"] = pd.cut(df["tau_obs"], bins=_tau_bin_edges(), include_lowest=True, right=False)
    rows = []
    for interval, sub in df.groupby("tau_bin", observed=True):
        if sub.empty:
            continue
        diff = sub["log_tau_pred"].to_numpy(float) - sub["tau_obs_log"].to_numpy(float)
        rows.append(
            {
                "split": split,
                "tau_obs_bin": _format_tau_bin(interval),
                "n": int(len(sub)),
                "n_subjects": int(sub["subject_id"].nunique()) if "subject_id" in sub else np.nan,
                "obs_tau_mean": float(sub["tau_obs"].mean()),
                "pred_tau_mean": float(sub["tau_pred"].mean()),
                "obs_log_tau_mean": float(sub["tau_obs_log"].mean()),
                "pred_log_tau_mean": float(sub["log_tau_pred"].mean()),
                "log_tau_mae": float(np.mean(np.abs(diff))),
                "log_tau_bias": float(np.mean(diff)),
                "tau_fit_r2_median": float(sub["tau_fit_r2"].median()) if "tau_fit_r2" in sub else np.nan,
                "n_tau_beats_median": float(sub["n_tau_beats"].median()) if "n_tau_beats" in sub else np.nan,
                "tau_obs_se_median": float(sub["tau_obs_se"].median()) if "tau_obs_se" in sub else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _sensitivity_summary(window: pd.DataFrame, split: str) -> pd.DataFrame:
    masks = {
        "all": np.ones(len(window), dtype=bool),
        "tau>=0.32": window["tau_obs"].to_numpy(float) >= 0.32,
        "0.32<=tau<=2.20": (window["tau_obs"].to_numpy(float) >= 0.32)
        & (window["tau_obs"].to_numpy(float) <= 2.20),
        "0.35<=tau<=2.20": (window["tau_obs"].to_numpy(float) >= 0.35)
        & (window["tau_obs"].to_numpy(float) <= 2.20),
        "0.40<=tau<=1.50": (window["tau_obs"].to_numpy(float) >= 0.40)
        & (window["tau_obs"].to_numpy(float) <= 1.50),
    }
    rows = []
    for name, mask in masks.items():
        sub = window.loc[mask].copy()
        if sub.empty:
            continue
        stats = _agreement(sub["log_tau_pred"].to_numpy(float), sub["tau_obs_log"].to_numpy(float))
        rows.append(
            {
                "split": split,
                "subset": name,
                "n": stats["n"],
                "log_tau_mae": stats["mae"],
                "log_tau_bias": stats["bias"],
                "log_tau_r": stats["pearson"],
                "log_tau_rho": stats["spearman"],
            }
        )
    return pd.DataFrame(rows)


def _plot_calibration_split(root: Path, split: str, out_dir: Path) -> None:
    window = _load_window(root, split)
    patient = _load_patient(root, split)

    wx = window["tau_obs_log"].to_numpy(float)
    wy = window["log_tau_pred"].to_numpy(float)
    px = patient["tau_obs_log_mean"].to_numpy(float)
    py = patient["log_tau_pred_mean"].to_numpy(float)

    bin_df = _bin_summary(window, split)
    intervals = pd.cut(window["tau_obs"], bins=_tau_bin_edges(), include_lowest=True, right=False)
    bin_order = list(bin_df["tau_obs_bin"])

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4))

    ax = axes[0, 0]
    ax.scatter(wx, wy, s=4, alpha=0.18, linewidths=0, color="#1f77b4", rasterized=True)
    _set_equal_xy(ax, wx, wy)
    stats = _agreement(wy, wx)
    ax.set_title("Window")
    ax.set_xlabel("Observed log tau")
    ax.set_ylabel("Predicted log tau")
    ax.text(0.04, 0.96, _stats_label(stats), transform=ax.transAxes, va="top", fontsize=8)

    ax = axes[0, 1]
    ax.scatter(px, py, s=16, alpha=0.75, linewidths=0, color="#1f77b4", rasterized=True)
    _set_equal_xy(ax, px, py)
    stats = _agreement(py, px)
    ax.set_title("Patient mean")
    ax.set_xlabel("Observed log tau")
    ax.set_ylabel("Predicted log tau")
    ax.text(0.04, 0.96, _stats_label(stats), transform=ax.transAxes, va="top", fontsize=8)

    ax = axes[1, 0]
    x = bin_df["obs_log_tau_mean"].to_numpy(float)
    y = bin_df["pred_log_tau_mean"].to_numpy(float)
    lo = min(float(np.min(x)), float(np.min(y))) - 0.05
    hi = max(float(np.max(x)), float(np.max(y))) + 0.05
    ax.plot([lo, hi], [lo, hi], color="0.25", lw=1.0)
    ax.plot(x, y, marker="o", color="#1f77b4", lw=1.4)
    for xi, yi, n in zip(x, y, bin_df["n"].to_numpy(int)):
        ax.text(xi, yi, str(n), fontsize=7, ha="center", va="bottom")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_title("Calibration")
    ax.set_xlabel("Observed log tau")
    ax.set_ylabel("Predicted log tau")

    ax = axes[1, 1]
    abs_err_by_bin = []
    labels = []
    for label in bin_order:
        sub = window.loc[[ _format_tau_bin(iv) == label for iv in intervals ]]
        if sub.empty:
            continue
        abs_err_by_bin.append(np.abs(sub["log_tau_pred"].to_numpy(float) - sub["tau_obs_log"].to_numpy(float)))
        labels.append(label.replace(", ", ",\n"))
    ax.boxplot(abs_err_by_bin, tick_labels=labels, showfliers=False, widths=0.65)
    ax.set_title("Error")
    ax.set_xlabel("Observed tau bin")
    ax.set_ylabel("|log tau error|")

    for ax in axes.ravel():
        ax.grid(True, color="0.9", lw=0.6)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
    axes[1, 1].tick_params(axis="x", labelsize=6)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_tau_calibration_{split}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _main_table(root: Path, splits: list[str]) -> pd.DataFrame:
    rows = []
    for split in splits:
        summary = _load_summary(root, split)
        window = _load_window(root, split)
        patient = _load_patient(root, split)

        w_log = _agreement(window["log_tau_pred"].to_numpy(float), window["tau_obs_log"].to_numpy(float))
        w_sec = _agreement(window["tau_pred"].to_numpy(float), window["tau_obs"].to_numpy(float))
        p_mean = _agreement(patient["log_tau_pred_mean"].to_numpy(float), patient["tau_obs_log_mean"].to_numpy(float))
        p_median = _agreement(
            patient["log_tau_pred_median"].to_numpy(float),
            patient["tau_obs_log_median"].to_numpy(float),
        )

        abp = summary["abp"]
        rows.append(
            {
                "split": split,
                "windows": int(summary["n_windows"]),
                "patients": int(summary["n_patients"]),
                "ABP MAE": abp["mae_window_mean"],
                "SBP MAE": abp["sbp_mae"],
                "DBP MAE": abp["dbp_mae"],
                "MAP MAE": abp["map_mae"],
                "tau n": int(w_log["n"]),
                "tau MAE": w_sec["mae"],
                "log tau MAE": w_log["mae"],
                "log tau bias": w_log["bias"],
                "log tau r": w_log["pearson"],
                "log tau rho": w_log["spearman"],
                "patient mean n": int(p_mean["n"]),
                "patient mean MAE": p_mean["mae"],
                "patient mean r": p_mean["pearson"],
                "patient mean rho": p_mean["spearman"],
                "patient median MAE": p_median["mae"],
                "patient median r": p_median["pearson"],
                "patient median rho": p_median["spearman"],
            }
        )
    return pd.DataFrame(rows)


def _write_tables(table: pd.DataFrame, out_dir: Path) -> None:
    rounded = table.copy()
    numeric_cols = rounded.select_dtypes(include=[np.number]).columns
    rounded[numeric_cols] = rounded[numeric_cols].round(3)

    table.to_csv(out_dir / "main_table_tau_consistency.csv", index=False)
    rounded.to_csv(out_dir / "main_table_tau_consistency_rounded.csv", index=False)
    rounded.to_markdown(out_dir / "main_table_tau_consistency.md", index=False)
    rounded.to_latex(out_dir / "main_table_tau_consistency.tex", index=False, escape=False)


def _write_diagnostic_tables(root: Path, splits: list[str], out_dir: Path) -> None:
    bin_tables = []
    sensitivity_tables = []
    for split in splits:
        window = _load_window(root, split)
        bin_tables.append(_bin_summary(window, split))
        sensitivity_tables.append(_sensitivity_summary(window, split))

    bins = pd.concat(bin_tables, ignore_index=True)
    sens = pd.concat(sensitivity_tables, ignore_index=True)
    bins.to_csv(out_dir / "tau_bin_metrics.csv", index=False)
    sens.to_csv(out_dir / "tau_sensitivity_metrics.csv", index=False)

    bins_round = bins.copy()
    sens_round = sens.copy()
    for df in (bins_round, sens_round):
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].round(3)
    bins_round.to_markdown(out_dir / "tau_bin_metrics.md", index=False)
    sens_round.to_markdown(out_dir / "tau_sensitivity_metrics.md", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", type=Path, default=Path("eval_v9_A_tau_seed0"))
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--splits", default="validation,test")
    args = parser.parse_args()

    root = args.eval_dir
    out_dir = args.out_dir or root / "tau_consistency"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits:
        raise ValueError("--splits must select at least one split.")
    output_names = [
        "main_table_tau_consistency.csv",
        "main_table_tau_consistency_rounded.csv",
        "main_table_tau_consistency.md",
        "main_table_tau_consistency.tex",
        "tau_bin_metrics.csv",
        "tau_bin_metrics.md",
        "tau_sensitivity_metrics.csv",
        "tau_sensitivity_metrics.md",
        "manifest.json",
        *[f"fig_tau_consistency_{split}.{ext}" for split in splits for ext in ("png", "pdf")],
        *[f"fig_tau_calibration_{split}.{ext}" for split in splits for ext in ("png", "pdf")],
    ]
    existing_outputs = [str(out_dir / name) for name in output_names if (out_dir / name).exists()]
    if existing_outputs:
        raise FileExistsError(f"Tau-consistency outputs already exist: {existing_outputs}")
    for split in splits:
        _plot_split(root, split, out_dir)
        _plot_calibration_split(root, split, out_dir)
    table = _main_table(root, splits)
    _write_tables(table, out_dir)
    _write_diagnostic_tables(root, splits, out_dir)

    manifest = {
        "eval_dir": str(root),
        "splits": splits,
        "figures": [
            f"fig_tau_{kind}_{split}.{extension}"
            for kind in ("consistency", "calibration")
            for split in splits
            for extension in ("png", "pdf")
        ],
        "tables": [
            "main_table_tau_consistency.csv",
            "main_table_tau_consistency_rounded.csv",
            "main_table_tau_consistency.md",
            "main_table_tau_consistency.tex",
            "tau_bin_metrics.csv",
            "tau_bin_metrics.md",
            "tau_sensitivity_metrics.csv",
            "tau_sensitivity_metrics.md",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[saved] {out_dir}")


if __name__ == "__main__":
    main()
