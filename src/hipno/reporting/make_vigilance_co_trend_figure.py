#!/usr/bin/env python3
"""Plot contemporaneous Vigilance versus HIPNO adjacent-window CO changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from hipno.calibration.co_device_holdout_calibration import (
    MODEL_ORDER,
    _bootstrap_draws,
    _build_trend_pairs,
    _interval,
    _json_value,
    _write_csv,
)


MODEL_LABELS = {
    "D_minus_device": "Model D",
    "E_minus_device": "Model E",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--ci", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--max_order_gap", type=float, default=1.0)
    parser.add_argument("--max_time_gap_sec", type=float, default=60.0)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def _classify_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    output = pairs.copy()
    delta_ref = output["delta_ref_co_l_min"].to_numpy(float)
    delta_pred = output["delta_pred_co_l_min"].to_numpy(float)
    if not np.isfinite(np.column_stack([delta_ref, delta_pred])).all():
        raise ValueError("Trend pairs contain non-finite CO changes.")
    quadrant = np.full(len(output), "axis", dtype=object)
    quadrant[(delta_ref > 0.0) & (delta_pred > 0.0)] = "I"
    quadrant[(delta_ref < 0.0) & (delta_pred > 0.0)] = "II"
    quadrant[(delta_ref < 0.0) & (delta_pred < 0.0)] = "III"
    quadrant[(delta_ref > 0.0) & (delta_pred < 0.0)] = "IV"
    observed_change = delta_ref != 0.0
    concordant = observed_change & ((delta_ref * delta_pred) > 0.0)
    trend_class = np.full(len(output), "no_vigilance_change", dtype=object)
    trend_class[observed_change] = "discordant"
    trend_class[concordant] = "concordant"
    output["quadrant"] = quadrant
    output["observed_vigilance_change"] = observed_change
    output["direction_concordant"] = concordant
    output["trend_class"] = trend_class
    return output


def _bootstrap_directional_consistency(
    pairs: pd.DataFrame,
    subjects: list[str],
    *,
    n_resamples: int,
    ci: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    weights, unique_counts = _bootstrap_draws(subjects, n_resamples, seed)
    point_weights = np.ones((1, len(subjects)), dtype=np.int16)
    summary_rows: list[dict[str, Any]] = []
    replicate_frames: list[pd.DataFrame] = []
    for model in MODEL_ORDER:
        model_pairs = pairs.loc[pairs["model"] == model].copy()
        model_pairs["subject_key"] = model_pairs["subject_id"].astype(str)
        grouped = model_pairs.groupby("subject_key", as_index=True).agg(
            n_pairs_all=("trend_class", "size"),
            n_observed_changes=("observed_vigilance_change", "sum"),
            n_concordant=("direction_concordant", "sum"),
        )
        grouped = grouped.reindex(subjects, fill_value=0)
        n_all_by_patient = grouped["n_pairs_all"].to_numpy(float)
        n_change_by_patient = grouped["n_observed_changes"].to_numpy(float)
        n_concordant_by_patient = grouped["n_concordant"].to_numpy(float)

        def calculate(current_weights: np.ndarray) -> dict[str, np.ndarray]:
            n_all = current_weights @ n_all_by_patient
            n_change = current_weights @ n_change_by_patient
            n_concordant = current_weights @ n_concordant_by_patient
            consistency = np.divide(
                100.0 * n_concordant,
                n_change,
                out=np.full(n_change.shape, np.nan),
                where=n_change > 0.0,
            )
            return {
                "n_pairs_all": n_all,
                "n_observed_changes": n_change,
                "n_concordant": n_concordant,
                "directional_consistency_pct": consistency,
            }

        point = calculate(point_weights)
        sampled = calculate(weights)
        replicates = pd.DataFrame(
            {
                "replicate": np.arange(1, n_resamples + 1),
                "model": model,
                "n_patient_draws": len(subjects),
                "n_unique_patients": unique_counts,
                **sampled,
            }
        )
        low, high = _interval(
            replicates["directional_consistency_pct"].to_numpy(float), ci
        )
        counts = model_pairs["quadrant"].value_counts()
        summary_rows.append(
            {
                "model": model,
                "n_patients": len(subjects),
                "n_pairs_all": int(point["n_pairs_all"][0]),
                "n_no_vigilance_change": int(
                    point["n_pairs_all"][0] - point["n_observed_changes"][0]
                ),
                "n_observed_changes": int(point["n_observed_changes"][0]),
                "n_concordant": int(point["n_concordant"][0]),
                "n_discordant": int(
                    point["n_observed_changes"][0] - point["n_concordant"][0]
                ),
                "quadrant_I_n": int(counts.get("I", 0)),
                "quadrant_II_n": int(counts.get("II", 0)),
                "quadrant_III_n": int(counts.get("III", 0)),
                "quadrant_IV_n": int(counts.get("IV", 0)),
                "directional_consistency_pct": float(
                    point["directional_consistency_pct"][0]
                ),
                "directional_consistency_pct_ci_low": low,
                "directional_consistency_pct_ci_high": high,
                "n_resamples": n_resamples,
                "bootstrap_cluster": "patient",
            }
        )
        replicate_frames.append(replicates)
    return (
        pd.DataFrame(summary_rows),
        pd.concat(replicate_frames, ignore_index=True),
        {
            "n_patients": len(subjects),
            "draws_per_replicate": len(subjects),
            "n_resamples": n_resamples,
            "with_replacement": True,
            "seed": seed,
            "unique_patients_per_replicate": {
                "min": int(unique_counts.min()),
                "median": float(np.median(unique_counts)),
                "max": int(unique_counts.max()),
            },
        },
    )


def _plot(pairs: pd.DataFrame, summary: pd.DataFrame, out_dir: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    values = pairs[["delta_ref_co_l_min", "delta_pred_co_l_min"]].to_numpy(float)
    limit = float(np.max(np.abs(values)))
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("Trend figure requires at least one non-zero finite change.")
    limit *= 1.06
    colors = {
        "concordant": "#16845B",
        "discordant": "#C73E4D",
        "no_vigilance_change": "#808080",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), sharex=True, sharey=True)
    for axis, model in zip(axes, MODEL_ORDER, strict=True):
        model_pairs = pairs.loc[pairs["model"] == model]
        axis.add_patch(
            Rectangle((0.0, 0.0), limit, limit, color=colors["concordant"], alpha=0.035)
        )
        axis.add_patch(
            Rectangle((-limit, -limit), limit, limit, color=colors["concordant"], alpha=0.035)
        )
        axis.add_patch(
            Rectangle((-limit, 0.0), limit, limit, color=colors["discordant"], alpha=0.035)
        )
        axis.add_patch(
            Rectangle((0.0, -limit), limit, limit, color=colors["discordant"], alpha=0.035)
        )
        for trend_class in ("concordant", "discordant", "no_vigilance_change"):
            selected = model_pairs.loc[model_pairs["trend_class"] == trend_class]
            axis.scatter(
                selected["delta_ref_co_l_min"],
                selected["delta_pred_co_l_min"],
                s=22 if trend_class != "no_vigilance_change" else 15,
                alpha=0.70 if trend_class != "no_vigilance_change" else 0.42,
                linewidths=0,
                color=colors[trend_class],
                rasterized=True,
            )
        axis.axhline(0.0, color="#222222", linewidth=0.9)
        axis.axvline(0.0, color="#222222", linewidth=0.9)
        axis.plot(
            [-limit, limit],
            [-limit, limit],
            color="#6B6B6B",
            linewidth=0.9,
            linestyle="--",
            zorder=0,
        )
        row = summary.loc[summary["model"] == model].iloc[0]
        axis.set_title(MODEL_LABELS[model], fontsize=14, pad=8)
        axis.text(
            0.04,
            0.96,
            (
                f"Concordance {row.directional_consistency_pct:.1f}% "
                f"({row.directional_consistency_pct_ci_low:.1f}-"
                f"{row.directional_consistency_pct_ci_high:.1f})\n"
                f"n = {int(row.n_observed_changes)} changes"
            ),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=10.5,
        )
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        axis.set_aspect("equal", adjustable="box")
        axis.tick_params(labelsize=11)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"HIPNO $\Delta$CO (L/min)", fontsize=14)
    for axis in axes:
        axis.set_xlabel(r"Vigilance $\Delta$CO (L/min)", fontsize=14)
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["concordant"], markeredgewidth=0, markersize=7, label="Concordant"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["discordant"], markeredgewidth=0, markersize=7, label="Discordant"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["no_vigilance_change"], markeredgewidth=0, markersize=7, label="No Vigilance change"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.17, wspace=0.16)
    fig.savefig(out_dir / "vigilance_co_trend.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_dir / "vigilance_co_trend.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.n_resamples != 2000:
        raise ValueError("--n_resamples must be exactly 2000.")
    if not 0.0 < args.ci < 100.0:
        raise ValueError("--ci must be between 0 and 100.")
    if args.max_order_gap <= 0.0 or args.max_time_gap_sec <= 0.0:
        raise ValueError("Adjacent-pair gap limits must be positive.")
    predictions_path = Path(args.predictions_csv).expanduser().resolve(strict=True)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")

    predictions = pd.read_csv(predictions_path)
    pair_args = SimpleNamespace(
        subject_column="subject_id",
        record_column="record_id",
        time_column="start",
        order_column="clean_window_order",
        observed_map_column="true_map",
        predicted_map_column="pred_map",
        trend_max_order_gap=float(args.max_order_gap),
        trend_max_time_gap_sec=float(args.max_time_gap_sec),
    )
    pairs = _classify_pairs(_build_trend_pairs(predictions, pair_args))
    if pairs.empty:
        raise RuntimeError("No eligible adjacent Vigilance windows were found.")
    subjects = sorted(predictions["subject_id"].astype(str).unique().tolist())
    summary, replicates, draw_info = _bootstrap_directional_consistency(
        pairs,
        subjects,
        n_resamples=int(args.n_resamples),
        ci=float(args.ci),
        seed=int(args.seed),
    )
    _write_csv(pairs, out_dir / "vigilance_co_trend_pairs.csv")
    _write_csv(summary, out_dir / "vigilance_co_trend_summary.csv")
    _write_csv(replicates, out_dir / "vigilance_co_trend_bootstrap_replicates.csv")
    _plot(pairs, summary, out_dir, int(args.dpi))
    manifest = {
        "predictions_csv": str(predictions_path),
        "evaluation_mode": "contemporaneous",
        "delta_definition": "current minus previous adjacent window",
        "pair_scope": "same split, patient, and record",
        "maximum_clean_window_order_gap": float(args.max_order_gap),
        "maximum_time_gap_sec": float(args.max_time_gap_sec),
        "directional_consistency_estimand": (
            "Among pairs with non-zero Vigilance delta CO, percentage with "
            "Vigilance delta CO * HIPNO delta CO > 0."
        ),
        "zero_change_rule": (
            "Pairs with zero Vigilance delta CO are plotted in gray and excluded "
            "from directional-consistency numerator and denominator."
        ),
        "bootstrap": draw_info,
        "outputs": {
            "figure_png": str(out_dir / "vigilance_co_trend.png"),
            "figure_pdf": str(out_dir / "vigilance_co_trend.pdf"),
            "pairs": str(out_dir / "vigilance_co_trend_pairs.csv"),
            "summary": str(out_dir / "vigilance_co_trend_summary.csv"),
            "replicates": str(
                out_dir / "vigilance_co_trend_bootstrap_replicates.csv"
            ),
        },
    }
    manifest_path = out_dir / "vigilance_co_trend_manifest.json"
    manifest_path.write_text(
        json.dumps(_json_value(manifest), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {manifest_path}")


if __name__ == "__main__":
    main()
