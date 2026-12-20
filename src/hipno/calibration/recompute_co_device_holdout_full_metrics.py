#!/usr/bin/env python3
"""Recompute complete clustered-bootstrap metrics from held-out CO predictions.

This does not refit either calibrator. It reads the prediction artifacts from
``co_device_holdout_calibration.py`` and computes point estimates plus 2,000
patient-cluster bootstrap replicates for MAE, RMSE, MAPE, bias, Pearson r,
Spearman rho, ordinary Bland-Altman agreement, and repeated-measures-corrected
Bland-Altman agreement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from hipno.calibration.co_calibration import CO_REF_COL
from hipno.calibration.co_device_holdout_calibration import (
    MODEL_ORDER,
    _cluster_bootstrap,
    _json_value,
    _oracle_delay_matches,
    _point_metrics,
    _write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--ci", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--trend_exclusion_l_min", type=float, default=0.5)
    parser.add_argument("--time_column", default="start")
    parser.add_argument("--vigilance_delay_sec", type=float, default=420.0)
    parser.add_argument("--cardioq_delay_sec", type=float, default=420.0)
    return parser.parse_args()


def _required_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _bootstrap_seed(
    source_manifest: dict[str, Any], device: str, fallback: int
) -> int:
    try:
        return int(source_manifest["experiments"][device]["bootstrap"]["seed"])
    except (KeyError, TypeError, ValueError):
        return int(fallback)


def main() -> None:
    args = parse_args()
    if int(args.n_resamples) != 2000:
        raise ValueError("--n_resamples must be exactly 2000 for this protocol.")
    if not 0.0 < float(args.ci) < 100.0:
        raise ValueError("--ci must be between 0 and 100.")

    input_dir = Path(args.input_dir).expanduser().resolve(strict=True)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")

    source_manifest_path = _required_file(input_dir / "manifest.json")
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    bootstrap_args = SimpleNamespace(
        n_resamples=int(args.n_resamples),
        ci=float(args.ci),
        trend_exclusion_l_min=float(args.trend_exclusion_l_min),
    )
    output_manifest: dict[str, Any] = {
        "source_dir": str(input_dir),
        "source_manifest": str(source_manifest_path),
        "n_resamples": int(args.n_resamples),
        "ci": f"{float(args.ci):g}% percentile interval",
        "estimand": "window-level metrics with patient-cluster resampling",
        "draw_rule": "draw N patient IDs with replacement from N eligible patients",
        "duplication_rule": (
            "A patient drawn k times contributes all eligible windows and pairs k times."
        ),
        "mape": "mean(abs(prediction-reference)/reference)*100",
        "evaluation_modes": {
            "contemporaneous": "prediction and device reference from the same window",
            "oracle_forward_delay": (
                "minimum absolute-error device reference within the same patient and "
                "record from prediction time through the configured maximum device "
                "delay, selected separately per model; "
                "optimistic sensitivity analysis, not prospective performance"
            ),
        },
        "repeated_measures_bland_altman": (
            "One-way random-intercept method-of-moments decomposition of paired "
            "window differences; corrected LoA = bias +/- 1.96 * "
            "sqrt(between-patient variance + within-patient variance)."
        ),
        "repeated_measures_percentage_error": (
            "1.96 * corrected SD / abs((mean prediction + mean reference)/2) * 100"
        ),
        "devices": {},
    }

    for offset, device in enumerate(("vigilance", "cardioq")):
        input_device = input_dir / device
        output_device = out_dir / device
        output_device.mkdir(parents=True, exist_ok=False)
        predictions = pd.read_csv(
            _required_file(input_device / "heldout_window_predictions.csv")
        )
        jobs: list[
            tuple[pd.DataFrame, dict[str, str], pd.DataFrame | None, str]
        ] = [
            (
                predictions,
                {model: CO_REF_COL for model in MODEL_ORDER},
                None,
                "contemporaneous",
            )
        ]
        point_frames = [
            _point_metrics(
                predictions,
                {model: CO_REF_COL for model in MODEL_ORDER},
                "contemporaneous",
            )
        ]
        if device == "cardioq":
            pairs = pd.read_csv(
                _required_file(input_device / "heldout_adjacent_trend_pairs.csv")
            )
            jobs[0] = (
                predictions,
                {model: CO_REF_COL for model in MODEL_ORDER},
                pairs,
                "contemporaneous",
            )

        delay_sec = (
            float(args.vigilance_delay_sec)
            if device == "vigilance"
            else float(args.cardioq_delay_sec)
        )
        matched, matches = _oracle_delay_matches(
            predictions,
            delay_sec=delay_sec,
            time_column=args.time_column,
            device_name=device,
        )
        oracle_reference = {
            model: f"oracle_ref_{model}" for model in MODEL_ORDER
        }
        mode = f"oracle_min_abs_error_forward_{delay_sec:g}s"
        jobs.append((matched, oracle_reference, None, mode))
        point_frames.append(_point_metrics(matched, oracle_reference, mode))
        matches_path = output_device / f"{device}_oracle_delay_matches.csv"
        matched_path = output_device / "heldout_window_predictions_with_oracle_refs.csv"
        _write_csv(matches, matches_path)
        _write_csv(matched, matched_path)

        seed = _bootstrap_seed(source_manifest, device, int(args.seed) + offset)
        summary_frames = []
        replicate_frames = []
        draw_info: dict[str, Any] | None = None
        for windows, references, pairs, mode in jobs:
            summary, replicates, current_draw_info = _cluster_bootstrap(
                windows,
                references,
                pairs,
                evaluation_mode=mode,
                args=bootstrap_args,
                seed=seed,
            )
            summary_frames.append(summary)
            replicate_frames.append(replicates)
            if draw_info is None:
                draw_info = current_draw_info

        point = pd.concat(point_frames, ignore_index=True)
        summary = pd.concat(summary_frames, ignore_index=True)
        replicates = pd.concat(replicate_frames, ignore_index=True)
        point_path = output_device / "point_metrics_full.csv"
        summary_path = output_device / "patient_cluster_bootstrap_full_summary.csv"
        replicates_path = (
            output_device / "patient_cluster_bootstrap_full_replicates.csv"
        )
        _write_csv(point, point_path)
        _write_csv(summary, summary_path)
        _write_csv(replicates, replicates_path)
        output_manifest["devices"][device] = {
            "seed": seed,
            "bootstrap": draw_info,
            "evaluation_modes": [job[3] for job in jobs],
            "outputs": {
                "point_metrics": str(point_path),
                "bootstrap_summary": str(summary_path),
                "bootstrap_replicates": str(replicates_path),
                "oracle_matches": str(matches_path),
                "oracle_window_predictions": str(matched_path),
            },
        }

    manifest_path = out_dir / "full_metrics_manifest.json"
    manifest_path.write_text(
        json.dumps(
            _json_value(output_manifest), indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {manifest_path}")


if __name__ == "__main__":
    main()
