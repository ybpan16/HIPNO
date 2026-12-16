#!/usr/bin/env python3
"""Patient-cluster bootstrap for identifiable counterfactual change estimands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hipno.evaluation.paper_eval_shared import (
    bootstrap_cluster_means,
    clean_subjects,
    require_columns,
)


CHANGE_COLUMNS = (
    ("dMAP_physics_mmHg", "mmHg"),
    ("dMAP_blend_mmHg", "mmHg"),
    ("dPP_physics_mmHg", "mmHg"),
    ("dPP_blend_mmHg", "mmHg"),
    ("dCO_cal_L_min", "L/min"),
    ("dlog_tau", "log_s"),
    ("dPv_mmHg", "mmHg"),
    ("dU_mean", "arbitrary_unit"),
)

EXPECTED_RESPONSE_PAIRS = (
    ("expect_dMAP_physics_mmHg", "dMAP_physics_mmHg", "dMAP_physics"),
    ("expect_dDBP_physics_mmHg", "dDBP_physics_mmHg", "dDBP_physics"),
    ("expect_dPP_physics_mmHg", "dPP_physics_mmHg", "dPP_physics"),
    ("expect_dCO_cal_L_min", "dCO_cal_L_min", "dCO_cal"),
    ("expect_dlog_tau", "dlog_tau", "dlog_tau"),
    ("expect_dPv_mmHg", "dPv_mmHg", "dPv"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counterfactual_windows", type=Path, required=True)
    parser.add_argument("--counterfactual_scenarios", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--subject_col", default="subject_id")
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--ci", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=20260720)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.n_resamples != 2000:
        raise ValueError("--n_resamples must be exactly 2000 for this protocol.")
    if not 0.0 < float(args.ci) < 100.0:
        raise ValueError("--ci must be between 0 and 100.")
    for path in (args.counterfactual_windows, args.counterfactual_scenarios):
        if not path.is_file():
            raise FileNotFoundError(path)


def _scenario_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = [
        "scenario",
        *[expectation for expectation, _, _ in EXPECTED_RESPONSE_PAIRS],
    ]
    require_columns(frame, required, str(path))
    frame = frame.loc[:, required].copy()
    frame["scenario"] = frame["scenario"].astype(str)
    if bool(frame["scenario"].duplicated().any()):
        raise ValueError("Counterfactual scenario names must be unique.")
    return frame


def _window_table(args: argparse.Namespace, scenarios: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(args.counterfactual_windows)
    required = list(
        dict.fromkeys(
            [
                args.subject_col,
                "scenario",
                *[column for column, _ in CHANGE_COLUMNS],
                *[response for _, response, _ in EXPECTED_RESPONSE_PAIRS],
                "dMAP_blend_mmHg",
                "dPP_blend_mmHg",
            ]
        )
    )
    require_columns(frame, required, str(args.counterfactual_windows))
    if "split" in frame.columns:
        frame = frame.loc[frame["split"].astype(str) == args.split].copy()
    frame[args.subject_col] = clean_subjects(
        frame[args.subject_col], str(args.counterfactual_windows)
    )
    frame["scenario"] = frame["scenario"].astype(str)
    observed = set(frame["scenario"])
    defined = set(scenarios["scenario"])
    if observed != defined:
        raise ValueError(
            f"Scenario mismatch: missing={sorted(defined-observed)}, "
            f"extra={sorted(observed-defined)}"
        )

    expectation_columns = [
        expectation for expectation, _, _ in EXPECTED_RESPONSE_PAIRS
    ]
    embedded_expectations = [
        column for column in expectation_columns if column in frame.columns
    ]
    if embedded_expectations and set(embedded_expectations) != set(
        expectation_columns
    ):
        missing = sorted(set(expectation_columns).difference(embedded_expectations))
        raise ValueError(
            "Counterfactual windows contain only part of the scenario expectation "
            f"schema; missing={missing}."
        )
    if embedded_expectations:
        embedded = frame.loc[:, ["scenario", *expectation_columns]].merge(
            scenarios,
            on="scenario",
            how="left",
            validate="many_to_one",
            suffixes=("__window", "__scenario"),
        )
        for column in expectation_columns:
            window_values = pd.to_numeric(
                embedded[f"{column}__window"], errors="coerce"
            ).to_numpy(float)
            scenario_values = pd.to_numeric(
                embedded[f"{column}__scenario"], errors="coerce"
            ).to_numpy(float)
            equal = (np.isnan(window_values) & np.isnan(scenario_values)) | (
                np.isfinite(window_values)
                & np.isfinite(scenario_values)
                & (window_values == scenario_values)
            )
            if not bool(equal.all()):
                raise ValueError(
                    "Counterfactual window expectations disagree with the canonical "
                    f"scenario table for {column}."
                )

    # Scenario expectations come from the canonical scenario table only.
    frame = frame.loc[:, required].copy()
    numeric = [
        column
        for column in required
        if column not in {args.subject_col, "scenario"}
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if not np.isfinite(frame[numeric].to_numpy(float)).all():
        raise ValueError("Counterfactual response columns must all be finite.")
    return frame.merge(scenarios, on="scenario", how="left", validate="many_to_one")


def _direction_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    work = frame.copy()
    direction_columns: list[str] = []
    active_columns: list[str] = []
    for expectation, response, label in EXPECTED_RESPONSE_PAIRS:
        expected = pd.to_numeric(work[expectation], errors="coerce").to_numpy(float)
        active = np.isfinite(expected)
        if bool((~np.isin(expected[active], (-1.0, 1.0))).any()):
            raise ValueError(
                f"Active values in {expectation} must be -1 or +1."
            )
        active_column = f"active__{label}"
        pass_column = f"direction_pct__{label}"
        work[active_column] = active.astype(int)
        work[pass_column] = np.where(
            active,
            (
                np.sign(work[response].to_numpy(float)) == expected
            ).astype(float)
            * 100.0,
            np.nan,
        )
        active_columns.append(active_column)
        direction_columns.append(pass_column)

        if label == "dMAP_physics":
            blend_column = "direction_pct__dMAP_blend"
            work[blend_column] = np.where(
                active,
                (
                    np.sign(work["dMAP_blend_mmHg"].to_numpy(float)) == expected
                ).astype(float)
                * 100.0,
                np.nan,
            )
            direction_columns.append(blend_column)
        if label == "dPP_physics":
            blend_column = "direction_pct__dPP_blend"
            work[blend_column] = np.where(
                active,
                (
                    np.sign(work["dPP_blend_mmHg"].to_numpy(float)) == expected
                ).astype(float)
                * 100.0,
                np.nan,
            )
            direction_columns.append(blend_column)

    active_matrix = work[active_columns].to_numpy(int)
    if bool((active_matrix.sum(axis=1) == 0).any()):
        raise ValueError("Every counterfactual row must have an active expected direction.")
    physics_pass = []
    for expectation, response, _ in EXPECTED_RESPONSE_PAIRS:
        expected = pd.to_numeric(work[expectation], errors="coerce").to_numpy(float)
        active = np.isfinite(expected)
        physics_pass.append(
            (~active) | (np.sign(work[response].to_numpy(float)) == expected)
        )
    work["direction_pct__all_active_physics_responses"] = (
        np.logical_and.reduce(physics_pass).astype(float) * 100.0
    )
    direction_columns.append("direction_pct__all_active_physics_responses")
    return work, direction_columns


def _assert_outputs_absent(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"Bootstrap outputs already exist: {existing}")


def run(args: argparse.Namespace) -> None:
    _validate_args(args)
    scenarios = _scenario_table(args.counterfactual_scenarios)
    windows = _window_table(args, scenarios)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "change_summary": args.out_dir / "counterfactual_changes_bootstrap.csv",
        "change_replicates": args.out_dir
        / "counterfactual_changes_bootstrap_replicates.csv",
        "direction_summary": args.out_dir
        / "counterfactual_direction_bootstrap.csv",
        "direction_replicates": args.out_dir
        / "counterfactual_direction_bootstrap_replicates.csv",
        "manifest": args.out_dir / "counterfactual_bootstrap_manifest.json",
    }
    _assert_outputs_absent(list(paths.values()))

    change_summaries = []
    change_replicates = []
    direction_summaries = []
    direction_replicates = []
    seed_offset = 0
    unit_map = dict(CHANGE_COLUMNS)
    for scenario in scenarios["scenario"].astype(str):
        scenario_windows = windows.loc[windows["scenario"] == scenario].copy()
        change_columns = [column for column, _ in CHANGE_COLUMNS]
        summary, replicates = bootstrap_cluster_means(
            scenario_windows,
            subject_col=args.subject_col,
            value_columns=change_columns,
            n_resamples=args.n_resamples,
            seed=args.seed + seed_offset,
            ci=args.ci,
            source=f"counterfactual scenario {scenario}",
        )
        seed_offset += 1
        summary.insert(0, "scenario", scenario)
        summary.insert(3, "unit", summary["metric"].map(unit_map))
        replicates.insert(0, "scenario", scenario)
        change_summaries.append(summary)
        change_replicates.append(replicates)

        directional_windows, direction_columns = _direction_columns(scenario_windows)
        active_direction_columns = [
            column
            for column in direction_columns
            if np.isfinite(
                pd.to_numeric(
                    directional_windows[column], errors="coerce"
                ).to_numpy(float)
            ).all()
        ]
        direction_summary, direction_samples = bootstrap_cluster_means(
            directional_windows,
            subject_col=args.subject_col,
            value_columns=active_direction_columns,
            n_resamples=args.n_resamples,
            seed=args.seed + seed_offset,
            ci=args.ci,
            source=f"counterfactual directions {scenario}",
        )
        seed_offset += 1
        direction_summary.insert(0, "scenario", scenario)
        direction_summary["metric"] = direction_summary["metric"].str.replace(
            "direction_pct__", "", regex=False
        )
        direction_summary.insert(3, "unit", "%")
        direction_samples.insert(0, "scenario", scenario)
        direction_summaries.append(direction_summary)
        direction_replicates.append(direction_samples)

    change_summary = pd.concat(change_summaries, ignore_index=True)
    change_samples = pd.concat(change_replicates, ignore_index=True)
    direction_summary = pd.concat(direction_summaries, ignore_index=True)
    direction_samples = pd.concat(direction_replicates, ignore_index=True)
    change_summary.to_csv(paths["change_summary"], index=False)
    change_samples.to_csv(paths["change_replicates"], index=False)
    direction_summary.to_csv(paths["direction_summary"], index=False)
    direction_samples.to_csv(paths["direction_replicates"], index=False)

    manifest: dict[str, Any] = {
        "protocol": "nonparametric patient-cluster bootstrap",
        "windows_input": str(args.counterfactual_windows.resolve()),
        "scenario_input": str(args.counterfactual_scenarios.resolve()),
        "split": args.split,
        "n_scenarios": len(scenarios),
        "n_resamples": args.n_resamples,
        "ci": f"{args.ci:g}% percentile interval",
        "seed": args.seed,
        "draw_rule": (
            "Within each scenario, draw N patient IDs with replacement from N eligible patients."
        ),
        "duplication_rule": (
            "A patient drawn k times contributes all counterfactual windows k times."
        ),
        "estimands": {
            "window_mean": "mean change or pass percentage over duplicated windows",
            "patient_balanced_mean": (
                "first average within each selected patient occurrence, then average "
                "across patient occurrences"
            ),
        },
        "direction_rule": (
            "sign of each model response equals the prespecified -1/+1 scenario direction"
        ),
        "not_applicable_metrics": {
            "MAE_RMSE_MAPE_bias_LoA_PE_r_rho": (
                "No observed patient-level response under the hypothetical intervention "
                "is available. Computing agreement metrics would invent a reference."
            )
        },
        "outputs": {name: str(path.resolve()) for name, path in paths.items()},
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for path in paths.values():
        print(f"[saved] {path}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
