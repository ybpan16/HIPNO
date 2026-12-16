#!/usr/bin/env python3
"""Build counterfactual manuscript tables and the parameter-space figure.

This module is reporting-only. It reads the canonical 13-scenario definition
and the two patient-cluster bootstrap summaries; it does not rerun inference or
bootstrap sampling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hipno.counterfactual.counterfactual_v9_protocol import (
    PAPER_SCENARIO_COUNT,
    PROTOCOL_ID,
    SCENARIO_DISPLAY,
    validate_paper_scenarios,
)
from hipno.evaluation.paper_eval_shared import require_columns


BOOTSTRAP_RESAMPLES = 2000

WINDOW_METRICS = (
    "dMAP_physics_mmHg",
    "dMAP_blend_mmHg",
    "dPP_physics_mmHg",
    "dPP_blend_mmHg",
    "dCO_cal_L_min",
)

PATIENT_METRICS = (
    "dMAP_physics_mmHg",
    "dPP_physics_mmHg",
    "dCO_cal_L_min",
)

FIGURE_SCENARIOS = (
    "vasodilator_like_strong",
    "vasodilator_like_mild",
    "inotrope_like_mild",
    "inotrope_like_strong",
    "phenylephrine_like",
    "norepinephrine_like",
    "vasoconstrictor_like_mild",
    "vasoconstrictor_like_strong",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios_csv", type=Path, required=True)
    parser.add_argument("--changes_csv", type=Path, required=True)
    parser.add_argument("--directions_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def _read_csv(path: Path, required: tuple[str, ...]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    require_columns(frame, required, str(path))
    return frame


def _validated_scenarios(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return validate_paper_scenarios(pd.read_csv(path), source=str(path))


def _validate_bootstrap_summary(frame: pd.DataFrame, source: str) -> None:
    required = (
        "scenario",
        "metric",
        "estimand_level",
        "unit",
        "estimate",
        "ci_low",
        "ci_high",
        "n_patients",
        "n_windows",
        "n_resamples",
    )
    require_columns(frame, required, source)
    if bool(frame.duplicated(["scenario", "metric", "estimand_level"]).any()):
        duplicates = frame.loc[
            frame.duplicated(
                ["scenario", "metric", "estimand_level"], keep=False
            ),
            ["scenario", "metric", "estimand_level"],
        ].head(10)
        raise ValueError(
            f"{source} has duplicate summary rows: {duplicates.to_dict('records')}"
        )
    scenario_count = frame["scenario"].astype(str).nunique()
    if scenario_count != PAPER_SCENARIO_COUNT:
        raise ValueError(
            f"{source} must cover {PAPER_SCENARIO_COUNT} scenarios; got {scenario_count}."
        )
    resamples = pd.to_numeric(frame["n_resamples"], errors="coerce")
    if bool(resamples.ne(BOOTSTRAP_RESAMPLES).any()):
        values = sorted(resamples.dropna().unique().tolist())
        raise ValueError(
            f"{source} must contain exactly {BOOTSTRAP_RESAMPLES} resamples; got {values}."
        )
    intervals = frame[["estimate", "ci_low", "ci_high"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(intervals.to_numpy(float)).all():
        raise ValueError(f"{source} contains non-finite estimates or intervals.")
    if bool(
        (
            intervals["ci_low"].gt(intervals["estimate"])
            | intervals["ci_high"].lt(intervals["estimate"])
        ).any()
    ):
        raise ValueError(f"{source} contains a point estimate outside its interval.")


def _scenario_metadata(scenarios: pd.DataFrame) -> pd.DataFrame:
    metadata = scenarios.loc[
        :,
        [
            "scenario",
            "drug_motivation",
            "axis_class",
            "dose",
            "delta_log_tau",
            "delta_log_U",
            "delta_Pv_mmHg",
        ],
    ].copy()
    metadata.insert(
        1,
        "display_scenario",
        metadata["scenario"].map(
            {name: display for name, (display, _) in SCENARIO_DISPLAY.items()}
        ),
    )
    metadata.insert(
        2,
        "clinical_class_examples",
        metadata["scenario"].map(
            {name: examples for name, (_, examples) in SCENARIO_DISPLAY.items()}
        ),
    )
    if bool(
        metadata[["display_scenario", "clinical_class_examples"]].isna().any().any()
    ):
        raise RuntimeError("Canonical scenario display metadata is incomplete.")
    metadata["_scenario_order"] = np.arange(len(metadata))
    return metadata


def _wide_metrics(
    summary: pd.DataFrame,
    *,
    estimand_level: str,
    metrics: tuple[str, ...],
    source: str,
) -> pd.DataFrame:
    selected = summary.loc[
        summary["estimand_level"].astype(str).eq(estimand_level)
        & summary["metric"].astype(str).isin(metrics)
    ].copy()
    expected = PAPER_SCENARIO_COUNT * len(metrics)
    if len(selected) != expected:
        counts = selected.groupby("metric").size().to_dict()
        raise ValueError(
            f"{source} requires {expected} rows for {estimand_level}; got "
            f"{len(selected)}, counts={counts}."
        )
    values = selected.pivot(
        index="scenario",
        columns="metric",
        values=["estimate", "ci_low", "ci_high"],
    )
    values.columns = [
        f"{metric}__{stat}" for stat, metric in values.columns.to_flat_index()
    ]
    values = values.reset_index()

    counts = (
        selected.groupby("scenario", as_index=False)[
            ["n_patients", "n_windows", "n_resamples"]
        ]
        .first()
        .reset_index(drop=True)
    )
    for column in ("n_patients", "n_windows", "n_resamples"):
        consistency = selected.groupby("scenario")[column].nunique(dropna=False)
        if bool(consistency.ne(1).any()):
            raise ValueError(
                f"{source} has inconsistent {column} within a scenario."
            )
    return values.merge(counts, on="scenario", how="left", validate="one_to_one")


def _write_table(frame: pd.DataFrame, stem: Path) -> dict[str, str]:
    csv_path = stem.with_suffix(".csv")
    tex_path = stem.with_suffix(".tex")
    frame.to_csv(csv_path, index=False)
    tex_path.write_text(
        frame.to_latex(index=False, escape=True, float_format="%.4f"),
        encoding="utf-8",
    )
    return {"csv": str(csv_path.resolve()), "tex": str(tex_path.resolve())}


def _join_table(
    metadata: pd.DataFrame,
    changes: pd.DataFrame,
    directions: pd.DataFrame,
    *,
    estimand_level: str,
    metrics: tuple[str, ...],
) -> pd.DataFrame:
    change_wide = _wide_metrics(
        changes,
        estimand_level=estimand_level,
        metrics=metrics,
        source="counterfactual change summary",
    )
    direction_wide = _wide_metrics(
        directions,
        estimand_level="window_mean",
        metrics=("all_active_physics_responses",),
        source="counterfactual direction summary",
    )
    direction_columns = [
        "scenario",
        "all_active_physics_responses__estimate",
        "all_active_physics_responses__ci_low",
        "all_active_physics_responses__ci_high",
    ]
    output = metadata.merge(
        change_wide, on="scenario", how="left", validate="one_to_one"
    ).merge(
        direction_wide.loc[:, direction_columns],
        on="scenario",
        how="left",
        validate="one_to_one",
    )
    output = output.sort_values("_scenario_order").drop(columns="_scenario_order")
    required_numeric = [
        column
        for column in output.columns
        if column.endswith(("__estimate", "__ci_low", "__ci_high"))
    ]
    if not np.isfinite(output[required_numeric].to_numpy(float)).all():
        raise ValueError("Counterfactual manuscript table has missing values.")
    return output.reset_index(drop=True)


def _make_parameter_figure(
    scenarios: pd.DataFrame,
    changes: pd.DataFrame,
    *,
    png_path: Path,
    pdf_path: Path,
    dpi: int,
) -> None:
    colors = changes.loc[
        changes["estimand_level"].astype(str).eq("window_mean")
        & changes["metric"].astype(str).eq("dMAP_blend_mmHg"),
        ["scenario", "estimate"],
    ].rename(columns={"estimate": "dMAP_blend_mmHg"})
    points = scenarios.loc[
        scenarios["scenario"].astype(str).isin(FIGURE_SCENARIOS),
        ["scenario", "delta_log_tau", "delta_log_U"],
    ].merge(colors, on="scenario", how="left", validate="one_to_one")
    if set(points["scenario"].astype(str)) != set(FIGURE_SCENARIOS):
        raise ValueError("Counterfactual parameter figure is missing a canonical point.")
    if not np.isfinite(
        points[["delta_log_tau", "delta_log_U", "dMAP_blend_mmHg"]].to_numpy(float)
    ).all():
        raise ValueError("Counterfactual parameter figure contains non-finite values.")

    order = {name: index for index, name in enumerate(FIGURE_SCENARIOS)}
    points["_order"] = points["scenario"].map(order)
    points = points.sort_values("_order")
    display = {
        "vasodilator_like_strong": "Vasodilator\nstrong",
        "vasodilator_like_mild": "Vasodilator\nmild",
        "inotrope_like_mild": "Inotrope\nmild",
        "inotrope_like_strong": "Inotrope\nstrong",
        "phenylephrine_like": "Phenylephrine",
        "norepinephrine_like": "Norepinephrine",
        "vasoconstrictor_like_mild": "Vasoconstrictor\nmild",
        "vasoconstrictor_like_strong": "Vasoconstrictor\nstrong",
    }

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    values = points["dMAP_blend_mmHg"].to_numpy(float)
    bound = max(float(np.max(np.abs(values))), 1e-9)
    scatter = ax.scatter(
        points["delta_log_tau"],
        points["delta_log_U"],
        c=values,
        cmap="coolwarm",
        vmin=-bound,
        vmax=bound,
        s=105,
        edgecolors="black",
        linewidths=0.7,
        zorder=3,
    )
    for row in points.itertuples(index=False):
        x_offset = 7
        y_offset = 7
        if row.scenario == "vasodilator_like_strong":
            y_offset = -30
        elif row.scenario == "vasoconstrictor_like_strong":
            x_offset = -92
        elif row.scenario == "phenylephrine_like":
            y_offset = -28
        ax.annotate(
            display[row.scenario],
            (row.delta_log_tau, row.delta_log_U),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            fontsize=11,
        )
    ax.axhline(0.0, color="0.75", linewidth=0.8, zorder=1)
    ax.axvline(0.0, color="0.75", linewidth=0.8, zorder=1)
    ax.set_xlabel(r"$\Delta \log \tau_{\mathrm{WK}}$", fontsize=14)
    ax.set_ylabel(r"$\Delta \log U_L$", fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label(r"Blended $\Delta$MAP (mmHg)", fontsize=14)
    colorbar.ax.tick_params(labelsize=14)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    scenarios = _validated_scenarios(args.scenarios_csv)
    changes = _read_csv(
        args.changes_csv,
        (
            "scenario",
            "metric",
            "estimand_level",
            "unit",
            "estimate",
            "ci_low",
            "ci_high",
            "n_patients",
            "n_windows",
            "n_resamples",
        ),
    )
    directions = _read_csv(
        args.directions_csv,
        (
            "scenario",
            "metric",
            "estimand_level",
            "unit",
            "estimate",
            "ci_low",
            "ci_high",
            "n_patients",
            "n_windows",
            "n_resamples",
        ),
    )
    _validate_bootstrap_summary(changes, str(args.changes_csv))
    _validate_bootstrap_summary(directions, str(args.directions_csv))
    canonical_names = set(scenarios["scenario"].astype(str))
    for frame, source in (
        (changes, str(args.changes_csv)),
        (directions, str(args.directions_csv)),
    ):
        observed = set(frame["scenario"].astype(str))
        if observed != canonical_names:
            raise ValueError(
                f"{source} scenario mismatch: missing={sorted(canonical_names-observed)}, "
                f"extra={sorted(observed-canonical_names)}"
            )

    args.out_dir.mkdir(parents=True, exist_ok=False)
    metadata = _scenario_metadata(scenarios)
    window_table = _join_table(
        metadata,
        changes,
        directions,
        estimand_level="window_mean",
        metrics=WINDOW_METRICS,
    )
    patient_table = _join_table(
        metadata,
        changes,
        directions,
        estimand_level="patient_balanced_mean",
        metrics=PATIENT_METRICS,
    )
    outputs: dict[str, object] = {
        "window_table": _write_table(
            window_table, args.out_dir / "counterfactual_window_table"
        ),
        "patient_table": _write_table(
            patient_table, args.out_dir / "counterfactual_patient_table"
        ),
    }
    png_path = args.out_dir / "counterfactual_parameter_space.png"
    pdf_path = args.out_dir / "counterfactual_parameter_space.pdf"
    _make_parameter_figure(
        scenarios,
        changes,
        png_path=png_path,
        pdf_path=pdf_path,
        dpi=args.dpi,
    )
    outputs["parameter_figure"] = {
        "png": str(png_path.resolve()),
        "pdf": str(pdf_path.resolve()),
    }

    manifest = {
        "reporting_only": True,
        "protocol_id": PROTOCOL_ID,
        "scenario_count": PAPER_SCENARIO_COUNT,
        "bootstrap_resamples_required": BOOTSTRAP_RESAMPLES,
        "scenarios_input": str(args.scenarios_csv.resolve()),
        "changes_input": str(args.changes_csv.resolve()),
        "directions_input": str(args.directions_csv.resolve()),
        "window_table_estimand": "window_mean",
        "patient_table_estimand": "patient_balanced_mean",
        "direction_pass_estimand_in_both_tables": "window_mean",
        "outputs": outputs,
    }
    manifest_path = args.out_dir / "counterfactual_tables_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {manifest_path}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
