#!/usr/bin/env python3
"""Render the fixed 13-scenario counterfactual protocol as a paper table."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hipno.calibration.co_calibration import CO_CALIBRATION_PROTOCOL_ID
from hipno.counterfactual.counterfactual_v9_protocol import (
    EXPECTED_DIRECTION_COLUMNS,
    PAPER_CO_PRED_COLUMN,
    PAPER_SCENARIO_COUNT,
    PAPER_SPLIT,
    PROTOCOL_ID,
    SCENARIO_DISPLAY,
    validate_paper_scenarios,
)

SUMMARY_COLUMNS = (
    "scenario",
    "n_windows",
    "dMAP_physics_mmHg_median",
    "dPP_physics_mmHg_median",
    "dCO_cal_L_min_median",
    "all_expected_direction_pass_rate",
    "n_expected_direction_outcomes",
)
WINDOW_KEY_COLUMNS = ("subject_id", "record_id", "clean_window_order")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: Any, *, label: str) -> str:
    digest = str(value).strip()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a lowercase 64-character SHA256 digest.")
    return digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--counterfactual_dir",
        type=Path,
        default=Path("counterfactual_v9_drug_motivated"),
    )
    parser.add_argument("--out_dir", type=Path, default=None)
    return parser.parse_args()


def _signed(value: float, digits: int) -> str:
    if abs(float(value)) < 0.5 * 10.0 ** (-digits):
        return f"{0.0:.{digits}f}"
    return f"{float(value):+.{digits}f}"


def _axis_markdown(row: pd.Series) -> str:
    parts: list[str] = []
    if abs(float(row["delta_log_tau"])) > 0.0:
        parts.append(f"dlog(tau)={_signed(row['delta_log_tau'], 2)}")
    if abs(float(row["delta_log_U"])) > 0.0:
        parts.append(f"dlog(U)={_signed(row['delta_log_U'], 2)}")
    if abs(float(row["delta_Pv_mmHg"])) > 0.0:
        parts.append(f"dPv={_signed(row['delta_Pv_mmHg'], 1)} mmHg")
    return "; ".join(parts)


def _axis_latex(row: pd.Series) -> str:
    parts: list[str] = []
    if abs(float(row["delta_log_tau"])) > 0.0:
        parts.append(rf"$\Delta\log\tau={_signed(row['delta_log_tau'], 2)}$")
    if abs(float(row["delta_log_U"])) > 0.0:
        parts.append(rf"$\Delta\log U={_signed(row['delta_log_U'], 2)}$")
    if abs(float(row["delta_Pv_mmHg"])) > 0.0:
        parts.append(rf"$\Delta P_v={_signed(row['delta_Pv_mmHg'], 1)}$ mmHg")
    return "; ".join(parts)


def _latex_escape(value: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
    }
    out = str(value)
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def _build_table(counterfactual_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    scenario_path = counterfactual_dir / "counterfactual_scenarios.csv"
    summary_path = counterfactual_dir / "counterfactual_summary.csv"
    window_path = counterfactual_dir / "counterfactual_window_responses.csv"
    lineage_path = counterfactual_dir / "counterfactual_summary.json"
    for path in (scenario_path, summary_path, window_path, lineage_path):
        if not path.exists():
            raise FileNotFoundError(path)

    scenarios = validate_paper_scenarios(
        pd.read_csv(scenario_path),
        source=str(scenario_path.resolve()),
    )
    summary = pd.read_csv(summary_path, usecols=list(SUMMARY_COLUMNS))
    if len(scenarios) != PAPER_SCENARIO_COUNT or len(summary) != PAPER_SCENARIO_COUNT:
        raise ValueError(
            f"Expected {PAPER_SCENARIO_COUNT} scenarios and summaries, "
            f"got {len(scenarios)} and {len(summary)}."
        )
    scenario_set = set(scenarios["scenario"].astype(str))

    table = scenarios.merge(summary, on="scenario", how="left", validate="one_to_one")
    if table[list(SUMMARY_COLUMNS[1:])].isna().any(axis=None):
        raise ValueError("The scenario summary contains missing paper-table values.")
    numeric_summary_columns = list(SUMMARY_COLUMNS[1:])
    numeric_summary = table[numeric_summary_columns].apply(pd.to_numeric, errors="raise").to_numpy(float)
    if not np.isfinite(numeric_summary).all():
        raise ValueError("Counterfactual paper-table summaries must all be finite.")
    pass_rates = table["all_expected_direction_pass_rate"].to_numpy(float)
    if bool(((pass_rates < 0.0) | (pass_rates > 1.0)).any()):
        raise ValueError("Counterfactual pass rates must lie in [0, 1].")
    expected_outcome_counts = scenarios[
        [f"expect_{column}" for column in EXPECTED_DIRECTION_COLUMNS]
    ].notna().sum(axis=1).to_numpy(int)
    observed_outcome_counts = table["n_expected_direction_outcomes"].to_numpy(float)
    if not np.equal(observed_outcome_counts, np.floor(observed_outcome_counts)).all():
        raise ValueError("Expected-direction outcome counts must be integers.")
    if not np.array_equal(
        observed_outcome_counts.astype(int),
        expected_outcome_counts,
    ):
        raise ValueError("Summary expected-direction counts disagree with the canonical protocol.")
    summary_window_counts = table["n_windows"].to_numpy(float)
    if not np.equal(summary_window_counts, np.floor(summary_window_counts)).all():
        raise ValueError("Scenario window counts must be integers.")
    if bool((summary_window_counts <= 0).any()):
        raise ValueError("Every scenario must contain at least one evaluated window.")

    window = pd.read_csv(window_path, usecols=[*WINDOW_KEY_COLUMNS, "scenario"])
    duplicated = window.duplicated([*WINDOW_KEY_COLUMNS, "scenario"], keep=False)
    if bool(duplicated.any()):
        examples = window.loc[duplicated, [*WINDOW_KEY_COLUMNS, "scenario"]].head(8)
        raise ValueError(f"Window-response keys are duplicated; examples:\n{examples}")
    scenarios_per_window = window.groupby(
        list(WINDOW_KEY_COLUMNS),
        dropna=False,
        sort=False,
    )["scenario"].nunique()
    if not bool((scenarios_per_window == PAPER_SCENARIO_COUNT).all()):
        examples = scenarios_per_window[scenarios_per_window != PAPER_SCENARIO_COUNT].head(8).to_dict()
        raise ValueError(
            f"Every paper-cohort window must contain all {PAPER_SCENARIO_COUNT} scenarios; "
            f"examples={examples}"
        )
    counts = window.groupby("scenario").agg(
        windows=("subject_id", "size"),
        patients=("subject_id", "nunique"),
    )
    if set(counts.index.astype(str)) != scenario_set:
        raise ValueError("Window-response scenarios do not match the saved protocol.")
    if counts["windows"].nunique() != 1 or counts["patients"].nunique() != 1:
        raise ValueError(f"Scenario cohorts differ:\n{counts}")
    if not np.array_equal(
        summary_window_counts.astype(int),
        counts.loc[table["scenario"], "windows"].to_numpy(int),
    ):
        raise ValueError("Summary and window-response scenario counts disagree.")

    table["display_scenario"] = table["scenario"].map(lambda value: SCENARIO_DISPLAY[str(value)][0])
    table["clinical_class_examples"] = table["scenario"].map(lambda value: SCENARIO_DISPLAY[str(value)][1])
    table["axis_perturbation"] = table.apply(_axis_markdown, axis=1)
    table["pass_rate_pct"] = 100.0 * table["all_expected_direction_pass_rate"].astype(float)
    output_columns = [
        "scenario",
        "display_scenario",
        "clinical_class_examples",
        "axis_perturbation",
        "delta_log_tau",
        "delta_log_U",
        "delta_Pv_mmHg",
        "dMAP_physics_mmHg_median",
        "dPP_physics_mmHg_median",
        "dCO_cal_L_min_median",
        "pass_rate_pct",
        "n_expected_direction_outcomes",
        "n_windows",
    ]
    with lineage_path.open("r", encoding="utf-8") as handle:
        lineage = json.load(handle)
    if lineage.get("protocol_id") != PROTOCOL_ID:
        raise ValueError(
            f"Counterfactual lineage is not the fixed {PROTOCOL_ID} protocol."
        )
    if lineage.get("scenario_selection") != "fixed_before_evaluation":
        raise ValueError("Counterfactual scenarios must be selected before responses are evaluated.")
    if int(lineage.get("n_scenarios", -1)) != PAPER_SCENARIO_COUNT:
        raise ValueError(
            f"Counterfactual lineage must report exactly {PAPER_SCENARIO_COUNT} scenarios."
        )
    if lineage.get("full_dataset_evaluation") is not True:
        raise ValueError("Counterfactual paper tables require a full-dataset evaluation.")
    if lineage.get("complete_calibrated_co_cohort") is not True:
        raise ValueError("Counterfactual paper tables require the complete calibrated-CO cohort.")
    if lineage.get("split") != PAPER_SPLIT:
        raise ValueError(
            f"Counterfactual paper tables require split={PAPER_SPLIT!r}, got {lineage.get('split')!r}."
        )
    if lineage.get("co_pred_column") != PAPER_CO_PRED_COLUMN:
        raise ValueError(
            "Counterfactual paper tables require the prespecified Model D CO readout; "
            f"got {lineage.get('co_pred_column')!r}."
        )
    if int(lineage.get("n_response_rows", -1)) != len(window):
        raise ValueError("Counterfactual lineage and window-response row counts disagree.")
    calibrated_windows = lineage.get("n_calibrated_co_csv_windows")
    used_windows = lineage.get("n_calibrated_co_keys_used")
    unused_windows = lineage.get("n_unused_calibrated_co_keys")
    for name, value in (
        ("n_calibrated_co_csv_windows", calibrated_windows),
        ("n_calibrated_co_keys_used", used_windows),
        ("n_unused_calibrated_co_keys", unused_windows),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Counterfactual lineage {name} must be a non-negative integer.")
    if calibrated_windows <= 0 or used_windows != calibrated_windows or unused_windows != 0:
        raise ValueError("Counterfactual lineage does not represent the complete calibrated-CO cohort.")
    if len(window) != used_windows * PAPER_SCENARIO_COUNT:
        raise ValueError("Counterfactual response rows must equal calibrated windows times 13 scenarios.")
    recorded_outputs = lineage.get("outputs")
    recorded_output_sha256 = lineage.get("output_sha256")
    if not isinstance(recorded_outputs, dict) or not isinstance(recorded_output_sha256, dict):
        raise TypeError("Counterfactual lineage must bind every source table by path and SHA256.")
    for output_key, source_path in (
        ("scenario_csv", scenario_path.resolve()),
        ("summary_csv", summary_path.resolve()),
        ("window_csv", window_path.resolve()),
    ):
        recorded_path = Path(str(recorded_outputs.get(output_key, ""))).expanduser().resolve()
        if recorded_path != source_path:
            raise ValueError(
                f"Counterfactual lineage records the wrong {output_key}: "
                f"{recorded_path} versus {source_path}."
            )
        expected_output_digest = _require_sha256(
            recorded_output_sha256.get(output_key),
            label=f"Counterfactual {output_key} SHA256",
        )
        observed_output_digest = _sha256_file(source_path)
        if observed_output_digest != expected_output_digest:
            raise ValueError(
                f"Counterfactual {output_key} changed after evaluation: expected "
                f"{expected_output_digest}, observed {observed_output_digest}."
            )
    checkpoint_sha256 = _require_sha256(
        lineage.get("checkpoint_sha256"),
        label="Counterfactual checkpoint_sha256",
    )
    source_meta_csv = Path(str(lineage.get("source_meta_csv", ""))).expanduser().resolve()
    source_meta_csv_sha256 = _require_sha256(
        lineage.get("source_meta_csv_sha256"),
        label="Counterfactual source_meta_csv_sha256",
    )
    if not source_meta_csv.is_file():
        raise FileNotFoundError(f"Counterfactual metadata CSV is missing: {source_meta_csv}")
    observed_meta_digest = _sha256_file(source_meta_csv)
    if observed_meta_digest != source_meta_csv_sha256:
        raise ValueError(
            "Counterfactual metadata CSV changed after evaluation: "
            f"expected {source_meta_csv_sha256}, observed {observed_meta_digest}."
        )
    if lineage.get("co_calibration_protocol_id") != CO_CALIBRATION_PROTOCOL_ID:
        raise ValueError(
            "Counterfactual lineage does not use the exact manuscript A--E CO calibration protocol."
        )
    co_calibrator_artifact_id = _require_sha256(
        lineage.get("co_calibrator_artifact_id"),
        label="Counterfactual co_calibrator_artifact_id",
    )
    co_summary_sha256 = _require_sha256(
        lineage.get("co_calibration_summary_sha256"),
        label="Counterfactual co_calibration_summary_sha256",
    )
    calibrated_co_csv_sha256 = _require_sha256(
        lineage.get("calibrated_co_csv_sha256"),
        label="Counterfactual calibrated_co_csv_sha256",
    )
    co_summary_source = Path(str(lineage.get("co_calibration_summary_json", ""))).expanduser().resolve()
    calibrated_co_source = Path(str(lineage.get("calibrated_co_csv", ""))).expanduser().resolve()
    for source_path, expected_digest, label in (
        (co_summary_source, co_summary_sha256, "CO calibration summary"),
        (calibrated_co_source, calibrated_co_csv_sha256, "calibrated CO CSV"),
    ):
        if not source_path.is_file():
            raise FileNotFoundError(f"{label} recorded by the counterfactual run is missing: {source_path}")
        observed_digest = _sha256_file(source_path)
        if observed_digest != expected_digest:
            raise ValueError(
                f"{label} changed after counterfactual evaluation: "
                f"expected SHA256 {expected_digest}, observed {observed_digest}."
            )
    metadata = {
        "protocol_id": lineage["protocol_id"],
        "source_scenarios": str(scenario_path.resolve()),
        "source_summary": str(summary_path.resolve()),
        "source_windows": str(window_path.resolve()),
        "source_lineage": str(lineage_path.resolve()),
        "checkpoint": lineage.get("checkpoint"),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_state": lineage.get("checkpoint_state"),
        "architecture": lineage.get("architecture"),
        "training_variant": lineage.get("training_variant"),
        "source_meta_csv": str(source_meta_csv),
        "source_meta_csv_sha256": source_meta_csv_sha256,
        "co_pred_column": lineage.get("co_pred_column"),
        "co_calibration_protocol_id": lineage.get("co_calibration_protocol_id"),
        "co_calibrator_artifact_id": co_calibrator_artifact_id,
        "co_calibration_summary_json": str(co_summary_source),
        "co_calibration_summary_sha256": co_summary_sha256,
        "calibrated_co_csv": str(calibrated_co_source),
        "calibrated_co_csv_sha256": calibrated_co_csv_sha256,
        "split": lineage.get("split"),
        "n_scenarios": int(len(table)),
        "n_windows_per_scenario": int(counts["windows"].iloc[0]),
        "n_patients": int(counts["patients"].iloc[0]),
        "response_aggregation": "window-level median",
        "pass_definition": "fraction of windows satisfying every prespecified expected direction",
        "claim_guardrail": lineage.get("claim_guardrail"),
    }
    return table.loc[:, output_columns].copy(), metadata


def _markdown(table: pd.DataFrame) -> str:
    lines = [
        "| Scenario | Clinical class and examples | Axis perturbation | dMAP (mmHg) | dPP (mmHg) | dCO (L/min) | Pass |\n",
        "|---|---|---|---:|---:|---:|---:|\n",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["display_scenario"]),
                    str(row["clinical_class_examples"]),
                    str(row["axis_perturbation"]),
                    _signed(row["dMAP_physics_mmHg_median"], 1),
                    _signed(row["dPP_physics_mmHg_median"], 1),
                    _signed(row["dCO_cal_L_min_median"], 2),
                    f"{float(row['pass_rate_pct']):.1f}%",
                ]
            )
            + " |\n"
        )
    lines.extend(
        [
            "\nPressure entries are window-level median physics-branch waveform responses; dCO is the "
            "window-level median response from the fixed baseline CO calibration.\n",
            "Pass is the fraction of windows satisfying every prespecified expected direction for the "
            "scenario. These are drug-motivated model-space diagnostics, not observed or causal drug "
            "effects.\n",
            "All 13 scenarios are fixed by the protocol before counterfactual responses are evaluated.\n",
        ]
    )
    return "".join(lines)


def _latex(
    table: pd.DataFrame,
    n_windows: int,
    n_patients: int,
) -> str:
    lines = [
        r"% Requires \usepackage{booktabs,threeparttable}",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Drug-motivated counterfactual diagnostic scenarios on the CO-calibrated "
            rf"test cohort ({n_windows:,} windows from {n_patients} patients).}}"
        ),
        r"\label{tab:counterfactual_clinical}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{threeparttable}",
        r"\begin{tabular}{p{0.14\textwidth} p{0.27\textwidth} p{0.21\textwidth} rrrr}",
        r"\toprule",
        r"Scenario & Clinical class and examples & Axis perturbation & $\Delta$MAP & $\Delta$PP & $\Delta$CO & Pass \\",
        r"\midrule",
    ]
    group_ends = {5, 7}
    for position, (_, row) in enumerate(table.iterrows()):
        values = [
            _latex_escape(str(row["display_scenario"])),
            _latex_escape(str(row["clinical_class_examples"])),
            _axis_latex(row),
            f"${_signed(row['dMAP_physics_mmHg_median'], 1)}$",
            f"${_signed(row['dPP_physics_mmHg_median'], 1)}$",
            f"${_signed(row['dCO_cal_L_min_median'], 2)}$",
            f"{float(row['pass_rate_pct']):.1f}\\%",
        ]
        lines.append(" & ".join(values) + r" \\")
        if position in group_ends:
            lines.append(r"\addlinespace[2pt]")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}",
            r"\footnotesize",
            r"\item Pressure entries are window-level median physics-branch waveform responses (mmHg); $\Delta$CO is the window-level median response from the fixed baseline CO calibration (L/min).",
            r"\item Pass denotes the fraction of windows satisfying every prespecified expected response direction for that scenario; scenarios specify three or four directional outcomes.",
            r"\item All 13 scenarios are fixed by the protocol before counterfactual responses are evaluated.",
            r"\item $\Delta\log\tau$ and $\Delta\log U$ are dimensionless model-space perturbations; $\Delta P_v$ is in mmHg. The calibrated CO readout holds the baseline window-specific calibration fixed during each intervention.",
            r"\item These are drug-motivated model-space diagnostics without medication timestamps or observed treatment responses. Clinical classes and examples motivate the perturbations but do not define estimated doses or causal drug effects.",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    counterfactual_dir = args.counterfactual_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir is not None else counterfactual_dir / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "counterfactual_paper_table.csv"
    md_path = out_dir / "counterfactual_paper_table.md"
    tex_path = out_dir / "counterfactual_paper_table.tex"
    manifest_path = out_dir / "counterfactual_paper_table_manifest.json"
    output_paths = (csv_path, md_path, tex_path, manifest_path)
    existing_outputs = [str(path) for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(f"Counterfactual paper-table outputs already exist: {existing_outputs}")
    table, metadata = _build_table(counterfactual_dir)
    table.to_csv(csv_path, index=False)
    md_path.write_text(_markdown(table), encoding="utf-8")
    tex_path.write_text(
        _latex(
            table,
            metadata["n_windows_per_scenario"],
            metadata["n_patients"],
        ),
        encoding="utf-8",
    )
    metadata["scenario_selection"] = "fixed_before_evaluation"
    metadata["outputs"] = [str(csv_path), str(md_path), str(tex_path)]
    manifest_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for path in (*metadata["outputs"], str(manifest_path)):
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
