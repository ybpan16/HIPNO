"""Canonical fixed protocol for the 13 paper counterfactual experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


PROTOCOL_ID = "paper_counterfactual_13_v1"
PAPER_SCENARIO_COUNT = 13
PAPER_SPLIT = "test"
PAPER_CO_PRED_COLUMN = "pred_model_D"

EXPECTED_DIRECTION_COLUMNS = (
    "dMAP_physics_mmHg",
    "dDBP_physics_mmHg",
    "dPP_physics_mmHg",
    "dCO_cal_L_min",
    "dlog_tau",
    "dPv_mmHg",
)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario: str
    drug_motivation: str
    axis_class: str
    dose: str
    delta_log_tau: float
    delta_log_U: float
    delta_Pv_mmHg: float
    expected: tuple[tuple[str, int], ...]
    display_scenario: str
    clinical_class_examples: str


SCENARIO_SPECS = (
    ScenarioSpec(
        "vasodilator_like_mild",
        "vascular-tone decrease",
        "vascular_tone",
        "mild",
        -0.25,
        0.0,
        0.0,
        (("dMAP_physics_mmHg", -1), ("dDBP_physics_mmHg", -1), ("dlog_tau", -1)),
        "Vasodilator-like (mild)",
        "Vasodilators: nitroglycerin; nitroprusside; nicardipine",
    ),
    ScenarioSpec(
        "vasoconstrictor_like_mild",
        "vascular-tone increase",
        "vascular_tone",
        "mild",
        0.25,
        0.0,
        0.0,
        (("dMAP_physics_mmHg", 1), ("dDBP_physics_mmHg", 1), ("dlog_tau", 1)),
        "Vasoconstrictor-like (mild)",
        "Vasoconstrictive vasopressors: phenylephrine; vasopressin",
    ),
    ScenarioSpec(
        "inotrope_like_mild",
        "flow-drive increase",
        "flow_drive",
        "mild",
        0.0,
        0.25,
        0.0,
        (("dMAP_physics_mmHg", 1), ("dPP_physics_mmHg", 1), ("dCO_cal_L_min", 1)),
        "Positive-inotrope-like (mild)",
        "Positive inotropy: contractility-support-like flow-drive increase",
    ),
    ScenarioSpec(
        "vasodilator_like_strong",
        "vascular-tone decrease",
        "vascular_tone",
        "strong",
        -0.50,
        0.0,
        0.0,
        (("dMAP_physics_mmHg", -1), ("dDBP_physics_mmHg", -1), ("dlog_tau", -1)),
        "Vasodilator-like (strong)",
        "Vasodilators: nitroglycerin; nitroprusside; nicardipine",
    ),
    ScenarioSpec(
        "vasoconstrictor_like_strong",
        "vascular-tone increase",
        "vascular_tone",
        "strong",
        0.50,
        0.0,
        0.0,
        (("dMAP_physics_mmHg", 1), ("dDBP_physics_mmHg", 1), ("dlog_tau", 1)),
        "Vasoconstrictor-like (strong)",
        "Vasoconstrictive vasopressors: phenylephrine; vasopressin",
    ),
    ScenarioSpec(
        "inotrope_like_strong",
        "flow-drive increase",
        "flow_drive",
        "strong",
        0.0,
        0.50,
        0.0,
        (("dMAP_physics_mmHg", 1), ("dPP_physics_mmHg", 1), ("dCO_cal_L_min", 1)),
        "Positive-inotrope-like (strong)",
        "Positive inotropy: contractility-support-like flow-drive increase",
    ),
    ScenarioSpec(
        "venous_pressure_down",
        "venous-pressure decrease",
        "venous_pressure",
        "fixed",
        0.0,
        0.0,
        -3.0,
        (("dMAP_physics_mmHg", -1), ("dDBP_physics_mmHg", -1), ("dPv_mmHg", -1)),
        "Venous-pressure decrease",
        "Preload reduction: decongestion; venodilation; ultrafiltration",
    ),
    ScenarioSpec(
        "venous_pressure_up",
        "venous-pressure increase",
        "venous_pressure",
        "fixed",
        0.0,
        0.0,
        3.0,
        (("dMAP_physics_mmHg", 1), ("dDBP_physics_mmHg", 1), ("dPv_mmHg", 1)),
        "Venous-pressure increase",
        "Preload augmentation: fluid administration; blood products",
    ),
    ScenarioSpec(
        "phenylephrine_like",
        "vascular-tone increase with reduced flow drive",
        "composite_drug_like",
        "mild",
        0.25,
        -0.10,
        0.0,
        (
            ("dMAP_physics_mmHg", 1),
            ("dDBP_physics_mmHg", 1),
            ("dCO_cal_L_min", -1),
            ("dlog_tau", 1),
        ),
        "Phenylephrine-like",
        "Predominantly alpha-adrenergic vasopressor: phenylephrine",
    ),
    ScenarioSpec(
        "norepinephrine_like",
        "vascular-tone increase with modest flow-drive increase",
        "composite_drug_like",
        "mild",
        0.25,
        0.10,
        0.0,
        (
            ("dMAP_physics_mmHg", 1),
            ("dDBP_physics_mmHg", 1),
            ("dCO_cal_L_min", 1),
            ("dlog_tau", 1),
        ),
        "Norepinephrine-like",
        "Mixed vasopressor/inotrope: norepinephrine",
    ),
    ScenarioSpec(
        "dobutamine_like",
        "flow-drive increase with mild vascular-tone decrease",
        "composite_drug_like",
        "mild",
        -0.10,
        0.25,
        0.0,
        (("dPP_physics_mmHg", 1), ("dCO_cal_L_min", 1), ("dlog_tau", -1)),
        "Dobutamine-like",
        "Inotrope/inodilator: dobutamine",
    ),
    ScenarioSpec(
        "fluid_bolus_like",
        "flow-drive and venous-pressure increase",
        "composite_drug_like",
        "mild",
        0.0,
        0.25,
        3.0,
        (("dMAP_physics_mmHg", 1), ("dCO_cal_L_min", 1), ("dPv_mmHg", 1)),
        "Fluid-bolus-like",
        "Preload augmentation: crystalloid or colloid bolus; blood products",
    ),
    ScenarioSpec(
        "preload_reduction_like",
        "flow-drive and venous-pressure decrease",
        "composite_drug_like",
        "mild",
        0.0,
        -0.25,
        -3.0,
        (("dMAP_physics_mmHg", -1), ("dCO_cal_L_min", -1), ("dPv_mmHg", -1)),
        "Preload-reduction-like",
        "Decongestion or venodilation: furosemide; nitroglycerin; ultrafiltration",
    ),
)


SCENARIO_DISPLAY = {
    spec.scenario: (spec.display_scenario, spec.clinical_class_examples)
    for spec in SCENARIO_SPECS
}


def paper_scenarios() -> pd.DataFrame:
    names = [spec.scenario for spec in SCENARIO_SPECS]
    if len(names) != PAPER_SCENARIO_COUNT or len(set(names)) != PAPER_SCENARIO_COUNT:
        raise RuntimeError(
            f"{PROTOCOL_ID} must define exactly {PAPER_SCENARIO_COUNT} unique scenarios, got {names}."
        )
    rows: list[dict[str, object]] = []
    for spec in SCENARIO_SPECS:
        row: dict[str, object] = {
            "scenario": spec.scenario,
            "drug_motivation": spec.drug_motivation,
            "axis_class": spec.axis_class,
            "dose": spec.dose,
            "delta_log_tau": spec.delta_log_tau,
            "delta_log_U": spec.delta_log_U,
            "delta_Pv_mmHg": spec.delta_Pv_mmHg,
        }
        row.update({f"expect_{column}": np.nan for column in EXPECTED_DIRECTION_COLUMNS})
        for column, sign in spec.expected:
            if column not in EXPECTED_DIRECTION_COLUMNS or sign not in {-1, 1}:
                raise RuntimeError(f"Invalid canonical expectation: {column}={sign}")
            row[f"expect_{column}"] = sign
        rows.append(row)
    return pd.DataFrame(rows)


def validate_paper_scenarios(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    expected = paper_scenarios()
    actual = frame.reset_index(drop=True).copy()
    try:
        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_dtype=False,
            check_exact=True,
            check_like=False,
        )
    except AssertionError as exc:
        raise ValueError(f"{source} does not match the canonical fixed 13-scenario protocol: {exc}") from exc
    return actual
