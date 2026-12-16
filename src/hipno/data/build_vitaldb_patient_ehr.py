#!/usr/bin/env python3
"""Build case- and patient-level VitalDB EHR covariate tables.

This script keeps the waveform parquet files immutable. It extracts static
clinical/demographic variables from VitalDB's cases_clinical.csv and writes
tables that can be joined to model outputs by subject_id or caseid.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CORE_INPUT_COLUMNS = (
    "caseid",
    "subjectid",
    "age",
    "sex",
    "height",
    "weight",
    "bmi",
)

CASE_OUTPUT_COLUMNS = (
    "caseid",
    "subject_id",
    "age_years",
    "sex",
    "sex_male",
    "height_cm",
    "weight_kg",
    "bmi_kg_m2",
    "bmi_from_height_weight_kg_m2",
    "bsa_m2",
    "asa",
    "preop_htn",
    "preop_dm",
)

PATIENT_OUTPUT_COLUMNS = (
    "subject_id",
    "n_cases",
    "caseids",
    "age_years",
    "sex",
    "sex_male",
    "height_cm",
    "weight_kg",
    "bmi_kg_m2",
    "bmi_from_height_weight_kg_m2",
    "bsa_m2",
    "asa",
    "preop_htn",
    "preop_dm",
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Export deterministic VitalDB EHR covariate tables keyed by subject_id "
            "and caseid for downstream CO/compliance calibration."
        )
    )
    p.add_argument("--clinical_csv", required=True, help="Path to VitalDB cases_clinical.csv.")
    p.add_argument("--out_patient_csv", required=True, help="Output patient-level CSV path.")
    p.add_argument("--out_case_csv", default="", help="Optional output case-level CSV path.")
    p.add_argument(
        "--meta_csv",
        action="append",
        default=[],
        help="Optional materialized metadata CSV to report subject coverage. May be repeated.",
    )
    p.add_argument("--coverage_json", default="", help="Optional JSON coverage report path.")
    return p.parse_args()


def _require_columns(df: pd.DataFrame, required: Iterable[str], *, table_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def _numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _normalized_sex(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip().str.upper()
    out = out.replace({"MALE": "M", "FEMALE": "F", "": pd.NA})
    out = out.where(out.isin(["M", "F"]), pd.NA)
    return out


def _sex_male(sex: pd.Series) -> pd.Series:
    arr = pd.Series(np.nan, index=sex.index, dtype="float64")
    arr.loc[sex == "M"] = 1.0
    arr.loc[sex == "F"] = 0.0
    return arr


def _mode_or_na(s: pd.Series):
    vals = s.dropna()
    if vals.empty:
        return pd.NA
    modes = vals.mode(dropna=True)
    if modes.empty:
        return pd.NA
    return modes.iloc[0]


def _median_or_nan(s: pd.Series) -> float:
    vals = _numeric(s).replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return float("nan")
    return float(vals.median())


def _join_caseids(s: pd.Series) -> str:
    vals = sorted({int(x) for x in pd.to_numeric(s, errors="coerce").dropna().tolist()})
    return ";".join(str(x) for x in vals)


def build_case_table(clinical_csv: str | Path) -> pd.DataFrame:
    clinical = pd.read_csv(clinical_csv)
    _require_columns(clinical, CORE_INPUT_COLUMNS, table_name=str(clinical_csv))

    case = pd.DataFrame()
    case["caseid"] = _numeric(clinical["caseid"]).astype("Int64")
    case["subject_id"] = _numeric(clinical["subjectid"]).astype("Int64")
    case["age_years"] = _numeric(clinical["age"])
    case["sex"] = _normalized_sex(clinical["sex"])
    case["sex_male"] = _sex_male(case["sex"])
    case["height_cm"] = _numeric(clinical["height"])
    case["weight_kg"] = _numeric(clinical["weight"])
    case["bmi_kg_m2"] = _numeric(clinical["bmi"])

    height_m = case["height_cm"] / 100.0
    valid_hw = (case["height_cm"] > 0.0) & (case["weight_kg"] > 0.0)
    case["bmi_from_height_weight_kg_m2"] = np.where(
        valid_hw,
        case["weight_kg"] / height_m.pow(2),
        np.nan,
    )
    case["bsa_m2"] = np.where(
        valid_hw,
        np.sqrt(case["height_cm"] * case["weight_kg"] / 3600.0),
        np.nan,
    )

    for col in ("asa", "preop_htn", "preop_dm"):
        if col in clinical.columns:
            case[col] = _numeric(clinical[col])
        else:
            case[col] = np.nan

    case = case.dropna(subset=["caseid", "subject_id"]).copy()
    case["caseid"] = case["caseid"].astype(int)
    case["subject_id"] = case["subject_id"].astype(int)
    case = case.drop_duplicates(subset=["caseid"], keep="first")
    case = case.sort_values(["subject_id", "caseid"]).reset_index(drop=True)
    return case.loc[:, CASE_OUTPUT_COLUMNS]


def build_patient_table(case: pd.DataFrame) -> pd.DataFrame:
    _require_columns(case, CASE_OUTPUT_COLUMNS, table_name="case table")

    rows = []
    for subject_id, g in case.groupby("subject_id", sort=True):
        row = {
            "subject_id": int(subject_id),
            "n_cases": int(g["caseid"].nunique()),
            "caseids": _join_caseids(g["caseid"]),
            "age_years": _median_or_nan(g["age_years"]),
            "sex": _mode_or_na(g["sex"]),
            "sex_male": _median_or_nan(g["sex_male"]),
            "height_cm": _median_or_nan(g["height_cm"]),
            "weight_kg": _median_or_nan(g["weight_kg"]),
            "bmi_kg_m2": _median_or_nan(g["bmi_kg_m2"]),
            "bmi_from_height_weight_kg_m2": _median_or_nan(g["bmi_from_height_weight_kg_m2"]),
            "bsa_m2": _median_or_nan(g["bsa_m2"]),
            "asa": _median_or_nan(g["asa"]),
            "preop_htn": _median_or_nan(g["preop_htn"]),
            "preop_dm": _median_or_nan(g["preop_dm"]),
        }
        rows.append(row)

    patient = pd.DataFrame(rows)
    if patient.empty:
        return pd.DataFrame(columns=PATIENT_OUTPUT_COLUMNS)
    return patient.loc[:, PATIENT_OUTPUT_COLUMNS].sort_values("subject_id").reset_index(drop=True)


def coverage_report(patient: pd.DataFrame, meta_csvs: list[str]) -> dict:
    report = {
        "patient_table_subjects": int(patient["subject_id"].nunique()) if "subject_id" in patient else 0,
        "patient_table_rows": int(len(patient)),
        "patient_complete_body_size_rows": int(
            patient[["height_cm", "weight_kg", "bsa_m2"]].notna().all(axis=1).sum()
        )
        if not patient.empty
        else 0,
        "meta": [],
    }
    patient_subjects = set(patient["subject_id"].dropna().astype(int).tolist()) if not patient.empty else set()
    complete_subjects = set(
        patient.loc[patient[["height_cm", "weight_kg", "bsa_m2"]].notna().all(axis=1), "subject_id"]
        .dropna()
        .astype(int)
        .tolist()
    )

    for path in meta_csvs:
        meta = pd.read_csv(path, usecols=lambda c: c in {"subject_id", "caseid"})
        _require_columns(meta, ["subject_id"], table_name=path)
        subjects = set(pd.to_numeric(meta["subject_id"], errors="coerce").dropna().astype(int).tolist())
        cases = (
            set(pd.to_numeric(meta["caseid"], errors="coerce").dropna().astype(int).tolist())
            if "caseid" in meta.columns
            else set()
        )
        covered = subjects & patient_subjects
        complete = subjects & complete_subjects
        report["meta"].append(
            {
                "meta_csv": str(path),
                "n_rows": int(len(meta)),
                "n_subjects": int(len(subjects)),
                "n_cases": int(len(cases)) if cases else None,
                "n_subjects_with_ehr": int(len(covered)),
                "n_subjects_with_complete_body_size": int(len(complete)),
                "ehr_subject_coverage": float(len(covered) / len(subjects)) if subjects else float("nan"),
                "complete_body_size_subject_coverage": float(len(complete) / len(subjects)) if subjects else float("nan"),
            }
        )
    return report


def main() -> None:
    args = _parse_args()
    case = build_case_table(args.clinical_csv)
    patient = build_patient_table(case)

    out_patient = Path(args.out_patient_csv)
    out_patient.parent.mkdir(parents=True, exist_ok=True)
    patient.to_csv(out_patient, index=False)
    print(f"[saved] {out_patient} rows={len(patient)} subjects={patient['subject_id'].nunique() if not patient.empty else 0}")

    if args.out_case_csv:
        out_case = Path(args.out_case_csv)
        out_case.parent.mkdir(parents=True, exist_ok=True)
        case.to_csv(out_case, index=False)
        print(f"[saved] {out_case} rows={len(case)} cases={case['caseid'].nunique() if not case.empty else 0}")

    if args.coverage_json or args.meta_csv:
        report = coverage_report(patient, args.meta_csv)
        print(json.dumps(report, indent=2, sort_keys=True))
        if args.coverage_json:
            out_json = Path(args.coverage_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            print(f"[saved] {out_json}")


if __name__ == "__main__":
    main()
