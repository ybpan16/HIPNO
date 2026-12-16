#!/usr/bin/env python3
"""Audit window, patient, record, and CO-device counts used by paper analyses.

This script is intentionally strict. It requires the complete pre-cleaning QC
window table, the exact fold-level selected-window table, materialized metadata,
and the final evaluation/calibration outputs. It does not infer missing counts.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


SPLITS = ("training", "validation", "test")
SPLIT_ALIASES = {"training": "training", "validation": "validation", "testing": "test", "test": "test"}
DEVICE_ORDER = ("Vigileo", "EV1000", "Vigilance", "CardioQ", "Solar8000")


@dataclass
class CountState:
    windows: int = 0
    patients: set[str] = field(default_factory=set)
    records: set[tuple[str, str]] = field(default_factory=set)

    def update(self, frame: pd.DataFrame, mask: pd.Series | np.ndarray | None = None) -> None:
        if mask is not None:
            frame = frame.loc[mask]
        if frame.empty:
            return
        patients = canonical_id(frame["subject_id"])
        records = canonical_id(frame["record_id"])
        self.windows += int(len(frame))
        self.patients.update(patients.dropna().astype(str).tolist())
        self.records.update(
            (patient, record)
            for patient, record in zip(patients.tolist(), records.tolist())
            if patient is not None and record is not None
        )

    def row(self) -> dict[str, int]:
        return {
            "n_windows": self.windows,
            "n_patients": len(self.patients),
            "n_records": len(self.records),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict audit of paper cohorts before/after QC and at each analysis filter."
    )
    parser.add_argument("--qc-windows", required=True, type=Path, help="Complete pre-cleaning qc_windows.csv.")
    parser.add_argument(
        "--selected-windows",
        required=True,
        type=Path,
        help="Exact fold-level selected_windows.csv used to materialize the model data.",
    )
    parser.add_argument(
        "--meta-dir",
        required=True,
        type=Path,
        help="Directory containing training_meta.csv, validation_meta.csv, and testing_meta.csv.",
    )
    parser.add_argument(
        "--eval-dir",
        required=True,
        type=Path,
        help="Evaluation root containing training/validation/test window_metrics files.",
    )
    parser.add_argument(
        "--co-dir",
        required=True,
        type=Path,
        help="CO calibration root containing train/validation/test calibrated prediction files.",
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    return args


def require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def require_columns(path: Path, required: Iterable[str]) -> list[str]:
    columns = [str(column) for column in pd.read_csv(path, nrows=0).columns]
    missing = sorted(set(required) - set(columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return columns


def canonical_id(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip()
    values = values.str.replace(r"^(-?\d+)\.0$", r"\1", regex=True)
    return values.mask(values.isna() | values.eq(""), None)


def bool_mask(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    numeric = pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip().str.lower()
    return numeric.eq(1) | text.isin({"true", "t", "yes", "y"})


def finite_mask(frame: pd.DataFrame, columns: Iterable[str]) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for column in columns:
        mask &= np.isfinite(pd.to_numeric(frame[column], errors="coerce"))
    return mask


def normalize_split(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip().str.lower().map(SPLIT_ALIASES)
    if normalized.isna().any():
        examples = series[normalized.isna()].drop_duplicates().head(10).tolist()
        raise ValueError(f"Unrecognized split value(s): {examples}")
    return normalized.astype(str)


def device_tokens(value: Any) -> tuple[str, ...]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ()
    lookup = {device.lower(): device for device in DEVICE_ORDER}
    found: set[str] = set()
    unknown: list[str] = []
    for raw in str(value).split("|"):
        token = raw.strip()
        if not token:
            continue
        base = token[:-3] if token.lower().endswith("/co") else token
        device = lookup.get(base.lower())
        if device is None:
            unknown.append(token)
        else:
            found.add(device)
    if unknown:
        raise ValueError(f"Unknown CO source token(s) in {value!r}: {unknown}")
    return tuple(device for device in DEVICE_ORDER if device in found)


def add_count_row(
    rows: list[dict[str, Any]],
    *,
    task: str,
    stage: str,
    split: str,
    state: CountState,
    selection: str,
    source_file: Path,
) -> None:
    rows.append(
        {
            "task": task,
            "stage": stage,
            "split": split,
            **state.row(),
            "selection": selection,
            "source_file": str(source_file),
        }
    )


def update_by_split(
    states: dict[str, CountState],
    frame: pd.DataFrame,
    split_values: pd.Series,
    mask: pd.Series,
) -> None:
    states.setdefault("ALL", CountState()).update(frame, mask)
    selected = frame.loc[mask]
    selected_splits = split_values.loc[mask]
    for split in sorted(selected_splits.dropna().unique().tolist()):
        states.setdefault(str(split), CountState()).update(selected, selected_splits.eq(split))


def update_device_states(
    states: dict[tuple[str, str], CountState],
    frame: pd.DataFrame,
    split_values: pd.Series,
    mask: pd.Series,
) -> None:
    selected = frame.loc[mask, ["subject_id", "record_id", "co_label_source"]].copy()
    selected["_split"] = split_values.loc[mask].to_numpy()
    parsed = selected["co_label_source"].map(device_tokens)
    if parsed.map(len).eq(0).any():
        examples = selected.loc[parsed.map(len).eq(0), "co_label_source"].head(10).tolist()
        raise ValueError(f"CO-valid rows have no recognized CO device: {examples}")
    selected["_devices"] = parsed
    scopes = [("ALL", pd.Series(True, index=selected.index))]
    scopes.extend((str(split), selected["_split"].eq(split)) for split in sorted(selected["_split"].unique()))
    for split, split_mask in scopes:
        part = selected.loc[split_mask]
        states.setdefault((split, "ALL_DEVICE_UNION"), CountState()).update(part)
        for device in DEVICE_ORDER:
            device_mask = part["_devices"].map(lambda values: device in values)
            states.setdefault((split, device), CountState()).update(part, device_mask)


def selected_windows_audit(
    path: Path,
    chunk_size: int,
) -> tuple[
    dict[str, str],
    set[tuple[int, int]],
    dict[str, CountState],
    dict[tuple[str, str], CountState],
]:
    required = {
        "subject_id",
        "record_id",
        "split",
        "source_manifest_row",
        "window_index",
        "co_valid",
        "co_label_source",
    }
    require_columns(path, required)
    subject_split: dict[str, str] = {}
    selected_keys: set[tuple[int, int]] = set()
    counts: dict[str, CountState] = {}
    devices: dict[tuple[str, str], CountState] = {}
    usecols = sorted(required)
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunk_size, low_memory=False):
        chunk["subject_id"] = canonical_id(chunk["subject_id"])
        chunk["record_id"] = canonical_id(chunk["record_id"])
        split = normalize_split(chunk["split"])
        for subject, value in zip(chunk["subject_id"].tolist(), split.tolist()):
            if subject is None:
                raise ValueError(f"Missing subject_id in {path}")
            previous = subject_split.setdefault(subject, value)
            if previous != value:
                raise ValueError(f"Subject {subject} appears in both {previous} and {value}")
        source_rows = pd.to_numeric(chunk["source_manifest_row"], errors="raise").astype(np.int64)
        window_indices = pd.to_numeric(chunk["window_index"], errors="raise").astype(np.int64)
        keys = set(zip(source_rows.tolist(), window_indices.tolist()))
        duplicate_count = len(selected_keys.intersection(keys)) + (len(chunk) - len(keys))
        if duplicate_count:
            raise ValueError(f"selected_windows contains duplicate source/window keys: at least {duplicate_count}")
        selected_keys.update(keys)
        update_by_split(counts, chunk, split, pd.Series(True, index=chunk.index))
        valid_co = bool_mask(chunk["co_valid"])
        update_device_states(devices, chunk, split, valid_co)
    return subject_split, selected_keys, counts, devices


def qc_windows_audit(
    path: Path,
    subject_split: dict[str, str],
    selected_keys: set[tuple[int, int]],
    chunk_size: int,
) -> tuple[
    dict[str, dict[str, CountState]],
    dict[str, dict[tuple[str, str], CountState]],
    int,
]:
    required = {
        "subject_id",
        "record_id",
        "source_manifest_row",
        "window_index",
        "waveform_qc_pass",
        "qc_valid",
        "co_valid",
        "co_label_source",
    }
    require_columns(path, required)
    stages = {
        "before_cleaning_candidates": lambda frame: pd.Series(True, index=frame.index),
        "after_waveform_qc": lambda frame: bool_mask(frame["waveform_qc_pass"]),
        "after_qc_valid": lambda frame: bool_mask(frame["qc_valid"]),
    }
    counts = {stage: {} for stage in stages}
    devices = {stage: {} for stage in stages}
    unmatched = set(selected_keys)
    usecols = sorted(required)
    any_rejected = False
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunk_size, low_memory=False):
        chunk["subject_id"] = canonical_id(chunk["subject_id"])
        chunk["record_id"] = canonical_id(chunk["record_id"])
        assigned_split = chunk["subject_id"].map(subject_split).fillna("UNASSIGNED")
        source_rows = pd.to_numeric(chunk["source_manifest_row"], errors="raise").astype(np.int64)
        window_indices = pd.to_numeric(chunk["window_index"], errors="raise").astype(np.int64)
        unmatched.difference_update(zip(source_rows.tolist(), window_indices.tolist()))
        any_rejected |= bool((~bool_mask(chunk["waveform_qc_pass"])).any() or (~bool_mask(chunk["qc_valid"])).any())
        valid_co = bool_mask(chunk["co_valid"])
        for stage, selector in stages.items():
            stage_mask = selector(chunk)
            update_by_split(counts[stage], chunk, assigned_split, stage_mask)
            update_device_states(devices[stage], chunk, assigned_split, stage_mask & valid_co)
    if not any_rejected:
        raise ValueError(
            "qc_windows contains no rejected rows. A valid-only/exported-after-QC file cannot prove pre-cleaning counts."
        )
    return counts, devices, len(unmatched)


def metadata_counts(meta_dir: Path) -> tuple[dict[str, CountState], dict[str, Path]]:
    filenames = {"training": "training_meta.csv", "validation": "validation_meta.csv", "test": "testing_meta.csv"}
    counts: dict[str, CountState] = {}
    paths: dict[str, Path] = {}
    for split, filename in filenames.items():
        path = require_file(meta_dir / filename, f"{split} metadata")
        paths[split] = path
        require_columns(path, {"subject_id", "record_id", "n_selected_windows"})
        frame = pd.read_csv(path, usecols=["subject_id", "record_id", "n_selected_windows"], low_memory=False)
        n_selected = pd.to_numeric(frame["n_selected_windows"], errors="raise")
        if (n_selected < 0).any() or not np.allclose(n_selected, np.round(n_selected)):
            raise ValueError(f"Invalid n_selected_windows values in {path}")
        state = CountState(windows=int(n_selected.sum()))
        state.patients.update(canonical_id(frame["subject_id"]).dropna().astype(str).tolist())
        patient = canonical_id(frame["subject_id"])
        record = canonical_id(frame["record_id"])
        state.records.update(
            (p, r) for p, r in zip(patient.tolist(), record.tolist()) if p is not None and r is not None
        )
        counts[split] = state
    return counts, paths


def frame_count(frame: pd.DataFrame, mask: pd.Series) -> CountState:
    state = CountState()
    state.update(frame, mask)
    return state


def window_keys(frame: pd.DataFrame) -> Counter[tuple[str, str, int]]:
    required = {"subject_id", "record_id", "clean_window_order"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Cannot compare window identities; missing columns: {missing}")
    patient = canonical_id(frame["subject_id"])
    record = canonical_id(frame["record_id"])
    order = pd.to_numeric(frame["clean_window_order"], errors="raise").astype(np.int64)
    return Counter(zip(patient.astype(str), record.astype(str), order.tolist()))


def analysis_counts(
    eval_dir: Path,
    co_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    device_rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    co_filenames = {"training": "train", "validation": "validation", "test": "test"}
    for split in SPLITS:
        eval_folder = eval_dir / split
        window_path = require_file(eval_folder / "window_metrics.csv", f"{split} ABP/Tau metrics")
        with_co_path = require_file(eval_folder / "window_metrics_with_co.csv", f"{split} CO-attached metrics")
        summary_path = require_file(eval_folder / "summary.json", f"{split} evaluation summary")
        calibrated_path = require_file(
            co_dir / f"{co_filenames[split]}_calibrated_window_predictions.csv",
            f"{split} calibrated CO predictions",
        )
        window = pd.read_csv(window_path, low_memory=False)
        require = {"subject_id", "record_id", "abp_mae", "tau_valid_raw", "tau_valid_eval"}
        missing = sorted(require - set(window.columns))
        if missing:
            raise ValueError(f"{window_path} is missing columns: {missing}")
        abp = finite_mask(window, ["abp_mae"])
        tau_raw = bool_mask(window["tau_valid_raw"]) & finite_mask(window, ["tau_obs", "tau_pred"])
        tau_eval = bool_mask(window["tau_valid_eval"]) & finite_mask(
            window, ["tau_obs", "tau_pred", "tau_obs_log", "log_tau_pred"]
        )
        for stage, state, selection in (
            ("abp_evaluated", frame_count(window, abp), "finite abp_mae"),
            ("tau_valid_raw", frame_count(window, tau_raw), "tau_valid_raw and finite tau_obs/tau_pred"),
            (
                "tau_valid_eval",
                frame_count(window, tau_eval),
                "tau_valid_eval and finite tau/log-tau observed and predicted values",
            ),
        ):
            task = "ABP reconstruction" if stage == "abp_evaluated" else "Tau validation"
            add_count_row(
                rows,
                task=task,
                stage=stage,
                split=split,
                state=state,
                selection=selection,
                source_file=window_path,
            )

        with_co = pd.read_csv(with_co_path, low_memory=False)
        co_required = {"co_valid_raw", "co_valid_eval", "co_ref_l_min", "co_label_source"}
        missing = sorted(co_required - set(with_co.columns))
        if missing:
            raise ValueError(f"{with_co_path} is missing columns: {missing}")
        co_raw = bool_mask(with_co["co_valid_raw"]) & finite_mask(with_co, ["co_ref_l_min"])
        co_eval = bool_mask(with_co["co_valid_eval"]) & finite_mask(with_co, ["co_ref_l_min"])
        for stage, mask, selection in (
            ("co_valid_raw", co_raw, "co_valid_raw and finite co_ref_l_min"),
            ("co_valid_eval", co_eval, "co_valid_eval and finite co_ref_l_min"),
        ):
            add_count_row(
                rows,
                task="CO calibration",
                stage=stage,
                split=split,
                state=frame_count(with_co, mask),
                selection=selection,
                source_file=with_co_path,
            )

        calibrated = pd.read_csv(calibrated_path, low_memory=False)
        calibrated_mask = bool_mask(calibrated["co_valid_eval"]) & finite_mask(calibrated, ["co_ref_l_min"])
        calibrated_state = frame_count(calibrated, calibrated_mask)
        add_count_row(
            rows,
            task="CO calibration",
            stage="calibrated_output",
            split=split,
            state=calibrated_state,
            selection="rows written by co_calibration.py with co_valid_eval and finite reference",
            source_file=calibrated_path,
        )
        final_devices: dict[tuple[str, str], CountState] = {}
        update_device_states(
            final_devices,
            calibrated,
            pd.Series(split, index=calibrated.index),
            calibrated_mask,
        )
        for (_, device), state in final_devices.items():
            if _ != split:
                continue
            device_rows.append(
                {
                    "stage": "co_calibrated",
                    "split": split,
                    "device": device,
                    **state.row(),
                    "counting": "non-exclusive token membership" if device != "ALL_DEVICE_UNION" else "unique union",
                    "source_file": str(calibrated_path),
                }
            )

        co_source = with_co.loc[co_eval].copy()
        co_target = calibrated.loc[calibrated_mask].copy()
        identity_match = window_keys(co_source) == window_keys(co_target)
        checks.append(
            {
                "check": "co_valid_eval identities equal calibrated output",
                "split": split,
                "passed": bool(identity_match),
                "detail": f"eligible={len(co_source)}, calibrated={len(co_target)}",
            }
        )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checks.append(
            {
                "check": "summary n_windows equals ABP evaluated CSV",
                "split": split,
                "passed": int(summary["n_windows"]) == int(abp.sum()),
                "detail": f"summary={summary['n_windows']}, csv={int(abp.sum())}",
            }
        )
    return rows, device_rows, checks


def write_markdown(path: Path, cohort: pd.DataFrame, devices: pd.DataFrame, checks: pd.DataFrame) -> None:
    lines = [
        "# Paper cohort count audit",
        "",
        "No count in this report is imputed. `ALL_DEVICE_UNION` is the unique CO cohort; individual device rows are non-exclusive.",
        "",
        "## Cohort counts",
        "",
        cohort.to_markdown(index=False),
        "",
        "## CO device counts",
        "",
        devices.to_markdown(index=False),
        "",
        "## Provenance checks",
        "",
        checks.to_markdown(index=False),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    qc_path = require_file(args.qc_windows, "complete QC window table")
    selected_path = require_file(args.selected_windows, "selected-window table")
    meta_dir = args.meta_dir.expanduser().resolve()
    eval_dir = args.eval_dir.expanduser().resolve()
    co_dir = args.co_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    subject_split, selected_keys, selected_counts, selected_devices = selected_windows_audit(
        selected_path, args.chunk_size
    )
    qc_counts, qc_devices, unmatched_selected_keys = qc_windows_audit(
        qc_path, subject_split, selected_keys, args.chunk_size
    )
    meta_counts, meta_paths = metadata_counts(meta_dir)
    analysis_rows, analysis_device_rows, checks = analysis_counts(eval_dir, co_dir)

    cohort_rows: list[dict[str, Any]] = []
    qc_selection = {
        "before_cleaning_candidates": (
            "All candidate windows. Split rows mean candidates from subjects later assigned to that split; "
            "UNASSIGNED subjects were removed before splitting."
        ),
        "after_waveform_qc": "waveform_qc_pass within candidate windows",
        "after_qc_valid": "qc_valid within candidate windows",
    }
    for stage, split_states in qc_counts.items():
        for split, state in split_states.items():
            add_count_row(
                cohort_rows,
                task="Cleaning pipeline",
                stage=stage,
                split=split,
                state=state,
                selection=qc_selection[stage],
                source_file=qc_path,
            )
    for split, state in selected_counts.items():
        add_count_row(
            cohort_rows,
            task="Cleaning pipeline",
            stage="after_split_selection",
            split=split,
            state=state,
            selection="Rows in the exact fold-level selected_windows.csv",
            source_file=selected_path,
        )
    for split, state in meta_counts.items():
        add_count_row(
            cohort_rows,
            task="Model input",
            stage="materialized_input",
            split=split,
            state=state,
            selection="sum(n_selected_windows) in the exact materialized split metadata",
            source_file=meta_paths[split],
        )
    cohort_rows.extend(analysis_rows)

    device_rows: list[dict[str, Any]] = []
    for stage, split_states in qc_devices.items():
        for (split, device), state in split_states.items():
            device_rows.append(
                {
                    "stage": stage,
                    "split": split,
                    "device": device,
                    **state.row(),
                    "counting": "non-exclusive token membership" if device != "ALL_DEVICE_UNION" else "unique union",
                    "source_file": str(qc_path),
                }
            )
    for (split, device), state in selected_devices.items():
        device_rows.append(
            {
                "stage": "after_split_selection",
                "split": split,
                "device": device,
                **state.row(),
                "counting": "non-exclusive token membership" if device != "ALL_DEVICE_UNION" else "unique union",
                "source_file": str(selected_path),
            }
        )
    device_rows.extend(analysis_device_rows)

    for split in SPLITS:
        selected = selected_counts.get(split, CountState())
        meta = meta_counts[split]
        checks.append(
            {
                "check": "selected-window counts equal materialized metadata",
                "split": split,
                "passed": selected.row() == meta.row(),
                "detail": f"selected={selected.row()}, meta={meta.row()}",
            }
        )
        summary_path = eval_dir / split / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checks.append(
            {
                "check": "materialized metadata windows equal evaluator n_input_windows",
                "split": split,
                "passed": meta.windows == int(summary["n_input_windows"]),
                "detail": f"meta={meta.windows}, evaluator={summary['n_input_windows']}",
            }
        )
    checks.append(
        {
            "check": "every selected source/window key occurs in qc_windows",
            "split": "ALL",
            "passed": unmatched_selected_keys == 0,
            "detail": f"unmatched_selected_keys={unmatched_selected_keys}",
        }
    )

    cohort = pd.DataFrame(cohort_rows)
    devices = pd.DataFrame(device_rows)
    check_frame = pd.DataFrame(checks)
    cohort.to_csv(out_dir / "paper_cohort_counts.csv", index=False)
    devices.to_csv(out_dir / "co_device_counts.csv", index=False)
    check_frame.to_csv(out_dir / "provenance_checks.csv", index=False)
    manifest = {
        "inputs": {
            "qc_windows": str(qc_path),
            "selected_windows": str(selected_path),
            "meta_dir": str(meta_dir),
            "eval_dir": str(eval_dir),
            "co_dir": str(co_dir),
        },
        "definitions": {
            "patient": "unique canonical subject_id",
            "record": "unique (subject_id, record_id)",
            "window": "one source/evaluation row",
            "device": "non-exclusive membership after splitting co_label_source on '|'; union is deduplicated",
            "pre_clean_split": (
                "candidate windows from subjects later assigned to each split; subjects removed before splitting "
                "are UNASSIGNED"
            ),
        },
        "all_checks_passed": bool(check_frame["passed"].all()),
    }
    (out_dir / "audit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_markdown(out_dir / "paper_cohort_counts.md", cohort, devices, check_frame)

    print(cohort.to_string(index=False))
    print("\nCO device counts:\n")
    print(devices.to_string(index=False))
    print("\nProvenance checks:\n")
    print(check_frame.to_string(index=False))
    print(f"\n[saved] {out_dir}")
    if not bool(check_frame["passed"].all()):
        raise RuntimeError("One or more provenance checks failed; do not use the resulting counts in the paper.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
