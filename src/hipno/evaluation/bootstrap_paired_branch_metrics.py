#!/usr/bin/env python3
"""Patient-aggregated bootstrap CIs for paired v9A direct/physics ABP outputs.

The script requires the two window-level files written by ``evaluate_v9_tau.py``
for a paired ``direct_physics`` run.  It intentionally does not use
``branch_metrics.csv`` because that file contains only two aggregate rows and no
patient identifier.

Waveform estimand
------------------
For each patient, arithmetic-mean the per-window ``abp_mae``, ``abp_rmse``,
``abp_bias``, and ``abp_corr`` values.  Then arithmetic-mean those patient
values, giving every patient equal weight.  ``abp_corr`` is the mean of the
within-window waveform Pearson correlations; it is not a correlation of
patient-mean waveforms.

Pressure-endpoint estimand
---------------------------
For each patient, arithmetic-mean predicted and reference SBP, DBP, MAP, and
PP separately.  Compute MAE, RMSE, bias, Pearson r, and Spearman rho across the
resulting patient pairs.

Bootstrap protocol
------------------
Sample N patients with replacement from the N paired patients.  Direct and
physics branches use the same draws.  Confidence intervals are nonparametric
percentile intervals.  Point estimates are calculated from the original
sample, not from the mean of the bootstrap replicates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .paper_eval_shared import correlation, spearman_correlation


PROTOCOL_ID = "v9A_paired_patient_aggregated_branch_bootstrap_v1"
PAIRED_EVALUATION_PROTOCOL_ID = "v9a_direct_physics_paired_evaluation_v1"
BRANCHES = ("direct", "physics")
BRANCH_LABELS = {"direct": "P_dir", "physics": "P_phy"}
PAIR_KEY = ("split", "subject_id", "record_id", "clean_window_order")
ALIGNMENT_COLUMNS = (
    "batch_idx",
    "window_in_batch",
    "start",
    "end",
    "true_sbp",
    "true_dbp",
    "true_map",
    "true_pp",
)
IDENTITY_COLUMNS = (
    "checkpoint_sha256",
    "checkpoint_state",
    "architecture",
    "training_variant",
    "meta_csv",
)
WAVEFORM_COLUMNS = ("abp_mae", "abp_rmse", "abp_bias", "abp_corr")
WAVEFORM_METRICS = {
    "abp_mae": ("mae", "mmHg"),
    "abp_rmse": ("mean_within_window_rmse", "mmHg"),
    "abp_bias": ("bias", "mmHg"),
    "abp_corr": ("mean_within_window_pearson_r", "unitless"),
}
ENDPOINTS = ("sbp", "dbp", "map", "pp")
ENDPOINT_METRICS = ("mae", "rmse", "bias", "pearson_r", "spearman_rho")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval_dir",
        type=Path,
        required=True,
        help="Directory containing direct/window_metrics.csv and physics/window_metrics.csv.",
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--ci", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=20260720)
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _single_value(frame: pd.DataFrame, column: str, source: Path) -> str:
    values = frame[column].astype("string").str.strip()
    if bool((values.isna() | values.eq("")).any()):
        raise ValueError(f"{source} contains a missing {column!r} value.")
    unique = values.unique().tolist()
    if len(unique) != 1:
        raise ValueError(
            f"{source} must contain exactly one {column!r} value; got {unique}."
        )
    return str(unique[0])


def _load_branch(path: Path, expected_branch: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    required = [
        *PAIR_KEY,
        *ALIGNMENT_COLUMNS,
        *IDENTITY_COLUMNS,
        "abp_endpoint",
        *WAVEFORM_COLUMNS,
        *(f"pred_{endpoint}" for endpoint in ENDPOINTS),
    ]
    header = pd.read_csv(path, nrows=0)
    missing = sorted(set(required).difference(header.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    frame = pd.read_csv(path, usecols=required)
    if frame.empty:
        raise ValueError(f"{path} contains no rows.")
    subjects = frame["subject_id"].astype("string").str.strip()
    if bool((subjects.isna() | subjects.eq("")).any()):
        raise ValueError(f"{path} contains a missing patient identifier.")
    frame["subject_id"] = subjects.astype(str)
    if bool(frame[list(PAIR_KEY)].isna().any().any()):
        raise ValueError(f"{path} contains a missing paired-window key.")
    if bool(frame.duplicated(list(PAIR_KEY), keep=False).any()):
        raise ValueError(f"{path} contains duplicate paired-window keys.")
    endpoint = _single_value(frame, "abp_endpoint", path)
    if endpoint != expected_branch:
        raise ValueError(
            f"{path} has abp_endpoint={endpoint!r}, expected {expected_branch!r}."
        )
    _single_value(frame, "split", path)
    numeric = [
        *ALIGNMENT_COLUMNS,
        *WAVEFORM_COLUMNS,
        *(f"pred_{endpoint}" for endpoint in ENDPOINTS),
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if not np.isfinite(frame[numeric].to_numpy(float)).all():
        raise ValueError(f"{path} contains non-finite required numeric values.")
    return frame


def _assert_paired(direct: pd.DataFrame, physics: pd.DataFrame) -> None:
    if len(direct) != len(physics):
        raise ValueError(
            f"Branch row counts differ: direct={len(direct)}, physics={len(physics)}."
        )
    for column in (*PAIR_KEY, *ALIGNMENT_COLUMNS):
        if not direct[column].reset_index(drop=True).equals(
            physics[column].reset_index(drop=True)
        ):
            raise ValueError(f"Direct and physics differ in paired column {column!r}.")
    for column in IDENTITY_COLUMNS:
        direct_value = _single_value(direct, column, Path("direct/window_metrics.csv"))
        physics_value = _single_value(
            physics, column, Path("physics/window_metrics.csv")
        )
        if direct_value != physics_value:
            raise ValueError(
                f"Direct and physics differ in lineage column {column!r}: "
                f"{direct_value!r} versus {physics_value!r}."
            )


def _cohort_sha256(keys: pd.DataFrame) -> str:
    canonical = keys.astype(str).sort_values(list(PAIR_KEY), kind="mergesort")
    payload = json.dumps(
        canonical.loc[:, PAIR_KEY].values.tolist(),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_paired_summary(
    eval_dir: Path,
    sources: dict[str, Path],
    frames: dict[str, pd.DataFrame],
) -> tuple[Path, dict[str, Any]]:
    path = eval_dir / "paired_summary.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise TypeError(f"{path} must contain a JSON object.")
    if summary.get("protocol_id") != PAIRED_EVALUATION_PROTOCOL_ID:
        raise ValueError(
            f"{path} must use protocol {PAIRED_EVALUATION_PROTOCOL_ID!r}."
        )
    if summary.get("endpoints") != list(BRANCHES):
        raise ValueError(f"{path} must record endpoints {list(BRANCHES)}.")
    if summary.get("single_model_forward_per_batch") is not True:
        raise ValueError(f"{path} does not certify a single model forward per batch.")
    if summary.get("shared_ordered_cohort") is not True:
        raise ValueError(f"{path} does not certify a shared ordered cohort.")
    if summary.get("cohort_key_columns") != list(PAIR_KEY):
        raise ValueError(f"{path} records the wrong cohort key columns.")

    direct = frames["direct"]
    split = _single_value(direct, "split", sources["direct"])
    expected_identity = {
        column: _single_value(direct, column, sources["direct"])
        for column in IDENTITY_COLUMNS
    }
    for field, expected in {"split": split, **expected_identity}.items():
        if str(summary.get(field, "")).strip() != expected:
            raise ValueError(
                f"{path} differs from the window CSVs for {field!r}: "
                f"{summary.get(field)!r} versus {expected!r}."
            )

    n_patients = int(direct["subject_id"].nunique())
    if int(summary.get("n_windows", -1)) != len(direct):
        raise ValueError(f"{path} records the wrong number of windows.")
    if int(summary.get("n_patients", -1)) != n_patients:
        raise ValueError(f"{path} records the wrong number of patients.")
    observed_cohort_sha256 = _cohort_sha256(direct.loc[:, PAIR_KEY])
    if summary.get("cohort_sha256") != observed_cohort_sha256:
        raise ValueError(f"{path} cohort SHA256 does not match the window CSVs.")

    branches = summary.get("branches")
    if not isinstance(branches, dict):
        raise TypeError(f"{path} is missing branch lineage.")
    for branch in BRANCHES:
        branch_info = branches.get(branch)
        if not isinstance(branch_info, dict):
            raise TypeError(f"{path} is missing {branch!r} branch lineage.")
        window_info = branch_info.get("window_metrics")
        if not isinstance(window_info, dict):
            raise TypeError(f"{path} is missing {branch!r} window-metric lineage.")
        observed_sha256 = _sha256_file(sources[branch])
        if window_info.get("sha256") != observed_sha256:
            raise ValueError(
                f"{path} recorded SHA256 for {branch!r} does not match "
                f"{sources[branch]}."
            )
    return path, summary


def _percentile_interval(values: np.ndarray, ci: float) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Bootstrap statistics must be a non-empty finite vector.")
    alpha = (100.0 - float(ci)) / 2.0
    low, high = np.percentile(values, [alpha, 100.0 - alpha])
    return float(low), float(high)


def _agreement(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if prediction.ndim != 1 or reference.shape != prediction.shape:
        raise ValueError("Prediction and reference must be equal-length vectors.")
    if prediction.size < 3:
        raise ValueError("At least three patients are required for agreement metrics.")
    if not (np.isfinite(prediction).all() and np.isfinite(reference).all()):
        raise ValueError("Agreement vectors must be finite.")
    difference = prediction - reference
    pearson = correlation(prediction, reference)
    spearman = spearman_correlation(prediction, reference)
    if not np.isfinite(pearson) or not np.isfinite(spearman):
        raise ValueError("Patient-level correlation is undefined for this sample.")
    return {
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "bias": float(np.mean(difference)),
        "pearson_r": pearson,
        "spearman_rho": spearman,
    }


def _summary_row(
    *,
    branch: str,
    domain: str,
    measure: str,
    metric: str,
    unit: str,
    estimate: float,
    replicates: np.ndarray,
    ci: float,
    n_source_windows: int,
    n_patients: int,
    n_resamples: int,
    seed: int,
    definition: str,
) -> dict[str, Any]:
    ci_low, ci_high = _percentile_interval(replicates, ci)
    return {
        "branch": BRANCH_LABELS[branch],
        "domain": domain,
        "measure": measure,
        "metric": metric,
        "estimate": estimate,
        "ci_percent": ci,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "unit": unit,
        "estimand_level": "patient_aggregated",
        "patient_aggregation": definition,
        "n_observations": n_patients,
        "n_source_windows": n_source_windows,
        "n_patients": n_patients,
        "n_resamples": n_resamples,
        "bootstrap_seed": seed,
        "bootstrap_unit": "subject_id",
        "interval_method": "nonparametric_percentile",
    }


def run(args: argparse.Namespace) -> None:
    if args.n_resamples <= 0:
        raise ValueError("--n_resamples must be positive.")
    if not 0.0 < float(args.ci) < 100.0:
        raise ValueError("--ci must be between 0 and 100.")

    eval_dir = args.eval_dir.expanduser().resolve()
    sources = {
        branch: eval_dir / branch / "window_metrics.csv" for branch in BRANCHES
    }
    frames = {
        branch: _load_branch(path, branch) for branch, path in sources.items()
    }
    _assert_paired(frames["direct"], frames["physics"])
    paired_summary_path, paired_summary = _validate_paired_summary(
        eval_dir, sources, frames
    )

    patient_ids = (
        frames["direct"]["subject_id"].sort_values().unique()
    )
    if bool(pd.isna(patient_ids).any()) or len(patient_ids) < 3:
        raise ValueError("At least three non-missing paired patients are required.")
    n_patients = len(patient_ids)
    n_windows = len(frames["direct"])
    rng = np.random.default_rng(int(args.seed))
    draws = rng.integers(
        0, n_patients, size=(int(args.n_resamples), n_patients), endpoint=False
    )

    patient_frames: dict[str, pd.DataFrame] = {}
    for branch, frame in frames.items():
        work = frame.copy()
        patient_frame = work.groupby("subject_id", sort=True, as_index=True).mean(
            numeric_only=True
        )
        if not patient_frame.index.equals(pd.Index(patient_ids, name="subject_id")):
            raise ValueError(f"{branch} patient ordering does not match the paired cohort.")
        patient_frames[branch] = patient_frame

    summary_rows: list[dict[str, Any]] = []
    replicate_columns: dict[str, np.ndarray] = {
        "replicate": np.arange(1, int(args.n_resamples) + 1, dtype=int)
    }

    for branch in BRANCHES:
        patients = patient_frames[branch]
        for source_column, (metric, unit) in WAVEFORM_METRICS.items():
            patient_values = patients[source_column].to_numpy(float)
            estimate = float(np.mean(patient_values))
            replicates = np.mean(patient_values[draws], axis=1)
            column = f"{branch}__waveform__{metric}"
            replicate_columns[column] = replicates
            summary_rows.append(
                _summary_row(
                    branch=branch,
                    domain="waveform",
                    measure="ABP_waveform",
                    metric=metric,
                    unit=unit,
                    estimate=estimate,
                    replicates=replicates,
                    ci=args.ci,
                    n_source_windows=n_windows,
                    n_patients=n_patients,
                    n_resamples=args.n_resamples,
                    seed=args.seed,
                    definition=(
                        "Arithmetic mean within patient over complete-window metrics, "
                        "then equal-weight arithmetic mean across patients."
                    ),
                )
            )

    for branch in BRANCHES:
        patients = patient_frames[branch]
        for endpoint in ENDPOINTS:
            prediction = patients[f"pred_{endpoint}"].to_numpy(float)
            reference = patients[f"true_{endpoint}"].to_numpy(float)
            point = _agreement(prediction, reference)
            endpoint_replicates = {metric: [] for metric in ENDPOINT_METRICS}
            for selected in draws:
                statistics = _agreement(prediction[selected], reference[selected])
                for metric in ENDPOINT_METRICS:
                    endpoint_replicates[metric].append(statistics[metric])
            for metric in ENDPOINT_METRICS:
                replicates = np.asarray(endpoint_replicates[metric], dtype=float)
                column = f"{branch}__{endpoint}__{metric}"
                replicate_columns[column] = replicates
                summary_rows.append(
                    _summary_row(
                        branch=branch,
                        domain="pressure_endpoint",
                        measure=endpoint.upper(),
                        metric=metric,
                        unit="unitless" if metric in {"pearson_r", "spearman_rho"} else "mmHg",
                        estimate=point[metric],
                        replicates=replicates,
                        ci=args.ci,
                        n_source_windows=n_windows,
                        n_patients=n_patients,
                        n_resamples=args.n_resamples,
                        seed=args.seed,
                        definition=(
                            "Arithmetic mean prediction and reference within each patient, "
                            "then agreement across the patient-mean pairs."
                        ),
                    )
                )

    summary = pd.DataFrame(summary_rows)
    replicates = pd.DataFrame(replicate_columns)

    contrast_rows: list[dict[str, Any]] = []
    for domain, measure, metric, unit in summary.loc[
        summary["branch"].eq("P_dir"), ["domain", "measure", "metric", "unit"]
    ].itertuples(index=False, name=None):
        direct_row = summary.loc[
            summary["branch"].eq("P_dir")
            & summary["domain"].eq(domain)
            & summary["measure"].eq(measure)
            & summary["metric"].eq(metric)
        ].iloc[0]
        physics_row = summary.loc[
            summary["branch"].eq("P_phy")
            & summary["domain"].eq(domain)
            & summary["measure"].eq(measure)
            & summary["metric"].eq(metric)
        ].iloc[0]
        stem = "waveform" if domain == "waveform" else measure.lower()
        direct_samples = replicates[f"direct__{stem}__{metric}"].to_numpy(float)
        physics_samples = replicates[f"physics__{stem}__{metric}"].to_numpy(float)
        difference = direct_samples - physics_samples
        low, high = _percentile_interval(difference, args.ci)
        contrast_rows.append(
            {
                "contrast": "P_dir_minus_P_phy",
                "domain": domain,
                "measure": measure,
                "metric": metric,
                "estimate": float(direct_row["estimate"] - physics_row["estimate"]),
                "ci_percent": args.ci,
                "ci_low": low,
                "ci_high": high,
                "unit": unit,
                "estimand_level": "patient_aggregated",
                "patient_aggregation": str(direct_row["patient_aggregation"]),
                "n_observations": n_patients,
                "n_source_windows": n_windows,
                "n_patients": n_patients,
                "n_resamples": args.n_resamples,
                "bootstrap_seed": args.seed,
                "bootstrap_unit": "subject_id",
                "interval_method": "paired_nonparametric_percentile",
            }
        )
    contrasts = pd.DataFrame(contrast_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "summary": args.out_dir / "patient_aggregated_branch_metrics_bootstrap.csv",
        "contrasts": args.out_dir / "patient_aggregated_branch_contrasts_bootstrap.csv",
        "replicates": args.out_dir / "patient_aggregated_branch_bootstrap_replicates.csv",
        "manifest": args.out_dir / "patient_aggregated_branch_bootstrap_manifest.json",
    }
    existing = [str(path) for path in output_paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")

    summary.to_csv(output_paths["summary"], index=False)
    contrasts.to_csv(output_paths["contrasts"], index=False)
    replicates.to_csv(output_paths["replicates"], index=False)
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "estimand": {
            "waveform": (
                "Within-patient mean of complete-window metric, then equal-patient-weight mean."
            ),
            "pressure_endpoints": (
                "Within-patient mean prediction/reference, then agreement across patient pairs."
            ),
        },
        "bootstrap": {
            "unit": "subject_id",
            "sampling": "N patients with replacement from the N paired patients",
            "paired_branches": True,
            "n_resamples": args.n_resamples,
            "seed": args.seed,
            "ci_percent": args.ci,
            "interval_method": "nonparametric_percentile",
        },
        "cohort": {"n_windows": n_windows, "n_patients": n_patients},
        "paired_evaluation": {
            "path": str(paired_summary_path.resolve()),
            "sha256": _sha256_file(paired_summary_path),
            "protocol_id": paired_summary["protocol_id"],
            "cohort_sha256": paired_summary["cohort_sha256"],
            "shared_ordered_cohort": paired_summary["shared_ordered_cohort"],
            "single_model_forward_per_batch": paired_summary[
                "single_model_forward_per_batch"
            ],
        },
        "sources": {
            branch: {"path": str(path.resolve()), "sha256": _sha256_file(path)}
            for branch, path in sources.items()
        },
        "outputs": {
            key: str(path.resolve()) for key, path in output_paths.items()
        },
    }
    output_paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    waveform = summary.loc[summary["domain"].eq("waveform")].copy()
    print(
        waveform[
            ["branch", "metric", "estimate", "ci_low", "ci_high", "n_patients"]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    for name, path in output_paths.items():
        print(f"[{name}] {path.resolve()}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
