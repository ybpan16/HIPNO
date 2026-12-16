#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


TAU_WINDOW_METRICS = (
    "ABP MAE",
    "SBP MAE",
    "DBP MAE",
    "MAP MAE",
    "tau MAE",
    "log tau MAE",
    "log tau bias",
    "log tau r",
    "log tau rho",
)

TAU_PATIENT_SPECS = (
    ("patient mean log-tau MAE", "log_tau_pred_mean", "tau_obs_log_mean", "mae"),
    ("patient mean log-tau r", "log_tau_pred_mean", "tau_obs_log_mean", "pearson"),
    ("patient mean log-tau rho", "log_tau_pred_mean", "tau_obs_log_mean", "spearman"),
    ("patient median log-tau MAE", "log_tau_pred_median", "tau_obs_log_median", "mae"),
    ("patient median log-tau r", "log_tau_pred_median", "tau_obs_log_median", "pearson"),
    ("patient median log-tau rho", "log_tau_pred_median", "tau_obs_log_median", "spearman"),
)

CO_METRICS = ("mae", "rmse", "bias", "percentage_error", "pearson", "spearman")

COUNTERFACTUAL_METRICS = (
    ("dMAP physics", "dMAP_physics_mmHg", "median"),
    ("dDBP physics", "dDBP_physics_mmHg", "median"),
    ("dPP physics", "dPP_physics_mmHg", "median"),
    ("dCO calibrated", "dCO_cal_L_min", "median"),
    ("expected direction pass rate", "all_expected_pass", "mean"),
)

EXPECTED_DIRECTION_COLUMNS = (
    "dMAP_physics_mmHg",
    "dDBP_physics_mmHg",
    "dPP_physics_mmHg",
    "dCO_cal_L_min",
    "dlog_tau",
    "dPv_mmHg",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build patient-level resampling 95% CI tables for v9_A_tau tau consistency, "
            "calibrated CO validation, and drug-motivated counterfactual summaries."
        )
    )
    p.add_argument("--tau_dir", default="eval_v9_A_tau_seed0")
    p.add_argument("--co_dir", default="co_calibration_v9_A_tau_seed0")
    p.add_argument("--counterfactual_dir", default="counterfactual_v9_A_tau_seed0_drug_motivated")
    p.add_argument("--out_dir", default="resampling_ci_v9_A_tau_seed0")
    p.add_argument("--splits", default="validation,test")
    p.add_argument("--co_models", default="D")
    p.add_argument("--n_resamples", type=int, default=300)
    p.add_argument("--seed", type=int, default=20260702)
    p.add_argument("--ci", type=float, default=95.0)
    return p.parse_args()


def _as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin({"1", "true", "t", "yes", "y"})


def _finite_mask(*arrays: pd.Series) -> np.ndarray:
    mask = np.ones(len(arrays[0]), dtype=bool)
    for arr in arrays:
        mask &= np.isfinite(pd.to_numeric(arr, errors="coerce").to_numpy(dtype=float))
    return mask


def _agreement(pred: pd.Series | np.ndarray, ref: pd.Series | np.ndarray) -> dict[str, float]:
    pred_s = pd.Series(pred, dtype="float64")
    ref_s = pd.Series(ref, dtype="float64")
    mask = _finite_mask(pred_s, ref_s)
    pred_a = pred_s.to_numpy(dtype=float)[mask]
    ref_a = ref_s.to_numpy(dtype=float)[mask]
    if pred_a.size == 0:
        return {k: float("nan") for k in CO_METRICS}
    diff = pred_a - ref_a
    out = {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "bias": float(np.mean(diff)),
        "mean_ref": float(np.mean(ref_a)),
    }
    sd_diff = float(np.std(diff, ddof=1)) if pred_a.size >= 2 else float("nan")
    out["percentage_error"] = float(1.96 * sd_diff / abs(out["mean_ref"]) * 100.0) if out["mean_ref"] != 0.0 else float("nan")
    if pred_a.size >= 3 and float(np.std(pred_a)) > 0.0 and float(np.std(ref_a)) > 0.0:
        out["pearson"] = float(np.corrcoef(pred_a, ref_a)[0, 1])
        out["spearman"] = float(pd.Series(pred_a).corr(pd.Series(ref_a), method="spearman"))
    else:
        out["pearson"] = float("nan")
        out["spearman"] = float("nan")
    return out


def _percentile_interval(values: list[float], ci: float) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    lo = (100.0 - float(ci)) / 2.0
    hi = 100.0 - lo
    return float(np.nanpercentile(arr, lo)), float(np.nanpercentile(arr, hi))


def _cluster_bootstrap(
    df: pd.DataFrame,
    subject_col: str,
    statistic: Callable[[pd.DataFrame], float],
    n_resamples: int,
    rng: np.random.Generator,
) -> list[float]:
    work = df.reset_index(drop=True)
    subjects = work[subject_col].astype(str).to_numpy()
    unique_subjects = np.array(sorted(pd.unique(subjects).tolist()), dtype=object)
    index_by_subject = {sid: np.flatnonzero(subjects == sid) for sid in unique_subjects}
    values: list[float] = []
    for _ in range(int(n_resamples)):
        sampled = rng.choice(unique_subjects, size=len(unique_subjects), replace=True)
        idx = np.concatenate([index_by_subject[sid] for sid in sampled])
        values.append(float(statistic(work.iloc[idx])))
    return values


def _add_ci_row(
    rows: list[dict[str, Any]],
    *,
    family: str,
    split: str,
    level: str,
    metric: str,
    estimate: float,
    boot_values: list[float],
    ci: float,
    n: int,
    n_subjects: int,
    details: dict[str, Any] | None = None,
) -> None:
    ci_low, ci_high = _percentile_interval(boot_values, ci)
    row: dict[str, Any] = {
        "family": family,
        "split": split,
        "level": level,
        "metric": metric,
        "estimate": float(estimate),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n": int(n),
        "n_subjects": int(n_subjects),
    }
    if details:
        row.update(details)
    rows.append(row)


def _tau_window_stat(df: pd.DataFrame, metric: str) -> float:
    if metric == "ABP MAE":
        return float(pd.to_numeric(df["abp_mae"], errors="coerce").mean())
    if metric == "SBP MAE":
        return float(np.mean(np.abs(df["pred_sbp"].to_numpy(float) - df["true_sbp"].to_numpy(float))))
    if metric == "DBP MAE":
        return float(np.mean(np.abs(df["pred_dbp"].to_numpy(float) - df["true_dbp"].to_numpy(float))))
    if metric == "MAP MAE":
        return float(np.mean(np.abs(df["pred_map"].to_numpy(float) - df["true_map"].to_numpy(float))))
    tau_df = df.loc[_as_bool(df["tau_valid_eval"])].copy()
    if metric == "tau MAE":
        return _agreement(tau_df["tau_pred"], tau_df["tau_obs"])["mae"]
    if metric == "log tau MAE":
        return _agreement(tau_df["log_tau_pred"], tau_df["tau_obs_log"])["mae"]
    if metric == "log tau bias":
        return _agreement(tau_df["log_tau_pred"], tau_df["tau_obs_log"])["bias"]
    if metric == "log tau r":
        return _agreement(tau_df["log_tau_pred"], tau_df["tau_obs_log"])["pearson"]
    if metric == "log tau rho":
        return _agreement(tau_df["log_tau_pred"], tau_df["tau_obs_log"])["spearman"]
    raise KeyError(metric)


def build_tau_ci(tau_dir: Path, splits: list[str], n_resamples: int, rng: np.random.Generator, ci: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for split in splits:
        print(f"[tau] split={split}", flush=True)
        window = pd.read_csv(tau_dir / split / "window_metrics.csv")
        patient = pd.read_csv(tau_dir / split / "patient_metrics.csv")
        for metric in TAU_WINDOW_METRICS:
            estimate = _tau_window_stat(window, metric)
            boot = _cluster_bootstrap(window, "subject_id", lambda d, m=metric: _tau_window_stat(d, m), n_resamples, rng)
            n = int(_as_bool(window["tau_valid_eval"]).sum()) if "tau" in metric else int(len(window))
            _add_ci_row(
                rows,
                family="tau_consistency",
                split=split,
                level="window",
                metric=metric,
                estimate=estimate,
                boot_values=boot,
                ci=ci,
                n=n,
                n_subjects=int(window["subject_id"].nunique()),
            )
        patient = patient.loc[patient["n_tau"] > 0].copy()
        for metric, pred_col, ref_col, value_name in TAU_PATIENT_SPECS:
            stat = lambda d, p=pred_col, r=ref_col, v=value_name: _agreement(d[p], d[r])[v]
            estimate = stat(patient)
            boot = _cluster_bootstrap(patient, "subject_id", stat, n_resamples, rng)
            _add_ci_row(
                rows,
                family="tau_consistency",
                split=split,
                level="patient",
                metric=metric,
                estimate=estimate,
                boot_values=boot,
                ci=ci,
                n=int(len(patient)),
                n_subjects=int(patient["subject_id"].nunique()),
            )
    return pd.DataFrame(rows)


def _co_patient_table(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    keep = df.loc[_as_bool(df["co_valid_eval"])].copy()
    keep[pred_col] = pd.to_numeric(keep[pred_col], errors="coerce")
    keep["co_ref_l_min"] = pd.to_numeric(keep["co_ref_l_min"], errors="coerce")
    return (
        keep.groupby("subject_id", as_index=False)
        .agg(**{pred_col: (pred_col, "median"), "co_ref_l_min": ("co_ref_l_min", "median"), "n_windows": ("co_ref_l_min", "size")})
    )


def build_co_ci(co_dir: Path, splits: list[str], models: list[str], n_resamples: int, rng: np.random.Generator, ci: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    usecols = [
        "subject_id",
        "co_ref_l_min",
        "co_valid_eval",
    ] + [f"pred_model_{m}" for m in models]
    for split in splits:
        path = co_dir / f"{split}_calibrated_window_predictions.csv"
        print(f"[co] split={split}", flush=True)
        df = pd.read_csv(path, usecols=usecols)
        df = df.loc[_as_bool(df["co_valid_eval"])].copy()
        for model in models:
            pred_col = f"pred_model_{model}"
            for level in ("window", "patient"):
                work = df if level == "window" else _co_patient_table(df, pred_col)
                for metric in CO_METRICS:
                    stat = lambda d, p=pred_col, m=metric: _agreement(d[p], d["co_ref_l_min"])[m]
                    estimate = stat(work)
                    boot = _cluster_bootstrap(work, "subject_id", stat, n_resamples, rng)
                    _add_ci_row(
                        rows,
                        family="co_validation",
                        split=split,
                        level=level,
                        metric=metric,
                        estimate=estimate,
                        boot_values=boot,
                        ci=ci,
                        n=int(len(work)),
                        n_subjects=int(work["subject_id"].nunique()),
                        details={"model": model},
                    )
    return pd.DataFrame(rows)


def _counterfactual_pass_mask(df: pd.DataFrame) -> pd.Series:
    active_count = pd.Series(0, index=df.index, dtype=int)
    pass_count = pd.Series(0, index=df.index, dtype=int)
    for col in EXPECTED_DIRECTION_COLUMNS:
        expect_col = f"expect_{col}"
        if expect_col not in df.columns or col not in df.columns:
            continue
        expected = pd.to_numeric(df[expect_col], errors="coerce")
        active = expected.notna()
        if not bool(active.any()):
            continue
        observed = np.sign(pd.to_numeric(df.loc[active, col], errors="coerce").to_numpy(dtype=float))
        active_count.loc[active] += 1
        pass_count.loc[active] += (observed == expected.loc[active].astype(int).to_numpy()).astype(int)
    if not bool((active_count > 0).any()):
        return pd.Series(np.nan, index=df.index)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    active_rows = active_count > 0
    out.loc[active_rows] = (pass_count.loc[active_rows] == active_count.loc[active_rows]).astype(float)
    return out


def build_counterfactual_ci(counterfactual_dir: Path, n_resamples: int, rng: np.random.Generator, ci: float) -> pd.DataFrame:
    print("[counterfactual] loading window responses", flush=True)
    usecols = [
        "subject_id",
        "scenario",
        "dMAP_physics_mmHg",
        "dDBP_physics_mmHg",
        "dPP_physics_mmHg",
        "dCO_cal_L_min",
        "dlog_tau",
        "dPv_mmHg",
    ] + [f"expect_{c}" for c in EXPECTED_DIRECTION_COLUMNS]
    df = pd.read_csv(counterfactual_dir / "counterfactual_window_responses.csv", usecols=usecols)
    df["all_expected_pass"] = _counterfactual_pass_mask(df)
    rows: list[dict[str, Any]] = []
    scenario_order = pd.read_csv(counterfactual_dir / "counterfactual_scenarios.csv")["scenario"].tolist()
    for scenario in scenario_order:
        print(f"[counterfactual] scenario={scenario}", flush=True)
        work = df.loc[df["scenario"] == scenario].copy()
        for metric_label, col, agg in COUNTERFACTUAL_METRICS:
            if agg == "median":
                stat = lambda d, c=col: float(np.nanmedian(pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)))
            elif agg == "mean":
                stat = lambda d, c=col: float(np.nanmean(pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)))
            else:
                raise KeyError(agg)
            estimate = stat(work)
            boot = _cluster_bootstrap(work, "subject_id", stat, n_resamples, rng)
            _add_ci_row(
                rows,
                family="counterfactual",
                split="test",
                level="window",
                metric=metric_label,
                estimate=estimate,
                boot_values=boot,
                ci=ci,
                n=int(len(work)),
                n_subjects=int(work["subject_id"].nunique()),
                details={"scenario": scenario, "aggregation": agg},
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    models = [m.strip() for m in str(args.co_models).split(",") if m.strip()]
    rng = np.random.default_rng(int(args.seed))

    tau_ci = build_tau_ci(Path(args.tau_dir), splits, int(args.n_resamples), rng, float(args.ci))
    co_ci = build_co_ci(Path(args.co_dir), splits, models, int(args.n_resamples), rng, float(args.ci))
    counterfactual_ci = build_counterfactual_ci(Path(args.counterfactual_dir), int(args.n_resamples), rng, float(args.ci))

    tau_path = out_dir / "tau_consistency_patient_bootstrap_ci.csv"
    co_path = out_dir / "co_validation_patient_bootstrap_ci.csv"
    cf_path = out_dir / "counterfactual_patient_bootstrap_ci.csv"
    tau_ci.to_csv(tau_path, index=False)
    co_ci.to_csv(co_path, index=False)
    counterfactual_ci.to_csv(cf_path, index=False)

    manifest = {
        "method": "patient_cluster_nonparametric_bootstrap",
        "note": (
            "Rows are resampled by subject_id with replacement. This gives resampling-based "
            "95% confidence intervals; permutation tests are more appropriate for null p-values "
            "than for confidence intervals."
        ),
        "n_resamples": int(args.n_resamples),
        "seed": int(args.seed),
        "ci": float(args.ci),
        "splits": splits,
        "co_models": models,
        "inputs": {
            "tau_dir": str(args.tau_dir),
            "co_dir": str(args.co_dir),
            "counterfactual_dir": str(args.counterfactual_dir),
        },
        "outputs": {
            "tau_ci": str(tau_path),
            "co_ci": str(co_path),
            "counterfactual_ci": str(cf_path),
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[saved] {tau_path}")
    print(f"[saved] {co_path}")
    print(f"[saved] {cf_path}")
    print(f"[saved] {manifest_path}")


if __name__ == "__main__":
    main()
