#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _agreement(pred: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(ref)
    pred = pred[valid]
    ref = ref[valid]
    if pred.size == 0:
        return {"n": 0, "mae": np.nan, "pearson": np.nan, "spearman": np.nan}
    diff = pred - ref
    out = {
        "n": int(pred.size),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "bias": float(np.mean(diff)),
    }
    if pred.size >= 3 and float(np.std(pred)) > 1e-12 and float(np.std(ref)) > 1e-12:
        out["pearson"] = float(pd.Series(pred).corr(pd.Series(ref), method="pearson"))
        out["spearman"] = float(pd.Series(pred).corr(pd.Series(ref), method="spearman"))
    else:
        out["pearson"] = float("nan")
        out["spearman"] = float("nan")
    return out


def _finite_eval_windows(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"tau_valid_eval", "log_tau_pred", "tau_obs_log"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"{path} is missing columns: {sorted(missing)}")
    df = df.loc[df["tau_valid_eval"].astype(bool)].copy()
    for col in ("log_tau_pred", "tau_obs_log"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.loc[np.isfinite(df["log_tau_pred"]) & np.isfinite(df["tau_obs_log"])].copy()


def _finite_eval_patients(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"n_tau", "log_tau_pred_mean", "tau_obs_log_mean"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"{path} is missing columns: {sorted(missing)}")
    df = df.loc[pd.to_numeric(df["n_tau"], errors="coerce") > 0].copy()
    for col in ("log_tau_pred_mean", "tau_obs_log_mean"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.loc[np.isfinite(df["log_tau_pred_mean"]) & np.isfinite(df["tau_obs_log_mean"])].copy()


def _optional_split_half(split_half_dir: Path | None, split: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    if split_half_dir is None:
        return None, None
    window_path = split_half_dir / split / "split_half_window_metrics.csv"
    patient_path = split_half_dir / split / "split_half_patient_metrics.csv"
    if not window_path.exists() or not patient_path.exists():
        return None, None
    window = pd.read_csv(window_path)
    patient = pd.read_csv(patient_path)
    return window, patient


def _fmt_n(n: Any) -> str:
    if pd.isna(n):
        return "--"
    return f"{int(n):,}"


def _fmt_metric(x: Any, digits: int = 3) -> str:
    if pd.isna(x):
        return "--"
    return f"{float(x):.{digits}f}"


def _latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def _write_latex(table: pd.DataFrame, out_path: Path, caption: str, label: str) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"    \centering",
        r"    \setlength{\tabcolsep}{4pt}",
        r"    \small",
        rf"    \caption{{{caption}}}",
        rf"    \label{{{label}}}",
        r"    \begin{tabular}{@{}llcccccccc@{}}",
        r"        \toprule",
        r"        \textbf{Data set} & \textbf{Method} & \textbf{Window n} & "
        r"\textbf{Window MAE} & \textbf{Window $r$} & \textbf{Window $\rho$} & "
        r"\textbf{Patient n} & \textbf{Patient MAE} & \textbf{Patient $r$} & "
        r"\textbf{Patient $\rho$} \\",
        r"        \midrule",
    ]
    for _, row in table.iterrows():
        lines.append(
            "        "
            + " & ".join(
                [
                    _latex_escape(row["data_set"]),
                    _latex_escape(row["method"]),
                    _fmt_n(row["window_n"]),
                    _fmt_metric(row["window_log_tau_mae"]),
                    _fmt_metric(row["window_pearson_r"]),
                    _fmt_metric(row["window_spearman_rho"]),
                    _fmt_n(row["patient_n"]),
                    _fmt_metric(row["patient_log_tau_mae"]),
                    _fmt_metric(row["patient_pearson_r"]),
                    _fmt_metric(row["patient_spearman_rho"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"        \bottomrule",
            r"    \end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_table(
    *,
    eval_dir: Path,
    splits: list[str],
    prior_split: str,
    split_half_dir: Path | None,
    median_label: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    prior_window = _finite_eval_windows(eval_dir / prior_split / "window_metrics.csv")
    prior_patient = _finite_eval_patients(eval_dir / prior_split / "patient_metrics.csv")
    window_prior = float(prior_window["tau_obs_log"].median())
    patient_prior = float(prior_patient["tau_obs_log_mean"].median())

    rows: list[dict[str, Any]] = []
    for split in splits:
        window = _finite_eval_windows(eval_dir / split / "window_metrics.csv")
        patient = _finite_eval_patients(eval_dir / split / "patient_metrics.csv")

        w_median = _agreement(
            np.full(len(window), window_prior, dtype=float),
            window["tau_obs_log"].to_numpy(float),
        )
        p_median = _agreement(
            np.full(len(patient), patient_prior, dtype=float),
            patient["tau_obs_log_mean"].to_numpy(float),
        )
        rows.append(
            {
                "data_set": split.capitalize(),
                "method": median_label,
                "window_n": w_median["n"],
                "window_log_tau_mae": w_median["mae"],
                "window_pearson_r": w_median["pearson"],
                "window_spearman_rho": w_median["spearman"],
                "patient_n": p_median["n"],
                "patient_log_tau_mae": p_median["mae"],
                "patient_pearson_r": p_median["pearson"],
                "patient_spearman_rho": p_median["spearman"],
            }
        )

        sh_window, sh_patient = _optional_split_half(split_half_dir, split)
        if sh_window is not None and sh_patient is not None:
            w_sh = _agreement(
                pd.to_numeric(sh_window["half_a_log_tau"], errors="coerce").to_numpy(float),
                pd.to_numeric(sh_window["half_b_log_tau"], errors="coerce").to_numpy(float),
            )
            p_sh = _agreement(
                pd.to_numeric(sh_patient["half_a_log_tau_mean"], errors="coerce").to_numpy(float),
                pd.to_numeric(sh_patient["half_b_log_tau_mean"], errors="coerce").to_numpy(float),
            )
            rows.append(
                {
                    "data_set": split.capitalize(),
                    "method": "Observed ABP split-half",
                    "window_n": w_sh["n"],
                    "window_log_tau_mae": w_sh["mae"],
                    "window_pearson_r": w_sh["pearson"],
                    "window_spearman_rho": w_sh["spearman"],
                    "patient_n": p_sh["n"],
                    "patient_log_tau_mae": p_sh["mae"],
                    "patient_pearson_r": p_sh["pearson"],
                    "patient_spearman_rho": p_sh["spearman"],
                }
            )

        w_ours = _agreement(window["log_tau_pred"].to_numpy(float), window["tau_obs_log"].to_numpy(float))
        p_ours = _agreement(
            patient["log_tau_pred_mean"].to_numpy(float),
            patient["tau_obs_log_mean"].to_numpy(float),
        )
        rows.append(
            {
                "data_set": split.capitalize(),
                "method": "Ours",
                "window_n": w_ours["n"],
                "window_log_tau_mae": w_ours["mae"],
                "window_pearson_r": w_ours["pearson"],
                "window_spearman_rho": w_ours["spearman"],
                "patient_n": p_ours["n"],
                "patient_log_tau_mae": p_ours["mae"],
                "patient_pearson_r": p_ours["pearson"],
                "patient_spearman_rho": p_ours["spearman"],
            }
        )

    manifest = {
        "eval_dir": str(eval_dir),
        "splits": splits,
        "prior_split": prior_split,
        "median_label": median_label,
        "window_prior_log_tau": window_prior,
        "patient_prior_log_tau": patient_prior,
        "split_half_dir": str(split_half_dir) if split_half_dir is not None else None,
    }
    return pd.DataFrame(rows), manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", type=Path, default=Path("eval_v9_A_tau_seed0"))
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--splits", default="validation,test")
    parser.add_argument("--prior_split", default="validation")
    parser.add_argument("--split_half_dir", type=Path, default=None)
    parser.add_argument("--median_label", default="Development median prior")
    parser.add_argument(
        "--caption",
        default=(
            "Tau target agreement compared with simple baselines. MAE is computed "
            "on log tau and is dimensionless."
        ),
    )
    parser.add_argument("--label", default="tab:tau_baseline_comparison")
    args = parser.parse_args()

    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir is not None else eval_dir / "tau_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    split_half_dir = args.split_half_dir.resolve() if args.split_half_dir is not None else None

    table, manifest = build_table(
        eval_dir=eval_dir,
        splits=splits,
        prior_split=str(args.prior_split),
        split_half_dir=split_half_dir,
        median_label=str(args.median_label),
    )
    rounded = table.copy()
    for col in rounded.select_dtypes(include=[np.number]).columns:
        if col.endswith("_n"):
            continue
        rounded[col] = rounded[col].round(3)

    table.to_csv(out_dir / "tau_baseline_comparison.csv", index=False)
    rounded.to_csv(out_dir / "tau_baseline_comparison_rounded.csv", index=False)
    rounded.to_markdown(out_dir / "tau_baseline_comparison.md", index=False)
    _write_latex(
        rounded,
        out_dir / "tau_baseline_comparison.tex",
        caption=str(args.caption),
        label=str(args.label),
    )
    manifest["tables"] = [
        "tau_baseline_comparison.csv",
        "tau_baseline_comparison_rounded.csv",
        "tau_baseline_comparison.md",
        "tau_baseline_comparison.tex",
    ]
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[saved] {out_dir}")
    print(rounded.to_markdown(index=False))


if __name__ == "__main__":
    main()
