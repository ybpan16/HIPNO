#!/usr/bin/env python3
"""Build CO main-text tables with patient-cluster bootstrap confidence intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ALL_MODELS = ("A", "B", "C", "D", "E")
SELECTED_MODELS = ("D", "E")
METRICS = ("mae", "rmse", "bias", "percentage_error", "pearson", "spearman")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction_csv",
        action="append",
        required=True,
        help="Split-tagged calibrated predictions as split=/path/file.csv.",
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--n_resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--ci", type=float, default=95.0)
    parser.add_argument("--ref_col", default="co_ref_l_min")
    parser.add_argument("--valid_col", default="co_valid_eval")
    parser.add_argument("--subject_col", default="subject_id")
    return parser.parse_args()


def _parse_split_paths(items: list[str]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected split=/path.csv, got {item!r}")
        split, raw_path = item.split("=", 1)
        split = split.strip()
        path = Path(raw_path).expanduser().resolve()
        if not split or split in paths:
            raise ValueError(f"Invalid or duplicate split name: {split!r}")
        if not path.exists():
            raise FileNotFoundError(path)
        paths[split] = path
    return paths


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "t", "yes", "y"})


def _pearson(pred: np.ndarray, ref: np.ndarray) -> float:
    if pred.size < 3 or float(np.std(pred)) <= 0.0 or float(np.std(ref)) <= 0.0:
        return float("nan")
    return float(np.corrcoef(pred, ref)[0, 1])


def _spearman(pred: np.ndarray, ref: np.ndarray) -> float:
    if pred.size < 3:
        return float("nan")
    return _pearson(rankdata(pred, method="average"), rankdata(ref, method="average"))


def _agreement(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(ref)
    pred = pred[valid]
    ref = ref[valid]
    if pred.size == 0:
        raise ValueError("Agreement metrics received no finite observations.")
    error = pred - ref
    sd = float(np.std(error, ddof=1)) if pred.size >= 2 else float("nan")
    mean_ref = float(np.mean(ref))
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "bias": float(np.mean(error)),
        "percentage_error": float(1.96 * sd / mean_ref * 100.0)
        if np.isfinite(sd) and mean_ref > 0.0
        else float("nan"),
        "pearson": _pearson(pred, ref),
        "spearman": _spearman(pred, ref),
    }


def _complete_frame(
    frame: pd.DataFrame,
    *,
    pred_col: str,
    ref_col: str,
    valid_col: str,
    subject_col: str,
) -> pd.DataFrame:
    required = {subject_col, pred_col, ref_col}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Prediction table is missing columns: {missing}")
    work = frame.loc[:, [subject_col, pred_col, ref_col, *([valid_col] if valid_col in frame else [])]].copy()
    work[pred_col] = pd.to_numeric(work[pred_col], errors="coerce")
    work[ref_col] = pd.to_numeric(work[ref_col], errors="coerce")
    valid = np.isfinite(work[pred_col].to_numpy(float)) & np.isfinite(work[ref_col].to_numpy(float))
    if valid_col in work:
        valid &= _as_bool(work[valid_col]).to_numpy(bool)
    work = work.loc[valid].copy()
    if work.empty:
        raise ValueError(f"No complete observations for {pred_col}.")
    return work


def _groups(
    complete: pd.DataFrame,
    *,
    pred_col: str,
    ref_col: str,
    subject_col: str,
    level: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if level not in {"window", "patient"}:
        raise ValueError(level)
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    for _, patient in complete.groupby(subject_col, sort=True, dropna=False):
        pred = patient[pred_col].to_numpy(float)
        ref = patient[ref_col].to_numpy(float)
        if level == "patient":
            pred = np.asarray([float(np.median(pred))])
            ref = np.asarray([float(np.median(ref))])
        groups.append((pred, ref))
    if len(groups) < 3:
        raise ValueError(f"At least three patients are required, got {len(groups)}.")
    return groups


def _bootstrap(
    groups: list[tuple[np.ndarray, np.ndarray]],
    *,
    n_resamples: int,
    rng: np.random.Generator,
    ci: float,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    pred = np.concatenate([group[0] for group in groups])
    ref = np.concatenate([group[1] for group in groups])
    point = _agreement(pred, ref)
    samples = {metric: np.empty(int(n_resamples), dtype=float) for metric in METRICS}
    n_patients = len(groups)
    for index in range(int(n_resamples)):
        selected = rng.integers(0, n_patients, size=n_patients, endpoint=False)
        pred_b = np.concatenate([groups[i][0] for i in selected])
        ref_b = np.concatenate([groups[i][1] for i in selected])
        stat = _agreement(pred_b, ref_b)
        for metric in METRICS:
            samples[metric][index] = stat[metric]
    alpha = (100.0 - float(ci)) / 2.0
    intervals: dict[str, tuple[float, float]] = {}
    for metric, values in samples.items():
        values = values[np.isfinite(values)]
        if values.size == 0:
            intervals[metric] = (float("nan"), float("nan"))
        else:
            low, high = np.percentile(values, [alpha, 100.0 - alpha])
            intervals[metric] = (float(low), float(high))
    return point, intervals


def _metric_row(
    *,
    split: str,
    model: str,
    level: str,
    complete: pd.DataFrame,
    pred_col: str,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> dict[str, Any]:
    groups = _groups(
        complete,
        pred_col=pred_col,
        ref_col=args.ref_col,
        subject_col=args.subject_col,
        level=level,
    )
    point, intervals = _bootstrap(
        groups,
        n_resamples=int(args.n_resamples),
        rng=rng,
        ci=float(args.ci),
    )
    row: dict[str, Any] = {
        "split": split,
        "model": model,
        "level": level,
        "n": int(sum(len(group[0]) for group in groups)),
        "n_patients": int(len(groups)),
    }
    for metric in METRICS:
        row[metric] = point[metric]
        row[f"{metric}_ci_low"] = intervals[metric][0]
        row[f"{metric}_ci_high"] = intervals[metric][1]
    return row


def _fmt(row: pd.Series, metric: str, digits: int = 3) -> str:
    value = float(row[metric])
    if not np.isfinite(value):
        return "--"
    low = float(row[f"{metric}_ci_low"])
    high = float(row[f"{metric}_ci_high"])
    if not (np.isfinite(low) and np.isfinite(high)):
        return f"{value:.{digits}f}"
    return f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def _main_markdown(table: pd.DataFrame, ci: float) -> str:
    lines = [
        f"| Model | Split | Patients | MAE ({ci:g}% CI) | RMSE ({ci:g}% CI) | Pearson r ({ci:g}% CI) | Spearman rho ({ci:g}% CI) |\n",
        "|---|---|---:|---:|---:|---:|---:|\n",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    str(row["split"]).capitalize(),
                    f"{int(row['n_patients']):,}",
                    _fmt(row, "mae"),
                    _fmt(row, "rmse"),
                    _fmt(row, "pearson"),
                    _fmt(row, "spearman"),
                ]
            )
            + " |\n"
        )
    lines.append(
        "\nA: MAP, PP, HR, and tau; B: A + age, sex, and BSA; C: B + device/source; "
        "D: C + log(U_mean); E: the same features as D fitted by patient-median Huber regression. "
        "Models A-D use patient-balanced window-level ridge regression.\n"
    )
    return "".join(lines)


def _selected_markdown(table: pd.DataFrame, ci: float) -> str:
    lines = [
        f"| Model | Split | Level | n | Patients | MAE ({ci:g}% CI) | RMSE ({ci:g}% CI) | Bias ({ci:g}% CI) | PE, % ({ci:g}% CI) | r ({ci:g}% CI) | rho ({ci:g}% CI) |\n",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    str(row["split"]).capitalize(),
                    str(row["level"]).capitalize(),
                    f"{int(row['n']):,}",
                    f"{int(row['n_patients']):,}",
                    _fmt(row, "mae"),
                    _fmt(row, "rmse"),
                    _fmt(row, "bias"),
                    _fmt(row, "percentage_error", digits=1),
                    _fmt(row, "pearson"),
                    _fmt(row, "spearman"),
                ]
            )
            + " |\n"
        )
    return "".join(lines)


def _selected_test_markdown(table: pd.DataFrame, ci: float) -> str:
    lines = [
        f"| Model | Level | n | Patients | MAE ({ci:g}% CI) | RMSE ({ci:g}% CI) | Bias ({ci:g}% CI) | PE, % ({ci:g}% CI) | r ({ci:g}% CI) | rho ({ci:g}% CI) |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    str(row["level"]).capitalize(),
                    f"{int(row['n']):,}",
                    f"{int(row['n_patients']):,}",
                    _fmt(row, "mae"),
                    _fmt(row, "rmse"),
                    _fmt(row, "bias"),
                    _fmt(row, "percentage_error", digits=1),
                    _fmt(row, "pearson"),
                    _fmt(row, "spearman"),
                ]
            )
            + " |\n"
        )
    lines.append(
        "\nAll results are from the independent test set. Window-level confidence intervals "
        "use patient-cluster bootstrap resampling. Patient-level predictions and references "
        "are medians across each patient's eligible windows. MAE, RMSE, and bias are in L/min.\n"
    )
    return "".join(lines)


def _write_main_latex(table: pd.DataFrame, path: Path, ci: float) -> None:
    lines = [
        r"% Requires \usepackage{booktabs,graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            rf"\caption{{Patient-level CO calibration performance with {ci:g}\% patient-bootstrap "
            r"confidence intervals. A uses MAP, PP, HR, and $\tau$; B adds age, sex, and BSA; "
            r"C adds device/source; D adds $\log U_{mean}$; E uses the same features as D with "
            r"patient-median Huber regression. Models A--D use patient-balanced window-level ridge regression.}}"
        ),
        r"\label{tab:co_main_abcde}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrcccc}",
        r"\toprule",
        r"Model & Split & Patients & MAE & RMSE & $r$ & $\rho$ \\",
        r"\midrule",
    ]
    previous_model = None
    for _, row in table.iterrows():
        model = str(row["model"])
        if previous_model is not None and model != previous_model:
            lines.append(r"\addlinespace")
        values = [
            model,
            str(row["split"]).capitalize(),
            f"{int(row['n_patients']):,}",
            _fmt(row, "mae"),
            _fmt(row, "rmse"),
            _fmt(row, "pearson"),
            _fmt(row, "spearman"),
        ]
        lines.append(" & ".join(values) + r" \\")
        previous_model = model
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_selected_latex(table: pd.DataFrame, path: Path, ci: float) -> None:
    lines = [
        r"% Requires \usepackage{booktabs,graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        (
            rf"\caption{{Window- and patient-level performance of the selected D/E CO calibrators. "
            rf"Intervals are {ci:g}\% patient-cluster bootstrap confidence intervals.}}"
        ),
        r"\label{tab:co_main_de_multilevel}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrcccccc}",
        r"\toprule",
        r"Model & Split & Level & $n$ & Patients & MAE & RMSE & Bias & PE (\%) & $r$ & $\rho$ \\",
        r"\midrule",
    ]
    previous_model = None
    for _, row in table.iterrows():
        model = str(row["model"])
        if previous_model is not None and model != previous_model:
            lines.append(r"\midrule")
        values = [
            model,
            str(row["split"]).capitalize(),
            str(row["level"]).capitalize(),
            f"{int(row['n']):,}",
            f"{int(row['n_patients']):,}",
            _fmt(row, "mae"),
            _fmt(row, "rmse"),
            _fmt(row, "bias"),
            _fmt(row, "percentage_error", digits=1),
            _fmt(row, "pearson"),
            _fmt(row, "spearman"),
        ]
        lines.append(" & ".join(values) + r" \\")
        previous_model = model
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_selected_test_latex(table: pd.DataFrame, path: Path, ci: float) -> None:
    lines = [
        r"% Requires \usepackage{booktabs,graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        (
            r"\caption{Window- and patient-level CO calibration performance of Models D and E "
            r"on the independent test set. Values are point estimates with "
            rf"{ci:g}\% patient-cluster bootstrap confidence intervals. Patient-level estimates "
            r"are medians across each patient's eligible windows. MAE, RMSE, and bias are in L/min.}"
        ),
        r"\label{tab:co_main_de_test_multilevel}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrcccccc}",
        r"\toprule",
        r"Model & Level & $n$ & Patients & MAE & RMSE & Bias & PE (\%) & $r$ & $\rho$ \\",
        r"\midrule",
    ]
    previous_model = None
    for _, row in table.iterrows():
        model = str(row["model"])
        if previous_model is not None and model != previous_model:
            lines.append(r"\addlinespace")
        values = [
            model,
            str(row["level"]).capitalize(),
            f"{int(row['n']):,}",
            f"{int(row['n_patients']):,}",
            _fmt(row, "mae"),
            _fmt(row, "rmse"),
            _fmt(row, "bias"),
            _fmt(row, "percentage_error", digits=1),
            _fmt(row, "pearson"),
            _fmt(row, "spearman"),
        ]
        lines.append(" & ".join(values) + r" \\")
        previous_model = model
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _paired_patient_delta(
    frame: pd.DataFrame,
    *,
    split: str,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> dict[str, Any]:
    columns = [args.subject_col, args.ref_col, "pred_model_D", "pred_model_E"]
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"Cannot compare D/E; missing columns: {missing}")
    selected_columns = [*columns, *([args.valid_col] if args.valid_col in frame else [])]
    patient = frame.loc[:, selected_columns].copy()
    for column in columns[1:]:
        patient[column] = pd.to_numeric(patient[column], errors="coerce")
    finite = np.isfinite(patient[columns[1:]].to_numpy(float)).all(axis=1)
    if args.valid_col in patient:
        finite &= _as_bool(patient[args.valid_col]).to_numpy(bool)
    patient = patient.loc[finite].groupby(args.subject_col, as_index=False).median(numeric_only=True)
    ref = patient[args.ref_col].to_numpy(float)
    pred_d = patient["pred_model_D"].to_numpy(float)
    pred_e = patient["pred_model_E"].to_numpy(float)
    delta = float(np.mean(np.abs(pred_e - ref)) - np.mean(np.abs(pred_d - ref)))
    samples = np.empty(int(args.n_resamples), dtype=float)
    for index in range(int(args.n_resamples)):
        selected = rng.integers(0, len(patient), size=len(patient), endpoint=False)
        samples[index] = float(
            np.mean(np.abs(pred_e[selected] - ref[selected]))
            - np.mean(np.abs(pred_d[selected] - ref[selected]))
        )
    alpha = (100.0 - float(args.ci)) / 2.0
    low, high = np.percentile(samples, [alpha, 100.0 - alpha])
    return {
        "split": split,
        "contrast": "E minus D patient MAE",
        "n_patients": int(len(patient)),
        "delta_mae": delta,
        "delta_mae_ci_low": float(low),
        "delta_mae_ci_high": float(high),
        "bootstrap_probability_e_better": float(np.mean(samples < 0.0)),
    }


def main() -> None:
    args = _parse_args()
    if int(args.n_resamples) < 1000:
        raise ValueError("Use at least 1000 bootstrap resamples for manuscript tables.")
    if not (0.0 < float(args.ci) < 100.0):
        raise ValueError("--ci must be strictly between 0 and 100.")
    split_paths = _parse_split_paths(args.prediction_csv)
    rng = np.random.default_rng(int(args.seed))
    main_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = {}
    for split, path in split_paths.items():
        frame = pd.read_csv(path)
        split_counts[split] = {"rows": int(len(frame)), "patients": int(frame[args.subject_col].nunique())}
        for model in ALL_MODELS:
            pred_col = f"pred_model_{model}"
            complete = _complete_frame(
                frame,
                pred_col=pred_col,
                ref_col=args.ref_col,
                valid_col=args.valid_col,
                subject_col=args.subject_col,
            )
            row = _metric_row(
                split=split,
                model=model,
                level="patient",
                complete=complete,
                pred_col=pred_col,
                args=args,
                rng=rng,
            )
            main_rows.append(row)
            if model in SELECTED_MODELS:
                selected_rows.append(row.copy())
                selected_rows.append(
                    _metric_row(
                        split=split,
                        model=model,
                        level="window",
                        complete=complete,
                        pred_col=pred_col,
                        args=args,
                        rng=rng,
                    )
                )
        contrast_rows.append(_paired_patient_delta(frame, split=split, args=args, rng=rng))

    split_order = {name: index for index, name in enumerate(split_paths)}
    model_order = {name: index for index, name in enumerate(ALL_MODELS)}
    level_order = {"window": 0, "patient": 1}
    main_table = pd.DataFrame(main_rows)
    main_table["_split"] = main_table["split"].map(split_order)
    main_table["_model"] = main_table["model"].map(model_order)
    main_table = main_table.sort_values(["_model", "_split"]).drop(columns=["_split", "_model"])
    selected_table = pd.DataFrame(selected_rows)
    selected_table["_split"] = selected_table["split"].map(split_order)
    selected_table["_model"] = selected_table["model"].map(model_order)
    selected_table["_level"] = selected_table["level"].map(level_order)
    selected_table = selected_table.sort_values(["_model", "_split", "_level"]).drop(
        columns=["_split", "_model", "_level"]
    )
    contrast_table = pd.DataFrame(contrast_rows)

    selected_test_table = selected_table.loc[selected_table["split"].eq("test")].copy()
    if len(selected_test_table) != len(SELECTED_MODELS) * len(level_order):
        raise ValueError(
            "The test-only D/E table requires one window and one patient row for each selected model."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "main_csv": args.out_dir / "co_main_abcde_patient_bootstrap.csv",
        "main_md": args.out_dir / "co_main_abcde_patient_bootstrap.md",
        "main_tex": args.out_dir / "co_main_abcde_patient_bootstrap.tex",
        "selected_csv": args.out_dir / "co_main_de_multilevel_bootstrap.csv",
        "selected_md": args.out_dir / "co_main_de_multilevel_bootstrap.md",
        "selected_tex": args.out_dir / "co_main_de_multilevel_bootstrap.tex",
        "selected_test_csv": args.out_dir / "co_main_de_test_multilevel_bootstrap.csv",
        "selected_test_md": args.out_dir / "co_main_de_test_multilevel_bootstrap.md",
        "selected_test_tex": args.out_dir / "co_main_de_test_multilevel_bootstrap.tex",
        "contrast_csv": args.out_dir / "co_de_paired_patient_mae_bootstrap.csv",
    }
    main_table.to_csv(outputs["main_csv"], index=False)
    outputs["main_md"].write_text(_main_markdown(main_table, float(args.ci)), encoding="utf-8")
    _write_main_latex(main_table, outputs["main_tex"], float(args.ci))
    selected_table.to_csv(outputs["selected_csv"], index=False)
    outputs["selected_md"].write_text(_selected_markdown(selected_table, float(args.ci)), encoding="utf-8")
    _write_selected_latex(selected_table, outputs["selected_tex"], float(args.ci))
    selected_test_table.to_csv(outputs["selected_test_csv"], index=False)
    outputs["selected_test_md"].write_text(
        _selected_test_markdown(selected_test_table, float(args.ci)), encoding="utf-8"
    )
    _write_selected_test_latex(
        selected_test_table, outputs["selected_test_tex"], float(args.ci)
    )
    contrast_table.to_csv(outputs["contrast_csv"], index=False)
    manifest = {
        "prediction_csv": {split: str(path) for split, path in split_paths.items()},
        "split_counts": split_counts,
        "n_resamples": int(args.n_resamples),
        "seed": int(args.seed),
        "ci": float(args.ci),
        "bootstrap_unit": "patient",
        "window_level_bootstrap": "resample patients and retain all windows in each sampled patient cluster",
        "patient_aggregation": "median",
        "outputs": {name: str(path) for name, path in outputs.items()},
    }
    manifest_path = args.out_dir / "co_bootstrap_tables_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in [*outputs.values(), manifest_path]:
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
