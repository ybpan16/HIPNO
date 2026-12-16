#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "CO validation robustness and trendability analysis from calibrated "
            "window-level prediction CSVs. This script does not train or recalibrate "
            "a model; it only stratifies existing predictions."
        )
    )
    parser.add_argument(
        "--prediction_csv",
        action="append",
        required=True,
        help="Split-tagged prediction CSV as split=/path/file.csv. Repeat for train/validation/test.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--models", default="auto", help="Comma list like A,B,C,D, or auto for pred_model_* columns.")
    parser.add_argument("--ref_col", default="co_ref_l_min")
    parser.add_argument("--valid_col", default="co_valid_eval")
    parser.add_argument("--subject_col", default="subject_id")
    parser.add_argument("--record_col", default="record_id")
    parser.add_argument("--device_col", default="co_label_source")
    parser.add_argument("--order_col", default="clean_window_order")
    parser.add_argument("--time_col", default="start")
    parser.add_argument("--trend_exclusion_l_min", type=float, default=0.5)
    parser.add_argument("--trend_max_order_gap", type=float, default=1.0)
    parser.add_argument("--trend_max_time_gap_sec", type=float, default=60.0)
    parser.add_argument("--make_plots", type=int, default=1)
    parser.add_argument("--plot_split", default="test")
    parser.add_argument("--plot_models", default="D")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def _parse_prediction_csv(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--prediction_csv must be split=/path.csv, got {item!r}")
        split, path = item.split("=", 1)
        split = split.strip()
        if not split:
            raise ValueError(f"Empty split name in --prediction_csv {item!r}")
        p = Path(path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Prediction CSV not found for split {split!r}: {p}")
        out[split] = p
    return out


def _model_columns(df: pd.DataFrame, requested: str) -> dict[str, str]:
    if requested.strip().lower() == "auto":
        cols = sorted(c for c in df.columns if c.startswith("pred_model_"))
        if not cols:
            raise ValueError("No pred_model_* columns found and --models=auto was requested.")
        return {c.replace("pred_model_", ""): c for c in cols}
    out = {}
    for model in [x.strip() for x in requested.split(",") if x.strip()]:
        col = f"pred_model_{model}"
        if col not in df.columns:
            raise KeyError(f"Requested model {model!r}, but column {col!r} is absent.")
        out[model] = col
    if not out:
        raise ValueError("--models did not select any model.")
    return out


def _finite_mask(*arrays: pd.Series) -> np.ndarray:
    mask = np.ones(len(arrays[0]), dtype=bool)
    for arr in arrays:
        mask &= np.isfinite(pd.to_numeric(arr, errors="coerce").to_numpy(dtype=float))
    return mask


def _agreement(pred: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(ref)
    pred = pred[valid]
    ref = ref[valid]
    if pred.size == 0:
        return {"n": 0}
    diff = pred - ref
    out: dict[str, Any] = {
        "n": int(pred.size),
        "bias": float(np.mean(diff)),
        "sd_diff": float(np.std(diff, ddof=1)) if pred.size >= 2 else float("nan"),
        "loa_lower": float(np.mean(diff) - 1.96 * np.std(diff, ddof=1)) if pred.size >= 2 else float("nan"),
        "loa_upper": float(np.mean(diff) + 1.96 * np.std(diff, ddof=1)) if pred.size >= 2 else float("nan"),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "mean_ref": float(np.mean(ref)),
    }
    if pred.size >= 2 and np.isfinite(out["sd_diff"]) and out["mean_ref"] != 0.0:
        out["percentage_error"] = float(1.96 * out["sd_diff"] / abs(out["mean_ref"]) * 100.0)
    else:
        out["percentage_error"] = float("nan")
    if pred.size >= 3 and float(np.std(pred)) > 0.0 and float(np.std(ref)) > 0.0:
        out["pearson"] = float(np.corrcoef(pred, ref)[0, 1])
        out["spearman"] = float(pd.Series(pred).corr(pd.Series(ref), method="spearman"))
    else:
        out["pearson"] = float("nan")
        out["spearman"] = float("nan")
    return out


def _age_group(age: Any) -> str:
    x = _to_float(age)
    if not np.isfinite(x):
        return "missing"
    return "<65" if x < 65.0 else ">=65"


def _bmi_group(bmi: Any) -> str:
    x = _to_float(bmi)
    if not np.isfinite(x):
        return "missing"
    if x < 18.5:
        return "underweight_<18.5"
    if x < 25.0:
        return "normal_18.5-24.9"
    if x < 30.0:
        return "overweight_25-29.9"
    return "obese_>=30"


def _map_group(map_value: Any) -> str:
    x = _to_float(map_value)
    if not np.isfinite(x):
        return "missing"
    if x < 65.0:
        return "hypotension_MAP<65"
    if x <= 100.0:
        return "normal_MAP_65-100"
    return "hypertension_MAP>100"


def _co_group(co: Any) -> str:
    x = _to_float(co)
    if not np.isfinite(x):
        return "missing"
    if x < 4.0:
        return "low_CO<4"
    if x <= 8.0:
        return "normal_CO_4-8"
    return "high_CO>8"


def _sex_group(sex: Any) -> str:
    s = str(sex).strip()
    if not s or s.lower() in {"nan", "none", "missing"}:
        return "missing"
    return s


def _to_float(value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def _prepare_df(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    required = [args.ref_col, args.valid_col, args.subject_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Prediction CSV missing required columns: {missing}")
    out = df.copy()
    valid = out[args.valid_col].astype(bool) & np.isfinite(pd.to_numeric(out[args.ref_col], errors="coerce"))
    out = out.loc[valid].copy()
    out["subgroup_device"] = out[args.device_col].astype("string").fillna("missing") if args.device_col in out else "missing"
    out["subgroup_age"] = out["age_years"].map(_age_group) if "age_years" in out else "missing"
    bmi_col = "bmi_kg_m2" if "bmi_kg_m2" in out else "bmi_from_height_weight_kg_m2"
    out["subgroup_bmi"] = out[bmi_col].map(_bmi_group) if bmi_col in out else "missing"
    out["subgroup_sex"] = out["sex"].map(_sex_group) if "sex" in out else "missing"
    map_col = "true_map" if "true_map" in out else "map_pred_for_calibrator"
    out["subgroup_map"] = out[map_col].map(_map_group) if map_col in out else "missing"
    out["subgroup_co_ref"] = out[args.ref_col].map(_co_group)
    return out


def _patient_level(df: pd.DataFrame, pred_col: str, ref_col: str, subject_col: str, subgroup_col: str | None = None) -> pd.DataFrame:
    group_cols = [subject_col] if subgroup_col is None else [subject_col, subgroup_col]
    rows = []
    for key, group in df.groupby(group_cols, sort=False, dropna=False):
        if subgroup_col is None:
            sid = key
            subgroup = "all"
        else:
            sid, subgroup = key
        rows.append(
            {
                subject_col: sid,
                "subgroup": subgroup,
                "ref": float(pd.to_numeric(group[ref_col], errors="coerce").median()),
                "pred": float(pd.to_numeric(group[pred_col], errors="coerce").median()),
                "n_windows": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def _metrics_rows(
    *,
    split: str,
    df: pd.DataFrame,
    model_cols: dict[str, str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    subgroup_specs = [
        ("all", None),
        ("device", "subgroup_device"),
        ("age", "subgroup_age"),
        ("bmi", "subgroup_bmi"),
        ("sex", "subgroup_sex"),
        ("map", "subgroup_map"),
        ("co_ref", "subgroup_co_ref"),
    ]
    for model, pred_col in model_cols.items():
        for subgroup_type, subgroup_col in subgroup_specs:
            if subgroup_col is None:
                groups = [("all", df)]
            else:
                groups = list(df.groupby(subgroup_col, sort=True, dropna=False))
            for subgroup, group in groups:
                m = _finite_mask(group[pred_col], group[args.ref_col])
                stat = _agreement(group.loc[m, pred_col].to_numpy(float), group.loc[m, args.ref_col].to_numpy(float))
                rows.append({"split": split, "model": model, "level": "window", "subgroup_type": subgroup_type, "subgroup": subgroup, **stat})

                p_df = _patient_level(group.loc[m], pred_col, args.ref_col, args.subject_col)
                stat_p = _agreement(p_df["pred"].to_numpy(float), p_df["ref"].to_numpy(float))
                rows.append({"split": split, "model": model, "level": "patient", "subgroup_type": subgroup_type, "subgroup": subgroup, **stat_p})
    return rows


def _trend_pairs(split: str, df: pd.DataFrame, model_cols: dict[str, str], args: argparse.Namespace) -> pd.DataFrame:
    required = [args.subject_col, args.ref_col, args.order_col, args.time_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Trend analysis missing required columns: {missing}")
    record_col = args.record_col if args.record_col in df.columns else None
    sort_cols = [args.subject_col] + ([record_col] if record_col else []) + [args.time_col, args.order_col]
    work = df.copy()
    work[args.time_col] = pd.to_numeric(work[args.time_col], errors="coerce")
    work[args.order_col] = pd.to_numeric(work[args.order_col], errors="coerce")
    group_cols = [args.subject_col] + ([record_col] if record_col else [])
    rows: list[dict[str, Any]] = []
    for group_key, group in work.sort_values(sort_cols).groupby(group_cols, sort=False, dropna=False):
        group = group.reset_index(drop=True)
        if len(group) < 2:
            continue
        for i in range(1, len(group)):
            prev = group.iloc[i - 1]
            cur = group.iloc[i]
            order_gap = _to_float(cur[args.order_col]) - _to_float(prev[args.order_col])
            time_gap = _to_float(cur[args.time_col]) - _to_float(prev[args.time_col])
            if not (np.isfinite(order_gap) and np.isfinite(time_gap)):
                continue
            if order_gap <= 0 or time_gap <= 0:
                continue
            if order_gap > float(args.trend_max_order_gap):
                continue
            if time_gap > float(args.trend_max_time_gap_sec):
                continue
            base = {
                "split": split,
                "subject_id": cur[args.subject_col],
                "record_id": cur[record_col] if record_col else "",
                "prev_start": float(prev[args.time_col]),
                "start": float(cur[args.time_col]),
                "time_gap_sec": float(time_gap),
                "order_gap": float(order_gap),
                "device": str(cur.get("subgroup_device", "missing")),
                "age_group": str(cur.get("subgroup_age", "missing")),
                "bmi_group": str(cur.get("subgroup_bmi", "missing")),
                "map_group": str(cur.get("subgroup_map", "missing")),
                "delta_ref": _to_float(cur[args.ref_col]) - _to_float(prev[args.ref_col]),
            }
            if not np.isfinite(base["delta_ref"]):
                continue
            for model, pred_col in model_cols.items():
                delta_pred = _to_float(cur[pred_col]) - _to_float(prev[pred_col])
                if not np.isfinite(delta_pred):
                    continue
                rows.append({**base, "model": model, "delta_pred": float(delta_pred)})
    return pd.DataFrame(rows)


def _trend_stats(pairs: pd.DataFrame, exclusion: float) -> dict[str, Any]:
    if pairs.empty:
        return {"n_pairs_all": 0, "n_pairs_ref_exclusion": 0, "n_pairs_central_exclusion": 0}
    dref = pairs["delta_ref"].to_numpy(float)
    dpred = pairs["delta_pred"].to_numpy(float)
    valid = np.isfinite(dref) & np.isfinite(dpred)
    dref = dref[valid]
    dpred = dpred[valid]
    if dref.size == 0:
        return {"n_pairs_all": 0, "n_pairs_ref_exclusion": 0, "n_pairs_central_exclusion": 0}

    def pack(mask: np.ndarray, prefix: str) -> dict[str, Any]:
        rr = dref[mask]
        pp = dpred[mask]
        out: dict[str, Any] = {f"n_pairs_{prefix}": int(rr.size)}
        if rr.size == 0:
            out[f"concordance_{prefix}"] = float("nan")
            out[f"pearson_delta_{prefix}"] = float("nan")
            out[f"spearman_delta_{prefix}"] = float("nan")
            return out
        signs_same = np.sign(rr) == np.sign(pp)
        out[f"concordance_{prefix}"] = float(np.mean(signs_same) * 100.0)
        out[f"delta_ref_mean_abs_{prefix}"] = float(np.mean(np.abs(rr)))
        out[f"delta_pred_mean_abs_{prefix}"] = float(np.mean(np.abs(pp)))
        if rr.size >= 3 and float(np.std(rr)) > 0.0 and float(np.std(pp)) > 0.0:
            out[f"pearson_delta_{prefix}"] = float(np.corrcoef(pp, rr)[0, 1])
            out[f"spearman_delta_{prefix}"] = float(pd.Series(pp).corr(pd.Series(rr), method="spearman"))
        else:
            out[f"pearson_delta_{prefix}"] = float("nan")
            out[f"spearman_delta_{prefix}"] = float("nan")
        return out

    out = {"n_pairs_all": int(dref.size)}
    out.update(pack(np.abs(dref) >= float(exclusion), "ref_exclusion"))
    central_mask = ~((np.abs(dref) < float(exclusion)) & (np.abs(dpred) < float(exclusion)))
    out.update(pack(central_mask, "central_exclusion"))
    return out


def _trend_rows(pairs: pd.DataFrame, exclusion: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if pairs.empty:
        return rows
    specs = [("all", None), ("device", "device"), ("age", "age_group"), ("bmi", "bmi_group"), ("map", "map_group")]
    for (split, model), sm in pairs.groupby(["split", "model"], sort=True):
        for subgroup_type, col in specs:
            if col is None:
                groups = [("all", sm)]
            else:
                groups = list(sm.groupby(col, sort=True, dropna=False))
            for subgroup, group in groups:
                rows.append({"split": split, "model": model, "subgroup_type": subgroup_type, "subgroup": subgroup, **_trend_stats(group, exclusion)})
    return rows


def _plot_four_quadrant(pairs: pd.DataFrame, out_dir: Path, split: str, models: list[str], exclusion: float, dpi: int) -> list[str]:
    if pairs.empty:
        return []
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return []
    paths: list[str] = []
    plot_dir = out_dir / "figures"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        df = pairs[(pairs["split"] == split) & (pairs["model"] == model)].copy()
        if df.empty:
            continue
        dref = df["delta_ref"].to_numpy(float)
        dpred = df["delta_pred"].to_numpy(float)
        lim = float(np.nanpercentile(np.abs(np.r_[dref, dpred]), 99))
        lim = max(lim, exclusion * 2.0, 1.0)
        fig, ax = plt.subplots(figsize=(5.6, 5.2))
        ax.scatter(dref, dpred, s=7, alpha=0.22, linewidths=0, color="#2166ac")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.axhspan(-exclusion, exclusion, color="gray", alpha=0.10)
        ax.axvspan(-exclusion, exclusion, color="gray", alpha=0.10)
        ax.plot([-lim, lim], [-lim, lim], color="#b2182b", linewidth=1.0, alpha=0.75)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Delta reference CO (L/min)")
        ax.set_ylabel("Delta predicted CO (L/min)")
        stats = _trend_stats(df, exclusion)
        ax.set_title(
            f"{split} Model {model}: four-quadrant trendability\n"
            f"ref-zone concordance={stats.get('concordance_ref_exclusion', float('nan')):.1f}% "
            f"(n={stats.get('n_pairs_ref_exclusion', 0)})"
        )
        fig.tight_layout()
        path = plot_dir / f"four_quadrant_{split}_model_{model}.png"
        fig.savefig(path, dpi=int(dpi))
        plt.close(fig)
        paths.append(str(path))
    return paths


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, tuple):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if math.isfinite(x) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    split_paths = _parse_prediction_csv(args.prediction_csv)

    all_metrics: list[dict[str, Any]] = []
    all_pairs: list[pd.DataFrame] = []
    model_cols_ref: dict[str, str] | None = None
    split_row_counts: dict[str, int] = {}
    for split, path in split_paths.items():
        df_raw = pd.read_csv(path)
        df = _prepare_df(df_raw, args)
        model_cols = _model_columns(df, args.models)
        if model_cols_ref is None:
            model_cols_ref = model_cols
        elif model_cols != model_cols_ref:
            raise ValueError(f"Model columns differ across splits. First={model_cols_ref}, {split}={model_cols}")
        split_row_counts[split] = int(len(df))
        all_metrics.extend(_metrics_rows(split=split, df=df, model_cols=model_cols, args=args))
        all_pairs.append(_trend_pairs(split, df, model_cols, args))

    metrics_df = pd.DataFrame(all_metrics)
    pairs_df = pd.concat(all_pairs, ignore_index=True) if all_pairs else pd.DataFrame()
    trend_df = pd.DataFrame(_trend_rows(pairs_df, float(args.trend_exclusion_l_min)))

    metrics_path = out_dir / "co_robustness_metrics.csv"
    pairs_path = out_dir / "co_trend_pairs.csv"
    trend_path = out_dir / "co_trendability_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    pairs_df.to_csv(pairs_path, index=False)
    trend_df.to_csv(trend_path, index=False)

    plot_models = [x.strip() for x in args.plot_models.split(",") if x.strip()]
    figure_paths = (
        _plot_four_quadrant(pairs_df, out_dir, str(args.plot_split), plot_models, float(args.trend_exclusion_l_min), int(args.dpi))
        if bool(args.make_plots)
        else []
    )

    summary = {
        "prediction_csv": {k: str(v) for k, v in split_paths.items()},
        "out_dir": str(out_dir),
        "models": sorted(model_cols_ref.keys()) if model_cols_ref else [],
        "n_valid_rows_by_split": split_row_counts,
        "trend_pairing": {
            "max_order_gap": float(args.trend_max_order_gap),
            "max_time_gap_sec": float(args.trend_max_time_gap_sec),
            "exclusion_l_min": float(args.trend_exclusion_l_min),
            "main_concordance": "concordance_ref_exclusion keeps pairs with |Delta reference CO| >= exclusion.",
            "central_concordance": "concordance_central_exclusion excludes only the central square where both methods change less than exclusion.",
        },
        "outputs": {
            "robustness_metrics_csv": str(metrics_path),
            "trend_pairs_csv": str(pairs_path),
            "trendability_metrics_csv": str(trend_path),
            "figures": figure_paths,
        },
    }
    summary_path = out_dir / "co_robustness_trend_summary.json"
    summary_path.write_text(json.dumps(_json_clean(summary), indent=2), encoding="utf-8")
    print(f"[saved] {metrics_path}")
    print(f"[saved] {pairs_path}")
    print(f"[saved] {trend_path}")
    print(f"[saved] {summary_path}")
    for p in figure_paths:
        print(f"[saved] {p}")

    if "test" in split_paths:
        test_core = metrics_df[
            (metrics_df["split"] == "test")
            & (metrics_df["level"] == "patient")
            & (metrics_df["subgroup_type"].isin(["all", "device", "age", "bmi", "map"]))
        ]
        print("\n[test patient robustness]")
        print(
            test_core[
                ["model", "subgroup_type", "subgroup", "n", "mae", "bias", "percentage_error", "pearson", "spearman"]
            ].to_string(index=False)
        )
        test_trend = trend_df[(trend_df["split"] == "test") & (trend_df["subgroup_type"] == "all")]
        print("\n[test trendability]")
        print(
            test_trend[
                [
                    "model",
                    "n_pairs_all",
                    "n_pairs_ref_exclusion",
                    "concordance_ref_exclusion",
                    "pearson_delta_ref_exclusion",
                    "n_pairs_central_exclusion",
                    "concordance_central_exclusion",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
