#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "window_key",
    "segment_index",
    "dia_start",
    "dia_end",
    "target_T",
    "source_T",
    "operator_fs_hz",
    "tau_obs_log",
    "tau_obs",
    "tau_obs_se",
    "tau_weight",
    "tau_valid",
}


def _quantiles(series: pd.Series, qs=(0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)) -> dict:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return {"n": 0}
    out = {"n": int(values.shape[0])}
    for q in qs:
        name = "min" if q == 0.0 else "max" if q == 1.0 else f"p{int(q * 100):02d}"
        out[name] = float(values.quantile(q))
    return out


def _value_counts(series: pd.Series, max_rows: int = 20) -> dict:
    counts = series.value_counts(dropna=False).head(max_rows)
    return {str(k): int(v) for k, v in counts.items()}


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError("--parquet must point to a .parquet or .csv file.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit precomputed v10 tau morphology segment parquet/csv.")
    parser.add_argument("--parquet", required=True, help="Path to v10 tau morphology segment parquet/csv.")
    parser.add_argument("--expected_target_T", type=int, default=1000)
    parser.add_argument("--tau_min_sec", type=float, default=0.10)
    parser.add_argument("--tau_max_sec", type=float, default=4.00)
    parser.add_argument("--out_json", default=None)
    parser.add_argument("--print_sample", type=int, default=5)
    args = parser.parse_args()

    path = Path(args.parquet).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)

    df = _read_table(path)
    red_flags: list[str] = []
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        red_flags.append(f"missing required columns: {missing}")
        raise RuntimeError(red_flags[-1])

    n_rows = int(len(df))
    n_windows = int(df["window_key"].nunique(dropna=False))
    duplicate_segment_keys = int(df.duplicated(["window_key", "segment_index"]).sum())
    duplicate_full_rows = int(df.duplicated().sum())
    if duplicate_segment_keys:
        red_flags.append(f"duplicate window_key+segment_index rows: {duplicate_segment_keys}")

    start = pd.to_numeric(df["dia_start"], errors="coerce")
    end = pd.to_numeric(df["dia_end"], errors="coerce")
    target_T = pd.to_numeric(df["target_T"], errors="coerce")
    fs = pd.to_numeric(df["operator_fs_hz"], errors="coerce")
    seg_len = end - start
    seg_sec = seg_len / fs

    invalid_segment = int(((start < 0) | (end <= start) | (end > target_T)).sum())
    if invalid_segment:
        red_flags.append(f"invalid segment bounds: {invalid_segment}")
    bad_target = int((target_T != int(args.expected_target_T)).sum())
    if bad_target:
        red_flags.append(f"rows with target_T != {args.expected_target_T}: {bad_target}")
    bad_fs = int((~np.isfinite(fs) | (fs <= 0)).sum())
    if bad_fs:
        red_flags.append(f"rows with invalid operator_fs_hz: {bad_fs}")

    tau = pd.to_numeric(df["tau_obs"], errors="coerce")
    tau_valid = df["tau_valid"].astype(bool)
    valid_tau = tau[tau_valid]
    below_tau = int((valid_tau < float(args.tau_min_sec)).sum())
    above_tau = int((valid_tau > float(args.tau_max_sec)).sum())
    if below_tau:
        red_flags.append(f"valid tau below support {args.tau_min_sec}: {below_tau}")
    if above_tau:
        red_flags.append(f"valid tau above support {args.tau_max_sec}: {above_tau}")

    per_window_segments = df.groupby("window_key", sort=False).size()
    tau_per_window = df.groupby("window_key", sort=False)["tau_valid"].first().astype(bool)
    summary = {
        "path": str(path),
        "n_rows": n_rows,
        "n_unique_windows": n_windows,
        "duplicate_window_segment_keys": duplicate_segment_keys,
        "duplicate_full_rows": duplicate_full_rows,
        "columns": list(df.columns),
        "target_T_counts": _value_counts(df["target_T"]),
        "source_T_counts": _value_counts(df["source_T"]),
        "tau_valid_rows": int(tau_valid.sum()),
        "tau_valid_windows": int(tau_per_window.sum()),
        "segments_per_window": _quantiles(per_window_segments),
        "operator_fs_hz": _quantiles(fs),
        "segment_length_points": _quantiles(seg_len),
        "segment_length_seconds": _quantiles(seg_sec),
        "tau_obs": _quantiles(df["tau_obs"]),
        "tau_obs_log": _quantiles(df["tau_obs_log"]),
        "tau_obs_se": _quantiles(df["tau_obs_se"]),
        "tau_weight": _quantiles(df["tau_weight"]),
        "tau_fit_r2": _quantiles(df["tau_fit_r2"]) if "tau_fit_r2" in df.columns else {"n": 0},
        "n_tau_beats": _quantiles(df["n_tau_beats"]) if "n_tau_beats" in df.columns else {"n": 0},
        "invalid_segment_bounds": invalid_segment,
        "rows_with_wrong_target_T": bad_target,
        "rows_with_invalid_fs": bad_fs,
        "valid_tau_below_support": below_tau,
        "valid_tau_above_support": above_tau,
        "red_flags": red_flags,
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if int(args.print_sample) > 0:
        cols = [
            "window_key",
            "segment_index",
            "dia_start",
            "dia_end",
            "target_T",
            "operator_fs_hz",
            "tau_obs",
            "tau_obs_log",
            "tau_valid",
        ]
        print("\n[sample]")
        print(df[cols].head(int(args.print_sample)).to_string(index=False))

    if args.out_json:
        out_path = Path(args.out_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
