#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from hipno.data.dataset_vitaldb4 import (
    MaterializedVitalDBWaveformDataset,
    TauDecayTargetConfig,
    _detect_dicrotic_notch_index,
    _fit_log_decay_tau_profile,
    _pair_abp_cycles,
    detect_abp_peaks_and_troughs,
)


def _sample_interval_seconds(value: Any, units: str) -> float:
    if torch.is_tensor(value):
        array = value.detach().float().cpu().numpy()
    else:
        array = np.asarray(value, dtype=np.float64)
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all() or np.any(array <= 0.0):
        raise RuntimeError("Each batch item must contain a finite, positive dt value.")
    if units == "seconds":
        dt_seconds = array
    elif units == "hz":
        dt_seconds = 1.0 / array
    else:
        raise ValueError("dt units must be 'seconds' or 'hz'.")
    return float(np.median(dt_seconds))


def _agreement(pred: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(ref)
    pred = pred[valid]
    ref = ref[valid]
    if pred.size == 0:
        return {"n": 0}
    diff = pred - ref
    out = {
        "n": int(pred.size),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "bias": float(np.mean(diff)),
    }
    if pred.size >= 3 and float(np.std(pred)) > 0.0 and float(np.std(ref)) > 0.0:
        out["pearson"] = float(pd.Series(pred).corr(pd.Series(ref), method="pearson"))
        out["spearman"] = float(pd.Series(pred).corr(pd.Series(ref), method="spearman"))
    else:
        out["pearson"] = float("nan")
        out["spearman"] = float("nan")
    return out


def _as_list(value: Any, n: int) -> list[Any]:
    if torch.is_tensor(value):
        out = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, np.ndarray):
        out = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        out = list(value)
    else:
        out = [value]
    if len(out) != n:
        raise RuntimeError(f"Expected length {n}, got {len(out)}.")
    return out


def _per_beat_tau_fits(
    *,
    abp: np.ndarray,
    matched_abp_peaks: np.ndarray,
    fs: float,
    cfg: TauDecayTargetConfig,
) -> list[dict[str, float]]:
    x = np.asarray(abp, dtype=np.float64)
    peaks = np.asarray(matched_abp_peaks, dtype=np.int64)
    _, troughs = detect_abp_peaks_and_troughs(x, fs)
    if x.ndim != 1 or peaks.size == 0 or troughs.size == 0 or not np.isfinite(x).all():
        return []

    start_margin = int(round(float(cfg.diastolic_start_margin_sec) * float(fs)))
    end_margin = int(round(float(cfg.diastolic_end_margin_sec) * float(fs)))
    min_segment = max(3, int(round(float(cfg.min_segment_sec) * float(fs))))

    fits: list[dict[str, float]] = []
    for cycle_index, (prev_trough, peak, next_trough) in enumerate(_pair_abp_cycles(peaks, troughs)):
        if not (0 <= prev_trough < peak < next_trough <= x.size):
            continue
        pulse_pressure = float(x[peak] - min(x[prev_trough], x[next_trough]))
        if not np.isfinite(pulse_pressure) or pulse_pressure <= 0.0:
            continue
        notch = _detect_dicrotic_notch_index(
            x,
            peak_idx=int(peak),
            next_trough_idx=int(next_trough),
            fs=float(fs),
            pulse_pressure=pulse_pressure,
            cfg=cfg,
        )
        if notch is None:
            continue
        dia_start = int(notch) + start_margin
        dia_end = int(next_trough) - end_margin
        if dia_end - dia_start < min_segment:
            continue
        fit = _fit_log_decay_tau_profile(x[dia_start:dia_end], fs=float(fs), cfg=cfg)
        if fit is None:
            continue
        fits.append(
            {
                "cycle_index": int(cycle_index),
                "dia_start": int(dia_start),
                "dia_end": int(dia_end),
                "tau": float(fit["tau"]),
                "log_tau": float(fit["log_tau"]),
                "se_log_tau": float(fit["se_log_tau"]),
                "r2": float(fit["r2"]),
            }
        )
    return fits


def _combine_tau_fits(
    fits: list[dict[str, float]],
    *,
    min_beats: int,
    cfg: TauDecayTargetConfig,
) -> dict[str, float] | None:
    if len(fits) < int(min_beats):
        return None
    z = np.asarray([f["log_tau"] for f in fits], dtype=np.float64)
    se = np.asarray([f["se_log_tau"] for f in fits], dtype=np.float64)
    r2 = np.asarray([f["r2"] for f in fits], dtype=np.float64)
    finite = np.isfinite(z) & np.isfinite(se) & (se > 0.0) & np.isfinite(r2)
    if int(np.sum(finite)) < int(min_beats):
        return None
    z = z[finite]
    se = se[finite]
    r2 = r2[finite]
    weights = 1.0 / np.square(np.maximum(se, float(cfg.min_tau_obs_se)))
    mean_log_tau = float(np.sum(weights * z) / np.sum(weights))
    tau = float(math.exp(mean_log_tau))
    if not (float(cfg.min_tau_sec) <= tau <= float(cfg.max_tau_sec)):
        return None
    estimate_se = math.sqrt(float(1.0 / np.sum(weights)))
    if z.size > 1:
        estimate_se = max(estimate_se, float(np.std(z, ddof=1) / math.sqrt(float(z.size))))
    return {
        "tau": tau,
        "log_tau": mean_log_tau,
        "se_log_tau": float(max(estimate_se, float(cfg.min_tau_obs_se))),
        "n_beats": int(z.size),
        "fit_r2_median": float(np.median(r2)),
    }


def _build_dataset(args: argparse.Namespace, cfg: TauDecayTargetConfig) -> MaterializedVitalDBWaveformDataset:
    return MaterializedVitalDBWaveformDataset(
        metadata_csv=str(args.meta_csv),
        input_signals=["II", "PLETH"],
        output_signals=["ABP"],
        meta_fields=("subject_id", "record_id", "hadm_id"),
        chunk_duration=float(args.chunk_duration),
        forecast_duration=0.0,
        M=int(args.grid_points),
        normalize_t=True,
        shuffle=False,
        buffer_size=1,
        emit_t=False,
        emit_x_locs=False,
        emit_coords=False,
        emit_phase_targets=False,
        emit_beat_bounds=False,
        emit_tau_targets=False,
        tau_target_config=cfg,
        arrow_use_threads=bool(args.arrow_use_threads),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate observed-waveform split-half tau reproducibility by fitting "
            "diastolic log-decay tau on alternating paired ABP cycles within each window."
        )
    )
    parser.add_argument("--meta_csv", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dt_units", choices=["seconds", "hz"], default="seconds")
    parser.add_argument("--grid_points", type=int, default=250)
    parser.add_argument("--chunk_duration", type=float, default=10.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_windows", type=int, default=0)
    parser.add_argument("--arrow_use_threads", type=int, default=0)
    parser.add_argument("--min_half_beats", type=int, default=3)
    parser.add_argument("--tau_min_sec", type=float, default=0.10)
    parser.add_argument("--tau_max_sec", type=float, default=4.00)
    parser.add_argument("--min_log_fit_r2", type=float, default=0.70)
    parser.add_argument("--min_decay_drop_mmHg", type=float, default=3.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve() / str(args.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = TauDecayTargetConfig(
        min_tau_sec=float(args.tau_min_sec),
        max_tau_sec=float(args.tau_max_sec),
        min_log_fit_r2=float(args.min_log_fit_r2),
        min_decay_drop_mmHg=float(args.min_decay_drop_mmHg),
    )
    ds = _build_dataset(args, cfg)
    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        collate_fn=ds.collate_fn,
        num_workers=int(args.num_workers),
        shuffle=False,
    )

    rows: list[dict[str, Any]] = []
    n_scanned = 0
    total = len(ds)
    if int(args.max_windows) > 0:
        total = min(total, int(args.max_windows))

    pbar = tqdm(total=total, desc=f"split-half tau {args.split}", unit="window")
    for batch_idx, batch in enumerate(dl):
        y = batch["output"]
        mask = batch["output_mask"].bool()
        B, _ = y.shape

        subject_ids = _as_list(batch.get("subject_id"), B)
        record_ids = _as_list(batch.get("record_id"), B)
        hadm_ids = _as_list(batch.get("hadm_id"), B)
        clean_orders = _as_list(batch.get("clean_window_order"), B)
        starts = _as_list(batch.get("start"), B)
        ends = _as_list(batch.get("end"), B)

        for b in range(B):
            if int(args.max_windows) > 0 and n_scanned >= int(args.max_windows):
                break
            n_scanned += 1
            pbar.update(1)
            if not bool(mask[b].all().detach().cpu()):
                continue
            dt_value = batch["dt"][b] if torch.is_tensor(batch["dt"]) else batch["dt"][b]
            dt_seconds = _sample_interval_seconds(dt_value, str(args.dt_units))
            fs = float(1.0 / dt_seconds)
            abp = y[b].detach().float().cpu().numpy()
            peaks_tensor = batch["matched_abp_peaks"][b]
            peaks = peaks_tensor.detach().cpu().numpy() if torch.is_tensor(peaks_tensor) else np.asarray(peaks_tensor)
            fits = _per_beat_tau_fits(abp=abp, matched_abp_peaks=peaks, fs=fs, cfg=cfg)
            # Preserve parity of the original paired cardiac cycles. A rejected
            # fit does not renumber later cycles or move them to the other half.
            half_a_fits = [fit for fit in fits if int(fit["cycle_index"]) % 2 == 0]
            half_b_fits = [fit for fit in fits if int(fit["cycle_index"]) % 2 == 1]
            half_a = _combine_tau_fits(half_a_fits, min_beats=int(args.min_half_beats), cfg=cfg)
            half_b = _combine_tau_fits(half_b_fits, min_beats=int(args.min_half_beats), cfg=cfg)
            if half_a is None or half_b is None:
                continue
            rows.append(
                {
                    "split": str(args.split),
                    "batch_idx": int(batch_idx),
                    "window_in_batch": int(b),
                    "subject_id": str(subject_ids[b]),
                    "record_id": str(record_ids[b]),
                    "hadm_id": str(hadm_ids[b]),
                    "start": starts[b],
                    "end": ends[b],
                    "clean_window_order": clean_orders[b],
                    "n_valid_beat_fits": int(len(fits)),
                    "half_a_n_beats": int(half_a["n_beats"]),
                    "half_b_n_beats": int(half_b["n_beats"]),
                    "half_a_tau": float(half_a["tau"]),
                    "half_b_tau": float(half_b["tau"]),
                    "half_a_log_tau": float(half_a["log_tau"]),
                    "half_b_log_tau": float(half_b["log_tau"]),
                    "half_a_se_log_tau": float(half_a["se_log_tau"]),
                    "half_b_se_log_tau": float(half_b["se_log_tau"]),
                    "half_a_fit_r2_median": float(half_a["fit_r2_median"]),
                    "half_b_fit_r2_median": float(half_b["fit_r2_median"]),
                }
            )
        if int(args.max_windows) > 0 and n_scanned >= int(args.max_windows):
            break
    pbar.close()

    window_df = pd.DataFrame(rows)
    if window_df.empty:
        raise RuntimeError("No valid split-half tau windows were produced.")
    patient_rows = []
    for sid, group in window_df.groupby("subject_id", dropna=False):
        patient_rows.append(
            {
                "subject_id": sid,
                "n_windows": int(len(group)),
                "half_a_tau_mean": float(group["half_a_tau"].mean()),
                "half_b_tau_mean": float(group["half_b_tau"].mean()),
                "half_a_tau_median": float(group["half_a_tau"].median()),
                "half_b_tau_median": float(group["half_b_tau"].median()),
                "half_a_log_tau_mean": float(group["half_a_log_tau"].mean()),
                "half_b_log_tau_mean": float(group["half_b_log_tau"].mean()),
                "half_a_log_tau_median": float(group["half_a_log_tau"].median()),
                "half_b_log_tau_median": float(group["half_b_log_tau"].median()),
            }
        )
    patient_df = pd.DataFrame(patient_rows)

    window_stats = _agreement(
        window_df["half_a_log_tau"].to_numpy(float),
        window_df["half_b_log_tau"].to_numpy(float),
    )
    patient_stats = _agreement(
        patient_df["half_a_log_tau_mean"].to_numpy(float),
        patient_df["half_b_log_tau_mean"].to_numpy(float),
    )
    summary = {
        "meta_csv": str(Path(args.meta_csv).expanduser()),
        "split": str(args.split),
        "dt_units": str(args.dt_units),
        "chunk_duration": float(args.chunk_duration),
        "grid_points": int(args.grid_points),
        "min_half_beats": int(args.min_half_beats),
        "tau_min_sec": float(args.tau_min_sec),
        "tau_max_sec": float(args.tau_max_sec),
        "min_log_fit_r2": float(args.min_log_fit_r2),
        "min_decay_drop_mmHg": float(args.min_decay_drop_mmHg),
        "cycle_partition": "paired_cycle_index_parity_before_tau_fit_qc",
        "n_windows_scanned": int(n_scanned),
        "n_split_half_windows": int(len(window_df)),
        "n_split_half_patients": int(len(patient_df)),
        "window_log_tau": window_stats,
        "patient_mean_log_tau": patient_stats,
    }

    window_df.to_csv(out_dir / "split_half_window_metrics.csv", index=False)
    patient_df.to_csv(out_dir / "split_half_patient_metrics.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
