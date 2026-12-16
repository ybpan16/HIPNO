#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset_vitaldb4 import MaterializedVitalDBWaveformDataset, TauDecayTargetConfig
from hipno.models import training_v9_core as v9c
from hipno.models.training_v9_tauA import (
    _batch_window_value,
    _key_scalar,
    _rescaled_matched_abp_peaks,
    _tau_morphology_window_key,
    _true_abp_tau_segments_from_matched_peaks,
)


def _scalar_from_batch(batch, name: str, b: int):
    if name not in batch:
        return None
    return _batch_window_value(batch, name, b)


def _tensor_scalar_from_batch(batch, name: str, b: int):
    if name not in batch:
        return None
    value = batch[name]
    if isinstance(value, torch.Tensor):
        item = value.detach().cpu().view(-1)[int(b)]
        if item.dtype == torch.bool:
            return bool(item.item())
        if item.dtype.is_floating_point:
            return float(item.item())
        return int(item.item())
    if isinstance(value, (list, tuple)):
        return value[int(b)]
    return value


def _build_dataset(args, cfg: TauDecayTargetConfig) -> MaterializedVitalDBWaveformDataset:
    return MaterializedVitalDBWaveformDataset(
        metadata_csv=args.meta_csv,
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
        emit_tau_targets=True,
        tau_target_config=cfg,
        arrow_use_threads=bool(args.arrow_use_threads),
    )


def _write_table(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".parquet":
        df.to_parquet(out_path, index=False)
    elif out_path.suffix == ".csv":
        df.to_csv(out_path, index=False)
    else:
        raise RuntimeError("--out must end with .parquet or .csv")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute true-ABP post-notch diastolic morphology segments for "
            "the v9-A morphology loss."
        )
    )
    parser.add_argument("--meta_csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dt_units", default="seconds", choices=("seconds", "hz"))
    parser.add_argument("--grid_points", type=int, default=250)
    parser.add_argument("--chunk_duration", type=float, default=10.0)
    parser.add_argument("--tau_min_sec", type=float, default=0.30)
    parser.add_argument("--tau_max_sec", type=float, default=2.50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--arrow_use_threads", type=int, default=0)
    parser.add_argument("--max_windows", type=int, default=None)
    args = parser.parse_args()

    if int(args.grid_points) <= 2:
        raise ValueError("--grid_points must be greater than 2.")
    if float(args.chunk_duration) <= 0.0:
        raise ValueError("--chunk_duration must be positive.")
    if int(args.batch_size) <= 0:
        raise ValueError("--batch_size must be positive.")
    if int(args.num_workers) < 0:
        raise ValueError("--num_workers must be non-negative.")
    if not 0.0 < float(args.tau_min_sec) < float(args.tau_max_sec):
        raise ValueError("--tau_min_sec and --tau_max_sec must define a positive interval.")

    os.environ["PINN_DT_UNITS"] = str(args.dt_units)
    cfg = TauDecayTargetConfig(
        min_tau_sec=float(args.tau_min_sec),
        max_tau_sec=float(args.tau_max_sec),
    )
    ds = _build_dataset(args, cfg)
    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        collate_fn=ds.collate_fn,
        num_workers=int(args.num_workers),
        shuffle=False,
    )

    rows: list[dict] = []
    n_windows = 0
    n_tau_valid = 0
    n_windows_with_segments = 0

    total = len(ds)
    if args.max_windows is not None:
        total = min(total, int(args.max_windows))

    pbar = tqdm(total=total, desc="precompute tau morphology", unit="window")
    for batch in dl:
        x = batch["input"]
        y = batch["output"]
        mask = batch["output_mask"]
        B, source_T = x.shape[0], x.shape[1]
        raw_dt_b = v9c._broadcast_dt(batch["dt"], B, source_T, x.device, x.dtype)
        raw_dt_b = v9c._calibrate_dt(raw_dt_b)
        x_op, y_op, mask_op, dt_b = v9c._resample_to_operator_grid(
            x,
            y,
            mask,
            raw_dt_b,
            int(args.grid_points),
        )
        del x_op
        v9c._assert_operator_grid_dt_consistency(raw_dt_b, dt_b, source_T, int(args.grid_points))
        y_bt = v9c._to_bt2d(y_op)
        mask_bt = mask_op.bool()
        dt_bt = dt_b.squeeze(-1)
        target_T = int(y_bt.shape[1])

        for b in range(B):
            if args.max_windows is not None and n_windows >= int(args.max_windows):
                break
            n_windows += 1
            key = _tau_morphology_window_key(batch, b)
            tau_valid = bool(_tensor_scalar_from_batch(batch, "tau_valid", b))
            if tau_valid:
                n_tau_valid += 1
            valid_mask = mask_bt[b].detach().cpu().numpy().astype(bool, copy=False)
            dt_row = dt_bt[b].detach()
            if not bool(torch.isfinite(dt_row).all().cpu()):
                raise RuntimeError(f"Non-finite operator dt for window_key={key}")
            fs = float(1.0 / torch.median(dt_row.float()).detach().cpu().item())
            if not math.isfinite(fs) or fs <= 0.0:
                raise RuntimeError(f"Invalid operator sampling rate for window_key={key}: fs={fs}")

            peaks = _rescaled_matched_abp_peaks(batch, b, source_T, target_T)
            true_np = y_bt[b].detach().float().cpu().numpy()
            segments = _true_abp_tau_segments_from_matched_peaks(true_np, peaks, fs, cfg)
            kept_segments = 0
            for seg_idx, (dia_start, dia_end, p_inf) in enumerate(segments):
                if not bool(valid_mask[dia_start:dia_end].all()):
                    continue
                kept_segments += 1
                row = {
                    "window_key": key,
                    "segment_index": int(seg_idx),
                    "dia_start": int(dia_start),
                    "dia_end": int(dia_end),
                    "p_inf": float(p_inf),
                    "target_T": int(target_T),
                    "source_T": int(source_T),
                    "operator_fs_hz": float(fs),
                    "tau_obs_log": _tensor_scalar_from_batch(batch, "tau_obs_log", b),
                    "tau_obs": _tensor_scalar_from_batch(batch, "tau_obs", b),
                    "tau_obs_se": _tensor_scalar_from_batch(batch, "tau_obs_se", b),
                    "tau_weight": _tensor_scalar_from_batch(batch, "tau_weight", b),
                    "tau_valid": tau_valid,
                    "n_tau_beats": _tensor_scalar_from_batch(batch, "n_tau_beats", b),
                    "tau_fit_r2": _tensor_scalar_from_batch(batch, "tau_fit_r2", b),
                    "subject_id": _key_scalar(_scalar_from_batch(batch, "subject_id", b)),
                    "record_id": _key_scalar(_scalar_from_batch(batch, "record_id", b)),
                    "hadm_id": _key_scalar(_scalar_from_batch(batch, "hadm_id", b)),
                    "clean_window_order": _key_scalar(_scalar_from_batch(batch, "clean_window_order", b)),
                    "start": _key_scalar(_scalar_from_batch(batch, "start", b)),
                    "end": _key_scalar(_scalar_from_batch(batch, "end", b)),
                }
                rows.append(row)
            if kept_segments > 0:
                n_windows_with_segments += 1
            pbar.update(1)
        if args.max_windows is not None and n_windows >= int(args.max_windows):
            break
    pbar.close()

    if not rows:
        raise RuntimeError("No tau morphology segments were found; check metadata, ABP targets, and grid settings.")

    out_path = Path(args.out).resolve()
    df = pd.DataFrame(rows)
    df = df.sort_values(["window_key", "segment_index"]).reset_index(drop=True)
    _write_table(df, out_path)

    summary = {
        "meta_csv": os.path.abspath(args.meta_csv),
        "out": str(out_path),
        "dt_units": args.dt_units,
        "grid_points": int(args.grid_points),
        "chunk_duration": float(args.chunk_duration),
        "tau_min_sec": float(cfg.min_tau_sec),
        "tau_max_sec": float(cfg.max_tau_sec),
        "n_windows_scanned": int(n_windows),
        "n_tau_valid_windows": int(n_tau_valid),
        "n_windows_with_segments": int(n_windows_with_segments),
        "n_segments": int(len(df)),
        "segments_per_window_with_segments": float(len(df) / max(1, n_windows_with_segments)),
    }
    summary_path = out_path.with_suffix(out_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[saved] {out_path}")
    print(f"[saved] {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
