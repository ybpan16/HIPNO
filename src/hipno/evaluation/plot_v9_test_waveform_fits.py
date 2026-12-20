#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import re
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from hipno.evaluation import evaluate_v9_tau as ev9
from hipno.models import training_v9_core as v9c
from hipno.models import training_v9_tau as v9tau
from hipno.data.dataset_vitaldb4 import MaterializedVitalDBWaveformDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot best/median/worst v9 ABP waveform fits on a materialized test split. "
            "Selection is by per-window masked ABP MAE."
        )
    )
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--meta_csv", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--state", choices=["ema", "model"], default="ema")
    parser.add_argument("--out_dir", default="v9_test_waveform_fit_examples")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    parser.add_argument("--dt_units", choices=["seconds", "hz"], default="")
    parser.add_argument("--grid_points", type=int, default=250)
    parser.add_argument("--chunk_duration", type=float, default=10.0)
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--encoder_temporal_stride", type=int, default=1)
    parser.add_argument("--abp_endpoint", choices=["blend", "direct", "physics"], default="blend")
    parser.add_argument("--nibp_mode", choices=["valid_subset", "required", "disabled"], default="valid_subset")
    parser.add_argument("--require_tau_targets", type=int, default=1)
    parser.add_argument("--amp", type=int, default=1)
    parser.add_argument("--arrow_use_threads", type=int, default=0)
    parser.add_argument("--best_n", type=int, default=10)
    parser.add_argument("--middle_n", type=int, default=2)
    parser.add_argument("--worst_n", type=int, default=2)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def _slug(value: Any, max_len: int = 48) -> str:
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return text[:max_len] if text else "na"


def _window_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    return (
        str(row["subject_id"]),
        str(row["record_id"]),
        str(row["hadm_id"]),
        str(row["clean_window_order"]),
        str(row["start"]),
        str(row["end"]),
    )


def _make_dataset(args: argparse.Namespace) -> MaterializedVitalDBWaveformDataset:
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
        emit_tau_targets=True,
        arrow_use_threads=bool(args.arrow_use_threads),
    )


def _make_loader(ds: MaterializedVitalDBWaveformDataset, args: argparse.Namespace, device: torch.device) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        collate_fn=ds.collate_fn,
        pin_memory=(device.type == "cuda"),
    )


def _prepare_batch(batch: dict[str, Any], args: argparse.Namespace, device: torch.device, batch_idx: int):
    raw_b = int(batch["input"].shape[0])
    excluded = 0
    if args.nibp_mode in {"required", "valid_subset"}:
        nibp_valid_cpu = ev9._nibp_valid_mask_from_batch(batch, raw_b, torch.device("cpu"), torch.float32)
        if args.nibp_mode == "valid_subset":
            n_keep = int(nibp_valid_cpu.sum().item())
            excluded = raw_b - n_keep
            if n_keep == 0:
                return None, raw_b, excluded
            batch = ev9._select_batch_rows(batch, nibp_valid_cpu, raw_b)
        elif not bool(nibp_valid_cpu.all().item()):
            raise RuntimeError(ev9._format_invalid_nibp_rows(batch, nibp_valid_cpu, raw_b, batch_idx=batch_idx))

    x = batch["input"].to(device)
    y = batch["output"].to(device)
    mask = batch["output_mask"].to(device)
    batch_size, source_t = x.shape[:2]
    raw_dt_b = v9c._broadcast_dt(batch["dt"], batch_size, source_t, x.device, x.dtype)
    raw_dt_b = v9c._calibrate_dt(raw_dt_b)
    x, y, mask, dt_b = v9c._resample_to_operator_grid(x, y, mask, raw_dt_b, int(args.grid_points))

    if args.nibp_mode == "disabled":
        nibp_features = None
    else:
        nibp_features = v9tau._nibp_features_from_batch(
            batch,
            device=x.device,
            dtype=x.dtype,
            require_all_valid=True,
        )
    return (batch, x, y, mask, dt_b, nibp_features), raw_b, excluded


def _model_predict(model, x, dt_b, nibp_features, args: argparse.Namespace, use_amp: bool, amp_dtype):
    if use_amp:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            y_hat, fields, aux = model(x, dt_seconds=dt_b, nibp_features=nibp_features)
    else:
        y_hat, fields, aux = model(x, dt_seconds=dt_b, nibp_features=nibp_features)

    if args.abp_endpoint == "blend":
        endpoint = y_hat
    elif args.abp_endpoint == "direct":
        endpoint = fields["abp_direct"]
    elif args.abp_endpoint == "physics":
        endpoint = fields["abp_physics"]
    else:
        raise ValueError(f"Unsupported ABP endpoint: {args.abp_endpoint!r}")
    return endpoint, fields, aux


def _collect_rows(args: argparse.Namespace, model, device: torch.device) -> tuple[pd.DataFrame, dict[str, Any]]:
    ds = _make_dataset(args)
    dl = _make_loader(ds, args, device)
    iterator = islice(dl, int(args.max_steps)) if int(args.max_steps) > 0 else dl
    use_amp = bool(args.amp) and device.type == "cuda"
    amp_dtype = v9c.resolve_amp_dtype(device) if use_amp else torch.float32

    rows: list[dict[str, Any]] = []
    n_input_windows = 0
    n_excluded_invalid_nibp = 0
    evaluated_index = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(iterator):
            prepared, raw_b, excluded = _prepare_batch(batch, args, device, batch_idx)
            n_input_windows += raw_b
            n_excluded_invalid_nibp += excluded
            if prepared is None:
                continue
            batch, x, y, mask, dt_b, nibp_features = prepared
            batch_size = int(x.shape[0])
            endpoint, fields, aux = _model_predict(model, x, dt_b, nibp_features, args, use_amp, amp_dtype)
            ev9._assert_tau_parameterization(aux, batch_idx=batch_idx)

            y_pred_bt = v9c._to_bt2d(endpoint).float()
            y_true_bt = v9c._to_bt2d(y).float()
            y_pred_bt, y_true_bt, mask = v9c._align_bt(y_pred_bt, y_true_bt, mask)
            mask_bool = mask.bool()
            w = mask_bool.float()
            wsum = w.sum(dim=1).clamp_min(1.0)

            err = (y_pred_bt - y_true_bt).masked_fill(~mask_bool, 0.0)
            mae = err.abs().sum(dim=1) / wsum
            rmse = torch.sqrt(err.pow(2).sum(dim=1) / wsum)
            true_map = (y_true_bt * w).sum(dim=1) / wsum
            pred_map = (y_pred_bt * w).sum(dim=1) / wsum
            true_sbp = y_true_bt.masked_fill(~mask_bool, float("-inf")).max(dim=1).values
            true_dbp = y_true_bt.masked_fill(~mask_bool, float("inf")).min(dim=1).values
            pred_sbp = y_pred_bt.masked_fill(~mask_bool, float("-inf")).max(dim=1).values
            pred_dbp = y_pred_bt.masked_fill(~mask_bool, float("inf")).min(dim=1).values

            tau_obs = ev9._tensor1d(
                batch,
                "tau_obs",
                batch_size,
                device,
                y_pred_bt.dtype,
                required=bool(args.require_tau_targets),
            )
            tau_obs_log = ev9._tensor1d(
                batch,
                "tau_obs_log",
                batch_size,
                device,
                y_pred_bt.dtype,
                required=bool(args.require_tau_targets),
            )
            tau_valid = ev9._bool1d(
                batch,
                "tau_valid",
                batch_size,
                device,
                required=bool(args.require_tau_targets),
            )
            wk = aux["wk"]
            tau_pred = wk["tau"].view(-1).float()
            log_tau_pred = torch.log(tau_pred)
            pv = wk["Pv"].view(-1).float()
            rho1 = (wk["rho1"] if "rho1" in wk else wk["R1"]).view(-1).float()
            uscale = aux["Uscale"].view(-1).float()

            subject_ids = ev9._as_list(batch.get("subject_id"), batch_size, key="subject_id", required=True)
            record_ids = ev9._as_list(batch.get("record_id"), batch_size, key="record_id", required=True)
            hadm_ids = ev9._as_list(batch.get("hadm_id"), batch_size, key="hadm_id", required=True)
            clean_orders = ev9._as_list(batch.get("clean_window_order"), batch_size, key="clean_window_order", required=True)
            start_values = ev9._as_list(batch.get("start"), batch_size, key="start", required=True)
            end_values = ev9._as_list(batch.get("end"), batch_size, key="end", required=True)

            for b in range(batch_size):
                row = {
                    "global_index": int(evaluated_index),
                    "batch_idx": int(batch_idx),
                    "window_in_batch": int(b),
                    "subject_id": str(subject_ids[b]),
                    "record_id": str(record_ids[b]),
                    "hadm_id": str(hadm_ids[b]),
                    "clean_window_order": str(clean_orders[b]),
                    "start": str(start_values[b]),
                    "end": str(end_values[b]),
                    "abp_endpoint": str(args.abp_endpoint),
                    "abp_mae": float(mae[b].detach().cpu()),
                    "abp_rmse": float(rmse[b].detach().cpu()),
                    "abp_corr": ev9._window_corr(y_pred_bt[b], y_true_bt[b], mask_bool[b]),
                    "true_sbp": float(true_sbp[b].detach().cpu()),
                    "true_dbp": float(true_dbp[b].detach().cpu()),
                    "true_map": float(true_map[b].detach().cpu()),
                    "pred_sbp": float(pred_sbp[b].detach().cpu()),
                    "pred_dbp": float(pred_dbp[b].detach().cpu()),
                    "pred_map": float(pred_map[b].detach().cpu()),
                    "tau_pred": float(tau_pred[b].detach().cpu()),
                    "tau_obs": float(tau_obs[b].detach().cpu()),
                    "tau_valid": bool(tau_valid[b].detach().cpu()),
                    "tau_log_abs_err": float((log_tau_pred[b] - tau_obs_log[b]).abs().detach().cpu())
                    if bool(tau_valid[b].detach().cpu()) and math.isfinite(float(tau_obs_log[b].detach().cpu()))
                    else float("nan"),
                    "Pv_pred": float(pv[b].detach().cpu()),
                    "rho1_gauge": float(rho1[b].detach().cpu()),
                    "Uscale": float(uscale[b].detach().cpu()),
                }
                row["window_key"] = "|".join(_window_key(row))
                rows.append(row)
                evaluated_index += 1

            if batch_idx % 25 == 0:
                print(f"[plot_v9] scanned batch={batch_idx} evaluated_windows={len(rows)}", flush=True)

    if not rows:
        raise RuntimeError("No evaluated windows were produced.")
    return pd.DataFrame(rows), {
        "n_input_windows": int(n_input_windows),
        "n_excluded_invalid_nibp": int(n_excluded_invalid_nibp),
        "n_evaluated_windows": int(len(rows)),
    }


def _select_examples(metrics: pd.DataFrame, best_n: int, middle_n: int, worst_n: int) -> pd.DataFrame:
    finite = metrics[np.isfinite(pd.to_numeric(metrics["abp_mae"], errors="coerce"))].copy()
    if finite.empty:
        raise RuntimeError("No finite abp_mae values available for example selection.")
    ordered = finite.sort_values("abp_mae", ascending=True).reset_index(drop=True)

    chunks = []
    best = ordered.head(max(0, int(best_n))).copy()
    best["fit_group"] = "best"
    best["fit_rank"] = np.arange(1, len(best) + 1)
    chunks.append(best)

    mid_n = max(0, int(middle_n))
    if mid_n > 0:
        center = len(ordered) // 2
        start = max(0, center - mid_n // 2)
        end = min(len(ordered), start + mid_n)
        start = max(0, end - mid_n)
        middle = ordered.iloc[start:end].copy()
        middle["fit_group"] = "middle"
        middle["fit_rank"] = np.arange(1, len(middle) + 1)
        chunks.append(middle)

    worst = ordered.tail(max(0, int(worst_n))).iloc[::-1].copy()
    worst["fit_group"] = "worst"
    worst["fit_rank"] = np.arange(1, len(worst) + 1)
    chunks.append(worst)

    selected = pd.concat(chunks, ignore_index=True)
    selected = selected.drop_duplicates("window_key", keep="first").reset_index(drop=True)
    selected["plot_index"] = np.arange(1, len(selected) + 1)
    return selected


def _plot_single(row: pd.Series, waveform: dict[str, np.ndarray], out_path: Path, dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    t = waveform["time_sec"]
    y_true = waveform["true_abp"]
    y_pred = waveform["pred_abp"]
    mask = waveform["mask"].astype(bool)

    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    ax.plot(t[mask], y_true[mask], color="black", linewidth=1.4, label="True ABP")
    ax.plot(t[mask], y_pred[mask], color="#1f77b4", linewidth=1.25, alpha=0.95, label="Pred ABP")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ABP (mmHg)")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper right", frameon=False)
    title = (
        f"{row['fit_group']} #{int(row['fit_rank'])} | "
        f"MAE={float(row['abp_mae']):.2f}, RMSE={float(row['abp_rmse']):.2f}, r={float(row['abp_corr']):.2f} | "
        f"subject={row['subject_id']} record={row['record_id']} window={row['clean_window_order']}"
    )
    subtitle = (
        f"SBP {float(row['true_sbp']):.1f}->{float(row['pred_sbp']):.1f}, "
        f"DBP {float(row['true_dbp']):.1f}->{float(row['pred_dbp']):.1f}, "
        f"MAP {float(row['true_map']):.1f}->{float(row['pred_map']):.1f}; "
        f"tau pred/obs {float(row['tau_pred']):.2f}/{float(row['tau_obs']):.2f}s, "
        f"Pv={float(row['Pv_pred']):.2f}, rho={float(row['rho1_gauge']):.3f}, Uscale={float(row['Uscale']):.3f}"
    )
    ax.set_title(title + "\n" + subtitle, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _plot_contact_sheet(index_df: pd.DataFrame, image_paths: list[Path], out_path: Path, dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    n = len(image_paths)
    if n == 0:
        return
    ncols = 2
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, max(3.2, 3.15 * nrows)))
    axes_arr = np.asarray(axes).reshape(-1)
    for ax, path, (_, row) in zip(axes_arr, image_paths, index_df.iterrows()):
        ax.imshow(mpimg.imread(path))
        ax.axis("off")
        ax.set_title(
            f"{row['fit_group']} #{int(row['fit_rank'])}: MAE={float(row['abp_mae']):.2f}",
            fontsize=9,
        )
    for ax in axes_arr[len(image_paths) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _render_selected(args: argparse.Namespace, model, device: torch.device, selected: pd.DataFrame, out_dir: Path) -> list[Path]:
    selected_by_key = {str(row["window_key"]): row for _, row in selected.iterrows()}
    found: set[str] = set()
    image_paths_by_index: dict[int, Path] = {}

    ds = _make_dataset(args)
    dl = _make_loader(ds, args, device)
    iterator = islice(dl, int(args.max_steps)) if int(args.max_steps) > 0 else dl
    use_amp = bool(args.amp) and device.type == "cuda"
    amp_dtype = v9c.resolve_amp_dtype(device) if use_amp else torch.float32

    with torch.no_grad():
        for batch_idx, batch in enumerate(iterator):
            prepared, _, _ = _prepare_batch(batch, args, device, batch_idx)
            if prepared is None:
                continue
            batch, x, y, mask, dt_b, nibp_features = prepared
            batch_size = int(x.shape[0])
            subject_ids = ev9._as_list(batch.get("subject_id"), batch_size, key="subject_id", required=True)
            record_ids = ev9._as_list(batch.get("record_id"), batch_size, key="record_id", required=True)
            hadm_ids = ev9._as_list(batch.get("hadm_id"), batch_size, key="hadm_id", required=True)
            clean_orders = ev9._as_list(batch.get("clean_window_order"), batch_size, key="clean_window_order", required=True)
            start_values = ev9._as_list(batch.get("start"), batch_size, key="start", required=True)
            end_values = ev9._as_list(batch.get("end"), batch_size, key="end", required=True)
            keys = [
                "|".join(
                    (
                        str(subject_ids[b]),
                        str(record_ids[b]),
                        str(hadm_ids[b]),
                        str(clean_orders[b]),
                        str(start_values[b]),
                        str(end_values[b]),
                    )
                )
                for b in range(batch_size)
            ]
            wanted_rows = [b for b, key in enumerate(keys) if key in selected_by_key and key not in found]
            if not wanted_rows:
                continue

            endpoint, _, _ = _model_predict(model, x, dt_b, nibp_features, args, use_amp, amp_dtype)
            y_pred_bt = v9c._to_bt2d(endpoint).float()
            y_true_bt = v9c._to_bt2d(y).float()
            y_pred_bt, y_true_bt, mask_aligned = v9c._align_bt(y_pred_bt, y_true_bt, mask)
            dt_bt = dt_b.squeeze(-1).float()

            for b in wanted_rows:
                key = keys[b]
                row = selected_by_key[key]
                dt_np = dt_bt[b].detach().cpu().numpy().astype(np.float64)
                t = np.cumsum(dt_np) - float(dt_np[0])
                waveform = {
                    "time_sec": t,
                    "true_abp": y_true_bt[b].detach().cpu().numpy(),
                    "pred_abp": y_pred_bt[b].detach().cpu().numpy(),
                    "mask": mask_aligned[b].detach().cpu().numpy(),
                }
                filename = (
                    f"{int(row['plot_index']):02d}_{row['fit_group']}_{int(row['fit_rank']):02d}"
                    f"_mae{float(row['abp_mae']):05.2f}"
                    f"_sid{_slug(row['subject_id'])}_rec{_slug(row['record_id'])}"
                    f"_win{_slug(row['clean_window_order'])}.png"
                )
                out_path = out_dir / filename
                _plot_single(row, waveform, out_path, int(args.dpi))
                image_paths_by_index[int(row["plot_index"])] = out_path
                found.add(key)

            if len(found) == len(selected_by_key):
                break

    missing = sorted(set(selected_by_key) - found)
    if missing:
        raise RuntimeError(f"Failed to render {len(missing)} selected windows; first missing key={missing[0]}")
    plot_indices = [int(row["plot_index"]) for _, row in selected.iterrows()]
    return [image_paths_by_index[idx] for idx in plot_indices]


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    meta_csv = Path(args.meta_csv)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not meta_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {meta_csv}")
    args.meta_csv = str(meta_csv)

    dt_units = (args.dt_units or os.getenv("PINN_DT_UNITS", "")).strip().lower()
    if not dt_units:
        raise RuntimeError("Set --dt_units seconds or PINN_DT_UNITS=seconds.")
    os.environ["PINN_DT_UNITS"] = dt_units

    device = ev9._resolve_device(args.device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(ckpt)!r}")
    state = ev9._load_state(ckpt, args.state)
    ev9._validate_checkpoint(ckpt, state)

    model = ev9._make_model(args)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[plot_v9] pass 1/2: scanning test windows", flush=True)
    metrics, scan_summary = _collect_rows(args, model, device)
    metrics_path = out_dir / "all_window_metrics_for_selection.csv"
    metrics.to_csv(metrics_path, index=False)

    selected = _select_examples(metrics, args.best_n, args.middle_n, args.worst_n)
    selected_path = out_dir / "selected_waveform_examples.csv"
    selected.to_csv(selected_path, index=False)

    print("[plot_v9] pass 2/2: rendering selected waveforms", flush=True)
    image_paths = _render_selected(args, model, device, selected, out_dir)
    contact_path = out_dir / "v9_test_waveform_examples_contact_sheet.png"
    _plot_contact_sheet(selected, image_paths, contact_path, int(args.dpi))

    summary = {
        "checkpoint": str(ckpt_path),
        "checkpoint_state": str(args.state),
        "meta_csv": str(meta_csv),
        "split": str(args.split),
        "abp_endpoint": str(args.abp_endpoint),
        "dt_units": dt_units,
        **scan_summary,
        "n_plots": int(len(image_paths)),
        "metrics_csv": str(metrics_path),
        "selected_csv": str(selected_path),
        "contact_sheet": str(contact_path),
        "plot_files": [str(p) for p in image_paths],
    }
    with open(out_dir / "plot_summary.json", "w", encoding="utf-8") as f:
        import json

        json.dump(summary, f, indent=2)

    print(f"[plot_v9] wrote {selected_path}")
    print(f"[plot_v9] wrote {contact_path}")
    print(f"[plot_v9] wrote {len(image_paths)} individual waveform PNGs in {out_dir}")


if __name__ == "__main__":
    main()
