#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from hipno.models import training_v9_core as v9c
from hipno.models import training_v9_tauA as v9a
from hipno.data.dataset_vitaldb4 import MaterializedVitalDBWaveformDataset
from hipno.evaluation.v9a_inference import (
    TAU_CHECKPOINT_ARCHITECTURE,
    TAU_CHECKPOINT_VARIANT,
    load_checkpoint_state as _load_checkpoint_state,
    sha256_file as _sha256_file,
    validate_v9a_checkpoint as _validate_v9a_checkpoint,
)


PAIRED_ABP_ENDPOINT = "direct_physics"
ABP_ENDPOINT_TENSOR_KEYS = {
    "direct": "abp_direct",
    "physics": "abp_physics",
}
ABP_BATCH_METRIC_COLUMNS = (
    "abp_mae",
    "abp_rmse",
    "abp_bias",
    "abp_corr",
    "true_sbp",
    "true_dbp",
    "true_map",
    "true_pp",
    "pred_sbp",
    "pred_dbp",
    "pred_map",
    "pred_pp",
)
COHORT_KEY_COLUMNS = ("split", "subject_id", "record_id", "clean_window_order")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a training_v9_tauA checkpoint on ABP waveform, tau, and "
            "compliance-normalized drive U=Q/C. This script intentionally does "
            "not evaluate CO, R, or physical C without a downstream C_cal calibrator."
        )
    )
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--meta_csv", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--state", choices=["ema", "model"], default="ema")
    parser.add_argument("--out_dir", default="eval_v9_tau")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="DataLoader workers; omitted uses the exact hardware-aware v9 runtime setting.",
    )
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    parser.add_argument(
        "--dt_units",
        choices=["seconds", "hz"],
        default="",
        help="Explicit units for batch['dt']; may also be supplied by PINN_DT_UNITS.",
    )
    parser.add_argument("--grid_points", type=int, default=250)
    parser.add_argument("--chunk_duration", type=float, default=10.0)
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--encoder_temporal_stride", type=int, default=1)
    parser.add_argument(
        "--abp_endpoint",
        choices=["blend", "direct", "physics", PAIRED_ABP_ENDPOINT],
        default="blend",
        help=(
            "ABP endpoint used for waveform metrics. direct_physics evaluates both branches "
            "from the same model forward and writes paired, cohort-identical outputs."
        ),
    )
    parser.add_argument(
        "--nibp_mode",
        choices=["valid_subset", "required", "disabled"],
        default="valid_subset",
        help=(
            "required: every evaluated row must have valid NIBP input; "
            "valid_subset: explicitly evaluate only rows with valid NIBP; "
            "disabled: pass no NIBP features to the model."
        ),
    )
    parser.add_argument(
        "--require_tau_targets",
        type=int,
        choices=[0, 1],
        default=1,
        help=(
            "Set to 0 for waveform-only branch reporting; matched-event and tau-target "
            "derivation are then omitted because they do not enter ABP branch metrics."
        ),
    )
    parser.add_argument("--amp", type=int, choices=[0, 1], default=1)
    parser.add_argument("--arrow_use_threads", type=int, choices=[0, 1], default=0)
    return parser.parse_args()


def _requested_abp_endpoints(mode: str) -> tuple[str, ...]:
    if mode == PAIRED_ABP_ENDPOINT:
        return ("direct", "physics")
    if mode in {"blend", "direct", "physics"}:
        return (mode,)
    raise ValueError(f"Unsupported ABP endpoint mode: {mode!r}")


def _as_list(value: Any, n: int, *, key: str, required: bool = True) -> list[Any]:
    if value is None:
        if required:
            raise KeyError(f"Batch is missing required field {key!r}.")
        return [""] * n
    if torch.is_tensor(value):
        out = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, np.ndarray):
        out = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        out = list(value)
    else:
        out = [value]
    if len(out) != n:
        raise RuntimeError(f"Field {key!r} has length {len(out)} but batch size is {n}.")
    return out


def _tensor1d(batch: dict, key: str, n: int, device, dtype, *, required: bool) -> torch.Tensor:
    value = batch.get(key)
    if value is None:
        if required:
            raise KeyError(f"Batch is missing required tensor field {key!r}.")
        return torch.full((n,), float("nan"), device=device, dtype=dtype)
    if torch.is_tensor(value):
        out = value.to(device=device, dtype=dtype).view(-1)
    else:
        out = torch.tensor(_as_list(value, n, key=key), device=device, dtype=dtype).view(-1)
    if out.numel() != n:
        raise RuntimeError(f"Tensor field {key!r} has length {out.numel()} but batch size is {n}.")
    return out


def _bool1d(batch: dict, key: str, n: int, device, *, required: bool) -> torch.Tensor:
    value = batch.get(key)
    if value is None:
        if required:
            raise KeyError(f"Batch is missing required boolean field {key!r}.")
        return torch.zeros((n,), device=device, dtype=torch.bool)
    if torch.is_tensor(value):
        raw = value.to(device=device).view(-1)
        if raw.dtype == torch.bool:
            out = raw
        else:
            if raw.is_floating_point() and not bool(torch.isfinite(raw).all().item()):
                raise ValueError(f"Boolean field {key!r} contains non-finite values.")
            if not bool(((raw == 0) | (raw == 1)).all().item()):
                raise ValueError(f"Boolean field {key!r} must contain only booleans or numeric 0/1.")
            out = raw.bool()
    else:
        parsed: list[bool] = []
        for item in _as_list(value, n, key=key):
            if isinstance(item, np.generic):
                item = item.item()
            if isinstance(item, bool):
                parsed.append(item)
            elif (
                isinstance(item, (int, float))
                and math.isfinite(float(item))
                and float(item) in {0.0, 1.0}
            ):
                parsed.append(bool(item))
            elif isinstance(item, str) and item.strip().lower() in {"true", "false"}:
                parsed.append(item.strip().lower() == "true")
            else:
                raise ValueError(
                    f"Boolean field {key!r} must contain only booleans, numeric 0/1, "
                    f"or true/false strings; got {item!r}."
                )
        out = torch.tensor(parsed, device=device, dtype=torch.bool)
    if out.numel() != n:
        raise RuntimeError(f"Boolean field {key!r} has length {out.numel()} but batch size is {n}.")
    return out


def _nibp_valid_mask_from_batch(batch: dict, n: int, device, dtype) -> torch.Tensor:
    sbp = _tensor1d(batch, "nibp_sbp_label", n, device, dtype, required=True)
    dbp = _tensor1d(batch, "nibp_dbp_label", n, device, dtype, required=True)
    map_p = _tensor1d(batch, "nibp_map_label", n, device, dtype, required=True)
    delta = _tensor1d(batch, "nearest_nibp_delta_sec", n, device, dtype, required=True)
    valid = _bool1d(batch, "nibp_valid", n, device, required=True)
    finite = (
        torch.isfinite(sbp)
        & torch.isfinite(dbp)
        & torch.isfinite(map_p)
        & torch.isfinite(delta)
    )
    inconsistent = valid & ~finite
    if bool(inconsistent.any().item()):
        rows = torch.nonzero(inconsistent, as_tuple=False).view(-1).detach().cpu().tolist()
        raise ValueError(
            "Rows declared nibp_valid=True must have finite SBP, DBP, MAP, and nearest-NIBP "
            f"delta values; inconsistent rows={rows[:8]}."
        )
    return valid


def _select_batch_rows(batch: dict, keep_mask: torch.Tensor, n: int) -> dict:
    keep_mask = keep_mask.detach().cpu().view(-1).bool()
    if keep_mask.numel() != n:
        raise RuntimeError(f"Row selection mask has length {keep_mask.numel()} but batch size is {n}.")
    idx = torch.nonzero(keep_mask, as_tuple=False).view(-1)
    selected = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            selected[key] = value.index_select(0, idx.to(value.device)) if value.ndim > 0 and value.shape[0] == n else value
        elif isinstance(value, np.ndarray):
            selected[key] = value[idx.numpy()] if value.ndim > 0 and value.shape[0] == n else value
        elif isinstance(value, list):
            selected[key] = [value[int(i)] for i in idx.tolist()] if len(value) == n else value
        elif isinstance(value, tuple):
            selected[key] = tuple(value[int(i)] for i in idx.tolist()) if len(value) == n else value
        else:
            selected[key] = value
    return selected


def _slice_batch_rows(batch: dict, start: int, stop: int, n: int) -> dict:
    if not (0 <= int(start) <= int(stop) <= int(n)):
        raise ValueError(f"Invalid batch slice [{start}:{stop}] for batch size {n}.")
    sliced: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            sliced[key] = value[start:stop] if value.ndim > 0 and value.shape[0] == n else value
        elif isinstance(value, np.ndarray):
            sliced[key] = value[start:stop] if value.ndim > 0 and value.shape[0] == n else value
        elif isinstance(value, list):
            sliced[key] = value[start:stop] if len(value) == n else value
        elif isinstance(value, tuple):
            sliced[key] = value[start:stop] if len(value) == n else value
        else:
            sliced[key] = value
    return sliced


def _concatenate_batch_rows(
    batches: list[dict],
    sizes: list[int],
    *,
    pin_memory: bool,
) -> dict:
    if not batches or len(batches) != len(sizes):
        raise ValueError("Dense batch concatenation requires matching non-empty batches and sizes.")
    reference_keys = tuple(batches[0])
    if any(tuple(batch) != reference_keys for batch in batches[1:]):
        raise RuntimeError("Cannot densely batch inputs with different field sets or field order.")
    total = int(sum(sizes))
    concatenated: dict[str, Any] = {}
    for key in reference_keys:
        values = [batch[key] for batch in batches]
        first = values[0]
        if torch.is_tensor(first) and first.ndim > 0 and first.shape[0] == sizes[0]:
            for value, size in zip(values, sizes):
                if not torch.is_tensor(value) or value.ndim == 0 or value.shape[0] != size:
                    raise RuntimeError(f"Field {key!r} is not consistently row-batched.")
                if value.shape[1:] != first.shape[1:] or value.dtype != first.dtype or value.device != first.device:
                    raise RuntimeError(f"Field {key!r} has incompatible tensor batches.")
            output_shape = (total, *first.shape[1:])
            use_pinned = bool(pin_memory) and first.device.type == "cpu"
            output = torch.empty(
                output_shape,
                dtype=first.dtype,
                device=first.device,
                pin_memory=use_pinned,
            )
            offset = 0
            for value, size in zip(values, sizes):
                output[offset : offset + size].copy_(value)
                offset += size
            concatenated[key] = output
        elif isinstance(first, np.ndarray) and first.ndim > 0 and first.shape[0] == sizes[0]:
            if any(not isinstance(value, np.ndarray) or value.shape[0] != size for value, size in zip(values, sizes)):
                raise RuntimeError(f"Field {key!r} is not consistently row-batched.")
            concatenated[key] = np.concatenate(values, axis=0)
        elif isinstance(first, list) and len(first) == sizes[0]:
            if any(not isinstance(value, list) or len(value) != size for value, size in zip(values, sizes)):
                raise RuntimeError(f"Field {key!r} is not consistently row-batched.")
            concatenated[key] = [item for value in values for item in value]
        elif isinstance(first, tuple) and len(first) == sizes[0]:
            if any(not isinstance(value, tuple) or len(value) != size for value, size in zip(values, sizes)):
                raise RuntimeError(f"Field {key!r} is not consistently row-batched.")
            concatenated[key] = tuple(item for value in values for item in value)
        else:
            if torch.is_tensor(first):
                equal = all(torch.is_tensor(value) and torch.equal(value, first) for value in values[1:])
            elif isinstance(first, np.ndarray):
                equal = all(isinstance(value, np.ndarray) and np.array_equal(value, first) for value in values[1:])
            else:
                equal = all(value == first for value in values[1:])
            if not equal:
                raise RuntimeError(f"Non-row field {key!r} differs across batches.")
            concatenated[key] = first
    return concatenated


def _iter_dense_evaluation_batches(
    iterator,
    *,
    nibp_mode: str,
    target_batch_size: int,
    pin_memory: bool,
    stats: dict[str, int],
):
    pending: list[tuple[dict, int]] = []
    pending_rows = 0
    for raw_batch_idx, batch in enumerate(iterator):
        raw_B = int(batch["input"].shape[0])
        stats["n_raw_batches"] += 1
        stats["n_input_windows"] += raw_B
        if nibp_mode in {"required", "valid_subset"}:
            nibp_valid = _nibp_valid_mask_from_batch(
                batch,
                raw_B,
                torch.device("cpu"),
                torch.float32,
            )
            if nibp_mode == "required":
                if not bool(nibp_valid.all().item()):
                    raise RuntimeError(
                        _format_invalid_nibp_rows(
                            batch,
                            nibp_valid,
                            raw_B,
                            batch_idx=raw_batch_idx,
                        )
                    )
            else:
                n_keep = int(nibp_valid.sum().item())
                stats["n_excluded_invalid_nibp"] += raw_B - n_keep
                if n_keep == 0:
                    continue
                batch = _select_batch_rows(batch, nibp_valid, raw_B)
                raw_B = n_keep

        if nibp_mode != "valid_subset":
            stats["n_model_batches"] += 1
            yield batch
            continue

        pending.append((batch, raw_B))
        pending_rows += raw_B
        while pending_rows >= target_batch_size:
            pieces: list[dict] = []
            piece_sizes: list[int] = []
            needed = target_batch_size
            while needed > 0:
                source, source_size = pending.pop(0)
                take = min(needed, source_size)
                pieces.append(_slice_batch_rows(source, 0, take, source_size))
                piece_sizes.append(take)
                if take < source_size:
                    pending.insert(0, (_slice_batch_rows(source, take, source_size, source_size), source_size - take))
                needed -= take
                pending_rows -= take
            stats["n_model_batches"] += 1
            yield _concatenate_batch_rows(pieces, piece_sizes, pin_memory=pin_memory)

    if pending_rows:
        batches = [batch for batch, _ in pending]
        sizes = [size for _, size in pending]
        stats["n_model_batches"] += 1
        yield _concatenate_batch_rows(batches, sizes, pin_memory=pin_memory)


def _format_invalid_nibp_rows(batch: dict, valid_mask: torch.Tensor, n: int, *, batch_idx: int) -> str:
    invalid = torch.nonzero(~valid_mask.detach().cpu().view(-1).bool(), as_tuple=False).view(-1).tolist()
    subject_ids = _as_list(batch.get("subject_id"), n, key="subject_id", required=False)
    record_ids = _as_list(batch.get("record_id"), n, key="record_id", required=False)
    clean_orders = _as_list(batch.get("clean_window_order"), n, key="clean_window_order", required=False)
    examples = []
    for row_idx in invalid[:8]:
        examples.append(
            "batch_row={row} subject_id={sid} record_id={rid} clean_window_order={order}".format(
                row=int(row_idx),
                sid=subject_ids[row_idx],
                rid=record_ids[row_idx],
                order=clean_orders[row_idx],
            )
        )
    suffix = "" if len(invalid) <= 8 else f" ... plus {len(invalid) - 8} more"
    return f"Batch {batch_idx} has invalid NIBP context in {len(invalid)} rows: " + "; ".join(examples) + suffix


def _batched_abp_metrics(
    pred: torch.Tensor,
    true: torch.Tensor,
    mask: torch.Tensor,
    *,
    batch_idx: int,
    endpoint: str,
) -> torch.Tensor:
    if pred.shape != true.shape or pred.shape != mask.shape:
        raise RuntimeError(
            f"Batch {batch_idx} endpoint {endpoint!r} has incompatible ABP shapes: "
            f"pred={tuple(pred.shape)}, true={tuple(true.shape)}, mask={tuple(mask.shape)}."
        )
    mask_bool = mask.bool()
    valid_count = mask_bool.sum(dim=1)
    invalid_prediction = mask_bool & ~torch.isfinite(pred)
    invalid_reference = mask_bool & ~torch.isfinite(true)

    weight = mask_bool.to(dtype=pred.dtype)
    count = valid_count.to(dtype=pred.dtype)
    pred_valid = torch.where(mask_bool, pred, torch.zeros_like(pred))
    true_valid = torch.where(mask_bool, true, torch.zeros_like(true))
    error = torch.where(mask_bool, pred - true, torch.zeros_like(pred))

    mae = error.abs().sum(dim=1) / count
    rmse = torch.sqrt(error.square().sum(dim=1) / count)
    bias = error.sum(dim=1) / count
    pred_map = (pred_valid * weight).sum(dim=1) / count
    true_map = (true_valid * weight).sum(dim=1) / count

    pred_centered = torch.where(mask_bool, pred - pred_map[:, None], torch.zeros_like(pred))
    true_centered = torch.where(mask_bool, true - true_map[:, None], torch.zeros_like(true))
    denominator = torch.sqrt(
        pred_centered.square().sum(dim=1) * true_centered.square().sum(dim=1)
    )
    invalid_correlation = ~torch.isfinite(denominator) | (denominator <= 0.0)
    corr = torch.clamp(
        (pred_centered * true_centered).sum(dim=1) / denominator,
        min=-1.0,
        max=1.0,
    )

    true_sbp = true.masked_fill(~mask_bool, float("-inf")).max(dim=1).values
    true_dbp = true.masked_fill(~mask_bool, float("inf")).min(dim=1).values
    pred_sbp = pred.masked_fill(~mask_bool, float("-inf")).max(dim=1).values
    pred_dbp = pred.masked_fill(~mask_bool, float("inf")).min(dim=1).values
    metrics = torch.stack(
        (
            mae,
            rmse,
            bias,
            corr,
            true_sbp,
            true_dbp,
            true_map,
            true_sbp - true_dbp,
            pred_sbp,
            pred_dbp,
            pred_map,
            pred_sbp - pred_dbp,
        ),
        dim=1,
    )
    invalid_rows = torch.stack(
        (
            valid_count < 6,
            invalid_prediction.any(dim=1),
            invalid_reference.any(dim=1),
            invalid_correlation,
            ~torch.isfinite(metrics).all(dim=1),
        ),
        dim=1,
    )
    if bool(invalid_rows.any().item()):
        invalid_cpu = invalid_rows.detach().cpu().numpy()
        labels = (
            "fewer_than_6_valid_points",
            "nonfinite_prediction",
            "nonfinite_reference",
            "undefined window Pearson",
            "nonfinite_metric",
        )
        details = {
            label: np.flatnonzero(invalid_cpu[:, column])[:8].tolist()
            for column, label in enumerate(labels)
            if bool(invalid_cpu[:, column].any())
        }
        raise RuntimeError(
            f"Batch {batch_idx} endpoint {endpoint!r} failed strict ABP metric "
            f"validation; rows_by_error={details}; windows are not silently discarded."
        )
    return metrics


def _make_model(args: argparse.Namespace) -> v9a.DirectWaveformDeepONet1DFlowPINN:
    return v9a.DirectWaveformDeepONet1DFlowPINN(
        hidden_dim=int(args.hidden_dim),
        latent_dim=int(args.latent_dim),
        nx=int(args.nx),
        encoder_temporal_stride=int(args.encoder_temporal_stride),
    )


def _resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available.")
        return torch.device("cuda")
    if name == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("--device mps was requested, but MPS is not available.")
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {name!r}.")


def _assert_valid_labels_are_finite(name: str, values: torch.Tensor, valid: torch.Tensor, *, batch_idx: int) -> None:
    bad = valid & ~torch.isfinite(values)
    if bool(bad.any().item()):
        rows = torch.nonzero(bad, as_tuple=False).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"Batch {batch_idx} marks {name} valid but contains non-finite values at rows {rows}.")


def _assert_tau_parameterization(aux: dict, *, batch_idx: int) -> None:
    if "wk" not in aux:
        raise KeyError("Model aux output is missing wk; this is not a training_v9_tauA forward output.")
    wk = aux["wk"]
    for key in ("tau", "C", "R1", "rho1", "R2", "Pv"):
        if key not in wk:
            raise KeyError(f"Windkessel output is missing {key!r}.")
    tau = wk["tau"].view(-1).float()
    C = wk["C"].view(-1).float()
    R2 = wk["R2"].view(-1).float()
    tau_invalid = ~torch.isfinite(tau) | (tau <= 0.0)
    checks = [
        tau_invalid.any(),
        (~torch.isclose(C, torch.ones_like(C), rtol=0.0, atol=1e-6)).any(),
        (~torch.isclose(R2, tau, rtol=1e-5, atol=1e-6)).any(),
    ]
    co_keys: list[str] = []
    for key in ("CO_L_min", "CO_physics_L_min", "CO_head_L_min"):
        value = aux.get(key)
        if value is not None:
            co_keys.append(key)
            checks.append(torch.isfinite(value).any())
    failures = torch.stack(checks)
    if not bool(failures.any().item()):
        return
    failed = failures.detach().cpu().numpy().astype(bool)
    if failed[0]:
        bad = torch.nonzero(tau_invalid, as_tuple=False).view(-1).detach().cpu().tolist()
        raise RuntimeError(f"Batch {batch_idx} produced non-positive or non-finite tau at rows {bad}.")
    if failed[1]:
        raise RuntimeError("training_v9_tauA checkpoint violated C_gauge=1; physical C must come from C_cal.")
    if failed[2]:
        raise RuntimeError("training_v9_tauA checkpoint violated R2=tau in the normalized pressure system.")
    for key, key_failed in zip(co_keys, failed[3:]):
        if bool(key_failed):
            raise RuntimeError(f"{key} is finite, but evaluate_v9_tau.py does not evaluate calibrated CO.")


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
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _series_stats(values: pd.Series) -> dict[str, Any]:
    x = pd.to_numeric(values, errors="raise").astype(float)
    if x.empty:
        return {"n": 0}
    if not np.isfinite(x.to_numpy(float)).all():
        raise ValueError(f"Summary series {values.name!r} must be finite; values are not discarded.")
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "median": float(x.median()),
        "sd": float(x.std(ddof=1)) if len(x) >= 2 else float("nan"),
        "p05": float(x.quantile(0.05)),
        "p25": float(x.quantile(0.25)),
        "p75": float(x.quantile(0.75)),
        "p95": float(x.quantile(0.95)),
    }


def _error_stats(df: pd.DataFrame, pred_col: str, ref_col: str, *, mask_col: str | None = None) -> dict[str, Any]:
    if df.empty:
        return {"n": 0}
    m = pd.Series(True, index=df.index)
    if mask_col is not None:
        m &= df[mask_col].astype(bool)
    pred = pd.to_numeric(df.loc[m, pred_col], errors="raise").astype(float)
    ref = pd.to_numeric(df.loc[m, ref_col], errors="raise").astype(float)
    if not np.isfinite(pred.to_numpy(float)).all() or not np.isfinite(ref.to_numpy(float)).all():
        raise ValueError(f"Error metric {pred_col} versus {ref_col} requires finite paired values.")
    if len(pred) == 0:
        return {"n": 0}
    err = pred - ref
    out = {
        "n": int(len(err)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "bias": float(np.mean(err)),
    }
    if len(err) >= 3 and float(np.std(pred)) > 0.0 and float(np.std(ref)) > 0.0:
        out["pearson"] = float(np.corrcoef(pred, ref)[0, 1])
        out["spearman"] = float(pd.Series(pred).corr(pd.Series(ref), method="spearman"))
    else:
        out["pearson"] = float("nan")
        out["spearman"] = float("nan")
    return out


def _patient_aggregate(window_df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "abp_mae",
        "abp_rmse",
        "abp_bias",
        "abp_corr",
        "true_sbp",
        "true_dbp",
        "true_map",
        "true_pp",
        "pred_sbp",
        "pred_dbp",
        "pred_map",
        "pred_pp",
        "tau_pred",
        "log_tau_pred",
        "tau_obs",
        "tau_obs_log",
        "tau_abs_err",
        "tau_log_abs_err",
        "tau_fit_r2",
        "U_mean",
        "U_abs_mean",
        "U_p05",
        "U_p50",
        "U_p95",
        "Uscale",
        "Pv_pred",
        "rho1_gauge",
        "direct_alpha",
    ]
    rows = []
    for sid, group in window_df.groupby("subject_id", dropna=False):
        row = {
            "subject_id": sid,
            "n_windows": int(len(group)),
            "n_tau": int(group["tau_valid_eval"].sum()) if "tau_valid_eval" in group else 0,
        }
        for col in numeric_cols:
            if col not in group.columns:
                continue
            is_tau_metric = col.startswith("tau_") or col == "log_tau_pred"
            source = group[group["tau_valid_eval"].astype(bool)] if is_tau_metric else group
            values = pd.to_numeric(source[col], errors="raise")
            row[f"{col}_median"] = float(values.median()) if values.notna().any() else float("nan")
            row[f"{col}_mean"] = float(values.mean()) if values.notna().any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _finite_column_mean(frame: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"ABP summary column {column!r} must be finite for every window.")
    return float(np.mean(values))


def _abp_summary(window_df: pd.DataFrame) -> dict[str, Any]:
    sbp = _error_stats(window_df, "pred_sbp", "true_sbp")
    dbp = _error_stats(window_df, "pred_dbp", "true_dbp")
    map_stats = _error_stats(window_df, "pred_map", "true_map")
    pp = _error_stats(window_df, "pred_pp", "true_pp")
    return {
        "metric_definition": (
            "MAE, RMSE, bias, and Pearson r are computed within each complete waveform "
            "window on the shared ABP mask, then averaged across all evaluated windows."
        ),
        "mae_window_mean": _finite_column_mean(window_df, "abp_mae"),
        "rmse_window_mean": _finite_column_mean(window_df, "abp_rmse"),
        "bias_window_mean": _finite_column_mean(window_df, "abp_bias"),
        "corr_window_mean": _finite_column_mean(window_df, "abp_corr"),
        "sbp_mae": float(sbp["mae"]),
        "dbp_mae": float(dbp["mae"]),
        "map_mae": float(map_stats["mae"]),
        "sbp": sbp,
        "dbp": dbp,
        "map": map_stats,
        "pp": pp,
    }


def _cohort_key_frame(window_df: pd.DataFrame, *, endpoint: str) -> pd.DataFrame:
    missing = [column for column in COHORT_KEY_COLUMNS if column not in window_df.columns]
    if missing:
        raise ValueError(f"Endpoint {endpoint!r} is missing cohort key columns: {missing}.")
    keys = window_df.loc[:, COHORT_KEY_COLUMNS].copy()
    if bool(keys.isna().any().any()):
        raise ValueError(f"Endpoint {endpoint!r} contains missing cohort keys.")
    if bool(keys.duplicated(COHORT_KEY_COLUMNS, keep=False).any()):
        examples = keys.loc[keys.duplicated(COHORT_KEY_COLUMNS, keep=False)].head(8)
        raise ValueError(f"Endpoint {endpoint!r} contains duplicate cohort keys:\n{examples}")
    return keys.reset_index(drop=True)


def _cohort_sha256(keys: pd.DataFrame) -> str:
    canonical = keys.astype(str).sort_values(list(COHORT_KEY_COLUMNS), kind="mergesort")
    payload = json.dumps(
        canonical.loc[:, COHORT_KEY_COLUMNS].values.tolist(),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _evaluation_summary(
    window_df: pd.DataFrame,
    *,
    endpoint: str,
    args: argparse.Namespace,
    ckpt_path: Path,
    checkpoint_sha256: str,
    meta_csv: Path,
    meta_csv_sha256: str,
    dt_units: str,
    n_input_windows: int,
    n_excluded_invalid_nibp: int,
    num_workers: int,
    n_raw_batches: int,
    n_model_batches: int,
    raw_loader_pin_memory: bool,
    model_batch_pin_memory: bool,
    paired_inference: bool,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    tau_valid_df = window_df.loc[window_df["tau_valid_eval"].astype(bool)]
    if bool(args.require_tau_targets) and tau_valid_df.empty:
        raise RuntimeError(
            "Tau targets were required, but no evaluated window has tau_valid=true "
            "with finite tau_obs."
        )
    return {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_state": str(args.state),
        "architecture": TAU_CHECKPOINT_ARCHITECTURE,
        "training_variant": TAU_CHECKPOINT_VARIANT,
        "meta_csv": str(meta_csv),
        "meta_csv_sha256": meta_csv_sha256,
        "dt_units": dt_units,
        "split": str(args.split),
        "abp_endpoint": endpoint,
        "paired_inference": paired_inference,
        "runtime": {
            "device": str(device),
            "amp_enabled": bool(use_amp),
            "amp_dtype": str(amp_dtype),
            "grid_points": int(args.grid_points),
            "chunk_duration": float(args.chunk_duration),
            "nx": int(args.nx),
            "hidden_dim": int(args.hidden_dim),
            "latent_dim": int(args.latent_dim),
            "encoder_temporal_stride": int(args.encoder_temporal_stride),
            "dense_valid_subset_batching": str(args.nibp_mode) == "valid_subset",
            "raw_dataloader_batches": int(n_raw_batches),
            "model_forward_batches": int(n_model_batches),
            "raw_loader_pin_memory": bool(raw_loader_pin_memory),
            "model_batch_pin_memory": bool(model_batch_pin_memory),
        },
        "nibp_mode": str(args.nibp_mode),
        "require_tau_targets": bool(args.require_tau_targets),
        "max_steps": int(args.max_steps),
        "batch_size": int(args.batch_size),
        "num_workers": int(num_workers),
        "n_input_windows": int(n_input_windows),
        "n_excluded_invalid_nibp": int(n_excluded_invalid_nibp),
        "n_windows": int(len(window_df)),
        "n_patients": int(window_df["subject_id"].nunique()),
        "abp": _abp_summary(window_df),
        "tau": {
            "n_raw": int(window_df["tau_valid_raw"].sum()),
            "n": int(tau_valid_df.shape[0]),
            "seconds": _error_stats(
                window_df,
                "tau_pred",
                "tau_obs",
                mask_col="tau_valid_eval",
            ),
            "log_seconds": _error_stats(
                window_df,
                "log_tau_pred",
                "tau_obs_log",
                mask_col="tau_valid_eval",
            ),
        },
        "normalized_drive": {
            "definition": "U = Q/C; absolute Q and CO require downstream physical C_cal.",
            "U_mean": _series_stats(window_df["U_mean"]),
            "U_abs_mean": _series_stats(window_df["U_abs_mean"]),
            "U_p50": _series_stats(window_df["U_p50"]),
            "Uscale": _series_stats(window_df["Uscale"]),
        },
        "Pv": _series_stats(window_df["Pv_pred"]),
        "gauge_checks": {
            "C_gauge": _series_stats(window_df["C_gauge"]),
            "R2_gauge": "R2 equals tau in this normalized parameterization.",
            "rho1_gauge": _series_stats(window_df["rho1_gauge"]),
        },
        "not_evaluated": {
            "CO": (
                "No physical CO is evaluated here. Use a downstream C_cal calibrator: "
                "CO=C_cal*U_mean*60/1000."
            ),
            "R_and_C": (
                "Internal C is a unit gauge and internal R2 is tau; neither is physical "
                "arterial compliance/resistance."
            ),
        },
    }


def run(args: argparse.Namespace) -> None:
    requested_endpoints = _requested_abp_endpoints(str(args.abp_endpoint))
    positive_args = {
        "batch_size": args.batch_size,
        "grid_points": args.grid_points,
        "chunk_duration": args.chunk_duration,
        "nx": args.nx,
        "hidden_dim": args.hidden_dim,
        "latent_dim": args.latent_dim,
        "encoder_temporal_stride": args.encoder_temporal_stride,
    }
    invalid_positive = {name: value for name, value in positive_args.items() if float(value) <= 0.0}
    if invalid_positive:
        raise ValueError(f"These arguments must be positive: {invalid_positive}")
    if int(args.grid_points) < 6:
        raise ValueError("grid_points must be at least 6 for waveform statistics.")
    if (args.num_workers is not None and int(args.num_workers) < 0) or int(args.max_steps) < 0:
        raise ValueError("num_workers and max_steps must be non-negative.")
    ckpt_path = Path(args.ckpt).expanduser().resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    meta_csv = Path(args.meta_csv).expanduser().resolve()
    if not meta_csv.exists():
        raise FileNotFoundError(f"Validation metadata not found: {meta_csv}.")
    meta_csv_sha256 = _sha256_file(meta_csv)

    dt_units = (args.dt_units or os.getenv("PINN_DT_UNITS", "")).strip().lower()
    if not dt_units:
        raise RuntimeError(
            "Set --dt_units seconds or PINN_DT_UNITS=seconds before evaluation. "
            "Materialized VitalDB windows emit dt as sample interval seconds."
        )
    if dt_units not in {"seconds", "hz"}:
        raise ValueError(f"Unsupported dt units {dt_units!r}; expected 'seconds' or 'hz'.")
    os.environ["PINN_DT_UNITS"] = dt_units

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(requested_endpoints) == 1:
        output_paths = [
            out_dir / "window_metrics.csv",
            out_dir / "patient_metrics.csv",
            out_dir / "summary.json",
        ]
    else:
        output_paths = [
            out_dir / endpoint / filename
            for endpoint in requested_endpoints
            for filename in ("window_metrics.csv", "patient_metrics.csv", "summary.json")
        ]
        output_paths.extend(
            (out_dir / "branch_metrics.csv", out_dir / "paired_summary.json")
        )
    existing_outputs = [str(path) for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(f"Evaluation outputs already exist: {existing_outputs}")
    if len(requested_endpoints) > 1:
        for endpoint in requested_endpoints:
            (out_dir / endpoint).mkdir(parents=True, exist_ok=True)

    device = _resolve_device(args.device)
    if bool(args.amp) and device.type != "cuda":
        raise ValueError("--amp=1 is supported only with --device=cuda; set --amp=0 for CPU or MPS.")
    loader_runtime = v9c.resolve_dataloader_config(device)
    num_workers = (
        int(args.num_workers)
        if args.num_workers is not None
        else int(loader_runtime["num_workers"])
    )
    non_blocking = bool(loader_runtime["non_blocking"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(ckpt)!r}")
    model = _make_model(args)
    state = _load_checkpoint_state(
        ckpt,
        args.state,
        parameter_names=dict(model.named_parameters()),
    )
    _validate_v9a_checkpoint(ckpt, state)
    checkpoint_sha256 = _sha256_file(ckpt_path)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    ds = MaterializedVitalDBWaveformDataset(
        metadata_csv=str(meta_csv),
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
        emit_tau_targets=bool(args.require_tau_targets),
        emit_matched_events=bool(args.require_tau_targets),
        arrow_use_threads=bool(args.arrow_use_threads),
    )
    model_batch_pin_memory = bool(loader_runtime["pin_memory"])
    raw_loader_pin_memory = model_batch_pin_memory and args.nibp_mode != "valid_subset"
    loader_kwargs: dict[str, Any] = {
        "batch_size": int(args.batch_size),
        "num_workers": num_workers,
        "collate_fn": ds.collate_fn,
        "pin_memory": raw_loader_pin_memory,
    }
    if num_workers > 0:
        loader_kwargs.update(
            worker_init_fn=v9c.seed_worker,
            multiprocessing_context=v9c.dataloader_worker_context(),
            prefetch_factor=int(loader_runtime["prefetch_factor"]),
            persistent_workers=False,
        )
    dl = DataLoader(ds, **loader_kwargs)

    use_amp = bool(args.amp) and device.type == "cuda"
    amp_dtype = v9c.resolve_amp_dtype(device) if use_amp else torch.float32
    raw_iterator = islice(dl, int(args.max_steps)) if int(args.max_steps) > 0 else dl
    batch_stats = {
        "n_raw_batches": 0,
        "n_model_batches": 0,
        "n_input_windows": 0,
        "n_excluded_invalid_nibp": 0,
    }
    iterator = _iter_dense_evaluation_batches(
        raw_iterator,
        nibp_mode=str(args.nibp_mode),
        target_batch_size=int(args.batch_size),
        pin_memory=model_batch_pin_memory,
        stats=batch_stats,
    )

    rows_by_endpoint: dict[str, list[dict[str, Any]]] = {
        endpoint: [] for endpoint in requested_endpoints
    }
    with torch.inference_mode():
        for batch_idx, batch in enumerate(iterator):
            x = batch["input"].to(device, non_blocking=non_blocking)
            y = batch["output"].to(device, non_blocking=non_blocking)
            mask = batch["output_mask"].to(device, non_blocking=non_blocking)
            B, source_T = x.shape[:2]
            raw_dt_b = v9c._broadcast_dt(batch["dt"], B, source_T, x.device, x.dtype)
            raw_dt_b = v9c._calibrate_dt(raw_dt_b)
            x, y, mask, dt_b = v9c._resample_to_operator_grid(x, y, mask, raw_dt_b, int(args.grid_points))

            if args.nibp_mode == "disabled":
                nibp_features = None
            else:
                nibp_features = v9a._nibp_features_from_batch(
                    batch,
                    device=x.device,
                    dtype=x.dtype,
                    require_all_valid=True,
                )

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    y_hat, fields, aux = model(x, dt_seconds=dt_b, nibp_features=nibp_features)
            else:
                y_hat, fields, aux = model(x, dt_seconds=dt_b, nibp_features=nibp_features)

            _assert_tau_parameterization(aux, batch_idx=batch_idx)
            for key in ("U_L", "U_mean", "Uscale", "wk"):
                if key not in aux:
                    raise KeyError(f"Model aux output is missing required tau-eval key {key!r}.")

            endpoint_tensors: dict[str, torch.Tensor] = {}
            for endpoint in requested_endpoints:
                if endpoint == "blend":
                    endpoint_tensors[endpoint] = y_hat
                    continue
                field_key = ABP_ENDPOINT_TENSOR_KEYS[endpoint]
                if field_key not in fields:
                    raise KeyError(
                        f"Model fields are missing endpoint {endpoint!r} tensor {field_key!r}."
                    )
                endpoint_tensors[endpoint] = fields[field_key]

            reference_bt: torch.Tensor | None = None
            reference_mask: torch.Tensor | None = None
            endpoint_metric_tensors: dict[str, torch.Tensor] = {}
            for endpoint, endpoint_tensor in endpoint_tensors.items():
                pred_bt = v9c._to_bt2d(endpoint_tensor).float()
                true_bt = v9c._to_bt2d(y).float()
                pred_bt, true_bt, endpoint_mask = v9c._align_bt(pred_bt, true_bt, mask)
                if reference_bt is None:
                    reference_bt = true_bt
                    reference_mask = endpoint_mask
                elif (
                    true_bt.shape != reference_bt.shape
                    or endpoint_mask.shape != reference_mask.shape
                ):
                    raise RuntimeError(
                        f"Batch {batch_idx} endpoint {endpoint!r} is not aligned to the exact "
                        "same reference waveform and mask as the other requested endpoints."
                    )
                endpoint_metric_tensors[endpoint] = _batched_abp_metrics(
                    pred_bt,
                    true_bt,
                    endpoint_mask,
                    batch_idx=batch_idx,
                    endpoint=endpoint,
                )
            if reference_bt is None or reference_mask is None:
                raise RuntimeError("No ABP endpoints were selected for evaluation.")
            endpoint_metric_stack = (
                torch.stack(
                    tuple(endpoint_metric_tensors[endpoint] for endpoint in requested_endpoints),
                    dim=1,
                )
                .detach()
                .cpu()
                .numpy()
            )
            endpoint_metric_arrays = {
                endpoint: endpoint_metric_stack[:, endpoint_index, :]
                for endpoint_index, endpoint in enumerate(requested_endpoints)
            }

            if bool(args.require_tau_targets):
                tau_obs = _tensor1d(
                    batch, "tau_obs", B, device, reference_bt.dtype, required=True
                )
                tau_obs_log = _tensor1d(
                    batch, "tau_obs_log", B, device, reference_bt.dtype, required=True
                )
                tau_obs_se = _tensor1d(
                    batch, "tau_obs_se", B, device, reference_bt.dtype, required=True
                )
                tau_weight = _tensor1d(
                    batch, "tau_weight", B, device, reference_bt.dtype, required=True
                )
                tau_valid = _bool1d(batch, "tau_valid", B, device, required=True)
                n_tau_beats = _tensor1d(
                    batch, "n_tau_beats", B, device, reference_bt.dtype, required=True
                )
                tau_fit_r2 = _tensor1d(
                    batch, "tau_fit_r2", B, device, reference_bt.dtype, required=True
                )
                for label, values in (
                    ("tau_obs", tau_obs),
                    ("tau_obs_log", tau_obs_log),
                    ("tau_obs_se", tau_obs_se),
                    ("tau_weight", tau_weight),
                    ("n_tau_beats", n_tau_beats),
                    ("tau_fit_r2", tau_fit_r2),
                ):
                    _assert_valid_labels_are_finite(
                        label,
                        values,
                        tau_valid,
                        batch_idx=batch_idx,
                    )
                invalid_valid_tau = tau_valid & (
                    (tau_obs <= 0.0) | (tau_obs_se <= 0.0) | (tau_weight <= 0.0)
                )
                if bool(invalid_valid_tau.any().item()):
                    bad = (
                        torch.nonzero(invalid_valid_tau, as_tuple=False)
                        .view(-1)
                        .detach()
                        .cpu()
                        .tolist()
                    )
                    raise RuntimeError(
                        f"Batch {batch_idx} marks tau targets valid but has non-positive "
                        f"tau/se/weight at rows {bad}."
                    )
                tau_valid_eval = (
                    tau_valid
                    & torch.isfinite(tau_obs)
                    & torch.isfinite(tau_obs_log)
                    & torch.isfinite(tau_obs_se)
                    & torch.isfinite(tau_weight)
                    & (tau_obs > 0.0)
                    & (tau_obs_se > 0.0)
                    & (tau_weight > 0.0)
                )
                tau_label_values = (
                    torch.stack(
                        (
                            tau_obs,
                            tau_obs_log,
                            tau_obs_se,
                            tau_weight,
                            n_tau_beats,
                            tau_fit_r2,
                        ),
                        dim=1,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                tau_bool_values = (
                    torch.stack((tau_valid, tau_valid_eval), dim=1).detach().cpu().numpy()
                )
            else:
                tau_label_values = np.full((B, 6), float("nan"), dtype=np.float32)
                tau_bool_values = np.zeros((B, 2), dtype=np.bool_)

            wk = aux["wk"]
            tau_pred = wk["tau"].view(-1).float()
            log_tau_pred = torch.log(tau_pred)
            Pv = wk["Pv"].view(-1).float()
            rho1 = wk["rho1"].view(-1).float()
            C_gauge = wk["C"].view(-1).float()
            R2_gauge = wk["R2"].view(-1).float()
            direct_alpha = fields["abp_blend_alpha"].reshape(()).float()

            U_L = aux["U_L"].float()
            U_mean = aux["U_mean"].view(-1).float()
            Uscale = aux["Uscale"].view(-1).float()
            dt_bt = dt_b.squeeze(-1).float()
            if bool((~torch.isfinite(dt_bt) | (dt_bt <= 0.0)).any().item()):
                bad = torch.nonzero(~torch.isfinite(dt_bt) | (dt_bt <= 0.0), as_tuple=False)[:8].detach().cpu().tolist()
                raise RuntimeError(f"Batch {batch_idx} has non-positive or non-finite sample intervals; examples={bad}")
            dt_sum = dt_bt.sum(dim=1)
            if bool((~torch.isfinite(dt_sum) | (dt_sum <= 0.0)).any().item()):
                bad = torch.nonzero(~torch.isfinite(dt_sum) | (dt_sum <= 0.0), as_tuple=False).view(-1).detach().cpu().tolist()
                raise RuntimeError(f"Batch {batch_idx} has invalid integrated duration at rows {bad}.")
            U_abs_mean = (U_L.abs() * dt_bt).sum(dim=1) / dt_sum
            U_p05, U_p50, U_p95 = torch.quantile(
                U_L,
                U_L.new_tensor((0.05, 0.50, 0.95)),
                dim=1,
            ).unbind(dim=0)
            predicted_state = {
                "tau_pred": tau_pred,
                "log_tau_pred": log_tau_pred,
                "Pv": Pv,
                "rho1": rho1,
                "C_gauge": C_gauge,
                "R2_gauge": R2_gauge,
                "direct_alpha": direct_alpha.reshape(1),
                "U_L": U_L,
                "U_mean": U_mean,
                "U_abs_mean": U_abs_mean,
                "U_p05": U_p05,
                "U_p50": U_p50,
                "U_p95": U_p95,
                "Uscale": Uscale,
            }
            state_names = tuple(predicted_state)
            finite_state = torch.stack(
                tuple(torch.isfinite(predicted_state[name]).all() for name in state_names)
            )
            if not bool(finite_state.all().item()):
                finite_state_cpu = finite_state.detach().cpu().numpy()
                nonfinite_state = [
                    name for name, finite in zip(state_names, finite_state_cpu) if not bool(finite)
                ]
                raise RuntimeError(
                    f"Batch {batch_idx} produced non-finite model state: {nonfinite_state}"
                )
            if bool((Uscale <= 0.0).any().item()):
                bad = torch.nonzero(Uscale <= 0.0, as_tuple=False).view(-1).detach().cpu().tolist()
                raise RuntimeError(f"Batch {batch_idx} produced non-positive Uscale at rows {bad}.")

            subject_ids = _as_list(batch.get("subject_id"), B, key="subject_id", required=True)
            record_ids = _as_list(batch.get("record_id"), B, key="record_id", required=True)
            hadm_ids = _as_list(batch.get("hadm_id"), B, key="hadm_id", required=True)
            clean_orders = _as_list(batch.get("clean_window_order"), B, key="clean_window_order", required=True)
            start_values = _as_list(batch.get("start"), B, key="start", required=True)
            end_values = _as_list(batch.get("end"), B, key="end", required=True)

            model_float_columns = (
                "tau_pred",
                "log_tau_pred",
                "U_mean",
                "U_abs_mean",
                "U_p05",
                "U_p50",
                "U_p95",
                "Uscale",
                "Pv_pred",
                "rho1_gauge",
                "C_gauge",
                "R2_gauge",
                "direct_alpha",
            )
            model_float_values = (
                torch.stack(
                    (
                        tau_pred,
                        log_tau_pred,
                        U_mean,
                        U_abs_mean,
                        U_p05,
                        U_p50,
                        U_p95,
                        Uscale,
                        Pv,
                        rho1,
                        C_gauge,
                        R2_gauge,
                        direct_alpha.expand(B),
                    ),
                    dim=1,
                )
                .detach()
                .cpu()
                .numpy()
            )

            for b in range(B):
                common_values = {
                    name: float(model_float_values[b, index])
                    for index, name in enumerate(model_float_columns)
                }
                for label_index, label in enumerate(
                    (
                        "tau_obs",
                        "tau_obs_log",
                        "tau_obs_se",
                        "tau_weight",
                        "n_tau_beats",
                        "tau_fit_r2",
                    )
                ):
                    common_values[label] = float(tau_label_values[b, label_index])
                tau_valid_b = bool(tau_bool_values[b, 0])
                tau_valid_eval_b = bool(tau_bool_values[b, 1])
                n_tau_beats_value = common_values["n_tau_beats"]
                common_row = {
                    "checkpoint": str(ckpt_path),
                    "checkpoint_sha256": checkpoint_sha256,
                    "checkpoint_state": args.state,
                    "architecture": TAU_CHECKPOINT_ARCHITECTURE,
                    "training_variant": TAU_CHECKPOINT_VARIANT,
                    "meta_csv": str(meta_csv),
                    "meta_csv_sha256": meta_csv_sha256,
                    "split": str(args.split),
                    "batch_idx": int(batch_idx),
                    "window_in_batch": int(b),
                    "subject_id": str(subject_ids[b]),
                    "record_id": str(record_ids[b]),
                    "hadm_id": str(hadm_ids[b]),
                    "start": start_values[b],
                    "end": end_values[b],
                    "clean_window_order": clean_orders[b],
                    "tau_pred": common_values["tau_pred"],
                    "log_tau_pred": common_values["log_tau_pred"],
                    "tau_obs": common_values["tau_obs"],
                    "tau_obs_log": common_values["tau_obs_log"],
                    "tau_obs_se": common_values["tau_obs_se"],
                    "tau_weight": common_values["tau_weight"],
                    "tau_valid_raw": tau_valid_b,
                    "tau_valid_eval": tau_valid_eval_b,
                    "tau_abs_err": abs(common_values["tau_pred"] - common_values["tau_obs"])
                    if tau_valid_eval_b
                    else float("nan"),
                    "tau_log_abs_err": abs(
                        common_values["log_tau_pred"] - common_values["tau_obs_log"]
                    )
                    if tau_valid_eval_b
                    else float("nan"),
                    "n_tau_beats": int(n_tau_beats_value)
                    if math.isfinite(n_tau_beats_value)
                    else 0,
                    "tau_fit_r2": common_values["tau_fit_r2"],
                    "U_mean": common_values["U_mean"],
                    "U_abs_mean": common_values["U_abs_mean"],
                    "U_p05": common_values["U_p05"],
                    "U_p50": common_values["U_p50"],
                    "U_p95": common_values["U_p95"],
                    "Uscale": common_values["Uscale"],
                    "Pv_pred": common_values["Pv_pred"],
                    "rho1_gauge": common_values["rho1_gauge"],
                    "C_gauge": common_values["C_gauge"],
                    "R2_gauge": common_values["R2_gauge"],
                    "direct_alpha": common_values["direct_alpha"],
                }
                for endpoint in requested_endpoints:
                    endpoint_row = dict(common_row)
                    endpoint_row["abp_endpoint"] = endpoint
                    endpoint_row.update(
                        {
                            column: float(endpoint_metric_arrays[endpoint][b, index])
                            for index, column in enumerate(ABP_BATCH_METRIC_COLUMNS)
                        }
                    )
                    rows_by_endpoint[endpoint].append(endpoint_row)

            if batch_idx % 25 == 0:
                evaluated = len(rows_by_endpoint[requested_endpoints[0]])
                print(
                    f"[evaluate_v9_tauA] batch={batch_idx} windows={evaluated} "
                    f"endpoints={','.join(requested_endpoints)}"
                )

    n_input_windows = int(batch_stats["n_input_windows"])
    n_excluded_invalid_nibp = int(batch_stats["n_excluded_invalid_nibp"])
    expected_windows = n_input_windows - n_excluded_invalid_nibp
    observed_windows = len(rows_by_endpoint[requested_endpoints[0]])
    if observed_windows != expected_windows:
        raise RuntimeError(
            "Evaluation cohort accounting failed: "
            f"input={n_input_windows}, excluded_invalid_nibp={n_excluded_invalid_nibp}, "
            f"expected={expected_windows}, observed={observed_windows}."
        )
    print(
        "[evaluate_v9_tauA] batching "
        f"raw_batches={batch_stats['n_raw_batches']} "
        f"model_forward_batches={batch_stats['n_model_batches']} "
        f"input_windows={n_input_windows} "
        f"excluded_invalid_nibp={n_excluded_invalid_nibp}"
    )

    window_frames: dict[str, pd.DataFrame] = {}
    patient_frames: dict[str, pd.DataFrame] = {}
    summaries: dict[str, dict[str, Any]] = {}
    reference_keys: pd.DataFrame | None = None
    cohort_sha256: str | None = None
    for endpoint in requested_endpoints:
        window_df = pd.DataFrame(rows_by_endpoint[endpoint])
        if window_df.empty:
            raise RuntimeError(
                f"Endpoint {endpoint!r} produced zero windows; check --meta_csv, "
                "--max_steps, and --nibp_mode."
            )
        keys = _cohort_key_frame(window_df, endpoint=endpoint)
        if reference_keys is None:
            reference_keys = keys
            cohort_sha256 = _cohort_sha256(keys)
        else:
            try:
                pd.testing.assert_frame_equal(
                    keys,
                    reference_keys,
                    check_dtype=True,
                    check_exact=True,
                )
            except AssertionError as exc:
                raise RuntimeError(
                    f"Endpoint {endpoint!r} does not use the exact same ordered cohort as "
                    "the first paired endpoint."
                ) from exc

        patient_df = _patient_aggregate(window_df)
        summary = _evaluation_summary(
            window_df,
            endpoint=endpoint,
            args=args,
            ckpt_path=ckpt_path,
            checkpoint_sha256=checkpoint_sha256,
            meta_csv=meta_csv,
            meta_csv_sha256=meta_csv_sha256,
            dt_units=dt_units,
            n_input_windows=n_input_windows,
            n_excluded_invalid_nibp=n_excluded_invalid_nibp,
            num_workers=num_workers,
            n_raw_batches=int(batch_stats["n_raw_batches"]),
            n_model_batches=int(batch_stats["n_model_batches"]),
            raw_loader_pin_memory=raw_loader_pin_memory,
            model_batch_pin_memory=model_batch_pin_memory,
            paired_inference=len(requested_endpoints) > 1,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        endpoint_dir = out_dir if len(requested_endpoints) == 1 else out_dir / endpoint
        window_path = endpoint_dir / "window_metrics.csv"
        patient_path = endpoint_dir / "patient_metrics.csv"
        summary_path = endpoint_dir / "summary.json"
        window_df.to_csv(window_path, index=False)
        patient_df.to_csv(patient_path, index=False)
        summary_path.write_text(
            json.dumps(_json_clean(summary), indent=2) + "\n",
            encoding="utf-8",
        )
        window_frames[endpoint] = window_df
        patient_frames[endpoint] = patient_df
        summaries[endpoint] = summary
        print(f"[evaluate_v9_tauA] wrote {window_path}")
        print(f"[evaluate_v9_tauA] wrote {patient_path}")
        print(f"[evaluate_v9_tauA] wrote {summary_path}")
        print(
            "[evaluate_v9_tauA] "
            f"endpoint={endpoint} "
            f"ABP_MAE={summary['abp']['mae_window_mean']:.3f} "
            f"ABP_RMSE={summary['abp']['rmse_window_mean']:.3f} "
            f"ABP_r={summary['abp']['corr_window_mean']:.3f} "
            f"MAP_MAE={summary['abp']['map_mae']:.3f}"
        )

    if len(requested_endpoints) > 1:
        if reference_keys is None or cohort_sha256 is None:
            raise RuntimeError("Paired ABP evaluation did not produce a cohort identity.")
        reference_patient = patient_frames[requested_endpoints[0]].loc[
            :, ["subject_id", "n_windows", "n_tau"]
        ].reset_index(drop=True)
        for endpoint in requested_endpoints[1:]:
            patient_identity = patient_frames[endpoint].loc[
                :, ["subject_id", "n_windows", "n_tau"]
            ].reset_index(drop=True)
            try:
                pd.testing.assert_frame_equal(
                    patient_identity,
                    reference_patient,
                    check_dtype=True,
                    check_exact=True,
                )
            except AssertionError as exc:
                raise RuntimeError(
                    f"Endpoint {endpoint!r} patient aggregation differs from the paired cohort."
                ) from exc

        branch_rows: list[dict[str, Any]] = []
        for endpoint in requested_endpoints:
            abp = summaries[endpoint]["abp"]
            row: dict[str, Any] = {
                "endpoint": endpoint,
                "n_windows": summaries[endpoint]["n_windows"],
                "n_patients": summaries[endpoint]["n_patients"],
                "waveform_mae_window_mean": abp["mae_window_mean"],
                "waveform_rmse_window_mean": abp["rmse_window_mean"],
                "waveform_bias_window_mean": abp["bias_window_mean"],
                "waveform_pearson_r_window_mean": abp["corr_window_mean"],
            }
            for measure in ("sbp", "dbp", "map", "pp"):
                for metric in ("mae", "rmse", "bias", "pearson", "spearman"):
                    row[f"{measure}_{metric}"] = abp[measure][metric]
            branch_rows.append(row)
        branch_metrics = pd.DataFrame(branch_rows)
        branch_metrics_path = out_dir / "branch_metrics.csv"
        branch_metrics.to_csv(branch_metrics_path, index=False)

        paired_summary = {
            "protocol_id": "v9a_direct_physics_paired_evaluation_v1",
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_state": str(args.state),
            "architecture": TAU_CHECKPOINT_ARCHITECTURE,
            "training_variant": TAU_CHECKPOINT_VARIANT,
            "meta_csv": str(meta_csv),
            "meta_csv_sha256": meta_csv_sha256,
            "split": str(args.split),
            "nibp_mode": str(args.nibp_mode),
            "require_tau_targets": bool(args.require_tau_targets),
            "max_steps": int(args.max_steps),
            "endpoints": list(requested_endpoints),
            "single_model_forward_per_batch": True,
            "shared_ordered_cohort": True,
            "runtime": summaries[requested_endpoints[0]]["runtime"],
            "cohort_key_columns": list(COHORT_KEY_COLUMNS),
            "cohort_sha256": cohort_sha256,
            "n_input_windows": int(n_input_windows),
            "n_excluded_invalid_nibp": int(n_excluded_invalid_nibp),
            "n_windows": int(len(reference_keys)),
            "n_patients": int(reference_keys["subject_id"].nunique()),
            "batch_size": int(args.batch_size),
            "num_workers": int(num_workers),
            "raw_dataloader_batches": int(batch_stats["n_raw_batches"]),
            "model_forward_batches": int(batch_stats["n_model_batches"]),
            "branches": {
                endpoint: {
                    "abp": summaries[endpoint]["abp"],
                    "window_metrics": {
                        "path": str((out_dir / endpoint / "window_metrics.csv").resolve()),
                        "sha256": _sha256_file(out_dir / endpoint / "window_metrics.csv"),
                    },
                    "patient_metrics": {
                        "path": str((out_dir / endpoint / "patient_metrics.csv").resolve()),
                        "sha256": _sha256_file(out_dir / endpoint / "patient_metrics.csv"),
                    },
                    "summary": {
                        "path": str((out_dir / endpoint / "summary.json").resolve()),
                        "sha256": _sha256_file(out_dir / endpoint / "summary.json"),
                    },
                }
                for endpoint in requested_endpoints
            },
            "branch_metrics": {
                "path": str(branch_metrics_path.resolve()),
                "sha256": _sha256_file(branch_metrics_path),
            },
        }
        paired_summary_path = out_dir / "paired_summary.json"
        paired_summary_path.write_text(
            json.dumps(_json_clean(paired_summary), indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[evaluate_v9_tauA] wrote {branch_metrics_path}")
        print(f"[evaluate_v9_tauA] wrote {paired_summary_path}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
