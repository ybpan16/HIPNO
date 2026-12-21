#!/usr/bin/env python3
from __future__ import annotations

import inspect
import os, math, random
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
from itertools import islice

TAU_MIN_SEC = 0.10
TAU_MAX_SEC = 4.00

# =============================================================
# Environment helpers
# =============================================================

def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int_list(name: str, default):
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return list(default)
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def seed_everything(seed: int, deterministic: bool = False):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# =============================================================
# Runtime / optimiser configuration
# =============================================================
 
def configure_gpu_runtime(device):
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(
            os.getenv("PINN_MATMUL_PRECISION", "high").strip() or "high"
        )
    if device.type != "cuda":
        return
    if _env_bool("PINN_TF32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if _env_bool("PINN_CUDNN_BENCHMARK", True):
        torch.backends.cudnn.benchmark = True


def resolve_amp_dtype(device) -> torch.dtype:
    """BF16 on Hopper/Ampere+ (better dynamic range, less overflow risk than FP16)."""
    if device.type != "cuda":
        return torch.float16
    override = os.getenv("PINN_AMP_DTYPE", "").strip().lower()
    if override in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if override in {"fp16", "float16"}:
        return torch.float16
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def build_fused_optimizer(model, lr: float, weight_decay: float, device):
    opt_kwargs = {"lr": lr, "weight_decay": weight_decay}
    adamw_params = inspect.signature(torch.optim.AdamW).parameters
    if (
        device.type == "cuda" 
        and _env_bool("PINN_FUSED_ADAMW", True) 
        and ("fused" in adamw_params)
    ):
        opt_kwargs["fused"] = True
    return torch.optim.AdamW(model.parameters(), **opt_kwargs)


def optional_compile_model(model, device):
    # Auto-enable on Hopper (sm_90+) unless explicitly disabled
    auto_compile = False
    if device.type == "cuda" and hasattr(torch, "compile"):
        try:
            cc = torch.cuda.get_device_capability(device)
            if cc[0] >= 9:  # Hopper or newer
                auto_compile = True
        except Exception:
            pass
    enabled = _env_bool("PINN_COMPILE", auto_compile)
    if not enabled:
        return model
    if device.type != "cuda":
        raise RuntimeError("PINN_COMPILE=1 requires a CUDA device.")
    if not hasattr(torch, "compile"):
        raise RuntimeError("PINN_COMPILE=1 requires torch.compile support.")
    compile_mode = os.getenv("PINN_COMPILE_MODE", "reduce-overhead").strip() or "reduce-overhead"
    print(f"[training_v4] torch.compile enabled, mode={compile_mode}")
    return torch.compile(model, mode=compile_mode)


def _unwrap_compiled_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def export_model_state_dict(model: nn.Module) -> dict:
    return _unwrap_compiled_model(model).state_dict()


def export_ema_state_dict(ema) -> dict | None:
    if ema is None:
        return None
    out = {}
    for key, value in ema.state_dict().items():
        clean_key = key[len("_orig_mod."):] if key.startswith("_orig_mod.") else key
        out[clean_key] = value
    return out


def checkpoint_history(history: dict) -> dict:
    return {
        k: v for k, v in history.items()
        if k not in {"best_model_state", "best_ema_state"}
    }


def dataloader_worker_context():
    context = os.getenv("PINN_MP_CONTEXT", "spawn").strip().lower()
    return context or "spawn"


def detect_unified_memory(device: torch.device | None = None) -> bool:
    """Detect whether CPU and accelerator share unified memory.

    On unified-memory systems, pin_memory is useless (already coherent),
    each DataLoader worker process consumes the same memory pool, and
    non_blocking host/device transfers do not hide PCIe latency.
    """
    if device is not None and torch.device(device).type == "mps":
        return True
    override = os.getenv("PINN_UNIFIED_MEMORY", "").strip().lower()
    if override in {"1", "true", "yes"}:
        return True
    if override in {"0", "false", "no"}:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties(0)
        name = props.name.lower()
        # Grace Hopper Superchip, DGX Spark, Jetson, other integrated GPU
        if any(tag in name for tag in ("gh200", "gh100", "grace", "orin", "tegra")):
            return True
        if hasattr(props, "is_integrated") and props.is_integrated:
            return True
    except Exception:
        pass
    return False


def resolve_dataloader_config(device: torch.device) -> dict:
    """Return optimal DataLoader kwargs for the detected memory architecture.

    On unified-memory systems (DGX Spark):
      - pin_memory=False (coherent memory makes pinning useless and wasteful)
      - num_workers=2 (each worker fork costs ~800MB of shared address space)
      - smaller shuffle buffer (buffer lives in the same memory pool as GPU)
      - prefetch_factor=2 (light prefetch, no PCIe bottleneck to hide)
      - non_blocking=False (no async DMA needed)

    On discrete-GPU systems:
      - pin_memory=True (enables async host-to-device DMA)
      - num_workers=4 (CPU memory is independent, workers are cheap)
      - prefetch_factor=2
    """
    unified = detect_unified_memory(device)
    default_workers = min(4, os.cpu_count() or 1)

    if unified:
        cfg = {
            "unified_memory": True,
            "num_workers": _env_int("PINN_NUM_WORKERS", 2),
            "pin_memory": _env_bool("PINN_PIN_MEMORY", False),
            "persistent_workers": True,
            "prefetch_factor": _env_int("PINN_PREFETCH_FACTOR", 2),
            "shuffle_buffer": _env_int("PINN_BUFFER_SIZE", 64),
            "eval_buffer": _env_int("PINN_EVAL_BUFFER_SIZE", 1),
            "non_blocking": False,
        }
    else:
        cfg = {
            "unified_memory": False,
            "num_workers": _env_int("PINN_NUM_WORKERS", default_workers),
            "pin_memory": _env_bool("PINN_PIN_MEMORY", device.type == "cuda"),
            "persistent_workers": True,
            "prefetch_factor": _env_int("PINN_PREFETCH_FACTOR", 2),
            "shuffle_buffer": _env_int("PINN_BUFFER_SIZE", 128),
            "eval_buffer": _env_int("PINN_EVAL_BUFFER_SIZE", 1),
            "non_blocking": True,
        }

    if cfg["num_workers"] <= 0:
        cfg["persistent_workers"] = False
        cfg["prefetch_factor"] = None

    return cfg



# =============================================================
# Config / Path resolution
# =============================================================

_VITALDB_ROOT = Path(os.getenv("VITALDB_DATA_ROOT") or Path(__file__).resolve().parents[3] / "data/vitaldb")
DEFAULT_DATA_ROOT = str(_VITALDB_ROOT / "materialized_vitaldb_kfold")
DEFAULT_SELECTED_WINDOWS_CSV = str(
    _VITALDB_ROOT / "split_vitaldb_kfold" / ("fold_" + (os.getenv("PINN_FOLD_INDEX") or "0")) / "selected_windows.csv"
)


def _data_root() -> str:
    return os.getenv("PINN_DATA_ROOT", DEFAULT_DATA_ROOT).strip() or DEFAULT_DATA_ROOT


def _fold_dir_name() -> str:
    explicit = os.getenv("PINN_FOLD_DIR", "").strip()
    if explicit:
        return explicit
    raw = os.getenv("PINN_FOLD_INDEX", os.getenv("PINN_FOLD_ID", "")).strip()
    if not raw:
        return ""
    idx = int(raw)
    if idx < 0:
        raise ValueError("PINN_FOLD_INDEX/PINN_FOLD_ID must be non-negative.")
    return f"fold_{idx:03d}"


def _default_meta_csv(split: str) -> str:
    fold_dir = _fold_dir_name()
    if fold_dir:
        return os.path.join(_data_root(), "meta", fold_dir, f"{split}_meta.csv")
    return os.path.join(_data_root(), "meta", f"{split}_meta.csv")


def _default_materialized_windows_manifest() -> str:
    fold_dir = _fold_dir_name()
    if fold_dir:
        return os.path.join(_data_root(), fold_dir, "materialized_windows_manifest.csv")
    return os.path.join(_data_root(), "materialized_windows_manifest.csv")

def resolve_train_mode() -> str:
    """Return the supported training mode for training_v4."""
    mode = os.getenv("PINN_TRAIN_MODE", "standard").strip().lower()
    if mode != "standard":
        raise ValueError(
            "PINN_TRAIN_MODE must be 'standard', "
            f"got {mode!r}."
        )
    return mode


def _resolve_meta_csv(split: str) -> str:
    split_key = split.strip().lower()
    if split_key not in {"training", "validation", "testing"}:
        raise ValueError(f"Unsupported metadata split {split!r}.")
    env_candidates = [
        os.getenv(f"PINN_{split_key.upper()}_META_CSV", "").strip(),
    ]
    if split_key == "training":
        env_candidates.extend([
            os.getenv("PINN_TRAIN_META_CSV", "").strip(),
            os.getenv("PINN_META_CSV", "").strip(),
        ])
    elif split_key == "validation":
        env_candidates.extend([
            os.getenv("PINN_VAL_META_CSV", "").strip(),
            os.getenv("PINN_EVAL_META_CSV", "").strip(),
        ])
    elif split_key == "testing":
        env_candidates.extend([
            os.getenv("PINN_TEST_META_CSV", "").strip(),
            os.getenv("PINN_EVAL_META_CSV", "").strip(),
        ])
    explicit_candidates = [path for path in env_candidates if path]
    for path in explicit_candidates:
        if materialized_training_data_exist(path):
            return path
    if explicit_candidates:
        raise FileNotFoundError(
            f"Explicit materialized {split_key} metadata CSV was provided but is not usable: "
            f"{explicit_candidates}. Expected a vitaldb_clean.py materialize metadata CSV "
            "with existing parquet shards."
        )

    default_candidate = _default_meta_csv(split_key)
    if materialized_training_data_exist(default_candidate):
        return default_candidate

    raise FileNotFoundError(
        f"Could not find a usable materialized {split_key} metadata CSV. Set "
        f"PINN_{split_key.upper()}_META_CSV to a vitaldb_clean.py materialize "
        "metadata CSV with columns parquet, fs, n_selected_windows, and n_rows, "
        "whose shard paths exist on this machine."
    )


def _resolve_omr_csv() -> str:
    candidates = [
        os.getenv("PINN_OMR_CSV", "").strip(),
        "./WaveformSample_selected/vitaldb/0.1.0/converted/omr.csv",
        "./WaveformSample_selected/physionet.org/files/mimic4wdb/0.1.0/converted/omr.csv",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Could not find an omr.csv file. Set PINN_OMR_CSV "
        "to the correct path for this machine."
    )

def materialized_training_data_exist(meta_csv: str, sample_rows: int = 3) -> bool:
    if not meta_csv or not os.path.exists(meta_csv):
        return False
    try:
        df = pd.read_csv(meta_csv, nrows=sample_rows)
    except Exception:
        return False
    required = {"parquet", "fs", "n_selected_windows", "n_rows"}
    if df.empty or not required.issubset(df.columns):
        return False
    meta_dir = os.path.dirname(os.path.abspath(meta_csv))
    sample_paths = [p for p in df["parquet"].tolist() if isinstance(p, str) and p.strip()]
    if not sample_paths:
        return False
    resolved = [
        p if os.path.isabs(p) else os.path.abspath(os.path.join(meta_dir, p))
        for p in sample_paths[:sample_rows]
    ]
    return all(os.path.exists(p) for p in resolved)





# =============================================================
# Tensor / batch / dt helpers
# =============================================================

def _broadcast_dt(dt, B, T, device, dtype):
    if not isinstance(dt, torch.Tensor):
        dt = torch.tensor(dt, device=device, dtype=dtype)
    dt = dt.to(device=device, dtype=dtype)

    if dt.ndim == 0:
        dt = dt.view(1, 1, 1).expand(B, T, 1)
    elif dt.ndim == 1:
        if dt.shape[0] != B:
            raise RuntimeError(f"dt len {len(dt)} != B={B}")
        dt = dt.view(B, 1, 1).expand(B, T, 1)
    elif dt.ndim == 2:
        if dt.shape == (B, 1):
            dt = dt.view(B, 1, 1).expand(B, T, 1)
        elif dt.shape == (B, T):
            dt = dt.unsqueeze(-1)
        else:
            raise RuntimeError("2D dt must be [B,1] or [B,T]")
    elif dt.ndim == 3:
        if dt.shape != (B, T, 1):
            raise RuntimeError("3D dt must be [B,T,1]")
    else:
        raise RuntimeError(f"Unsupported dt.ndim={dt.ndim}")
    return dt


def _calibrate_dt(dt_tensor):
    raw_unit = os.getenv("PINN_DT_UNITS")
    if raw_unit is None or raw_unit.strip() == "":
        raise RuntimeError(
            "training_v4 requires explicit PINN_DT_UNITS=seconds or PINN_DT_UNITS=hz. "
            "Use hz only when batch['dt'] contains a sampling rate such as 250; "
            "use seconds when batch['dt'] contains a sample interval such as 0.004."
        )
    unit = raw_unit.strip().lower()
    torch._assert((dt_tensor > 0).all(), "dt must be positive.")
    if unit in {"seconds", "second", "sec", "s"}:
        return dt_tensor
    if unit in {"hz", "frequency", "freq", "sample_rate", "sampling_rate"}:
        return 1.0 / dt_tensor
    raise ValueError("PINN_DT_UNITS must be 'seconds' or 'hz'.")


def _as_bt(dt_seconds, B, T, device, dtype):
    dt = _broadcast_dt(dt_seconds, B, T, device, dtype).squeeze(-1)
    dt = _calibrate_dt(dt)
    return dt


def _to_bt2d(x):
    if isinstance(x, torch.Tensor) and x.ndim == 3 and x.size(-1) == 1:
        return x.squeeze(-1)
    return x


def _align_bt(pred_bt, targ_bt, mask_bt):
    B, T = pred_bt.shape[0], pred_bt.shape[1]

    def fix(a, name):
        if a.shape == (B, T):
            return a
        if a.shape == (T, B):
            return a.transpose(0, 1).contiguous()
        raise RuntimeError(f"{name} bad shape {tuple(a.shape)}; expected [B,T]=({B},{T}) or [T,B].")

    pred_bt = fix(pred_bt, "pred")
    targ_bt = fix(targ_bt, "targ")

    if mask_bt.ndim == 3 and mask_bt.size(-1) == 1:
        mask_bt = mask_bt.squeeze(-1)
    if mask_bt.ndim != 2:
        raise RuntimeError(f"mask must be 2D (or [B,T,1]), got {mask_bt.ndim}D shape={tuple(mask_bt.shape)}")
    mask_bt = fix(mask_bt, "mask")
    return pred_bt, targ_bt, mask_bt


def _downsample_lowpass_1d(x_bct: torch.Tensor, target_T: int) -> torch.Tensor:
    """Windowed-sinc anti-aliasing filter for temporal downsampling.

    Linear interpolation alone is not a decimator.  For source_T > target_T this
    applies the standard signal-processing operation before resampling: low-pass
    the source at the target-grid Nyquist frequency, then interpolate.
    """
    source_T = int(x_bct.shape[-1])
    target_T = int(target_T)
    if source_T <= target_T:
        return x_bct
    ratio = float(source_T - 1) / float(target_T - 1)
    cutoff = 0.5 / ratio
    kernel_size = int(math.ceil(12.0 * ratio))
    if kernel_size % 2 == 0:
        kernel_size += 1
    max_odd = source_T if source_T % 2 == 1 else source_T - 1
    kernel_size = min(kernel_size, max_odd)
    work_dtype = torch.float64 if x_bct.dtype == torch.float64 else torch.float32
    device = x_bct.device
    half = (kernel_size - 1) / 2.0
    n = torch.arange(kernel_size, device=device, dtype=work_dtype) - half
    kernel = 2.0 * cutoff * torch.sinc(2.0 * cutoff * n)
    kernel = kernel * torch.hann_window(kernel_size, periodic=False, device=device, dtype=work_dtype)
    kernel = kernel / kernel.sum()

    channels = int(x_bct.shape[1])
    weight = kernel.view(1, 1, kernel_size).expand(channels, 1, kernel_size).contiguous()
    pad = kernel_size // 2
    y = F.conv1d(F.pad(x_bct.to(dtype=work_dtype), (pad, pad), mode="reflect"), weight, groups=channels)
    return y.to(dtype=x_bct.dtype)


def _resample_time_tensor(x: torch.Tensor, target_T: int) -> torch.Tensor:
    if target_T <= 1:
        raise ValueError("target_T must be greater than 1.")
    if x.shape[1] == target_T:
        return x
    if x.ndim == 2:
        y = F.interpolate(
            _downsample_lowpass_1d(x.unsqueeze(1), target_T),
            size=target_T,
            mode="linear",
            align_corners=True,
        )
        return y.squeeze(1)
    if x.ndim == 3:
        y = F.interpolate(
            _downsample_lowpass_1d(x.transpose(1, 2), target_T),
            size=target_T,
            mode="linear",
            align_corners=True,
        )
        return y.transpose(1, 2).contiguous()
    raise RuntimeError(f"Cannot resample tensor with shape {tuple(x.shape)}.")

def _resample_time_mask(mask: torch.Tensor, target_T: int) -> torch.Tensor:
    mask_bt = _to_bt2d(mask)
    if mask_bt.shape[1] == target_T:
        return mask_bt.bool()
    m = F.interpolate(
        mask_bt.float().unsqueeze(1),
        size=target_T,
        mode="linear",
        align_corners=True,
    ).squeeze(1)
    return m >= 0.999


def _resample_to_operator_grid(x, y, mask, dt_b, target_T: int):
    B, source_T = x.shape[0], x.shape[1]
    if target_T <= 1:
        raise ValueError("operator time grid must contain at least two points.")
    if source_T == target_T:
        return x, y, mask, dt_b

    x_r = _resample_time_tensor(x, target_T)
    y_r = _resample_time_tensor(y, target_T)
    mask_r = _resample_time_mask(mask, target_T)

    dt_bt = dt_b.squeeze(-1)
    torch._assert((dt_bt > 0).all(), "Operator-grid resampling requires positive dt.")
    if source_T > 1:
        source_span = dt_bt[:, 1:].sum(dim=1, keepdim=True)
    else:
        source_span = dt_bt[:, :1]
    dt_step = source_span / float(target_T - 1)
    dt_r = dt_step.view(B, 1, 1).expand(B, target_T, 1)
    return x_r, y_r, mask_r, dt_r


def _assert_operator_grid_dt_consistency(raw_dt_b: torch.Tensor, operator_dt_b: torch.Tensor, source_T: int, target_T: int):
    torch._assert(operator_dt_b.ndim == 3 and operator_dt_b.shape[-1] == 1, "Operator dt must have shape [B,T,1].")
    torch._assert(operator_dt_b.shape[1] == int(target_T), "Operator dt length does not match the resampled signal length.")
    torch._assert((operator_dt_b > 0).all(), "Operator-grid dt must be strictly positive.")
    if int(source_T) == int(target_T):
        torch._assert(raw_dt_b.shape == operator_dt_b.shape, "Unresampled operator dt must match raw dt shape.")
        return

    raw_dt_bt = raw_dt_b.squeeze(-1)
    op_dt_bt = operator_dt_b.squeeze(-1)
    if int(source_T) > 1:
        raw_span = raw_dt_bt[:, 1:].sum(dim=1)
    else:
        raw_span = raw_dt_bt[:, 0]
    if int(target_T) > 1:
        op_span = op_dt_bt[:, 1:].sum(dim=1)
    else:
        op_span = op_dt_bt[:, 0]
    tol = raw_span.abs().clamp_min(1e-6) * 1e-4 + 1e-6
    torch._assert(((op_span - raw_span).abs() <= tol).all(), "Resampled operator dt does not preserve the raw time span.")


def _rescale_indices_to_length(indices, source_T: int, target_T: int) -> list[int]:
    if indices is None:
        return []
    if isinstance(indices, torch.Tensor):
        indices = indices.detach().cpu().view(-1).tolist()
    source_T = int(source_T)
    target_T = int(target_T)
    if source_T <= 1 or target_T <= 1:
        return []
    scale = float(target_T - 1) / float(source_T - 1)
    out = []
    for idx in indices:
        p = int(idx)
        if 0 <= p < source_T:
            q = int(round(float(p) * scale))
            if 0 <= q < target_T:
                out.append(q)
    return sorted(set(out))


def _beat_bounds_from_local_peaks(r_peaks_local: list[list[int]], T: int) -> list[list[tuple[int, int]]]:
    out = []
    for peaks in r_peaks_local:
        clean = sorted(set(int(p) for p in peaks if 0 <= int(p) < T))
        out.append([(clean[k], clean[k + 1]) for k in range(len(clean) - 1) if clean[k + 1] > clean[k]])
    return out


def _masked_mean_std(y_bt, mask_bt, eps=1e-6):
    w = mask_bt.float()
    wsum = w.sum(dim=1, keepdim=True).clamp_min(eps)
    mean = (y_bt * w).sum(dim=1, keepdim=True) / wsum
    var = ((y_bt - mean).pow(2) * w).sum(dim=1, keepdim=True) / wsum
    return mean, torch.sqrt(var + eps)


def masked_mse(pred, target, mask, eps=1e-8):
    w = mask.float()
    return ((pred - target).pow(2) * w).sum() / (w.sum() + eps)


def masked_huber(pred, target, mask, delta=1.0, eps=1e-8):
    w = mask.float()
    loss = F.huber_loss(pred, target, delta=delta, reduction="none")
    return (loss * w).sum() / (w.sum() + eps)


def mean_flow(Q_bt, dt_bt, mask_bt=None, eps=1e-8):
    if mask_bt is None:
        w = torch.ones_like(Q_bt)
    else:
        w = mask_bt.float()
    num = (Q_bt * dt_bt * w).sum(dim=1)
    den = (dt_bt * w).sum(dim=1).clamp_min(eps)
    return num / den


def corr_loss(pred_bt, targ_bt, mask_bt, eps=1e-8):
    w = mask_bt.float()
    wsum = w.sum(dim=1, keepdim=True).clamp_min(eps)
    pm = (pred_bt * w).sum(dim=1, keepdim=True) / wsum
    tm = (targ_bt * w).sum(dim=1, keepdim=True) / wsum
    pz = (pred_bt - pm) * w
    tz = (targ_bt - tm) * w
    cov = (pz * tz).sum(dim=1, keepdim=True) / wsum
    psd = torch.sqrt(((pz**2).sum(dim=1, keepdim=True) / wsum) + eps)
    tsd = torch.sqrt(((tz**2).sum(dim=1, keepdim=True) / wsum) + eps)
    corr = (cov / (psd * tsd)).clamp(-1, 1)
    valid = (psd.squeeze(-1) > 1e-4) & (tsd.squeeze(-1) > 1e-4)
    if valid.any():
        return (1 - corr.squeeze(-1)[valid]).mean()
    return pred_bt.new_tensor(0.0)


def l2_second_derivative_time(x_bt, dt_bt, mask_bt=None, eps=1e-8):
    """
    Nonuniform-dt smoothness penalty aligned with classic second-difference scale.

    For uniform dt=h, this approximates (x[t+1] - 2x[t] + x[t-1]), not x''.
    That keeps loss magnitudes comparable across versions and avoids dt-driven blow-ups.
    """
    _, T = x_bt.shape
    if T < 3:
        return x_bt.new_tensor(0.0)
    torch._assert((dt_bt > 0).all(), "Second-derivative smoothness requires positive dt.")

    t_bt = torch.cumsum(dt_bt, dim=1)
    t_bt = t_bt - t_bt[:, :1]
    h_prev = t_bt[:, 1:-1] - t_bt[:, :-2]
    h_next = t_bt[:, 2:] - t_bt[:, 1:-1]

    slope_prev = (x_bt[:, 1:-1] - x_bt[:, :-2]) / h_prev
    slope_next = (x_bt[:, 2:] - x_bt[:, 1:-1]) / h_next
    x_ddot = (2.0 / (h_prev + h_next)) * (slope_next - slope_prev)
    h_mid = 0.5 * (h_prev + h_next)
    d2 = x_ddot * (h_mid * h_mid)

    if mask_bt is None:
        return d2.pow(2).mean()
    w = (mask_bt[:, 2:] & mask_bt[:, 1:-1] & mask_bt[:, :-2]).float()
    return (d2.pow(2) * w).sum() / (w.sum() + eps)


def extract_window_starts(batch: dict, B: int) -> list[int]:
    """Extract per-sample window-start indices from the batch dict."""
    starts = batch.get("start", [0] * B)
    if isinstance(starts, torch.Tensor):
        starts = starts.detach().cpu().tolist()
    elif not isinstance(starts, (list, tuple)):
        starts = [starts] * B
    return (list(starts) + [0] * B)[:B]


def extract_r_peaks_per_sample(batch: dict, B: int) -> list:
    r_peaks_list = batch.get("r_peaks", [None] * B)
    if r_peaks_list is None:
        r_peaks_list = [None] * B
    return (list(r_peaks_list) + [None] * B)[:B]


def extract_beat_bounds(batch, B, T, starts_list=None, r_peaks_list=None):
    beat_bounds = batch.get("beat_bounds", None)
    if beat_bounds is not None:
        out = []
        for b in range(B):
            seq = beat_bounds[b] if b < len(beat_bounds) else []
            local = []
            for item in seq:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    continue
                a, c = int(item[0]), int(item[1])
                if 0 <= a < c <= T:
                    local.append((a, c))
            out.append(local)
        return out

    starts = starts_list if starts_list is not None else extract_window_starts(batch, B)
    peaks_list = r_peaks_list if r_peaks_list is not None else extract_r_peaks_per_sample(batch, B)
    out = []
    for b in range(B):
        peaks = _normalize_rpeaks_to_window(peaks_list[b], start=starts[b], T=T)
        out.append([(peaks[k], peaks[k + 1]) for k in range(len(peaks) - 1) if peaks[k + 1] > peaks[k]])
    return out


def _resolve_phase_targets(batch, B, T, device, starts_list=None, r_peaks_list=None):
    phase_ref = batch.get("phase_ref", None)
    phase_mask = batch.get("phase_mask", None)
    if torch.is_tensor(phase_ref) and torch.is_tensor(phase_mask):
        return phase_ref.to(device=device), phase_mask.to(device=device)
    starts = starts_list if starts_list is not None else extract_window_starts(batch, B)
    peaks_list = r_peaks_list if r_peaks_list is not None else extract_r_peaks_per_sample(batch, B)
    return build_phase_ref_from_rpeaks(B, T, peaks_list, device=device, starts_list=starts)



# ============================================================
# EMA helper
# ============================================================
class ModelEMA:
    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, p in model.named_parameters():
            self.shadow[name] = p.data.clone()

    @torch.no_grad()
    def update(self, model):
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)

    def apply(self, model):
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = p.data.clone()
                p.data.copy_(self.shadow[name])

    def restore(self, model):
        for name, p in model.named_parameters():
            if name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}



# ============================================================
# Scheduler 
# ============================================================
def build_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=0.01):
    warmup_steps = max(warmup_steps, 0)
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return max(min_lr_ratio, current_step / max(1, warmup_steps))
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _canonical_param_name(name: str) -> str:
    return name[len("_orig_mod."):] if name.startswith("_orig_mod.") else name


def _is_phase_param(name: str) -> bool:
    return "phase_net" in _canonical_param_name(name)


def _is_waveform_param(name: str) -> bool:
    name = _canonical_param_name(name)
    waveform_modules = (
        "ecg_branch",
        "ppg_branch",
        "abp_decoder",
        "trunk",
        "head_scale_A",
        "head_bias_A",
        "head_scale_Q",
        "head_bias_Q",
        "head_logQscale",
        "inlet_param_head",
        "abp_residual_head",
        "_excess_gain_raw",
        "_abp_residual_scale_raw",
    )
    return any(token in name for token in waveform_modules)


def _is_wk_head_param(name: str) -> bool:
    name = _canonical_param_name(name)
    return (
        "wk_param_head" in name
        or "_Pc0_raw" in name
    )


def _set_trainable_stage(model: nn.Module, stage: str) -> None:
    for name, p in model.named_parameters():
        if stage == "phase":
            trainable = _is_phase_param(name)
        elif stage == "recon":
            trainable = _is_waveform_param(name)
        elif stage in {"tau", "r2"}:
            trainable = _is_waveform_param(name) or _is_wk_head_param(name)
        elif stage == "joint":
            trainable = True
        else:
            raise ValueError(f"Unsupported training stage: {stage!r}")
        p.requires_grad_(trainable)


def _parameters_with_grad(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad and p.grad is not None]


def _count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _curriculum_stage(
    epoch: int,
    phase_end_epoch: int,
    recon_end_epoch: int,
    tau_end_epoch: int,
    r2_end_epoch: int,
) -> str:
    if epoch <= phase_end_epoch:
        return "phase"
    if epoch <= recon_end_epoch:
        return "recon"
    if epoch <= tau_end_epoch:
        return "tau"
    if epoch <= r2_end_epoch:
        return "r2"
    return "joint"


def _post_recon_ramp(epoch: int, recon_end_epoch: int, ramp_epochs: int) -> float:
    if epoch <= recon_end_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    frac = (epoch - recon_end_epoch) / float(ramp_epochs)
    return float(max(0.0, min(1.0, frac)))


def _linear_ramp_between_epochs(
    epoch: int,
    start_epoch: int,
    full_epoch: int,
    *,
    initial_scale: float = 0.0,
) -> float:
    if epoch <= start_epoch:
        return 0.0
    if full_epoch <= start_epoch:
        return 1.0
    frac = (epoch - start_epoch) / float(full_epoch - start_epoch)
    frac = float(max(0.0, min(1.0, frac)))
    return float(initial_scale + (1.0 - initial_scale) * frac)


# ============================================================
# Embeddings / Networks
# ============================================================
class FourierAngle(nn.Module):
    def __init__(self, n_harmonics: int):
        super().__init__()
        k = torch.arange(1, n_harmonics + 1).float()
        self.register_buffer("k", k)

    def forward(self, theta):
        kt = theta * self.k.view(*([1] * (theta.ndim - 1)), -1)
        return torch.cat([kt.sin(), kt.cos()], dim=-1)


class Fourier1D(nn.Module):
    def __init__(self, n_freq: int):
        super().__init__()
        w = 2 * math.pi * torch.arange(1, n_freq + 1).float()
        self.register_buffer("w", w)

    def forward(self, s):
        wt = s * self.w.view(*([1] * (s.ndim - 1)), -1)
        return torch.cat([s, wt.sin(), wt.cos()], dim=-1)


class SinusoidalPosEnc(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        self.d_model = int(d_model)
        self.register_buffer(
            "pe",
            self._build(max_len, self.d_model, device=torch.device("cpu")),
            persistent=False,
        )

    @staticmethod
    def _build(length: int, d_model: int, device: torch.device) -> torch.Tensor:
        pe = torch.zeros(length, d_model, device=device, dtype=torch.float32)
        pos = torch.arange(0, length, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        return pe

    def forward(self, x):
        S = x.size(1)
        if S > self.pe.size(0) or self.pe.device != x.device:
            self.pe = self._build(S, self.d_model, device=x.device)
        return x + self.pe[:S].to(dtype=x.dtype).unsqueeze(0)


class PhaseNet1D(nn.Module):
    def __init__(self, hidden=64, ksize=7):
        super().__init__()
        pad = ksize // 2
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=ksize, padding=pad), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=ksize, padding=pad), nn.GELU(),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )
        self.softplus = nn.Softplus()
        self.log_omega = nn.Parameter(torch.tensor(math.log(2 * math.pi * 75.0 / 60.0)))

    def forward(self, ecg_bt1, dt_seconds=None):
        x = ecg_bt1.transpose(1, 2)
        v = self.net(x).transpose(1, 2)
        dphi = self.softplus(v) + 1e-4

        omega = torch.exp(self.log_omega)
        dphi = dphi * omega

        if dt_seconds is not None:
            B, T = ecg_bt1.shape[0], ecg_bt1.shape[1]
            dt_bt = _broadcast_dt(dt_seconds, B, T, ecg_bt1.device, ecg_bt1.dtype)
            dt_bt = _calibrate_dt(dt_bt)
            dphi = dphi * dt_bt

        phi = torch.cumsum(dphi, dim=1)
        phi = phi - phi[:, :1, :]
        return phi
    

class FiLM(nn.Module):
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.to_gamma = nn.Linear(latent_dim, hidden_dim)
        self.to_beta  = nn.Linear(latent_dim, hidden_dim)
        nn.init.zeros_(self.to_gamma.weight); nn.init.zeros_(self.to_gamma.bias)
        nn.init.zeros_(self.to_beta.weight);  nn.init.zeros_(self.to_beta.bias)

    def forward(self, h_btxd, z_b):
        B = z_b.size(0)
        gamma = self.to_gamma(z_b).view(B, 1, 1, -1)
        beta  = self.to_beta(z_b).view(B, 1, 1, -1)
        return (1.0 + gamma) * h_btxd + beta


class ResMLPBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, dropout=0.0, residual_scale=1.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        self.residual_scale = residual_scale

    def forward(self, h):
        x = self.norm(h)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return torch.add(h, x, alpha=float(self.residual_scale))


# ============================================================
# Phase reference from R-peaks
# ============================================================
def _normalize_rpeaks_to_window(peaks, start=None, T=None):
    if peaks is None:
        return []
    if isinstance(peaks, torch.Tensor):
        peaks = peaks.detach().cpu().tolist()
    peaks = [int(p) for p in peaks]
    peaks = sorted(peaks)
    if T is None:
        return peaks
    if len(peaks) > 0 and (max(peaks) >= T) and (start is not None):
        s = int(start)
        peaks = [p - s for p in peaks]
    peaks = [p for p in peaks if 0 <= p < T]
    peaks = sorted(set(peaks))
    return peaks


def build_phase_ref_from_rpeaks(B, T, r_peaks_list, device, starts_list=None):
    phi_ref = torch.zeros(B, T, 1, device=device)
    phi_mask = torch.zeros(B, T, device=device, dtype=torch.bool)
    idx = torch.arange(T, device=device)

    for b in range(B):
        start_b = None if starts_list is None else starts_list[b]
        peaks = _normalize_rpeaks_to_window(r_peaks_list[b], start=start_b, T=T)
        if len(peaks) < 2:
            continue
        for k in range(len(peaks) - 1):
            p0, p1 = peaks[k], peaks[k + 1]
            if p1 <= p0:
                continue
            m = (idx >= p0) & (idx <= p1)
            frac = (idx[m].float() - float(p0)) / float(p1 - p0)
            phi_ref[b, m, 0] = 2.0 * math.pi * (k + frac)
            phi_mask[b, m] = True

    return phi_ref, phi_mask


# =============================================================
# Model — extended DeepONet with inlet-flow & ABP-residual heads
# =============================================================

class SingleSignalSequenceEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 1,
        d_model: int = 128,
        latent_dim: int = 64,
        nhead: int = 8,
        num_layers: int = 2,
        dim_ff: int = 256,
        dropout: float = 0.0,
        max_len: int = 2048,
        temporal_stride: int = 1,
    ):
        super().__init__()
        if temporal_stride < 1:
            raise ValueError("temporal_stride must be positive.")
        self.temporal_stride = int(temporal_stride)
        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=15, padding=7, stride=self.temporal_stride),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, stride=1),
            nn.GELU(),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        self.pos = SinusoidalPosEnc(d_model, max_len=max_len + 1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.summary_proj = nn.Linear(d_model, latent_dim)

    def forward(self, x_btc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x_btc.shape[0]
        h = self.stem(x_btc.transpose(1, 2)).transpose(1, 2)
        cls = self.cls.expand(B, -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = self.pos(h)
        h = self.enc(h)
        h = self.norm(h)
        return h, self.summary_proj(h[:, 0])


class DirectionalABPDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int = 64,
        d_model: int = 128,
        nhead: int = 8,
        hidden_dim: int = 256,
        nfreq_theta: int = 12,
    ):
        super().__init__()
        self.emb_theta = FourierAngle(nfreq_theta)
        self.query_in = nn.Linear(2 * nfreq_theta + 1, d_model)

        self.ecg_cross = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ppg_cross = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.query_norm = nn.LayerNorm(d_model)
        self.local_fuse = nn.Sequential(
            nn.Linear(3 * d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        self.summary_query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.summary_query, std=0.02)
        self.summary_ecg_cross = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.summary_ppg_cross = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.summary_norm = nn.LayerNorm(d_model)
        self.global_fuse = nn.Sequential(
            nn.Linear(3 * d_model + 2 * latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self,
        theta_bt1: torch.Tensor,
        prog_bt1: torch.Tensor,
        ecg_memory: torch.Tensor,
        ppg_memory: torch.Tensor,
        ecg_summary: torch.Tensor,
        ppg_summary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        theta_feat = self.emb_theta(theta_bt1)
        query = self.query_in(torch.cat([theta_feat, prog_bt1], dim=-1))
        query_norm = self.query_norm(query)

        ecg_ctx, _ = self.ecg_cross(query_norm, ecg_memory, ecg_memory, need_weights=False)
        ppg_ctx, _ = self.ppg_cross(query_norm, ppg_memory, ppg_memory, need_weights=False)
        local_context = self.local_fuse(torch.cat([query, ecg_ctx, ppg_ctx], dim=-1))

        summary_query = self.summary_query.expand(theta_bt1.shape[0], -1, -1)
        summary_norm = self.summary_norm(summary_query)
        ecg_sum_ctx, _ = self.summary_ecg_cross(summary_norm, ecg_memory, ecg_memory, need_weights=False)
        ppg_sum_ctx, _ = self.summary_ppg_cross(summary_norm, ppg_memory, ppg_memory, need_weights=False)
        global_latent = self.global_fuse(
            torch.cat([summary_query[:, 0], ecg_sum_ctx[:, 0], ppg_sum_ctx[:, 0], ecg_summary, ppg_summary], dim=-1)
        )
        return local_context, global_latent


class DirectionalFiLMResMLPTrunk2D(nn.Module):
    def __init__(
        self,
        latent_dim: int = 64,
        local_context_dim: int = 64,
        hidden_dim: int = 256,
        nfreq_theta: int = 12,
        nfreq_x: int = 6,
        n_fields: int = 2,
        use_progress: bool = False,
        depth: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
        final_norm: bool = True,
    ):
        super().__init__()
        self.emb_theta = FourierAngle(nfreq_theta)
        self.emb_x = Fourier1D(nfreq_x)
        self.n_fields = n_fields
        self.local_context_dim = int(local_context_dim)
        self.use_progress = bool(use_progress)

        in_dim = (2 * nfreq_theta) + (1 if self.use_progress else 0) + (1 + 2 * nfreq_x) + self.local_context_dim
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.film_in = FiLM(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                ResMLPBlock(
                    hidden_dim,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    residual_scale=residual_scale,
                )
                for _ in range(depth)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim) if final_norm else nn.Identity()
        self.film_out = FiLM(latent_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, n_fields)

    def forward(
        self,
        theta_grid: torch.Tensor,
        x_grid: torch.Tensor,
        prog_grid: torch.Tensor,
        z_b: torch.Tensor,
        local_context_bt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        X = x_grid.shape[2]
        theta_expand = theta_grid.unsqueeze(2).expand(-1, -1, X, -1)

        tfe = self.emb_theta(theta_expand)
        xfe = self.emb_x(x_grid)
        parts = [tfe]
        if self.use_progress:
            prog_expand = prog_grid.unsqueeze(2).expand(-1, -1, X, -1)
            parts.append(prog_expand)
        parts.append(xfe)
        if self.local_context_dim > 0:
            if local_context_bt is None:
                raise ValueError("local_context_bt is required when local_context_dim > 0.")
            context_expand = local_context_bt.unsqueeze(2).expand(-1, -1, X, -1)
            parts.append(context_expand)
        feats = torch.cat(parts, dim=-1)

        h = self.in_proj(feats)
        h = self.film_in(h, z_b)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        h = self.film_out(h, z_b)
        return self.out_proj(h)


class DeepONet1DFlowPINN(nn.Module):
    def __init__(
        self,
        branch_dim=2,
        hidden_dim=256,
        latent_dim=64,
        nx=16,
        Lx=1.0,
        encoder_temporal_stride: int = 1,
    ):
        super().__init__()
        del branch_dim
        self.nx = nx
        self.Lx = Lx
        self.dx = Lx / (nx - 1)
        self.encoder_temporal_stride = int(encoder_temporal_stride)

        self.ecg_branch = SingleSignalSequenceEncoder(
            input_dim=1,
            d_model=128,
            latent_dim=latent_dim,
            nhead=8,
            num_layers=2,
            dim_ff=hidden_dim,
            temporal_stride=self.encoder_temporal_stride,
        )
        self.ppg_branch = SingleSignalSequenceEncoder(
            input_dim=1,
            d_model=128,
            latent_dim=latent_dim,
            nhead=8,
            num_layers=2,
            dim_ff=hidden_dim,
            temporal_stride=self.encoder_temporal_stride,
        )
        self.abp_decoder = DirectionalABPDecoder(
            latent_dim=latent_dim,
            d_model=128,
            nhead=8,
            hidden_dim=hidden_dim,
            nfreq_theta=12,
        )
        self.trunk = DirectionalFiLMResMLPTrunk2D(
            latent_dim=latent_dim,
            local_context_dim=0,
            hidden_dim=hidden_dim,
            nfreq_theta=12,
            nfreq_x=6,
            n_fields=2,
            use_progress=False,
            depth=8,
            mlp_ratio=4.0,
        )

        self.phase_net = PhaseNet1D(hidden=64, ksize=7)

        self.softplus = nn.Softplus()
        self.head_scale_A = nn.Linear(latent_dim, 1)
        self.head_bias_A  = nn.Linear(latent_dim, 1)
        self.head_scale_Q = nn.Linear(latent_dim, 1)
        self.head_bias_Q  = nn.Linear(latent_dim, 1)

        self.head_logQscale = nn.Linear(latent_dim, 1)
        nn.init.zeros_(self.head_logQscale.weight)
        nn.init.zeros_(self.head_logQscale.bias)

        self.register_buffer("A0_const", torch.tensor(1.0))
        self._beta_raw = nn.Parameter(torch.tensor(0.0))
        self.Pext = nn.Parameter(torch.tensor(80.0))

        self.alpha = 1.1
        self._cp_raw = nn.Parameter(torch.tensor(0.0))
        self._Cf_raw = nn.Parameter(torch.tensor(0.0))

        self.wk_param_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 4),
        )
        nn.init.zeros_(self.wk_param_head[-1].weight)

        def _raw_for(center, lo, hi):
            frac = min(max((center - lo) / (hi - lo), 1e-4), 1.0 - 1e-4)
            return math.log(frac / (1.0 - frac))

        with torch.no_grad():
            self.wk_param_head[-1].bias.copy_(
                torch.tensor(
                    [
                        _raw_for(0.06, 0.02, 0.15),
                        _raw_for(1.10, 0.50, 2.50),
                        _raw_for(1.00, 0.30, 2.50),
                        _raw_for(5.00, 2.00, 20.00),
                    ],
                    dtype=torch.float32,
                )
            )
        self._Pc0_raw = nn.Linear(latent_dim, 1)
        nn.init.zeros_(self._Pc0_raw.weight)
        nn.init.constant_(self._Pc0_raw.bias, 4.0)

        self.register_buffer("_wk_delta_mask", torch.zeros(4))
        self.register_buffer("_wk_reference_train_mask", torch.zeros(4))
        self.register_buffer("_wk_delta_scale", torch.tensor(0.0))
        self.register_buffer("_pc0_train_mask", torch.tensor(0.0))
        self.register_buffer("_pc0_delta_scale", torch.tensor(0.0))

        # Latent-conditioned pulse parameters keep Q_in smooth and physiologic:
        # one broad systolic ejection pulse, a tiny shoulder, and low diastolic flow.
        self.inlet_param_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 6),
        )
        nn.init.zeros_(self.inlet_param_head[-1].weight)
        with torch.no_grad():
            self.inlet_param_head[-1].bias.copy_(
                torch.tensor([-0.7, 0.3, 0.0, -1.6, -0.2, -1.4], dtype=torch.float32)
            )

        self._excess_gain_raw = nn.Parameter(torch.tensor(-1.35))
        self._abp_residual_scale_raw = nn.Parameter(torch.tensor(-2.4))

        self.emb_theta_abp = FourierAngle(10)
        residual_in_dim = 2 * 10 + 1 + 2 + 2 * latent_dim
        self.abp_residual_head = nn.Sequential(
            nn.Linear(residual_in_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )
        nn.init.zeros_(self.abp_residual_head[-1].weight)
        nn.init.zeros_(self.abp_residual_head[-1].bias)

        x = torch.linspace(0.0, 1.0, nx).view(1, 1, nx, 1)
        self.register_buffer("x_grid_unit", x)

    @property
    def A0(self):
        return self.A0_const

    @property
    def beta(self):
        return self.softplus(self._beta_raw) + 1e-3
    
    @property
    def c_p(self):
        return self.softplus(self._cp_raw) + 1e-4

    @property
    def C_f(self):
        return self.softplus(self._Cf_raw) + 1e-4
    
    @staticmethod
    def _bounded_sigmoid(raw, lo: float, hi: float):
        return lo + (hi - lo) * torch.sigmoid(raw)

    def _wk_from_raw(self, raw):
        R1 = self._bounded_sigmoid(raw[..., 0], 0.02, 0.15)
        R2 = self._bounded_sigmoid(raw[..., 1], 0.50, 2.50)
        tau = self._bounded_sigmoid(raw[..., 2], TAU_MIN_SEC, TAU_MAX_SEC)
        Pv = self._bounded_sigmoid(raw[..., 3], 2.00, 20.00)
        Cwk = tau / (R2 + 1e-8)
        return {"R1": R1, "R2": R2, "tau": tau, "Pv": Pv, "C": Cwk, "R_total": R1 + R2}

    def set_wk_adaptation(
        self,
        *,
        delta_scale: float,
        active_wk: tuple[bool, bool, bool, bool],
        train_reference: tuple[bool, bool, bool, bool],
        pc0_active: bool,
    ) -> None:
        if len(active_wk) != 4 or len(train_reference) != 4:
            raise ValueError("active_wk and train_reference must be 4-tuples ordered as R1,R2,tau,Pv.")
        device = self._wk_delta_mask.device
        dtype = self._wk_delta_mask.dtype
        self._wk_delta_mask.copy_(torch.tensor(active_wk, device=device, dtype=dtype))
        self._wk_reference_train_mask.copy_(torch.tensor(train_reference, device=device, dtype=dtype))
        self._wk_delta_scale.fill_(float(max(0.0, min(1.0, delta_scale))))
        self._pc0_train_mask.fill_(1.0 if pc0_active else 0.0)
        self._pc0_delta_scale.fill_(float(max(0.0, min(1.0, delta_scale if pc0_active else 0.0))))

    def _adapted_wk_raw(self, z_b):
        raw_head = self.wk_param_head(z_b)
        raw_ref = self.wk_param_head[-1].bias.view(1, -1)
        ref_mask = self._wk_reference_train_mask.view(1, -1).to(dtype=raw_head.dtype)
        delta_mask = self._wk_delta_mask.view(1, -1).to(dtype=raw_head.dtype)
        raw_ref_eff = raw_ref * ref_mask + raw_ref.detach() * (1.0 - ref_mask)
        raw_delta = raw_head - raw_ref
        return raw_ref_eff + self._wk_delta_scale.to(dtype=raw_head.dtype) * delta_mask * raw_delta

    def _adapted_pc0_raw(self, z_b):
        raw_head = self._Pc0_raw(z_b).squeeze(-1)
        raw_ref = self._Pc0_raw.bias.view(1).expand_as(raw_head)
        ref_mask = self._pc0_train_mask.to(dtype=raw_head.dtype)
        raw_ref_eff = raw_ref * ref_mask + raw_ref.detach() * (1.0 - ref_mask)
        raw_delta = raw_head - raw_ref
        return raw_ref_eff + self._pc0_delta_scale.to(dtype=raw_head.dtype) * raw_delta

    def patient_windkessel_params(self, z_b):
        """Reference WK plus gated patient/window-specific latent deltas."""
        return self._wk_from_raw(self._adapted_wk_raw(z_b))

    def _reference_windkessel_params(self):
        raw = self.wk_param_head[-1].bias.view(1, -1)
        return {k: v.squeeze(0) for k, v in self._wk_from_raw(raw).items()}

    @property
    def R1(self):
        return self._reference_windkessel_params()["R1"]
    
    @property
    def R2(self):
        return self._reference_windkessel_params()["R2"]

    @property
    def tau(self):
        return self._reference_windkessel_params()["tau"]
    
    @property
    def Pv(self):
        return self._reference_windkessel_params()["Pv"]

    @property
    def Cwk(self):
        return self._reference_windkessel_params()["C"]

    # Get all Windkessel params as dict
    def get_windkessel_params(self) -> Dict[str, float]:
        """Return the reference WK parameters implied by the head bias."""
        ref = self._reference_windkessel_params()
        return {k: float(v.detach().cpu()) for k, v in ref.items()}
    
    def windkessel_prior_loss(self, wk=None):
        """
        Gaussian priors on Windkessel parameters in log-space.

        Without priors, the data loss alone determines parameter values
        and routinely pushes them to sigmoid saturation (the bounds).
        These priors encode "typical adult cardiovascular physiology"
        and prevent bound collapse while still allowing the data to
        move parameters within the physiological range.

        The log-space formulation ensures scale-invariant penalties:
        a 2× deviation from prior center costs the same whether
        τ moves from 1.0→2.0 or from 1.0→0.5.
        """
        if wk is None:
            wk = self._reference_windkessel_params()
        L_tau = (torch.log(wk["tau"]) - math.log(1.0)).pow(2) / (2 * 0.5**2)
        L_R1 = (torch.log(wk["R1"]) - math.log(0.06)).pow(2) / (2 * 0.5**2)
        L_R2 = (torch.log(wk["R2"]) - math.log(1.0)).pow(2) / (2 * 0.4**2)
        L_Pv = (wk["Pv"] - wk["Pv"].new_tensor(5.0)).pow(2) / (2 * 3.0**2)
        return (L_tau + L_R1 + L_R2 + 0.2 * L_Pv).mean()

    
    def Q_scale(self, z_b):
        log_s = self.head_logQscale(z_b).squeeze(-1).clamp(-4.0, 6.0)
        return torch.exp(log_s)

    def predict_Pc0(self, z_b, wk=None):
        Pv = self.Pv if wk is None else wk["Pv"]
        return (Pv + self.softplus(self._adapted_pc0_raw(z_b)) + 1e-3)

    def tube_pressure(self, A):
        Acl = A.clamp_min(1e-3)
        return self.Pext + self.beta * (torch.sqrt(Acl / self.A0) - 1.0)
    
    @staticmethod
    def dt_centered(U, dt_seconds):
        scalar = (U.ndim == 2)
        if scalar:
            U = U.unsqueeze(-1)
        B, T, X = U.shape
        dt = _as_bt(dt_seconds, B, T, U.device, U.dtype)
        torch._assert((dt > 0).all(), "Time derivatives require positive dt.")

        t = torch.cumsum(dt, dim=1)
        t = t - t[:, :1]

        dU = torch.zeros_like(U)
        if T <= 1:
            return dU.squeeze(-1) if scalar else dU

        denom0 = t[:, 1:2] - t[:, 0:1]
        dU[:, 0, :] = (U[:, 1, :] - U[:, 0, :]) / denom0

        denomN = t[:, -1:] - t[:, -2:-1]
        dU[:, -1, :] = (U[:, -1, :] - U[:, -2, :]) / denomN

        if T >= 3:
            denom = t[:, 2:] - t[:, :-2]
            dU[:, 1:-1, :] = (U[:, 2:, :] - U[:, :-2, :]) / denom.unsqueeze(-1)

        return dU.squeeze(-1) if scalar else dU
    
    def dx_centered(self, U, dx=None):
        dU = torch.zeros_like(U)
        if U.shape[-1] > 1:
            dx = self.dx if dx is None else dx
            dU[:, :, 1:-1] = (U[:, :, 2:] - U[:, :, :-2]) / (2.0 * dx)
            dU[:, :, 0]    = (U[:, :, 1] - U[:, :, 0]) / dx
            dU[:, :, -1]   = (U[:, :, -1] - U[:, :, -2]) / dx
        return dU

    @property
    def excess_gain(self):
        return 1.2 * torch.sigmoid(self._excess_gain_raw)

    @property
    def abp_residual_scale(self):
        return 12.0 * torch.sigmoid(self._abp_residual_scale_raw)

    def physiologic_barrier_loss(self, wk=None):
        """Soft penalty keeping Windkessel params in physiologic ranges."""
        if wk is None:
            wk = self._reference_windkessel_params()
        tau = wk["tau"]
        R2 = wk["R2"]
        Cwk = wk["C"]
        loss = tau.new_tensor(0.0)
        loss = loss + F.relu(tau.new_tensor(0.55) - tau).pow(2).mean()
        loss = loss + 0.5 * F.relu(tau - tau.new_tensor(1.80)).pow(2).mean()
        loss = loss + 0.5 * F.relu(Cwk.new_tensor(0.20) - Cwk).pow(2).mean()
        loss = loss + 0.25 * F.relu(R2.new_tensor(0.70) - R2).pow(2).mean()
        loss = loss + 0.25 * F.relu(R2 - R2.new_tensor(2.20)).pow(2).mean()
        loss = loss + 0.1 * (self.excess_gain - self.excess_gain.new_tensor(0.25)).pow(2)
        loss = loss + 0.05 * (self.abp_residual_scale - self.abp_residual_scale.new_tensor(2.0)).pow(2)
        return loss

    def inlet_flow_shape(self, theta_bt1, prog_bt1, z_b):
        del prog_bt1

        if theta_bt1.ndim == 3:
            theta_bt = theta_bt1.squeeze(-1)
        else:
            theta_bt = theta_bt1

        u = torch.frac(theta_bt / (2.0 * math.pi))
        params = self.inlet_param_head(z_b)

        onset = 0.02 + 0.18 * torch.sigmoid(params[:, 0:1])
        width = 0.20 + 0.30 * torch.sigmoid(params[:, 1:2])
        sharp = 1.6 + 2.4 * torch.sigmoid(params[:, 2:3])
        shoulder_w = 0.20 * torch.sigmoid(params[:, 3:4])
        shoulder_phase = 0.55 + 0.20 * torch.sigmoid(params[:, 4:5])
        floor = 0.015 + 0.06 * torch.sigmoid(params[:, 5:6])

        onset = onset.clamp(0.01, 0.30)
        width = width.clamp(0.16, 0.42)
        sharp = sharp.clamp(1.2, 4.5)
        shoulder_w = shoulder_w.clamp(0.0, 0.30)
        floor = floor.clamp(0.005, 0.10)

        phase = ((u - onset) / width).clamp(0.0, 1.0)
        main_pulse = torch.sin(math.pi * phase).clamp_min(0.0).pow(sharp)

        shoulder_center = (onset + shoulder_phase * width).clamp_max(0.95)
        shoulder_sigma = (0.18 * width).clamp_min(0.03)
        circular_dist = torch.minimum((u - shoulder_center).abs(), 1.0 - (u - shoulder_center).abs())
        shoulder = torch.exp(-0.5 * (circular_dist / shoulder_sigma).pow(2))

        q = floor + main_pulse + shoulder_w * shoulder
        q = q / q.mean(dim=1, keepdim=True).clamp_min(1e-6)
        return q


    def windkessel_forward(self, QL_bt, dt_bt, wk, Pc0=None, eps=1e-8):
        B, T = QL_bt.shape
        R1 = wk["R1"].view(B, 1)
        R2 = wk["R2"].view(B, 1)
        Cwk = wk["C"].view(B, 1)
        Pv = wk["Pv"].view(B, 1)
        if Pc0 is None:
            Pc0 = wk["Pv"].view(B)
        else:
            Pc0 = Pc0.view(B)

        if T <= 1:
            Pc = Pc0.unsqueeze(1).expand(B, T)
            return Pc + R1 * QL_bt, Pc

        dt = dt_bt[:, :-1]
        torch._assert((dt > 0).all(), "Windkessel rollout requires positive dt.")
        k  = 1.0 / (Cwk * R2)
        a  = torch.exp(-k * dt)
        Pc_star = Pv + R2 * QL_bt[:, :-1]
        b  = (1.0 - a) * Pc_star

        ones  = QL_bt.new_ones(B, 1)
        zeros = QL_bt.new_zeros(B, 1)

        P = torch.cumprod(torch.cat([ones, a], dim=1), dim=1)
        P_next = P[:, 1:]
        c = b / (P_next + eps)
        S = torch.cumsum(torch.cat([zeros, c], dim=1), dim=1)
        Pc = P * (Pc0.unsqueeze(1) + S)

        Pwk = Pc + R1 * QL_bt
        return Pwk, Pc
    
    def operator_fields(self, theta, prog, z_b, x_grid=None):
        B, T = theta.shape[0], theta.shape[1]
        if x_grid is None:
            x_grid = self.x_grid_unit.expand(B, T, -1, -1)
        h_fields = self.trunk(theta, x_grid, prog, z_b)
        hA, hQ = h_fields[..., 0], h_fields[..., 1]

        sA = 1e-2 + self.softplus(self.head_scale_A(z_b)).view(B, 1, 1)
        bA = self.head_bias_A(z_b).view(B, 1, 1)
        sQ = 1e-2 + self.softplus(self.head_scale_Q(z_b)).view(B, 1, 1)
        bQ = self.head_bias_Q(z_b).view(B, 1, 1)

        A = self.softplus(sA * hA + bA) + 1e-3
        Qscale_b = self.Q_scale(z_b)
        Q_base = (sQ * hQ + bQ) * Qscale_b.view(B, 1, 1)
        Q_in_shape = self.inlet_flow_shape(theta, prog, z_b)
        Q_in_bc = Q_in_shape * Qscale_b.unsqueeze(1)
        Q = Q_base - Q_base[..., :1] + Q_in_bc.unsqueeze(-1)
        P = self.tube_pressure(A)
        return {
            "A": A,
            "Q": Q,
            "P": P,
            "Q_in": Q[..., 0],
            "Q_in_bc": Q_in_bc,
            "Qscale": Qscale_b,
        }

    def forward(self, input_func, t_unused=None, dt_seconds=None):
        del t_unused

        B, T = input_func.shape[0], input_func.shape[1]

        ecg = input_func[..., 0:1]
        ppg = input_func[..., 1:2]
        ecg_memory, ecg_summary = self.ecg_branch(ecg)
        ppg_memory, ppg_summary = self.ppg_branch(ppg)
        phi = self.phase_net(ecg, dt_seconds)

        u = phi / (2.0 * math.pi)
        theta = 2.0 * math.pi * torch.frac(u)
        final_cycle_count = u[:, -1:, :]
        torch._assert((final_cycle_count > 0).all(), "Phase network produced a non-positive final cycle count.")
        prog = u / final_cycle_count
        abp_context_bt, z_b = self.abp_decoder(theta, prog, ecg_memory, ppg_memory, ecg_summary, ppg_summary)
        wk = self.patient_windkessel_params(z_b)

        op = self.operator_fields(theta, prog, z_b)
        A = op["A"]
        Q = op["Q"]
        P = op["P"]
        Q_in = op["Q_in"]
        Q_in_bc = op["Q_in_bc"]
        Qscale_b = op["Qscale"]
        P_prox = P[..., 0]
        P_dist = P[..., -1]
        Q_L = Q[..., -1]
        dt_bt = _as_bt(dt_seconds if dt_seconds is not None else 1.0, B, T, Q.device, Q.dtype)

        Pc0_b = self.predict_Pc0(z_b, wk=wk)
        P_wk, Pc = self.windkessel_forward(Q_L, dt_bt, wk=wk, Pc0=Pc0_b)

        P_excess = P_prox - P_dist
        theta_feat = self.emb_theta_abp(theta)
        z_bt = z_b.unsqueeze(1).expand(-1, T, -1)
        residual_in = torch.cat(
            [
                theta_feat,
                prog,
                P_excess.unsqueeze(-1),
                Q_L.unsqueeze(-1),
                z_bt,
                abp_context_bt,
            ],
            dim=-1,
        )
        abp_residual = self.abp_residual_scale * torch.tanh(self.abp_residual_head(residual_in).squeeze(-1))
        abp_bt = P_wk + self.excess_gain * P_excess + abp_residual
        abp_pred = abp_bt.unsqueeze(-1)

        co_ml_s = mean_flow(Q_L, dt_bt)
        co_l_min = co_ml_s * 60.0 / 1000.0

        fields = {
            "A": A, "Q": Q, "P": P,
            "phi": phi, "theta": theta, "prog": prog,
            "P_wk": P_wk, "P_prox": P_prox, "P_dist": P_dist, "P_excess": P_excess,
            "abp_residual": abp_residual, "abp_bt": abp_bt,
            "abp_context": abp_context_bt,
            "ecg_summary": ecg_summary,
            "ppg_summary": ppg_summary,
        }
        aux = {
            "Q_in": Q_in, "Q_in_bc": Q_in_bc, "Pc": Pc,
            "Qscale": Qscale_b, "CO_ml_s": co_ml_s, "CO_L_min": co_l_min,
            "global_latent": z_b, "wk": wk,
        }
        return abp_pred, fields, aux

    def pde_loss_1d(self, A, Q, dt_seconds, mask_bt=None, delta=1.0, dx=None):
        eps = 1e-6
        B, T, X = A.shape

        dA_dt = self.dt_centered(A, dt_seconds)
        dQ_dx = self.dx_centered(Q, dx=dx)
        cont = dA_dt + dQ_dx

        Acl = A.clamp_min(1e-3)
        flux = self.alpha * (Q * Q) / Acl
        dflux_dx = self.dx_centered(flux, dx=dx)
        P = self.tube_pressure(Acl)
        dP_dx = self.dx_centered(P, dx=dx)

        mom = self.dt_centered(Q, dt_seconds) + dflux_dx + self.c_p * Acl * dP_dx + self.C_f * Q / Acl

        A_sc = A.detach().median().clamp_min(1e-3)
        Q_sc = Q.detach().median().abs().clamp_min(1e-3)
        cont = cont / A_sc
        mom = mom / Q_sc

        if X >= 3:
            cont_int = cont[:, :, 1:-1]
            mom_int  = mom[:, :, 1:-1]
        else:
            cont_int = cont
            mom_int  = mom

        Lc = F.huber_loss(cont_int, torch.zeros_like(cont_int), delta=delta, reduction="none")
        Lm = F.huber_loss(mom_int,  torch.zeros_like(mom_int),  delta=delta, reduction="none")

        if mask_bt is not None:
            w_bt = mask_bt.float().unsqueeze(-1)
            w_int = w_bt.expand_as(cont_int)
            cont_loss = (Lc * w_int).sum() / (w_int.sum() + eps)
            mom_loss  = (Lm * w_int).sum() / (w_int.sum() + eps)
        else:
            cont_loss = Lc.mean()
            mom_loss  = Lm.mean()

        return cont_loss + mom_loss

    def phase_speed_from_phi(self, phi, dt_seconds, mask_bt=None):
        B, T = phi.shape[0], phi.shape[1]
        phi_bt = phi.squeeze(-1) if phi.ndim == 3 else phi
        dt_bt = _as_bt(dt_seconds, B, T, phi_bt.device, phi_bt.dtype)
        if mask_bt is None:
            mask_bt = torch.ones(B, T, dtype=torch.bool, device=phi_bt.device)
        else:
            mask_bt = mask_bt.bool()

        valid_count = mask_bt.sum(dim=1)
        torch._assert((valid_count >= 2).all(), "Each sample needs at least two valid time points for phase speed estimation.")

        rows = torch.arange(B, device=phi_bt.device)
        first_idx = mask_bt.float().argmax(dim=1)
        last_idx = T - 1 - mask_bt.flip(dims=[1]).float().argmax(dim=1)
        torch._assert((last_idx > first_idx).all(), "Each sample needs distinct first and last valid time points.")

        t_full = torch.cumsum(dt_bt, dim=1)
        t_full = t_full - t_full[:, :1]
        duration = t_full[rows, last_idx] - t_full[rows, first_idx]
        phase_span = phi_bt[rows, last_idx] - phi_bt[rows, first_idx]
        torch._assert(
            ((duration > 0) & (phase_span > 0)).all(),
            "Phase-collocation PDE requires positive duration and positive learned phase span.",
        )
        return phase_span / duration

    def pde_loss_phase_collocation(
        self,
        z_b,
        phi,
        dt_seconds,
        mask_bt=None,
        n_time: int = 32,
        n_x: int = 8,
        delta: float = 1.0,
    ):
        B = z_b.shape[0]
        S = int(n_time)
        X = int(n_x)
        if S < 5:
            raise ValueError("n_time must be at least 5 for periodic phase collocation.")
        if X < 3:
            raise ValueError("n_x must be at least 3 for spatial PDE collocation.")

        omega = self.phase_speed_from_phi(phi, dt_seconds, mask_bt=mask_bt).view(B, 1, 1)
        phi_bt = phi.squeeze(-1) if phi.ndim == 3 else phi

        s = torch.arange(S, device=phi_bt.device, dtype=phi_bt.dtype) / float(S)
        theta = (2.0 * math.pi * s).view(1, S, 1).expand(B, -1, -1)
        prog = s.view(1, S, 1).expand(B, -1, -1)
        x = torch.linspace(0.0, 1.0, X, device=phi_bt.device, dtype=phi_bt.dtype).view(1, 1, X, 1).expand(B, S, -1, -1)
        op = self.operator_fields(theta, prog, z_b, x_grid=x)
        A = op["A"]
        Q = op["Q"]

        dtheta = (2.0 * math.pi) / float(S)
        dA_dt = omega * (torch.roll(A, shifts=-1, dims=1) - torch.roll(A, shifts=1, dims=1)) / (2.0 * dtheta)
        dQ_dt = omega * (torch.roll(Q, shifts=-1, dims=1) - torch.roll(Q, shifts=1, dims=1)) / (2.0 * dtheta)

        dx = self.Lx / float(X - 1)
        dQ_dx = self.dx_centered(Q, dx=dx)
        cont = dA_dt + dQ_dx

        Acl = A.clamp_min(1e-3)
        flux = self.alpha * (Q * Q) / Acl
        dflux_dx = self.dx_centered(flux, dx=dx)
        P = self.tube_pressure(Acl)
        dP_dx = self.dx_centered(P, dx=dx)
        mom = dQ_dt + dflux_dx + self.c_p * Acl * dP_dx + self.C_f * Q / Acl

        A_sc = A.detach().median().clamp_min(1e-3)
        Q_sc = Q.detach().median().abs().clamp_min(1e-3)
        cont = cont / A_sc
        mom = mom / Q_sc
        cont_int = cont[:, :, 1:-1]
        mom_int = mom[:, :, 1:-1]
        Lc = F.huber_loss(cont_int, torch.zeros_like(cont_int), delta=delta, reduction="mean")
        Lm = F.huber_loss(mom_int, torch.zeros_like(mom_int), delta=delta, reduction="mean")
        return Lc + Lm

    def bc_losses(self, Q, Q_in_bc, P, dt_seconds, wk, mask_bt=None):
        eps = 1e-8
        B = Q.shape[0]
        R1 = wk["R1"].view(B, 1)
        R2 = wk["R2"].view(B, 1)
        Cwk = wk["C"].view(B, 1)
        Pv = wk["Pv"].view(B, 1)
        Qin_pred = Q[..., 0]
        Lin = masked_mse(Qin_pred, Q_in_bc, mask_bt) if mask_bt is not None else ((Qin_pred - Q_in_bc) ** 2).mean()

        P_L = P[..., -1]
        Q_L = Q[..., -1]
        dP_L = self.dt_centered(P_L, dt_seconds)
        dQ_L = self.dt_centered(Q_L, dt_seconds)

        resid = Cwk * (dP_L - R1 * dQ_L) - (Q_L - (P_L - R1 * Q_L - Pv) / R2)
        scale = P_L.detach().std().clamp_min(5.0)
        resid = resid / scale

        if mask_bt is not None:
            w = mask_bt.float()
            Lwk = (resid.pow(2) * w).sum() / (w.sum() + eps)
        else:
            Lwk = resid.pow(2).mean()

        return Lin, Lwk

    def pc_periodic_phase_loss(self, z_b, wk, phi, dt_seconds, mask_bt=None, n_time: int = 32):
        B = z_b.shape[0]
        S = int(n_time)
        if S < 5:
            raise ValueError("n_time must be at least 5 for periodic Windkessel rollout.")
        phi_bt = phi.squeeze(-1) if phi.ndim == 3 else phi
        omega = self.phase_speed_from_phi(phi, dt_seconds, mask_bt=mask_bt).to(dtype=phi_bt.dtype)
        period = (2.0 * math.pi / omega).view(B, 1)

        s = torch.arange(S, device=phi_bt.device, dtype=phi_bt.dtype) / float(S)
        theta = (2.0 * math.pi * s).view(1, S, 1).expand(B, -1, -1)
        prog = s.view(1, S, 1).expand(B, -1, -1)
        op = self.operator_fields(theta, prog, z_b)
        Q_L = op["Q"][..., -1]
        Q_L = torch.cat([Q_L, Q_L[:, :1]], dim=1)
        dt_cycle = (period / float(S)).expand(B, S + 1)
        Pc0 = self.predict_Pc0(z_b, wk=wk)
        _, Pc = self.windkessel_forward(Q_L, dt_cycle, wk=wk, Pc0=Pc0)
        resid = Pc[:, -1] - Pc[:, 0]
        return F.huber_loss(resid / 100.0, torch.zeros_like(resid), delta=1.0, reduction="mean")

    def pde_and_periodic_collocation_loss(
        self,
        z_b,
        wk,
        phi,
        dt_seconds,
        mask_bt=None,
        n_time: int = 24,
        n_x: int = 16,
        delta: float = 1.0,
    ):
        """Fused PDE + periodic-WK loss sharing one trunk evaluation.

        Instead of calling operator_fields twice (once for PDE residual,
        once for Windkessel periodicity), this method evaluates the trunk
        once on the shared (theta, x) collocation grid and computes both
        losses from the same A, Q fields.
        """
        B = z_b.shape[0]
        S = int(n_time)
        X = max(int(n_x), 3)

        omega = self.phase_speed_from_phi(phi, dt_seconds, mask_bt=mask_bt)
        phi_bt = phi.squeeze(-1) if phi.ndim == 3 else phi
        period = (2.0 * math.pi / omega).view(B, 1)

        s = torch.arange(S, device=phi_bt.device, dtype=phi_bt.dtype) / float(S)
        theta = (2.0 * math.pi * s).view(1, S, 1).expand(B, -1, -1)
        prog = s.view(1, S, 1).expand(B, -1, -1)
        x = torch.linspace(0.0, 1.0, X, device=phi_bt.device, dtype=phi_bt.dtype)
        x = x.view(1, 1, X, 1).expand(B, S, -1, -1)

        # Single trunk call for both losses
        op = self.operator_fields(theta, prog, z_b, x_grid=x)
        A = op["A"]
        Q = op["Q"]

        # --- PDE residual loss (continuity + momentum) ---
        omega_v = omega.view(B, 1, 1)
        dtheta = (2.0 * math.pi) / float(S)
        dA_dt = omega_v * (torch.roll(A, -1, 1) - torch.roll(A, 1, 1)) / (2.0 * dtheta)
        dQ_dt = omega_v * (torch.roll(Q, -1, 1) - torch.roll(Q, 1, 1)) / (2.0 * dtheta)

        dx = self.Lx / float(X - 1)
        dQ_dx = self.dx_centered(Q, dx=dx)
        cont = dA_dt + dQ_dx

        Acl = A.clamp_min(1e-3)
        flux = self.alpha * (Q * Q) / Acl
        dflux_dx = self.dx_centered(flux, dx=dx)
        P = self.tube_pressure(Acl)
        dP_dx = self.dx_centered(P, dx=dx)
        mom = dQ_dt + dflux_dx + self.c_p * Acl * dP_dx + self.C_f * Q / Acl

        A_sc = A.detach().median().clamp_min(1e-3)
        Q_sc = Q.detach().median().abs().clamp_min(1e-3)
        Lc = F.huber_loss(
            (cont / A_sc)[:, :, 1:-1],
            torch.zeros_like(cont[:, :, 1:-1]),
            delta=delta, reduction="mean",
        )
        Lm = F.huber_loss(
            (mom / Q_sc)[:, :, 1:-1],
            torch.zeros_like(mom[:, :, 1:-1]),
            delta=delta, reduction="mean",
        )
        pde_loss = Lc + Lm

        # --- Periodic WK loss (reuse Q from the same trunk call) ---
        Q_L = Q[..., -1]
        Q_L_wrap = torch.cat([Q_L, Q_L[:, :1]], dim=1)
        dt_cycle = (period / float(S)).expand(B, S + 1)
        Pc0 = self.predict_Pc0(z_b, wk=wk)
        _, Pc = self.windkessel_forward(Q_L_wrap, dt_cycle, wk=wk, Pc0=Pc0)
        resid = Pc[:, -1] - Pc[:, 0]
        periodic_loss = F.huber_loss(resid / 100.0, torch.zeros_like(resid), delta=1.0, reduction="mean")

        return pde_loss, periodic_loss

    def rtotal_balance_loss(self, P_L, Q_L, dt_bt, wk, mask_bt=None):
        B = P_L.shape[0]
        dt_w = dt_bt.to(dtype=P_L.dtype)
        torch._assert((dt_w > 0).all(), "R_total balance requires positive dt.")
        if mask_bt is None:
            w = dt_w
        else:
            w = mask_bt.to(dtype=P_L.dtype) * dt_w
        denom = w.sum(dim=1)
        torch._assert((denom > 0).all(), "R_total balance requires at least one valid time point per sample.")
        Pv = wk["Pv"].view(B, 1)
        mean_pressure = ((P_L - Pv) * w).sum(dim=1) / denom
        mean_flow = (Q_L * w).sum(dim=1) / denom
        resid = mean_pressure - wk["R_total"] * mean_flow
        return F.huber_loss(resid / 100.0, torch.zeros_like(resid), delta=1.0, reduction="mean")

# =============================================================
# Loss functions — per-beat / per-window physics constraints
# =============================================================

@dataclass
class PackedBeatBatch:
    values: torch.Tensor
    valid: torch.Tensor
    lengths: torch.Tensor


BEAT_CH_PRED_ABP = 0
BEAT_CH_TRUE_ABP = 1
BEAT_CH_Q_IN = 2
BEAT_CH_Q_OUT = 3


def phase_reference_loss_offset_invariant(phi_hat_bt, phi_ref_bt, phi_mask, eps: float = 1e-8):
    if not phi_mask.any():
        return phi_hat_bt.new_tensor(0.0)
    w = phi_mask.to(dtype=phi_hat_bt.dtype)
    denom = w.sum(dim=1, keepdim=True).clamp_min(eps)
    offset = ((phi_hat_bt - phi_ref_bt) * w).sum(dim=1, keepdim=True) / denom
    resid = (phi_hat_bt - offset) - phi_ref_bt
    return (resid.pow(2) * w).sum() / w.sum().clamp_min(eps)


def phase_peak_anchor_loss_local(phi_hat_bt, r_peaks_list):
    pieces = []
    for b, peaks in enumerate(r_peaks_list):
        local = [int(p) for p in peaks if 0 <= int(p) < phi_hat_bt.shape[1]]
        if len(local) < 2:
            continue
        peak_t = torch.tensor(local, device=phi_hat_bt.device, dtype=torch.long)
        pred = phi_hat_bt[b, peak_t]
        pred = pred - pred[:1]
        target = torch.arange(len(local), device=phi_hat_bt.device, dtype=phi_hat_bt.dtype)
        target = target * (2.0 * math.pi)
        pieces.append((pred - target).pow(2))

    if not pieces:
        return phi_hat_bt.new_tensor(0.0)
    return torch.cat(pieces).mean()


def _masked_row_sum(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask.to(dtype=x.dtype)).sum(dim=1)


def _masked_row_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    denom = mask.sum(dim=1).clamp_min(1).to(dtype=x.dtype)
    return _masked_row_sum(x, mask) / (denom + eps)


def _masked_row_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(~mask, float("-inf")).max(dim=1).values


def _masked_row_min(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(~mask, float("inf")).min(dim=1).values


def _unit_grid_from_lengths(lengths: torch.Tensor, max_len: int, dtype: torch.dtype) -> torch.Tensor:
    idx = torch.arange(max_len, device=lengths.device, dtype=dtype).unsqueeze(0)
    denom = (lengths.to(dtype=dtype).unsqueeze(1) - 1.0).clamp_min(1.0)
    return (idx / denom).clamp(0.0, 1.0)


def _masked_soft_extrema(x: torch.Tensor, mask: torch.Tensor, tau: float, sign: float) -> torch.Tensor:
    scaled = sign * x / tau
    scaled = scaled.masked_fill(~mask, float("-inf"))
    return sign * tau * torch.logsumexp(scaled, dim=1)


def _masked_soft_argmax_unit_interval(
    x: torch.Tensor,
    mask: torch.Tensor,
    lengths: torch.Tensor,
    beta: float = 8.0,
) -> torch.Tensor:
    mu = _masked_row_mean(x, mask)
    xc = x - mu.unsqueeze(1)
    var = _masked_row_mean(xc.pow(2), mask)
    sd = torch.sqrt(var.clamp_min(1e-6))
    z = xc / sd.unsqueeze(1)
    logits = (beta * z).masked_fill(~mask, float("-inf"))
    weights = torch.softmax(logits, dim=1)
    grid = _unit_grid_from_lengths(lengths, x.shape[1], x.dtype)
    return (weights * grid).sum(dim=1)


def pack_valid_beat_tensors(
    stacked_signals_btc: torch.Tensor,
    mask_bt: torch.Tensor,
    beat_bounds_list,
    min_points: int = 6,
):
    segments = []
    lengths = []

    for b in range(stacked_signals_btc.shape[0]):
        for a, c in beat_bounds_list[b]:
            if c <= a:
                continue
            seg_mask = mask_bt[b, a:c].bool()
            seg_len = int(seg_mask.sum().item())
            if seg_len < min_points:
                continue
            seg = stacked_signals_btc[b, a:c][seg_mask]
            segments.append(seg)
            lengths.append(seg_len)

    if not segments:
        return None

    n_beats = len(segments)
    max_len = max(lengths)
    n_channels = stacked_signals_btc.shape[-1]

    values = stacked_signals_btc.new_zeros((n_beats, max_len, n_channels))
    valid = torch.zeros(n_beats, max_len, dtype=torch.bool, device=stacked_signals_btc.device)

    for idx, seg in enumerate(segments):
        seg_len = seg.shape[0]
        values[idx, :seg_len] = seg
        valid[idx, :seg_len] = True

    lengths_t = torch.tensor(lengths, device=stacked_signals_btc.device, dtype=torch.long)
    return PackedBeatBatch(values=values, valid=valid, lengths=lengths_t)


def softmax_max_1d(x, tau=2.0):
    return tau * torch.logsumexp(x / tau, dim=0)


def softmin_1d(x, tau=2.0):
    return -tau * torch.logsumexp((-x) / tau, dim=0)


def beatwise_sys_dia_loss_soft_vectorized(
    y_pred_beats: torch.Tensor,
    y_true_beats: torch.Tensor,
    valid_mask: torch.Tensor,
    tau: float = 2.0,
) -> torch.Tensor:
    if y_pred_beats.numel() == 0:
        return y_pred_beats.new_tensor(0.0)
    yt_sys = _masked_soft_extrema(y_true_beats, valid_mask, tau=tau, sign=+1.0)
    yp_sys = _masked_soft_extrema(y_pred_beats, valid_mask, tau=tau, sign=+1.0)
    yt_dia = _masked_soft_extrema(y_true_beats, valid_mask, tau=tau, sign=-1.0)
    yp_dia = _masked_soft_extrema(y_pred_beats, valid_mask, tau=tau, sign=-1.0)
    return ((yp_sys - yt_sys).pow(2) + (yp_dia - yt_dia).pow(2)).mean()


def beatwise_peak_lag_loss_vectorized(
    src_beats: torch.Tensor,
    dst_beats: torch.Tensor,
    valid_mask: torch.Tensor,
    lengths: torch.Tensor,
    min_lag_frac: float = 0.05,
    max_lag_frac: float = 0.30,
    beta: float = 8.0,
) -> torch.Tensor:
    if src_beats.numel() == 0:
        return src_beats.new_tensor(0.0)
    t_src_peak = _masked_soft_argmax_unit_interval(src_beats, valid_mask, lengths, beta=beta)
    t_dst_peak = _masked_soft_argmax_unit_interval(dst_beats, valid_mask, lengths, beta=beta)
    lag = t_dst_peak - t_src_peak
    return (
        F.relu(src_beats.new_tensor(min_lag_frac) - lag).pow(2)
        + F.relu(lag - src_beats.new_tensor(max_lag_frac)).pow(2)
    ).mean()


def normalized_masked_mse(pred_bt: torch.Tensor, targ_bt: torch.Tensor, mask_bt: torch.Tensor) -> torch.Tensor:
    mu_p, sd_p = _masked_mean_std(pred_bt, mask_bt)
    mu_t, sd_t = _masked_mean_std(targ_bt, mask_bt)
    pred_z = (pred_bt - mu_p) / (sd_p + 1e-6)
    targ_z = (targ_bt - mu_t) / (sd_t + 1e-6)
    return masked_mse(pred_z, targ_z, mask_bt)


def beatwise_flow_support_loss_vectorized(
    q_beats: torch.Tensor,
    valid_mask: torch.Tensor,
    rel_level: float = 0.35,
    min_support_frac: float = 0.16,
    max_support_frac: float = 0.45,
) -> torch.Tensor:
    if q_beats.numel() == 0:
        return q_beats.new_tensor(0.0)
    row_min = _masked_row_min(q_beats, valid_mask)
    row_max = _masked_row_max(q_beats, valid_mask)
    peak = row_max - row_min
    active = peak > 1e-6
    if not active.any():
        return q_beats.new_tensor(0.0)

    rel = (q_beats - row_min.unsqueeze(1)) / peak.clamp_min(1e-6).unsqueeze(1)
    support = _masked_row_mean(torch.sigmoid(12.0 * (rel - rel_level)), valid_mask)
    penalties = (
        F.relu(q_beats.new_tensor(min_support_frac) - support).pow(2)
        + F.relu(support - q_beats.new_tensor(max_support_frac)).pow(2)
    )
    active_f = active.to(dtype=q_beats.dtype)
    return (penalties * active_f).sum() / active_f.sum().clamp_min(1.0)


def beatwise_diastolic_qin_loss_vectorized(
    qin_beats: torch.Tensor,
    valid_mask: torch.Tensor,
    lengths: torch.Tensor,
    sys_frac_end: float = 0.45,
    dia_frac_start: float = 0.60,
    ratio_tol: float = 0.05,
    eps: float = 1e-6,
) -> torch.Tensor:
    n_beats, max_len = qin_beats.shape
    pos = torch.arange(max_len, device=qin_beats.device).unsqueeze(0).expand(n_beats, -1)
    denom = (lengths.to(dtype=qin_beats.dtype).unsqueeze(1) - 1.0).clamp_min(1.0)
    frac = pos.to(dtype=qin_beats.dtype) / denom

    sys_mask = valid_mask & (frac <= sys_frac_end)
    dia_mask = valid_mask & (frac >= dia_frac_start)
    torch._assert(sys_mask.any(dim=1).all(), "Each packed beat needs systolic samples for L_dia_qin.")
    torch._assert(dia_mask.any(dim=1).all(), "Each packed beat needs diastolic samples for L_dia_qin.")

    q_abs = qin_beats.abs()
    sys_w = sys_mask.to(dtype=qin_beats.dtype)
    dia_w = dia_mask.to(dtype=qin_beats.dtype)
    q_sys = (q_abs * sys_w).sum(dim=1) / sys_w.sum(dim=1).clamp_min(1.0)
    ratio = q_abs / (q_sys.unsqueeze(1) + eps)
    penalty = F.relu(ratio - ratio_tol).pow(2)
    return (penalty * dia_w).sum() / dia_w.sum().clamp_min(1.0)


def window_sys_dia_map_loss_soft(y_pred_bt, y_true_bt, mask_bt, tau=2.0):
    """
    Match clinically meaningful ABP summary targets over each window:
    systolic (soft max), diastolic (soft min), and MAP (masked mean).
    Fully vectorized — no Python loop over batch.
    """
    B, T = y_true_bt.shape
    mask_bool = mask_bt.bool()
    valid_count = mask_bool.float().sum(dim=1)
    valid = valid_count >= 6.0
    if not valid.any():
        return y_true_bt.new_tensor(0.0)

    yt_sys = _masked_soft_extrema(y_true_bt, mask_bool, tau=tau, sign=+1.0)
    yp_sys = _masked_soft_extrema(y_pred_bt, mask_bool, tau=tau, sign=+1.0)
    yt_dia = _masked_soft_extrema(y_true_bt, mask_bool, tau=tau, sign=-1.0)
    yp_dia = _masked_soft_extrema(y_pred_bt, mask_bool, tau=tau, sign=-1.0)

    w = mask_bool.float()
    wsum = w.sum(dim=1).clamp_min(1.0)
    yt_map = (y_true_bt * w).sum(dim=1) / wsum
    yp_map = (y_pred_bt * w).sum(dim=1) / wsum

    losses = (yp_sys - yt_sys).pow(2) + (yp_dia - yt_dia).pow(2) + (yp_map - yt_map).pow(2)
    return losses[valid].mean()


def window_nibp_loss_soft(
    y_pred_bt: torch.Tensor,
    mask_bt: torch.Tensor,
    nibp_sbp: torch.Tensor,
    nibp_dbp: torch.Tensor,
    nibp_map: torch.Tensor,
    nibp_valid: torch.Tensor,
    *,
    tau: float = 2.0,
    pressure_scale: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask_bool = mask_bt.bool()
    valid_count = mask_bool.float().sum(dim=1)
    valid = (
        nibp_valid.bool()
        & torch.isfinite(nibp_sbp)
        & torch.isfinite(nibp_dbp)
        & torch.isfinite(nibp_map)
        & (valid_count >= 6.0)
    )
    n_valid = valid.sum()
    if not valid.any():
        return y_pred_bt.new_tensor(0.0), n_valid

    yp_sys = _masked_soft_extrema(y_pred_bt, mask_bool, tau=tau, sign=+1.0)
    yp_dia = _masked_soft_extrema(y_pred_bt, mask_bool, tau=tau, sign=-1.0)

    w = mask_bool.float()
    yp_map = (y_pred_bt * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    sbp_err = (yp_sys[valid] - nibp_sbp[valid]) / pressure_scale
    dbp_err = (yp_dia[valid] - nibp_dbp[valid]) / pressure_scale
    map_err = (yp_map[valid] - nibp_map[valid]) / pressure_scale

    loss = (
        F.smooth_l1_loss(sbp_err, torch.zeros_like(sbp_err), beta=0.5)
        + F.smooth_l1_loss(dbp_err, torch.zeros_like(dbp_err), beta=0.5)
        + F.smooth_l1_loss(map_err, torch.zeros_like(map_err), beta=0.5)
    )
    return loss, n_valid


def masked_scalar_anchor_loss(
    pred: torch.Tensor,
    ref: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = valid_mask.bool() & torch.isfinite(ref) & torch.isfinite(pred)
    n_valid = valid.sum()
    if not valid.any():
        return pred.new_tensor(0.0), n_valid
    err = (pred[valid] - ref[valid]) / float(scale)
    return F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.5), n_valid


def require_batch_keys(batch: dict, keys: list[str], task_name: str) -> None:
    missing = [key for key in keys if key not in batch]
    if missing:
        raise KeyError(
            f"{task_name} supervision is enabled, but batch is missing keys: {missing}. "
            "Do not silently skip enabled supervision."
        )



# ============================================================
# Metadata -> CO prior
# ============================================================
@dataclass
class COPriorConfig:
    CI0_L_min_m2: float = 3.0
    sigma_log_CI: float = 0.35
    height_cm_min: float = 120.0
    height_cm_max: float = 230.0
    weight_kg_min: float = 25.0
    weight_kg_max: float = 300.0


def _parse_float(x):
    try:
        if pd.isna(x):
            return None
        s = str(x).strip()
        if s == "":
            return None
        return float(s)
    except Exception:
        return None


def build_subject_bsa_map_from_omr(omr_csv_path: str, cfg: COPriorConfig = COPriorConfig()):
    df = pd.read_csv(omr_csv_path)
    for col in ["subject_id", "result_name", "result_value"]:
        if col not in df.columns:
            raise RuntimeError(f"omr.csv missing column {col}, got {df.columns.tolist()}")

    df["result_name"] = df["result_name"].astype(str)
    df["result_value_num"] = df["result_value"].apply(_parse_float)

    h = df[df["result_name"].str.contains("Height", case=False, na=False)].copy()
    h["height_cm"] = np.where(
        h["result_name"].str.contains("Inch", case=False, na=False),
        h["result_value_num"] * 2.54,
        h["result_value_num"],
    )
    h = h[np.isfinite(h["height_cm"])]
    h = h[(h["height_cm"] >= cfg.height_cm_min) & (h["height_cm"] <= cfg.height_cm_max)]
    h_med = h.groupby("subject_id")["height_cm"].median()

    w = df[df["result_name"].str.contains("Weight", case=False, na=False)].copy()
    w["weight_kg"] = np.where(
        w["result_name"].str.contains("Lb", case=False, na=False) |
        w["result_name"].str.contains("Lbs", case=False, na=False),
        w["result_value_num"] * 0.45359237,
        w["result_value_num"],
    )
    w = w[np.isfinite(w["weight_kg"])]
    w = w[(w["weight_kg"] >= cfg.weight_kg_min) & (w["weight_kg"] <= cfg.weight_kg_max)]
    w_med = w.groupby("subject_id")["weight_kg"].median()

    subj_ids = sorted(set(h_med.index.tolist()) | set(w_med.index.tolist()))
    out = {}
    for sid in subj_ids:
        if sid not in h_med.index or sid not in w_med.index:
            continue
        height_cm = float(h_med[sid])
        weight_kg = float(w_med[sid])
        bsa = math.sqrt((height_cm * weight_kg) / 3600.0)
        out[int(sid)] = (height_cm, weight_kg, float(bsa))
    return out


def bsa_to_co_prior_ml_s(bsa_m2: float, cfg: COPriorConfig):
    co_L_min = cfg.CI0_L_min_m2 * bsa_m2
    return co_L_min * 1000.0 / 60.0


def get_subject_ids_from_batch(batch, B):
    if "subject_id" not in batch:
        return [None] * B
    sid = batch["subject_id"]
    if isinstance(sid, torch.Tensor):
        sid = sid.detach().cpu().view(-1).tolist()
        return [int(x) for x in sid]
    if isinstance(sid, (list, tuple, np.ndarray)):
        sid = list(sid)
        if len(sid) != B:
            sid = (sid * B)[:B]
        return [int(x) if x is not None else None for x in sid]
    return [int(sid)] * B


def co_prior_from_batch(subject_ids, co_prior_map, device, dtype=torch.float32, default_ml_s=85.0):
    vals = []
    for sid in subject_ids:
        if sid is None:
            vals.append(default_ml_s)
        else:
            vals.append(float(co_prior_map.get(int(sid), default_ml_s)))
    return torch.tensor(vals, device=device, dtype=dtype)


def latent_smoothness_loss(context_btd: torch.Tensor, mask_bt: torch.Tensor) -> torch.Tensor:
    if context_btd.ndim != 3 or context_btd.shape[1] < 3:
        return context_btd.new_tensor(0.0)
    d2 = context_btd[:, 2:, :] - 2.0 * context_btd[:, 1:-1, :] + context_btd[:, :-2, :]
    if mask_bt is None:
        return d2.pow(2).mean()
    mask_mid = (mask_bt[:, 2:] & mask_bt[:, 1:-1] & mask_bt[:, :-2]).to(dtype=context_btd.dtype)
    denom = mask_mid.sum().clamp_min(1.0)
    return (d2.pow(2).mean(dim=-1) * mask_mid).sum() / denom


def within_subject_parameter_consistency_loss(subject_ids, wk) -> torch.Tensor:
    ref = wk["tau"]
    if not subject_ids:
        return ref.new_tensor(0.0)
    groups = {}
    for idx, sid in enumerate(subject_ids):
        if sid is None:
            continue
        groups.setdefault(int(sid), []).append(idx)
    losses = []
    for indices in groups.values():
        if len(indices) < 2:
            continue
        idx_t = torch.tensor(indices, device=ref.device, dtype=torch.long)
        pieces = [
            torch.log(wk["R1"].index_select(0, idx_t).clamp_min(1e-6)),
            torch.log(wk["R2"].index_select(0, idx_t).clamp_min(1e-6)),
            torch.log(wk["tau"].index_select(0, idx_t).clamp_min(1e-6)),
            wk["Pv"].index_select(0, idx_t) / 10.0,
        ]
        params = torch.stack(pieces, dim=1)
        losses.append(params.var(dim=0, unbiased=False).mean())
    if not losses:
        return ref.new_tensor(0.0)
    return torch.stack(losses).mean()



# =============================================================
# Training loop
# =============================================================

def train_pinn_deeponet(
    dataloader,
    co_prior_map=None,
    default_co_ml_s=85.0,
    n_epochs=50,
    lr=1e-3,
    device="cpu",
    nx=16,
    model_factory=None,
    encoder_temporal_stride=1,
    operator_time_points=None,
    grad_clip=0.5,
    phase_pretrain_epochs=15,
    lambda_phase_anchor=1.0,
    lambda_phase_smooth=0.1,
    lambda_phase_mono=0.5,
    lambda_rec=1.0,
    lambda_op=0.05,
    lambda_phys=0.20,
    lambda_param=0.05,
    lambda_co=0.0,
    lambda_co_supervised=0.0,
    lambda_nibp=0.0,
    lambda_cvp=0.0,
    lambda_tau_dia=0.0,
    w_abs=1.0,
    w_z=0.25,
    w_der=2.0,
    w_beat=0.5,
    w_abp_stats=5.0,
    w_corr=0.5,
    w_inlet=0.0,
    w_couple=10.0,
    w_wk=0.1,
    w_rtot=0.5,
    w_pc_periodic=0.1,
    w_qvar=0.0,
    q_std_floor=1.0,
    q_std_rel=0.15,
    w_mass=0.10,
    w_flow_smooth=0.5,
    w_latent_smooth=0.05,
    w_qalign=0.0,
    w_qtransport=0.0,
    w_dia_qin=0.0,
    dia_qin_sys_frac_end=0.45,
    dia_qin_dia_frac_start=0.60,
    dia_qin_ratio_tol=0.10,
    w_flow_support=0.0,
    w_pressure_aux=0.25,
    w_abp_residual_reg=0.02,
    w_subject_param_consistency=0.05,
    qalign_min_lag_frac=0.05,
    qalign_max_lag_frac=0.30,
    w_prior=0.5,
    recon_end_epoch=30,
    tau_end_epoch=60,
    r2_end_epoch=80,
    w_pde_max=0.05,
    pde_collocation_time=24,
    pde_collocation_x=6,
    group_ramp_epochs=12,
    wk_delta_initial_scale=0.02,
    wk_delta_full_epoch=None,
    nibp_full_epoch=None,
    co_supervised_start_epoch=None,
    co_supervised_full_epoch=None,
    cvp_full_epoch=None,
    tau_dia_start_epoch=None,
    tau_dia_full_epoch=None,
    use_amp=False,
    max_steps_per_epoch=None,
    warmup_steps=0,
    min_lr_ratio=0.01,
    ema_decay=0.995,
    epoch_end_callback=None,
    eval_dataloader=None,
    eval_max_steps=None,
    eval_every_n_epochs=1,
    best_model_metric="val_mae",
    non_blocking=False,
    **kwargs,
):
    """
    Operator-only training loop with four ablation-friendly loss groups:
    L = lambda_rec * L_rec + lambda_op * L_op
        + lambda_phys * L_phys + lambda_param * L_param.

    If eval_dataloader is provided, runs validation at the end of every
    eval_every_n_epochs epochs and tracks the best model by
    best_model_metric (default: val_mae, lower is better).
    """
    if kwargs:
        raise TypeError(f"Unexpected train_pinn_deeponet kwargs: {sorted(kwargs)}")

    if isinstance(device, str):
        device = torch.device(device)
    configure_gpu_runtime(device)

    if model_factory is None:
        model = DeepONet1DFlowPINN(
            nx=nx,
            encoder_temporal_stride=encoder_temporal_stride,
        )
    else:
        model = model_factory(
            nx=nx,
            encoder_temporal_stride=encoder_temporal_stride,
        )
    model = model.to(device)
    model = optional_compile_model(model, device)

    if max_steps_per_epoch is not None and max_steps_per_epoch > 0:
        steps_per_epoch = max_steps_per_epoch
    else:
        try:
            steps_per_epoch = len(dataloader)
        except TypeError:
            raise ValueError("dataloader has no len() but max_steps_per_epoch is not set.")

    total_steps = n_epochs * steps_per_epoch
    if wk_delta_full_epoch is None:
        wk_delta_full_epoch = r2_end_epoch
    if nibp_full_epoch is None:
        nibp_full_epoch = recon_end_epoch + 13
    if co_supervised_start_epoch is None:
        co_supervised_start_epoch = recon_end_epoch + 5
    if co_supervised_full_epoch is None:
        co_supervised_full_epoch = tau_end_epoch + 7
    if cvp_full_epoch is None:
        cvp_full_epoch = tau_end_epoch + 12
    if tau_dia_start_epoch is None:
        tau_dia_start_epoch = recon_end_epoch
    if tau_dia_full_epoch is None:
        tau_dia_full_epoch = tau_end_epoch
    if not (1 <= phase_pretrain_epochs < recon_end_epoch < tau_end_epoch < r2_end_epoch < n_epochs):
        raise ValueError(
            "Stage boundaries must satisfy "
            "1 <= phase_pretrain_epochs < recon_end_epoch < tau_end_epoch < r2_end_epoch < n_epochs."
        )
    if not (0.0 <= wk_delta_initial_scale <= 1.0):
        raise ValueError("wk_delta_initial_scale must be in [0, 1].")
    if not (recon_end_epoch < int(wk_delta_full_epoch) <= n_epochs):
        raise ValueError("wk_delta_full_epoch must satisfy recon_end_epoch < wk_delta_full_epoch <= n_epochs.")
    if not (recon_end_epoch < int(nibp_full_epoch) <= n_epochs):
        raise ValueError("nibp_full_epoch must satisfy recon_end_epoch < nibp_full_epoch <= n_epochs.")
    if not (recon_end_epoch < int(co_supervised_start_epoch) < int(co_supervised_full_epoch) <= n_epochs):
        raise ValueError(
            "CO supervised schedule must satisfy "
            "recon_end_epoch < co_supervised_start_epoch < co_supervised_full_epoch <= n_epochs."
        )
    if not (tau_end_epoch < int(cvp_full_epoch) <= n_epochs):
        raise ValueError("cvp_full_epoch must satisfy tau_end_epoch < cvp_full_epoch <= n_epochs.")
    if not (recon_end_epoch <= int(tau_dia_start_epoch) < int(tau_dia_full_epoch) <= n_epochs):
        raise ValueError(
            "Diastolic tau schedule must satisfy "
            "recon_end_epoch <= tau_dia_start_epoch < tau_dia_full_epoch <= n_epochs."
        )

    print(f"[training_v4] Schedule: {steps_per_epoch} steps/epoch x {n_epochs} epochs = {total_steps} total")
    print(f"[training_v4] Warmup: {warmup_steps} steps | Phase pretrain: epochs 1-{phase_pretrain_epochs}")
    if operator_time_points is not None:
        print(f"[training_v4] Operator time grid: {int(operator_time_points)} points/window")
    print(f"[training_v4] Post-recon group ramp: {group_ramp_epochs} epochs")
    print(
        f"[training_v4] WK latent-delta scale: initial={wk_delta_initial_scale} "
        f"full_by_epoch={wk_delta_full_epoch}"
    )
    print(
        f"[training_v4] Aux supervision: "
        f"NIBP lambda={lambda_nibp} full_by_epoch={nibp_full_epoch}; "
        f"CO lambda={lambda_co_supervised} start={co_supervised_start_epoch} full_by_epoch={co_supervised_full_epoch}; "
        f"CVP lambda={lambda_cvp} full_by_epoch={cvp_full_epoch}; "
        f"tau_dia lambda={lambda_tau_dia} start={tau_dia_start_epoch} full_by_epoch={tau_dia_full_epoch}"
    )
    print(
        "[training_v4] Curriculum: "
        f"phase=1-{phase_pretrain_epochs}, "
        f"recon={phase_pretrain_epochs + 1}-{recon_end_epoch}, "
        f"tau={recon_end_epoch + 1}-{tau_end_epoch}, "
        f"r2={tau_end_epoch + 1}-{r2_end_epoch}, "
        f"joint={r2_end_epoch + 1}+"
    )

    opt = build_fused_optimizer(model, lr=lr, weight_decay=1e-5, device=device)
    scheduler = build_scheduler(opt, warmup_steps=warmup_steps, total_steps=total_steps, min_lr_ratio=min_lr_ratio)

    use_cuda_amp = (use_amp and device.type == "cuda")
    amp_dtype = resolve_amp_dtype(device) if use_cuda_amp else torch.float32
    use_grad_scaler = use_cuda_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    if use_cuda_amp:
        print(f"[training_v4] AMP dtype: {amp_dtype}; grad_scaler={use_grad_scaler}")
    if eval_dataloader is not None and int(eval_every_n_epochs) <= 0:
        raise ValueError("eval_every_n_epochs must be positive when eval_dataloader is provided.")

    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    # All tracked metric keys
    METRIC_KEYS = [
        "loss", "rec", "op", "phys", "param", "phase", "wk", "rtot", "pc_periodic",
        "couple", "pde", "qstd", "co", "flow_smooth", "latent_smooth",
        "qalign", "dia_qin", "prior", "abp_stats", "beat", "qtransport", "flow_support",
        "pressure_aux", "aux", "nibp_aux", "co_sup", "cvp_aux",
        "tau_dia", "tau_dia_w", "tau_dia_n", "tau_obs_mean", "tau_pred_mean",
        "resid_reg", "subject_param", "rec_w",
        "op_w", "phys_w", "param_w", "nibp_w", "co_sup_w", "cvp_w",
        "nibp_n", "co_sup_n", "cvp_n", "grad_norm",
    ]
    PARAM_KEYS = [
        "R1", "R2", "C", "tau", "Pv",
        "Pext", "beta", "c_p", "C_f", "excess_gain", "abp_residual_scale",
        "Qscale_mean", "Qscale_p05", "Qscale_p50", "Qscale_p95",
        "wk_delta_scale",
        "lr",
    ]
    history = {k: [] for k in METRIC_KEYS + PARAM_KEYS}
    history["wk_epoch_summary"] = []
    history["stage"] = []

    # Validation metric keys
    VAL_METRIC_KEYS = [
        "val_mae", "val_rmse", "val_corr",
        "val_sbp_mae", "val_dbp_mae", "val_map_mae",
        "val_nibp_sbp_mae", "val_nibp_dbp_mae", "val_nibp_map_mae",
        "val_co_mae", "val_cvp_mae",
        "val_tau_log_mae", "val_tau_mae", "val_tau_n",
        "val_nibp_n", "val_co_n", "val_cvp_n",
        "val_n_windows", "val_loss",
    ]
    for k in VAL_METRIC_KEYS:
        history[k] = []

    # Best-model tracking
    _lower_is_better = {
        "val_mae", "val_rmse", "val_loss", "val_sbp_mae", "val_dbp_mae", "val_map_mae",
        "val_nibp_sbp_mae", "val_nibp_dbp_mae", "val_nibp_map_mae", "val_co_mae", "val_cvp_mae",
        "val_tau_log_mae", "val_tau_mae",
    }
    best_val_score = float("inf") if best_model_metric in _lower_is_better else float("-inf")
    best_epoch = -1
    best_model_state = None
    best_ema_state = None

    for epoch in range(1, n_epochs + 1):
        model.train()
        run = {k: 0.0 for k in history if k in METRIC_KEYS}
        param_run = {k: 0.0 for k in ["R1", "R2", "C", "tau", "Pv"]}
        param_batches = 0
        n_batches = 0
        wk_epoch_rows = []
        qscale_epoch_values = []

        stage = _curriculum_stage(
            epoch,
            phase_pretrain_epochs,
            recon_end_epoch,
            tau_end_epoch,
            r2_end_epoch,
        )
        is_phase_pretrain = (stage == "phase")
        _set_trainable_stage(model, stage)

        wk_delta_scale = _linear_ramp_between_epochs(
            epoch,
            recon_end_epoch,
            int(wk_delta_full_epoch),
            initial_scale=wk_delta_initial_scale,
        )
        if stage in {"phase", "recon"}:
            active_wk = (False, False, False, False)
            train_reference = (False, False, False, False)
            pc0_active = False
            wk_delta_scale = 0.0
        elif stage == "tau":
            active_wk = (False, False, True, False)
            train_reference = (False, False, True, False)
            pc0_active = True
        elif stage == "r2":
            active_wk = (True, True, True, True)
            train_reference = (True, True, True, True)
            pc0_active = True
        elif stage == "joint":
            active_wk = (True, True, True, True)
            train_reference = (True, True, True, True)
            pc0_active = True
        else:
            raise ValueError(f"Unsupported training stage: {stage!r}")
        _unwrap_compiled_model(model).set_wk_adaptation(
            delta_scale=wk_delta_scale,
            active_wk=active_wk,
            train_reference=train_reference,
            pc0_active=pc0_active,
        )

        lambda_rec_eff = lambda_rec
        if stage in {"phase", "recon"}:
            ramp = 0.0
        else:
            ramp = _post_recon_ramp(epoch, recon_end_epoch, group_ramp_epochs)
        lambda_op_eff = lambda_op * ramp
        lambda_phys_eff = lambda_phys * ramp
        lambda_param_eff = lambda_param * ramp
        lambda_co_eff = lambda_co * ramp
        lambda_nibp_eff = lambda_nibp * _linear_ramp_between_epochs(
            epoch,
            recon_end_epoch,
            int(nibp_full_epoch),
        )
        lambda_co_supervised_eff = lambda_co_supervised * _linear_ramp_between_epochs(
            epoch,
            int(co_supervised_start_epoch),
            int(co_supervised_full_epoch),
        )
        lambda_cvp_eff = lambda_cvp * _linear_ramp_between_epochs(
            epoch,
            tau_end_epoch,
            int(cvp_full_epoch),
        )
        lambda_tau_dia_eff = lambda_tau_dia * _linear_ramp_between_epochs(
            epoch,
            int(tau_dia_start_epoch),
            int(tau_dia_full_epoch),
        )
        w_pde = w_pde_max * ramp

        cap = max_steps_per_epoch
        epoch_iter = islice(dataloader, cap) if cap else dataloader
        pbar = tqdm(epoch_iter, total=cap, desc=f"Epoch {epoch}/{n_epochs}", leave=False)

        for _, batch in enumerate(pbar, start=1):
            x = batch["input"].to(device, non_blocking=non_blocking)
            y = batch["output"].to(device, non_blocking=non_blocking)
            msk = batch["output_mask"].to(device, non_blocking=non_blocking)
            phi_ref = batch["phase_ref"].to(device, non_blocking=non_blocking)
            phi_mask = batch["phase_mask"].to(device, non_blocking=non_blocking)
            dt_in = batch["dt"]

            B, source_T = x.shape[0], x.shape[1]
            raw_dt_b = _broadcast_dt(dt_in, B, source_T, x.device, x.dtype)
            raw_dt_b = _calibrate_dt(raw_dt_b)
            raw_r_peaks_list = extract_r_peaks_per_sample(batch, B)

            target_T = int(operator_time_points) if operator_time_points is not None else source_T
            x, y, msk, dt_b = _resample_to_operator_grid(x, y, msk, raw_dt_b, target_T)
            _assert_operator_grid_dt_consistency(raw_dt_b, dt_b, source_T, target_T)
            phi_ref = _resample_time_tensor(phi_ref, target_T)
            phi_mask = _resample_time_mask(phi_mask, target_T)

            T = x.shape[1]
            dt_bt = dt_b.squeeze(-1)

            r_peaks_local = []
            for peaks in raw_r_peaks_list:
                r_peaks_local.append(_rescale_indices_to_length(peaks, source_T, T))

            beat_bounds = _beat_bounds_from_local_peaks(r_peaks_local, T)
            phi_ref_bt = phi_ref.squeeze(-1)

            opt.zero_grad(set_to_none=True)

            if is_phase_pretrain:
                ecg = x[..., 0:1]
                with torch.amp.autocast("cuda", enabled=use_cuda_amp, dtype=amp_dtype):
                    phi_hat_bt = model.phase_net(ecg, dt_b).squeeze(-1)
                    L_ref = phase_reference_loss_offset_invariant(phi_hat_bt, phi_ref_bt, phi_mask)
                    L_peak = phase_peak_anchor_loss_local(phi_hat_bt, r_peaks_local)
                    dphi = phi_hat_bt[:, 1:] - phi_hat_bt[:, :-1]
                    L_mono = F.relu(-dphi).mean()
                    L_smooth = (dphi[:, 1:] - dphi[:, :-1]).pow(2).mean()
                    phase_loss = L_ref + lambda_phase_anchor * L_peak + lambda_phase_mono * L_mono + lambda_phase_smooth * L_smooth

                scaler.scale(phase_loss).backward()
                scaler.unscale_(opt)
                grad_norm = nn.utils.clip_grad_norm_(_parameters_with_grad(model), grad_clip)
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                if ema:
                    ema.update(model)

                run["phase"] += phase_loss.item()
                run["loss"] += phase_loss.item()
                run["grad_norm"] += float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm)
                n_batches += 1
                continue

            sids = get_subject_ids_from_batch(batch, B)
            co0_b = (
                co_prior_from_batch(sids, co_prior_map or {}, x.device, x.dtype, default_co_ml_s)
                if (lambda_param_eff > 0 and lambda_co_eff > 0)
                else None
            )

            with torch.amp.autocast("cuda", enabled=use_cuda_amp, dtype=amp_dtype):
                y_hat, fields, aux = model(x, dt_seconds=dt_b)
                
                # Phase loss
                phi_hat_bt = fields["phi"].squeeze(-1)
                L_ref = phase_reference_loss_offset_invariant(phi_hat_bt, phi_ref_bt, phi_mask)
                L_peak = phase_peak_anchor_loss_local(phi_hat_bt, r_peaks_local)
                dphi = phi_hat_bt[:, 1:] - phi_hat_bt[:, :-1]
                L_mono = F.relu(-dphi).mean()
                L_smooth = (dphi[:, 1:] - dphi[:, :-1]).pow(2).mean()
                phase_loss = L_ref + lambda_phase_anchor * L_peak + lambda_phase_mono * L_mono + lambda_phase_smooth * L_smooth

                # Data-fidelity losses
                y_hat_bt = _to_bt2d(y_hat)
                y_bt = _to_bt2d(y)
                y_hat_bt, y_bt, msk = _align_bt(y_hat_bt, y_bt, msk)

                L_abs = masked_mse(y_hat_bt, y_bt, msk)
                mu, sd = _masked_mean_std(y_bt, msk)
                z_pred = (y_hat_bt - mu) / (sd + 1e-6)
                z_true = (y_bt - mu) / (sd + 1e-6)
                L_z = masked_huber(z_pred, z_true, msk, delta=1.0)
                dy_t = model.dt_centered(y_bt, dt_bt)
                dy_p = model.dt_centered(y_hat_bt, dt_bt)
                L_der = masked_mse(dy_p, dy_t, msk)
                L_corr = corr_loss(y_hat_bt, y_bt, msk)
                L_abp_stats = window_sys_dia_map_loss_soft(y_hat_bt, y_bt, msk)

                # Physics losses
                Qin, Qin_bc, Q, P, wk = aux["Q_in"], aux["Q_in_bc"], fields["Q"], fields["P"], aux["wk"]
                P_L, P_wk = P[..., -1], fields["P_wk"]
                Lcouple = masked_mse(P_L, P_wk, msk)
                Lin, Lwk = model.bc_losses(Q, Qin_bc, P, dt_bt, wk=wk, mask_bt=msk)

                # Fused PDE + periodic WK loss (single trunk call instead of two)
                if w_pde > 0 or w_pc_periodic > 0:
                    Lpde, L_pc_periodic = model.pde_and_periodic_collocation_loss(
                        aux["global_latent"],
                        wk,
                        fields["phi"],
                        dt_bt,
                        mask_bt=msk,
                        n_time=pde_collocation_time,
                        n_x=max(pde_collocation_x, model.nx),
                    )
                    if w_pde <= 0:
                        Lpde = Qin.new_tensor(0.0)
                else:
                    Lpde = Qin.new_tensor(0.0)
                    L_pc_periodic = Qin.new_tensor(0.0)

                Q_L_bt = Q[..., -1]
                L_rtot = model.rtotal_balance_loss(P_L, Q_L_bt, dt_bt, wk=wk, mask_bt=msk)
                abp_resid = fields["abp_residual"]
                beat_signal_stack = torch.stack(
                    [
                        y_hat_bt,
                        y_bt,
                        Qin,
                        Q_L_bt,
                    ],
                    dim=-1,
                )
                beat_pack = pack_valid_beat_tensors(
                    beat_signal_stack,
                    msk,
                    beat_bounds,
                    min_points=6,
                )

                Q_mean_in = mean_flow(Qin, dt_bt, msk)
                Q_mean_out = mean_flow(Q_L_bt, dt_bt, msk)
                scale_Q = Q_mean_in.detach().abs().clamp_min(1.0)
                Lmass = ((Q_mean_in - Q_mean_out) / scale_Q).pow(2).mean()

                w = msk.float()
                wsum = w.sum(dim=1, keepdim=True).clamp_min(1.0)
                qmean = (Qin * w).sum(dim=1, keepdim=True) / wsum
                qvar = ((Qin - qmean).pow(2) * w).sum(dim=1, keepdim=True) / wsum
                qstd = torch.sqrt(qvar + 1e-8).squeeze(1)
                target = torch.maximum(Qin.new_tensor(q_std_floor), q_std_rel * qmean.squeeze(1).abs() + 1e-6)
                L_qvar = F.relu(target - qstd).pow(2).mean()
                qstd_mean = qstd.mean()

                # CO prior loss
                if lambda_co_eff > 0 and co0_b is not None:
                    co_proxy = 0.5 * (Q_mean_in.abs() + Q_mean_out.abs())
                    Lco = F.smooth_l1_loss(
                        torch.log(co_proxy + 1e-6),
                        torch.log(co0_b.abs() + 1e-6),
                        beta=0.35,
                    )
                else:
                    Lco = Qin.new_tensor(0.0)

                # Sparse supervised CO loss, masked independently from NIBP/CVP.
                if lambda_co_supervised_eff > 0:
                    require_batch_keys(batch, ["co_ref_l_min", "co_valid"], "CO")
                co_ref = batch.get("co_ref_l_min", None)
                if lambda_co_supervised_eff > 0:
                    if isinstance(co_ref, torch.Tensor):
                        co_ref_t = co_ref.to(device=x.device, dtype=x.dtype).view(-1)
                    else:
                        co_ref_t = torch.tensor(co_ref, device=x.device, dtype=x.dtype).view(-1)
                    co_pred_t = aux["CO_L_min"].view(-1)
                    valid_co = torch.isfinite(co_ref_t)
                    co_valid = batch["co_valid"]
                    if isinstance(co_valid, torch.Tensor):
                        co_valid_t = co_valid.to(device=x.device).view(-1).bool()
                    else:
                        co_valid_t = torch.tensor(co_valid, device=x.device).view(-1).bool()
                    valid_co = valid_co & co_valid_t
                    Lco_sup, n_co_sup = masked_scalar_anchor_loss(
                        co_pred_t,
                        co_ref_t,
                        valid_co,
                        scale=2.0,
                    )
                else:
                    Lco_sup = Qin.new_tensor(0.0)
                    n_co_sup = torch.zeros((), device=x.device, dtype=torch.long)

                if lambda_nibp_eff > 0:
                    require_batch_keys(
                        batch,
                        ["nibp_sbp_label", "nibp_dbp_label", "nibp_map_label", "nibp_valid"],
                        "NIBP",
                    )
                    nibp_sbp_t = batch["nibp_sbp_label"].to(device=x.device, dtype=x.dtype).view(-1)
                    nibp_dbp_t = batch["nibp_dbp_label"].to(device=x.device, dtype=x.dtype).view(-1)
                    nibp_map_t = batch["nibp_map_label"].to(device=x.device, dtype=x.dtype).view(-1)
                    nibp_valid_t = batch["nibp_valid"].to(device=x.device).view(-1).bool()
                    L_nibp, n_nibp = window_nibp_loss_soft(
                        y_hat_bt,
                        msk,
                        nibp_sbp_t,
                        nibp_dbp_t,
                        nibp_map_t,
                        nibp_valid_t,
                    )
                else:
                    L_nibp = y_hat_bt.new_tensor(0.0)
                    n_nibp = torch.zeros((), device=x.device, dtype=torch.long)

                if lambda_cvp_eff > 0:
                    require_batch_keys(batch, ["cvp_label", "cvp_valid"], "CVP")
                    cvp_ref_t = batch["cvp_label"].to(device=x.device, dtype=x.dtype).view(-1)
                    cvp_valid_t = batch["cvp_valid"].to(device=x.device).view(-1).bool()
                    L_cvp, n_cvp = masked_scalar_anchor_loss(
                        wk["Pv"].view(-1),
                        cvp_ref_t,
                        cvp_valid_t,
                        scale=5.0,
                    )
                else:
                    L_cvp = y_hat_bt.new_tensor(0.0)
                    n_cvp = torch.zeros((), device=x.device, dtype=torch.long)

                if lambda_tau_dia_eff > 0:
                    require_batch_keys(
                        batch,
                        ["tau_obs_log", "tau_obs_se", "tau_weight", "tau_valid"],
                        "diastolic tau",
                    )
                    tau_obs_log_t = batch["tau_obs_log"].to(device=x.device, dtype=x.dtype).view(-1)
                    tau_obs_se_t = batch["tau_obs_se"].to(device=x.device, dtype=x.dtype).view(-1)
                    tau_weight_t = batch["tau_weight"].to(device=x.device, dtype=x.dtype).view(-1)
                    tau_valid_t = batch["tau_valid"].to(device=x.device).view(-1).bool()
                    log_tau_pred_t = torch.log(wk["tau"].view(-1).clamp_min(1e-4))
                    valid_tau = (
                        tau_valid_t
                        & torch.isfinite(tau_obs_log_t)
                        & torch.isfinite(tau_obs_se_t)
                        & torch.isfinite(tau_weight_t)
                        & torch.isfinite(log_tau_pred_t)
                        & (tau_obs_se_t > 0)
                        & (tau_weight_t > 0)
                    )
                    n_tau_dia = valid_tau.sum()
                    if valid_tau.any():
                        tau_err = log_tau_pred_t[valid_tau] - tau_obs_log_t[valid_tau]
                        tau_w = tau_weight_t[valid_tau] / tau_obs_se_t[valid_tau].pow(2)
                        L_tau_dia = (tau_w * tau_err.pow(2)).sum() / tau_w.sum()
                        tau_obs_epoch_mean = torch.exp(tau_obs_log_t[valid_tau]).mean()
                        tau_pred_epoch_mean = torch.exp(log_tau_pred_t[valid_tau]).mean()
                    else:
                        L_tau_dia = y_hat_bt.new_tensor(0.0)
                        tau_obs_epoch_mean = y_hat_bt.new_tensor(float("nan"))
                        tau_pred_epoch_mean = y_hat_bt.new_tensor(float("nan"))
                else:
                    L_tau_dia = y_hat_bt.new_tensor(0.0)
                    n_tau_dia = torch.zeros((), device=x.device, dtype=torch.long)
                    tau_obs_epoch_mean = y_hat_bt.new_tensor(float("nan"))
                    tau_pred_epoch_mean = y_hat_bt.new_tensor(float("nan"))

                # Flow smoothness
                L_flow_smooth = l2_second_derivative_time(Q_L_bt, dt_bt, mask_bt=msk)
                L_Qin_smooth = l2_second_derivative_time(Qin, dt_bt, mask_bt=msk)
                L_smooth_total = L_flow_smooth + L_Qin_smooth
                L_latent_smooth = latent_smoothness_loss(fields["abp_context"], msk)

                if beat_pack is None:
                    L_beat = y_hat_bt.new_tensor(0.0)
                    L_qalign = Qin.new_tensor(0.0)
                    L_qtransport_lag = Qin.new_tensor(0.0)
                    L_resid_dia = y_hat_bt.new_tensor(0.0)
                    L_flow_support = Qin.new_tensor(0.0)
                    L_dia_qin = Qin.new_tensor(0.0)
                else:
                    beat_values = beat_pack.values
                    beat_valid = beat_pack.valid
                    beat_lengths = beat_pack.lengths

                    L_beat = beatwise_sys_dia_loss_soft_vectorized(
                        beat_values[:, :, BEAT_CH_PRED_ABP],
                        beat_values[:, :, BEAT_CH_TRUE_ABP],
                        beat_valid,
                    ) if w_beat > 0 else y_hat_bt.new_tensor(0.0)

                    L_qalign = beatwise_peak_lag_loss_vectorized(
                        beat_values[:, :, BEAT_CH_Q_IN],
                        beat_values[:, :, BEAT_CH_TRUE_ABP],
                        beat_valid,
                        beat_lengths,
                        min_lag_frac=qalign_min_lag_frac,
                        max_lag_frac=qalign_max_lag_frac,
                    ) if (lambda_op_eff > 0 and w_qalign > 0) else Qin.new_tensor(0.0)

                    L_qtransport_lag = beatwise_peak_lag_loss_vectorized(
                        beat_values[:, :, BEAT_CH_Q_IN],
                        beat_values[:, :, BEAT_CH_Q_OUT],
                        beat_valid,
                        beat_lengths,
                        min_lag_frac=-0.02,
                        max_lag_frac=0.12,
                        beta=8.0,
                    ) if w_qtransport > 0 else Qin.new_tensor(0.0)

                    L_resid_dia = y_hat_bt.new_tensor(0.0)

                    L_flow_support = beatwise_flow_support_loss_vectorized(
                        beat_values[:, :, BEAT_CH_Q_IN],
                        beat_valid,
                    ) if w_flow_support > 0 else Qin.new_tensor(0.0)
                    L_dia_qin = beatwise_diastolic_qin_loss_vectorized(
                        beat_values[:, :, BEAT_CH_Q_IN],
                        beat_valid,
                        beat_lengths,
                        sys_frac_end=dia_qin_sys_frac_end,
                        dia_frac_start=dia_qin_dia_frac_start,
                        ratio_tol=dia_qin_ratio_tol,
                    ) if w_dia_qin > 0 else Qin.new_tensor(0.0)

                rec_loss = (
                    w_abs * L_abs
                    + w_z * L_z
                    + w_der * L_der
                    + w_corr * L_corr
                    + w_beat * L_beat
                    + w_abp_stats * L_abp_stats
                )

                L_qtransport = normalized_masked_mse(Q_L_bt, Qin, msk) + L_qtransport_lag

                P_prox = fields["P_prox"]
                L_pressure_aux = (
                    normalized_masked_mse(P_prox, y_bt, msk)
                    + 0.5 * window_sys_dia_map_loss_soft(P_prox, y_bt, msk)
                )
                rec_loss = rec_loss + w_pressure_aux * L_pressure_aux

                L_abp_resid_reg = (abp_resid / 10.0).pow(2).mean()
                L_abp_resid_reg = L_abp_resid_reg + 0.1 * l2_second_derivative_time(abp_resid, dt_bt, mask_bt=msk)

                if stage == "recon":
                    L_prior = y_hat_bt.new_tensor(0.0)
                else:
                    L_prior = model.windkessel_prior_loss(wk) + model.physiologic_barrier_loss(wk)
                L_subject_param = within_subject_parameter_consistency_loss(sids, wk)
                wk_epoch_rows.append({
                    "R1": wk["R1"].detach().float().cpu(),
                    "R2": wk["R2"].detach().float().cpu(),
                    "C": wk["C"].detach().float().cpu(),
                    "tau": wk["tau"].detach().float().cpu(),
                    "Pv": wk["Pv"].detach().float().cpu(),
                    "R_total": wk["R_total"].detach().float().cpu(),
                })

                op_loss = (
                    phase_loss
                    + w_flow_smooth * L_smooth_total
                    + w_latent_smooth * L_latent_smooth
                    + w_qalign * L_qalign
                    + w_qtransport * L_qtransport
                    + w_dia_qin * L_dia_qin
                )
                phys_loss = (
                    w_couple * Lcouple
                    + w_wk * Lwk
                    + w_mass * Lmass
                    + w_pde * Lpde
                    + w_rtot * L_rtot
                    + w_pc_periodic * L_pc_periodic
                )
                param_loss = (
                    w_prior * L_prior
                    + w_qvar * L_qvar
                    + w_flow_support * L_flow_support
                    + w_abp_residual_reg * L_abp_resid_reg
                    + w_subject_param_consistency * L_subject_param
                    + lambda_co_eff * Lco
                )

                base_loss = (
                    lambda_rec_eff * rec_loss
                    + lambda_op_eff * op_loss
                    + lambda_phys_eff * phys_loss
                    + lambda_param_eff * param_loss
                )
                aux_loss = (
                    lambda_nibp_eff * L_nibp
                    + lambda_co_supervised_eff * Lco_sup
                    + lambda_cvp_eff * L_cvp
                    + lambda_tau_dia_eff * L_tau_dia
                )
                total_loss = base_loss + aux_loss

            scaler.scale(total_loss).backward()
            scaler.unscale_(opt)
            grad_norm = nn.utils.clip_grad_norm_(_parameters_with_grad(model), grad_clip)
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            if ema:
                ema.update(model)

            run["loss"] += total_loss.item()
            run["rec"] += rec_loss.item()
            run["op"] += op_loss.item()
            run["phys"] += phys_loss.item()
            run["param"] += param_loss.item()
            run["phase"] += phase_loss.item()
            run["wk"] += Lwk.item()
            run["rtot"] += L_rtot.item()
            run["pc_periodic"] += L_pc_periodic.item()
            run["couple"] += Lcouple.item()
            run["pde"] += (Lpde.item() if torch.is_tensor(Lpde) else Lpde)
            run["qstd"] += qstd_mean.item()
            run["co"] += (Lco.item() if torch.is_tensor(Lco) else Lco)
            run["flow_smooth"] += L_smooth_total.item()
            run["latent_smooth"] += L_latent_smooth.item()
            run["qalign"] += (L_qalign.item() if torch.is_tensor(L_qalign) else L_qalign)
            run["dia_qin"] += L_dia_qin.item()
            run["prior"] += L_prior.item()
            run["abp_stats"] += L_abp_stats.item()
            run["beat"] += L_beat.item()
            run["qtransport"] += L_qtransport.item()
            run["flow_support"] += L_flow_support.item()
            run["pressure_aux"] += L_pressure_aux.item()
            run["aux"] += aux_loss.item()
            run["nibp_aux"] += L_nibp.item()
            run["co_sup"] += Lco_sup.item()
            run["cvp_aux"] += L_cvp.item()
            run["tau_dia"] += L_tau_dia.item()
            run["tau_dia_w"] += lambda_tau_dia_eff
            run["tau_dia_n"] += int(n_tau_dia.detach().cpu())
            if int(n_tau_dia.detach().cpu()) > 0:
                n_tau_int = int(n_tau_dia.detach().cpu())
                run["tau_obs_mean"] += float(tau_obs_epoch_mean.detach().cpu()) * n_tau_int
                run["tau_pred_mean"] += float(tau_pred_epoch_mean.detach().cpu()) * n_tau_int
            run["resid_reg"] += (L_abp_resid_reg + 0.5 * L_resid_dia).item()
            run["subject_param"] += L_subject_param.item()
            run["rec_w"] += lambda_rec_eff
            run["op_w"] += lambda_op_eff
            run["phys_w"] += lambda_phys_eff
            run["param_w"] += lambda_param_eff
            run["nibp_w"] += lambda_nibp_eff
            run["co_sup_w"] += lambda_co_supervised_eff
            run["cvp_w"] += lambda_cvp_eff
            run["nibp_n"] += int(n_nibp.detach().cpu())
            run["co_sup_n"] += int(n_co_sup.detach().cpu())
            run["cvp_n"] += int(n_cvp.detach().cpu())
            run["grad_norm"] += float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm)
            param_run["R1"] += wk["R1"].detach().mean().item()
            param_run["R2"] += wk["R2"].detach().mean().item()
            param_run["C"] += wk["C"].detach().mean().item()
            param_run["tau"] += wk["tau"].detach().mean().item()
            param_run["Pv"] += wk["Pv"].detach().mean().item()
            qscale_epoch_values.append(aux["Qscale"].detach().float().cpu().view(-1))
            param_batches += 1
            n_batches += 1

        COUNT_KEYS = {"nibp_n", "co_sup_n", "cvp_n", "tau_dia_n"}
        tau_obs_sum = run["tau_obs_mean"]
        tau_pred_sum = run["tau_pred_mean"]
        for k in run:
            if k not in COUNT_KEYS:
                run[k] /= max(1, n_batches)
        if int(run["tau_dia_n"]) > 0:
            run["tau_obs_mean"] = tau_obs_sum / float(run["tau_dia_n"])
            run["tau_pred_mean"] = tau_pred_sum / float(run["tau_dia_n"])
        else:
            run["tau_obs_mean"] = float("nan")
            run["tau_pred_mean"] = float("nan")
        if run["nibp_w"] > 0.0 and int(run["nibp_n"]) == 0:
            raise RuntimeError(
                "NIBP supervision is enabled, but this epoch used zero valid NIBP labels. "
                "Check dataset auxiliary keys, label masks, and sampling coverage."
            )
        if run["co_sup_w"] > 0.0 and int(run["co_sup_n"]) == 0:
            raise RuntimeError(
                "CO supervision is enabled, but this epoch used zero valid CO labels. "
                "Check dataset auxiliary keys, label masks, and sampling coverage."
            )
        if run["cvp_w"] > 0.0 and int(run["cvp_n"]) == 0:
            raise RuntimeError(
                "CVP supervision is enabled, but this epoch used zero valid CVP labels. "
                "Check dataset auxiliary keys, label masks, and sampling coverage."
            )
        wk_epoch_summary = _wk_summary_from_rows(wk_epoch_rows)

        for k in METRIC_KEYS:
            history[k].append(run[k])
        history["wk_epoch_summary"].append(wk_epoch_summary)
        history["stage"].append(stage)
        if param_batches > 0:
            for k in param_run:
                param_run[k] /= param_batches
            history["R1"].append(param_run["R1"])
            history["R2"].append(param_run["R2"])
            history["C"].append(param_run["C"])
            history["tau"].append(param_run["tau"])
            history["Pv"].append(param_run["Pv"])
        else:
            history["R1"].append(model.R1.item())
            history["R2"].append(model.R2.item())
            history["C"].append(model.Cwk.item())
            history["tau"].append(model.tau.item())
            history["Pv"].append(model.Pv.item())
        history["Pext"].append(float(model.Pext.detach().cpu()))
        history["beta"].append(float(model.beta.detach().cpu()))
        history["c_p"].append(float(model.c_p.detach().cpu()))
        history["C_f"].append(float(model.C_f.detach().cpu()))
        history["excess_gain"].append(float(model.excess_gain.detach().cpu()))
        history["abp_residual_scale"].append(float(model.abp_residual_scale.detach().cpu()))
        if qscale_epoch_values:
            qscale_summary = _tensor_summary_1d(torch.cat(qscale_epoch_values, dim=0))
            history["Qscale_mean"].append(qscale_summary["mean"])
            history["Qscale_p05"].append(qscale_summary["p05"])
            history["Qscale_p50"].append(qscale_summary["p50"])
            history["Qscale_p95"].append(qscale_summary["p95"])
        else:
            history["Qscale_mean"].append(float("nan"))
            history["Qscale_p05"].append(float("nan"))
            history["Qscale_p50"].append(float("nan"))
            history["Qscale_p95"].append(float("nan"))
        history["wk_delta_scale"].append(float(_unwrap_compiled_model(model)._wk_delta_scale.detach().cpu()))
        history["lr"].append(opt.param_groups[0]["lr"])

        print(
            f"Ep {epoch:2d} | stage={stage} | loss={run['loss']:.4f} "
            f"| rec={run['rec']:.4f} op={run['op']:.4f} phys={run['phys']:.4f} param={run['param']:.4f} "
            f"aux={run['aux']:.4f} "
            f"| R1={history['R1'][-1]:.3f} R2={history['R2'][-1]:.2f} C={history['C'][-1]:.3f} "
            f"| tau={history['tau'][-1]:.3f} Pv={history['Pv'][-1]:.2f} wk_delta={history['wk_delta_scale'][-1]:.3f} "
            f"| trainable={_count_trainable_parameters(model)} | pde={run['pde']:.3f} wk={run['wk']:.3f} "
            f"| rtot={run['rtot']:.3f} diaQin={run['dia_qin']:.3f} | "
            f"NIBP={run['nibp_aux']:.4f}/{run['nibp_w']:.3f}/n_epoch={int(run['nibp_n'])} "
            f"COsup={run['co_sup']:.4f}/{run['co_sup_w']:.3f}/n_epoch={int(run['co_sup_n'])} "
            f"CVP={run['cvp_aux']:.4f}/{run['cvp_w']:.3f}/n_epoch={int(run['cvp_n'])} | "
            f"TauDia={run['tau_dia']:.4f}/{run['tau_dia_w']:.3f}/n_epoch={int(run['tau_dia_n'])} "
            f"obs={run['tau_obs_mean']:.3f} pred={run['tau_pred_mean']:.3f} | "
            f"Qscale50={history['Qscale_p50'][-1]:.3f} resid_scale={history['abp_residual_scale'][-1]:.3f} | "
            f"weights=({run['rec_w']:.2f},{run['op_w']:.2f},"
            f"{run['phys_w']:.2f},{run['param_w']:.2f}) | "
            f"grad={run['grad_norm']:.2f} | lr={opt.param_groups[0]['lr']:.2e}"
        )

        # ---- Validation evaluation ----
        run_val = (
            eval_dataloader is not None
            and not is_phase_pretrain
            and (epoch % eval_every_n_epochs == 0 or epoch == n_epochs)
        )
        if run_val:
            val_metrics = evaluate_epoch(
                model,
                eval_dataloader,
                device,
                operator_time_points=operator_time_points,
                max_steps=eval_max_steps,
                use_amp=use_amp,
                ema=ema,
                non_blocking=non_blocking,
            )
            val_dict = val_metrics.to_dict()
            for k in VAL_METRIC_KEYS:
                history[k].append(val_dict[k])

            print(f"       | {val_metrics.summary_line()}")

            # Best-model checkpoint selection
            current_score = val_dict.get(best_model_metric, float("nan"))
            if np.isfinite(current_score):
                improved = (
                    (current_score < best_val_score)
                    if best_model_metric in _lower_is_better
                    else (current_score > best_val_score)
                )
                if improved:
                    best_val_score = current_score
                    best_epoch = epoch
                    best_model_state = {
                        k: v.detach().cpu().clone()
                        for k, v in export_model_state_dict(model).items()
                    }
                    best_ema_state = (
                        {k: v.detach().cpu().clone() for k, v in export_ema_state_dict(ema).items()}
                        if ema is not None
                        else None
                    )
                    print(
                        f"       | ** new best {best_model_metric}={current_score:.4f} "
                        f"at epoch {epoch} **"
                    )
        else:
            for k in VAL_METRIC_KEYS:
                history[k].append(float("nan"))

        if epoch_end_callback is not None:
            epoch_end_callback(
                epoch=epoch,
                model=model,
                ema=ema,
                history=history,
                metrics=run,
                wk_epoch_summary=wk_epoch_summary,
            )

    # Attach best-model info to history for downstream use
    history["best_epoch"] = best_epoch
    history["best_val_score"] = best_val_score
    history["best_model_metric"] = best_model_metric
    history["best_model_state"] = best_model_state
    history["best_ema_state"] = best_ema_state
    if best_epoch > 0:
        print(
            f"\n[training_v4] Best {best_model_metric}={best_val_score:.4f} "
            f"at epoch {best_epoch}/{n_epochs}"
        )

    return model, ema, history


# =============================================================
# Validation evaluation
# =============================================================

@dataclass
class ValidationMetrics:
    """Clinically relevant ABP estimation metrics."""
    mae_mmHg: float = float("nan")
    rmse_mmHg: float = float("nan")
    corr: float = float("nan")
    sbp_mae_mmHg: float = float("nan")
    dbp_mae_mmHg: float = float("nan")
    map_mae_mmHg: float = float("nan")
    nibp_sbp_mae_mmHg: float = float("nan")
    nibp_dbp_mae_mmHg: float = float("nan")
    nibp_map_mae_mmHg: float = float("nan")
    co_mae_l_min: float = float("nan")
    cvp_mae_mmHg: float = float("nan")
    tau_log_mae: float = float("nan")
    tau_mae_sec: float = float("nan")
    direct_mae_mmHg: float = float("nan")
    physics_mae_mmHg: float = float("nan")
    blend_mae_mmHg: float = float("nan")
    direct_corr: float = float("nan")
    physics_corr: float = float("nan")
    blend_corr: float = float("nan")
    rho1_upper_frac: float = float("nan")
    tau_upper_frac: float = float("nan")
    pv_upper_frac: float = float("nan")
    nibp_n: int = 0
    co_n: int = 0
    cvp_n: int = 0
    tau_n: int = 0
    n_windows: int = 0
    val_loss: float = float("nan")

    def to_dict(self) -> dict:
        return {
            "val_mae": self.mae_mmHg,
            "val_rmse": self.rmse_mmHg,
            "val_corr": self.corr,
            "val_sbp_mae": self.sbp_mae_mmHg,
            "val_dbp_mae": self.dbp_mae_mmHg,
            "val_map_mae": self.map_mae_mmHg,
            "val_nibp_sbp_mae": self.nibp_sbp_mae_mmHg,
            "val_nibp_dbp_mae": self.nibp_dbp_mae_mmHg,
            "val_nibp_map_mae": self.nibp_map_mae_mmHg,
            "val_co_mae": self.co_mae_l_min,
            "val_cvp_mae": self.cvp_mae_mmHg,
            "val_tau_log_mae": self.tau_log_mae,
            "val_tau_mae": self.tau_mae_sec,
            "val_direct_mae": self.direct_mae_mmHg,
            "val_physics_mae": self.physics_mae_mmHg,
            "val_blend_mae": self.blend_mae_mmHg,
            "val_direct_corr": self.direct_corr,
            "val_physics_corr": self.physics_corr,
            "val_blend_corr": self.blend_corr,
            "val_rho1_upper_frac": self.rho1_upper_frac,
            "val_tau_upper_frac": self.tau_upper_frac,
            "val_pv_upper_frac": self.pv_upper_frac,
            "val_nibp_n": self.nibp_n,
            "val_co_n": self.co_n,
            "val_cvp_n": self.cvp_n,
            "val_tau_n": self.tau_n,
            "val_n_windows": self.n_windows,
            "val_loss": self.val_loss,
        }

    def summary_line(self) -> str:
        return (
            f"val MAE={self.mae_mmHg:.2f} RMSE={self.rmse_mmHg:.2f} r={self.corr:.4f} | "
            f"SBP_MAE={self.sbp_mae_mmHg:.2f} DBP_MAE={self.dbp_mae_mmHg:.2f} "
            f"MAP_MAE={self.map_mae_mmHg:.2f} | n={self.n_windows} | "
            f"aux NIBP=({self.nibp_sbp_mae_mmHg:.2f}, {self.nibp_dbp_mae_mmHg:.2f}, "
            f"{self.nibp_map_mae_mmHg:.2f}) n={self.nibp_n} "
            f"CO_MAE={self.co_mae_l_min:.2f} n={self.co_n} "
            f"CVP_MAE={self.cvp_mae_mmHg:.2f} n={self.cvp_n} "
            f"Tau_MAE={self.tau_mae_sec:.3f}s log={self.tau_log_mae:.3f} n={self.tau_n} | "
            f"branch MAE d/p/b=({self.direct_mae_mmHg:.2f}, {self.physics_mae_mmHg:.2f}, "
            f"{self.blend_mae_mmHg:.2f}) r=({self.direct_corr:.3f}, "
            f"{self.physics_corr:.3f}, {self.blend_corr:.3f}) | "
            f"sat_hi rho/tau/Pv=({self.rho1_upper_frac:.2f}, {self.tau_upper_frac:.2f}, "
            f"{self.pv_upper_frac:.2f})"
        )


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    eval_dataloader,
    device: torch.device,
    *,
    operator_time_points: int | None = None,
    max_steps: int | None = None,
    use_amp: bool = False,
    ema: ModelEMA | None = None,
    tau_soft_extrema: float = 2.0,
    non_blocking: bool = False,
) -> ValidationMetrics:
    """
    Run one full pass over the validation set and return clinically
    relevant ABP estimation metrics.

    Computes per-window:
      - MAE (mmHg), RMSE (mmHg), Pearson correlation
      - Beat-level SBP/DBP error via soft extrema (differentiable proxy)
      - MAP error (masked mean pressure)

    If an EMA is provided, temporarily swaps in EMA weights for evaluation.
    """
    was_training = model.training
    if ema is not None:
        ema.apply(model)

    model.eval()
    use_cuda_amp = (use_amp and device.type == "cuda")
    amp_dtype = resolve_amp_dtype(device) if use_cuda_amp else torch.float32

    try:
        # Running accumulators (Welford-style for numerical stability)
        sum_ae = 0.0        # sum of absolute errors (per sample-timepoint)
        sum_se = 0.0        # sum of squared errors
        sum_corr = 0.0      # sum of per-window Pearson r
        sum_sbp_ae = 0.0    # sum of |SBP_pred - SBP_true| per window
        sum_dbp_ae = 0.0
        sum_map_ae = 0.0
        sum_nibp_sbp_ae = 0.0
        sum_nibp_dbp_ae = 0.0
        sum_nibp_map_ae = 0.0
        sum_co_ae = 0.0
        sum_cvp_ae = 0.0
        sum_tau_log_ae = 0.0
        sum_tau_ae = 0.0
        sum_loss = 0.0      # reconstruction loss (MSE) for model selection
        n_valid_points = 0  # total valid time points across all windows
        n_windows = 0       # windows with enough valid points
        n_stat_windows = 0  # windows with valid SBP/DBP/MAP stats
        n_nibp = 0
        n_co = 0
        n_cvp = 0
        n_tau = 0

        cap = max_steps
        eval_iter = islice(eval_dataloader, cap) if cap else eval_dataloader

        for batch in eval_iter:
            x = batch["input"].to(device, non_blocking=non_blocking)
            y = batch["output"].to(device, non_blocking=non_blocking)
            msk = batch["output_mask"].to(device, non_blocking=non_blocking)
            dt_in = batch["dt"]

            B, source_T = x.shape[0], x.shape[1]
            raw_dt_b = _broadcast_dt(dt_in, B, source_T, x.device, x.dtype)
            raw_dt_b = _calibrate_dt(raw_dt_b)

            target_T = int(operator_time_points) if operator_time_points is not None else source_T
            x, y, msk, dt_b = _resample_to_operator_grid(x, y, msk, raw_dt_b, target_T)

            T = x.shape[1]

            with torch.amp.autocast("cuda", enabled=use_cuda_amp, dtype=amp_dtype):
                y_hat, fields, aux = model(x, dt_seconds=dt_b)

            y_hat_bt = _to_bt2d(y_hat)
            y_bt = _to_bt2d(y)
            y_hat_bt, y_bt, msk = _align_bt(y_hat_bt, y_bt, msk)
            msk_bool = msk.bool()

            # --- per-sample metrics ---
            for b in range(B):
                m = msk_bool[b]
                n_valid = int(m.sum().item())
                if n_valid < 6:
                    continue

                pred = y_hat_bt[b][m]
                true = y_bt[b][m]

                # MAE / RMSE
                ae = (pred - true).abs()
                se = (pred - true).pow(2)
                sum_ae += float(ae.sum().item())
                sum_se += float(se.sum().item())
                n_valid_points += n_valid

                # Pearson r (per window)
                pm = pred - pred.mean()
                tm = true - true.mean()
                numer = (pm * tm).sum()
                denom = torch.sqrt(pm.pow(2).sum() * tm.pow(2).sum() + 1e-12)
                r = float((numer / denom).clamp(-1, 1).item())
                sum_corr += r

                # Window-level SBP / DBP / MAP via soft extrema
                pred_all = y_hat_bt[b].unsqueeze(0)  # [1, T]
                true_all = y_bt[b].unsqueeze(0)
                mask_all = msk_bool[b].unsqueeze(0)

                sbp_pred = _masked_soft_extrema(pred_all, mask_all, tau=tau_soft_extrema, sign=+1.0)
                sbp_true = _masked_soft_extrema(true_all, mask_all, tau=tau_soft_extrema, sign=+1.0)
                dbp_pred = _masked_soft_extrema(pred_all, mask_all, tau=tau_soft_extrema, sign=-1.0)
                dbp_true = _masked_soft_extrema(true_all, mask_all, tau=tau_soft_extrema, sign=-1.0)
                map_pred = float((pred_all * mask_all.float()).sum() / mask_all.float().sum())
                map_true = float((true_all * mask_all.float()).sum() / mask_all.float().sum())

                sum_sbp_ae += abs(float(sbp_pred.item()) - float(sbp_true.item()))
                sum_dbp_ae += abs(float(dbp_pred.item()) - float(dbp_true.item()))
                sum_map_ae += abs(map_pred - map_true)
                n_stat_windows += 1

                n_windows += 1

            # Batch-level reconstruction loss for model selection
            batch_loss = masked_mse(y_hat_bt, y_bt, msk)
            sum_loss += float(batch_loss.item()) * B

            valid_count = msk_bool.float().sum(dim=1)
            valid_window = valid_count >= 6.0
            if all(key in batch for key in ("nibp_sbp_label", "nibp_dbp_label", "nibp_map_label", "nibp_valid")):
                nibp_sbp = batch["nibp_sbp_label"].to(device=device, dtype=y_hat_bt.dtype).view(-1)
                nibp_dbp = batch["nibp_dbp_label"].to(device=device, dtype=y_hat_bt.dtype).view(-1)
                nibp_map = batch["nibp_map_label"].to(device=device, dtype=y_hat_bt.dtype).view(-1)
                nibp_valid = batch["nibp_valid"].to(device=device).view(-1).bool()
                valid_nibp = (
                    nibp_valid
                    & torch.isfinite(nibp_sbp)
                    & torch.isfinite(nibp_dbp)
                    & torch.isfinite(nibp_map)
                    & valid_window
                )
                n_batch_nibp = int(valid_nibp.sum().item())
                if n_batch_nibp > 0:
                    pred_sbp = _masked_soft_extrema(y_hat_bt, msk_bool, tau=tau_soft_extrema, sign=+1.0)
                    pred_dbp = _masked_soft_extrema(y_hat_bt, msk_bool, tau=tau_soft_extrema, sign=-1.0)
                    w = msk_bool.float()
                    pred_map = (y_hat_bt * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
                    sum_nibp_sbp_ae += float((pred_sbp[valid_nibp] - nibp_sbp[valid_nibp]).abs().sum().item())
                    sum_nibp_dbp_ae += float((pred_dbp[valid_nibp] - nibp_dbp[valid_nibp]).abs().sum().item())
                    sum_nibp_map_ae += float((pred_map[valid_nibp] - nibp_map[valid_nibp]).abs().sum().item())
                    n_nibp += n_batch_nibp

            if all(key in batch for key in ("co_ref_l_min", "co_valid")):
                co_ref = batch["co_ref_l_min"].to(device=device, dtype=y_hat_bt.dtype).view(-1)
                co_valid = batch["co_valid"].to(device=device).view(-1).bool()
                co_pred = aux["CO_L_min"].view(-1)
                valid_co = co_valid & torch.isfinite(co_ref) & torch.isfinite(co_pred)
                n_batch_co = int(valid_co.sum().item())
                if n_batch_co > 0:
                    sum_co_ae += float((co_pred[valid_co] - co_ref[valid_co]).abs().sum().item())
                    n_co += n_batch_co

            if all(key in batch for key in ("cvp_label", "cvp_valid")):
                cvp_ref = batch["cvp_label"].to(device=device, dtype=y_hat_bt.dtype).view(-1)
                cvp_valid = batch["cvp_valid"].to(device=device).view(-1).bool()
                cvp_pred = aux["wk"]["Pv"].view(-1)
                valid_cvp = cvp_valid & torch.isfinite(cvp_ref) & torch.isfinite(cvp_pred)
                n_batch_cvp = int(valid_cvp.sum().item())
                if n_batch_cvp > 0:
                    sum_cvp_ae += float((cvp_pred[valid_cvp] - cvp_ref[valid_cvp]).abs().sum().item())
                    n_cvp += n_batch_cvp

            if all(key in batch for key in ("tau_obs_log", "tau_valid")):
                tau_obs_log = batch["tau_obs_log"].to(device=device, dtype=y_hat_bt.dtype).view(-1)
                tau_valid = batch["tau_valid"].to(device=device).view(-1).bool()
                log_tau_pred = torch.log(aux["wk"]["tau"].view(-1).clamp_min(1e-4))
                valid_tau = tau_valid & torch.isfinite(tau_obs_log) & torch.isfinite(log_tau_pred)
                n_batch_tau = int(valid_tau.sum().item())
                if n_batch_tau > 0:
                    tau_obs = torch.exp(tau_obs_log[valid_tau])
                    tau_pred = torch.exp(log_tau_pred[valid_tau])
                    sum_tau_log_ae += float((log_tau_pred[valid_tau] - tau_obs_log[valid_tau]).abs().sum().item())
                    sum_tau_ae += float((tau_pred - tau_obs).abs().sum().item())
                    n_tau += n_batch_tau

    finally:
        if ema is not None:
            ema.restore(model)
        model.train(was_training)

    if n_windows == 0 or n_valid_points == 0:
        return ValidationMetrics()

    mae = sum_ae / n_valid_points
    rmse = math.sqrt(sum_se / n_valid_points)
    mean_corr = sum_corr / n_windows
    val_loss = sum_loss / n_windows

    if n_stat_windows > 0:
        sbp_mae = sum_sbp_ae / n_stat_windows
        dbp_mae = sum_dbp_ae / n_stat_windows
        map_mae = sum_map_ae / n_stat_windows
    else:
        sbp_mae = dbp_mae = map_mae = float("nan")
    if n_nibp > 0:
        nibp_sbp_mae = sum_nibp_sbp_ae / n_nibp
        nibp_dbp_mae = sum_nibp_dbp_ae / n_nibp
        nibp_map_mae = sum_nibp_map_ae / n_nibp
    else:
        nibp_sbp_mae = nibp_dbp_mae = nibp_map_mae = float("nan")
    co_mae = sum_co_ae / n_co if n_co > 0 else float("nan")
    cvp_mae = sum_cvp_ae / n_cvp if n_cvp > 0 else float("nan")
    tau_log_mae = sum_tau_log_ae / n_tau if n_tau > 0 else float("nan")
    tau_mae = sum_tau_ae / n_tau if n_tau > 0 else float("nan")

    return ValidationMetrics(
        mae_mmHg=mae,
        rmse_mmHg=rmse,
        corr=mean_corr,
        sbp_mae_mmHg=sbp_mae,
        dbp_mae_mmHg=dbp_mae,
        map_mae_mmHg=map_mae,
        nibp_sbp_mae_mmHg=nibp_sbp_mae,
        nibp_dbp_mae_mmHg=nibp_dbp_mae,
        nibp_map_mae_mmHg=nibp_map_mae,
        co_mae_l_min=co_mae,
        cvp_mae_mmHg=cvp_mae,
        tau_log_mae=tau_log_mae,
        tau_mae_sec=tau_mae,
        nibp_n=n_nibp,
        co_n=n_co,
        cvp_n=n_cvp,
        tau_n=n_tau,
        n_windows=n_windows,
        val_loss=val_loss,
    )


# ============================================================
# Visualization (updated from v16 with tau plot)
# ============================================================
@torch.no_grad()
def visualize_results(model, history, batch, device="cpu", outdir="figs_v27", ema=None, operator_time_points=None):
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)

    if ema is not None:
        ema.apply(model)

    model.eval()

    x = batch["input"].to(device)
    y = batch["output"].to(device)
    msk = batch["output_mask"].to(device)
    dt = batch["dt"]

    B, T = x.size(0), x.size(1)
    raw_dt_b = _broadcast_dt(dt, B, T, x.device, x.dtype)
    raw_dt_b = _calibrate_dt(raw_dt_b)
    if operator_time_points is not None:
        x, y, msk, dt_b = _resample_to_operator_grid(x, y, msk, raw_dt_b, int(operator_time_points))
        _assert_operator_grid_dt_consistency(raw_dt_b, dt_b, T, int(operator_time_points))
    else:
        dt_b = raw_dt_b

    y_hat, fields, aux = model(x, dt_seconds=dt_b)

    dt_bt = dt_b.squeeze(-1)
    tb = torch.cumsum(dt_bt[0], dim=0).detach().cpu().numpy()
    tb = tb - tb[0]

    y_true = _to_bt2d(y)[0, :].detach().cpu().numpy()
    y_pred = y_hat[0, :, 0].detach().cpu().numpy()
    Qin = aux["Q_in"][0, :].detach().cpu().numpy()
    Qin_bc = aux["Q_in_bc"][0, :].detach().cpu().numpy()
    phi = fields["phi"][0, :, 0].detach().cpu().numpy()

    # ABP
    fig1, ax = plt.subplots(figsize=(11, 4))
    ax.plot(tb, y_true, label="True ABP")
    ax.plot(tb, y_pred, label="Pred ABP", alpha=0.9)
    ax.set_title("ABP: true vs prediction")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Pressure (mmHg)")
    ax.legend(); plt.tight_layout()
    fig1.savefig(os.path.join(outdir, "abp_comparison.png"), dpi=300)

    # Flow
    fig2, ax = plt.subplots(figsize=(11, 3))
    ax.plot(tb, Qin, label="Q(x=0)")
    ax.plot(tb, Qin_bc, "--", label="BC head", alpha=0.8)
    ax.set_title("Inlet Flow"); ax.set_xlabel("Time (s)"); ax.set_ylabel("Flow (mL/s)")
    ax.legend(); plt.tight_layout()
    fig2.savefig(os.path.join(outdir, "flow.png"), dpi=300)

    # Training curves with tau
    ep = np.arange(1, len(history["loss"]) + 1)
    fig3, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0, 0].plot(ep, history["loss"], label="Total")
    axes[0, 0].plot(ep, history["rec"], label="Rec")
    axes[0, 0].plot(ep, history["op"], label="Op")
    axes[0, 0].plot(ep, history["phys"], label="Phys")
    axes[0, 0].plot(ep, history["param"], label="Param")
    axes[0, 0].set_title("Loss Curves"); axes[0, 0].legend()
    
    axes[0, 1].plot(ep, history["R1"], label="R1")
    axes[0, 1].plot(ep, history["R2"], label="R2")
    axes[0, 1].plot(ep, history["C"], label="C")
    axes[0, 1].set_title("Windkessel Parameters"); axes[0, 1].legend()
    
    # tau plot
    axes[1, 0].plot(ep, history["tau"], 'g-', lw=2)
    axes[1, 0].set_title("τ = R₂ × C")
    axes[1, 0].set_xlabel("Epoch"); axes[1, 0].set_ylabel("τ (seconds)")
    
    axes[1, 1].plot(ep, history["lr"])
    axes[1, 1].set_title("Learning Rate")
    axes[1, 1].set_xlabel("Epoch"); axes[1, 1].set_yscale("log")
    
    plt.tight_layout()
    fig3.savefig(os.path.join(outdir, "training_curves.png"), dpi=300)

    # Validation metrics plot (if available)
    val_mae = history.get("val_mae", [])
    val_finite = [v for v in val_mae if np.isfinite(v)]
    if val_finite:
        val_ep = [i + 1 for i, v in enumerate(val_mae) if np.isfinite(v)]
        val_rmse = [history["val_rmse"][i] for i in range(len(val_mae)) if np.isfinite(val_mae[i])]
        val_corr = [history["val_corr"][i] for i in range(len(val_mae)) if np.isfinite(val_mae[i])]
        val_sbp = [history["val_sbp_mae"][i] for i in range(len(val_mae)) if np.isfinite(val_mae[i])]
        val_dbp = [history["val_dbp_mae"][i] for i in range(len(val_mae)) if np.isfinite(val_mae[i])]
        val_map = [history["val_map_mae"][i] for i in range(len(val_mae)) if np.isfinite(val_mae[i])]

        fig4, axes4 = plt.subplots(2, 2, figsize=(12, 8))
        axes4[0, 0].plot(val_ep, val_finite, "o-", label="MAE")
        axes4[0, 0].plot(val_ep, val_rmse, "s-", label="RMSE")
        axes4[0, 0].set_title("Validation Error (mmHg)")
        axes4[0, 0].set_xlabel("Epoch"); axes4[0, 0].set_ylabel("mmHg")
        axes4[0, 0].legend()

        axes4[0, 1].plot(val_ep, val_corr, "o-", color="teal")
        axes4[0, 1].set_title("Validation Correlation")
        axes4[0, 1].set_xlabel("Epoch"); axes4[0, 1].set_ylabel("Pearson r")
        axes4[0, 1].set_ylim(0.0, 1.0)

        axes4[1, 0].plot(val_ep, val_sbp, "^-", label="SBP MAE")
        axes4[1, 0].plot(val_ep, val_dbp, "v-", label="DBP MAE")
        axes4[1, 0].plot(val_ep, val_map, "D-", label="MAP MAE")
        axes4[1, 0].set_title("Clinical BP Errors (mmHg)")
        axes4[1, 0].set_xlabel("Epoch"); axes4[1, 0].set_ylabel("MAE (mmHg)")
        axes4[1, 0].legend()

        # Train loss vs val loss
        val_loss = [history["val_loss"][i] for i in range(len(val_mae)) if np.isfinite(val_mae[i])]
        train_rec = [history["rec"][i] for i in range(len(val_mae)) if np.isfinite(val_mae[i])]
        axes4[1, 1].plot(val_ep, train_rec, "o-", label="Train rec loss")
        axes4[1, 1].plot(val_ep, val_loss, "s-", label="Val loss (MSE)")
        axes4[1, 1].set_title("Train vs Val Loss")
        axes4[1, 1].set_xlabel("Epoch"); axes4[1, 1].legend()

        best_ep = history.get("best_epoch", -1)
        if best_ep > 0 and best_ep in val_ep:
            for ax in axes4.flat:
                ax.axvline(best_ep, color="red", linestyle="--", alpha=0.4, label=f"best@{best_ep}")

        plt.tight_layout()
        fig4.savefig(os.path.join(outdir, "validation_curves.png"), dpi=300)
    
    plt.close('all')

    if ema is not None:
        ema.restore(model)


def _batch_to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _batch_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_batch_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_batch_to_cpu(v) for v in obj)
    return obj


def _tensor_summary_1d(x: torch.Tensor) -> dict:
    x = x.detach().float().cpu().view(-1)
    if x.numel() == 0:
        return {}
    q = torch.quantile(x, torch.tensor([0.05, 0.50, 0.95], dtype=x.dtype))
    return {
        "mean": float(x.mean()),
        "std": float(x.std(unbiased=False)),
        "min": float(x.min()),
        "p05": float(q[0]),
        "p50": float(q[1]),
        "p95": float(q[2]),
        "max": float(x.max()),
    }


def _wk_summary_from_rows(rows: list[dict]) -> dict:
    if not rows:
        return {}
    out = {}
    for key in rows[0].keys():
        vals = torch.cat([row[key].detach().cpu().view(-1) for row in rows], dim=0)
        out[key] = _tensor_summary_1d(vals)
    return out


def _save_training_snapshot(
    *,
    epoch: int,
    seed: int,
    artifact_tag: str,
    train_mode: str,
    manifest_csv: str,
    model,
    ema,
    history: dict,
    wk_epoch_summary: dict | None = None,
):
    os.makedirs("runs", exist_ok=True)
    reference_params = _unwrap_compiled_model(model).get_windkessel_params()
    save_dict = {
        "seed": seed,
        "epoch": epoch,
        "train_mode": train_mode,
        "manifest_csv": manifest_csv,
        "model_state": export_model_state_dict(model),
        "history": checkpoint_history(history),
        "windkessel_reference_params": reference_params,
        "windkessel_reference_params_note": (
            "Reference WK parameters implied by wk_param_head bias only; "
            "not the inferred patient/window-specific WK distribution."
        ),
        "windkessel_epoch_summary": wk_epoch_summary or {},
        "windkessel_params": reference_params,
        "windkessel_params_note": (
            "DEPRECATED: use windkessel_reference_params. "
            "This is not the patient/window-specific inferred WK distribution."
        ),
    }
    if ema is not None:
        save_dict["ema_state"] = export_ema_state_dict(ema)
    ckpt_path = f"runs/run_seed_{seed:02d}_{artifact_tag}_ep{epoch:03d}.pt"
    torch.save(save_dict, ckpt_path)

    return ckpt_path



def build_tiny_patient_manifest(src_csv: str, dst_csv: str, n_patients: int = 3, rows_per_patient: int = 8):
    df = pd.read_csv(src_csv)
    if "subject_id" not in df.columns:
        raise ValueError("Manifest must contain subject_id.")

    keep_ids = (
        df["subject_id"]
        .dropna()
        .drop_duplicates()
        .iloc[:n_patients]
        .tolist()
    )

    tiny = (
        df[df["subject_id"].isin(keep_ids)]
        .groupby("subject_id", group_keys=False)
        .head(rows_per_patient)
        .reset_index(drop=True)
    )

    Path(dst_csv).parent.mkdir(parents=True, exist_ok=True)
    tiny.to_csv(dst_csv, index=False)
    print(f"[tiny-manifest] kept subject_ids={keep_ids}")
    print(f"[tiny-manifest] rows={len(tiny)}")
    print(f"[tiny-manifest] saved to {dst_csv}")
    return dst_csv




if __name__ == "__main__":
    task = os.getenv("PINN_TASK", "").strip()
    if task:
        raise RuntimeError("Data preparation tasks are not part of training_v4.py.")

    from torch.utils.data import DataLoader
    from hipno.data.dataset_vitaldb4 import MaterializedVitalDBWaveformDataset, TauDecayTargetConfig

    TRAIN_MODE = resolve_train_mode()
    DEVICE = get_device()
    print("Using device:", DEVICE)
    print(f"[training_v4] Training mode: {TRAIN_MODE}")

    # Auto-detect memory architecture and set optimal DataLoader config
    DL_CFG = resolve_dataloader_config(DEVICE)
    UNIFIED_MEMORY = DL_CFG["unified_memory"]
    print(f"[training_v4] Unified memory: {UNIFIED_MEMORY}")

    dt_units = os.getenv("PINN_DT_UNITS", "").strip().lower()
    if dt_units not in {"seconds", "second", "sec", "s", "hz", "frequency", "freq", "sample_rate", "sampling_rate"}:
        raise RuntimeError(
            "training_v4 requires PINN_DT_UNITS=seconds or PINN_DT_UNITS=hz before launch. "
            "dataset_vitaldb4.py currently emits seconds as dt=1/fs."
        )
    print(f"[training_v4] PINN_DT_UNITS={dt_units}")

    N_EPOCHS = _env_int("PINN_EPOCHS", 90)
    MAX_STEPS_PER_EPOCH = _env_int("PINN_MAX_STEPS", 9000)
    WARMUP_STEPS = _env_int("PINN_WARMUP_STEPS", 3000)
    PHASE_PRETRAIN_EPOCHS = _env_int("PINN_PHASE_PRETRAIN_EPOCHS", 10)
    RECON_END_EPOCH = _env_int("PINN_RECON_END_EPOCH", 32)
    TAU_END_EPOCH = _env_int("PINN_TAU_END_EPOCH", 48)
    R2_END_EPOCH = _env_int("PINN_R2_END_EPOCH", 60)
    BATCH_SIZE = _env_int("PINN_BATCH_SIZE", 16)
    NUM_WORKERS = DL_CFG["num_workers"]
    BUFFER_SIZE = DL_CFG["shuffle_buffer"]
    EVAL_BUFFER_SIZE = DL_CFG["eval_buffer"]
    EVAL_MAX_STEPS = _env_int("PINN_EVAL_MAX_STEPS", 500)
    EVAL_EVERY_N_EPOCHS = _env_int("PINN_EVAL_EVERY_N_EPOCHS", 1)
    PREFETCH_FACTOR = DL_CFG["prefetch_factor"]
    PIN_MEMORY = DL_CFG["pin_memory"]
    NON_BLOCKING = DL_CFG["non_blocking"]
    PERSISTENT_WORKERS = DL_CFG["persistent_workers"] and NUM_WORKERS > 0
    ARROW_USE_THREADS = _env_bool("PINN_ARROW_USE_THREADS", False)
    USE_AMP = _env_bool("PINN_USE_AMP", True)
    ema_decay = _env_float("PINN_EMA_DECAY", 0.995)
    seeds = _env_int_list("PINN_SEEDS", [0])
    MILESTONE_EPOCHS = sorted(
        {
            ep
            for ep in _env_int_list(
                "PINN_MILESTONE_EPOCHS",
                [1, 10, 30, 32, 48, 60, 72, 80, 90],
            )
            if ep > 0
        }
    )

    lambda_rec = _env_float("PINN_LAMBDA_REC", 1.0)
    lambda_op = _env_float("PINN_LAMBDA_OP", 0.05)
    lambda_phys = _env_float("PINN_LAMBDA_PHYS", 0.20)
    lambda_param = _env_float("PINN_LAMBDA_PARAM", 0.05)
    lambda_co = _env_float("PINN_LAMBDA_CO", 0.0)
    lambda_co_supervised = _env_float("PINN_LAMBDA_CO_SUPERVISED", 0.0)
    lambda_nibp = _env_float("PINN_LAMBDA_NIBP", 0.0)
    lambda_cvp = _env_float("PINN_LAMBDA_CVP", 0.0)
    lambda_tau_dia = _env_float("PINN_LAMBDA_TAU_DIA", 0.0)
    EMIT_TAU_TARGETS = _env_bool("PINN_EMIT_TAU_TARGETS", lambda_tau_dia > 0.0)
    pde_collocation_time = _env_int("PINN_PDE_COLLOCATION_TIME", 24)
    pde_collocation_x = _env_int("PINN_PDE_COLLOCATION_X", 6)
    group_ramp_epochs = _env_int("PINN_GROUP_RAMP_EPOCHS", 12)
    wk_delta_initial_scale = _env_float("PINN_WK_DELTA_INITIAL_SCALE", 0.02)
    wk_delta_full_epoch = _env_int("PINN_WK_DELTA_FULL_EPOCH", R2_END_EPOCH)
    nibp_full_epoch = _env_int("PINN_NIBP_FULL_EPOCH", RECON_END_EPOCH + 13)
    co_supervised_start_epoch = _env_int("PINN_CO_SUPERVISED_START_EPOCH", RECON_END_EPOCH + 5)
    co_supervised_full_epoch = _env_int("PINN_CO_SUPERVISED_FULL_EPOCH", TAU_END_EPOCH + 7)
    cvp_full_epoch = _env_int("PINN_CVP_FULL_EPOCH", TAU_END_EPOCH + 12)
    tau_dia_start_epoch = _env_int("PINN_TAU_DIA_START_EPOCH", RECON_END_EPOCH)
    tau_dia_full_epoch = _env_int("PINN_TAU_DIA_FULL_EPOCH", TAU_END_EPOCH)
    w_qalign = _env_float("PINN_W_QALIGN", 0.0)
    w_qvar = _env_float("PINN_W_QVAR", 0.0)
    w_dia_qin = _env_float("PINN_W_DIA_QIN", 0.0)
    dia_qin_ratio_tol = _env_float("PINN_DIA_QIN_RATIO_TOL", 0.10)
    dia_qin_sys_frac_end = _env_float("PINN_DIA_QIN_SYS_FRAC_END", 0.45)
    dia_qin_dia_frac_start = _env_float("PINN_DIA_QIN_DIA_FRAC_START", 0.60)
    w_abp_residual_reg = _env_float("PINN_W_ABP_RESIDUAL_REG", 0.10)
    w_qtransport = _env_float("PINN_W_QTRANSPORT", 0.0)
    w_pressure_aux = _env_float("PINN_W_PRESSURE_AUX", 0.5)
    w_flow_support = _env_float("PINN_W_FLOW_SUPPORT", 0.0)
    w_prior = _env_float("PINN_W_PRIOR", 0.75)
    w_abp_stats = _env_float("PINN_W_ABP_STATS", 6.5)
    encoder_temporal_stride = _env_int("PINN_ENCODER_TEMPORAL_STRIDE", 1)
    CHUNK_DURATION = _env_float("PINN_CHUNK_DURATION", 10.0)
    GRID_POINTS = _env_int("PINN_GRID_POINTS", 250)
    eval_split = os.getenv("PINN_EVAL_SPLIT", "validation").strip().lower() or "validation"

    if NUM_WORKERS < 0:
        raise ValueError("PINN_NUM_WORKERS must be non-negative.")
    if NUM_WORKERS > 0 and PREFETCH_FACTOR <= 0:
        raise ValueError("PINN_PREFETCH_FACTOR must be positive when workers are enabled.")

    co_cfg = COPriorConfig()
    train_meta_csv = _resolve_meta_csv("training")
    eval_meta_csv = _resolve_meta_csv(eval_split)
    train_manifest_rows = len(pd.read_csv(train_meta_csv))
    eval_manifest_rows = len(pd.read_csv(eval_meta_csv))
    materialized_manifest = os.getenv(
        "PINN_MATERIALIZED_WINDOWS_MANIFEST",
        _default_materialized_windows_manifest(),
    ).strip()
    selected_windows_csv = os.getenv(
        "PINN_SELECTED_WINDOWS_CSV",
        DEFAULT_SELECTED_WINDOWS_CSV,
    ).strip()
    print(f"[training_v4] Data root: {_data_root()}")
    print(f"[training_v4] Materialized windows manifest: {materialized_manifest}")
    print(f"[training_v4] Selected windows CSV: {selected_windows_csv}")
    print(f"[training_v4] Training metadata actually used: {train_meta_csv}")
    print(f"[training_v4] Training rows: {train_manifest_rows}")
    print(f"[training_v4] Eval split: {eval_split}")
    print(f"[training_v4] Eval metadata actually used: {eval_meta_csv}")
    print(f"[training_v4] Eval rows: {eval_manifest_rows}")
    print(
        "[training_v4] Materialized loader: using vitaldb_clean.py clean-window shards; "
        "no raw stream chunking or eligibility scan is run during training."
    )
    print(
        "[training_v4] DataLoader config: "
        f"batch_size={BATCH_SIZE}, workers={NUM_WORKERS}, "
        f"persistent_workers={PERSISTENT_WORKERS and NUM_WORKERS > 0}, "
        f"prefetch_factor={PREFETCH_FACTOR if NUM_WORKERS > 0 else 'n/a'}, "
        f"pin_memory={PIN_MEMORY and DEVICE.type == 'cuda'}, "
        f"shuffle_buffer={BUFFER_SIZE}, arrow_use_threads={ARROW_USE_THREADS}"
    )

    if lambda_co > 0:
        omr_csv = _resolve_omr_csv()
        print(f"[training_v4] Using OMR table for optional CO prior: {omr_csv}")
        subject_bsa_map = build_subject_bsa_map_from_omr(omr_csv, cfg=co_cfg)
        co_prior_map = {
            int(sid): float(bsa_to_co_prior_ml_s(bsa, cfg=co_cfg))
            for sid, (_, _, bsa) in subject_bsa_map.items()
        }
        print(f"[training_v4] Precomputed CO priors: {len(co_prior_map)}")
    else:
        subject_bsa_map = None
        co_prior_map = {}
        print("[training_v4] PINN_LAMBDA_CO=0; training without external CO prior.")

    artifact_tag = os.getenv("PINN_ARTIFACT_TAG", "training_v4").strip() or "training_v4"
    print(
        f"[training_v4] budget: epochs={N_EPOCHS}, max_steps={MAX_STEPS_PER_EPOCH}, "
        f"warmup={WARMUP_STEPS}, phase_pretrain={PHASE_PRETRAIN_EPOCHS}, "
        f"chunk_duration={CHUNK_DURATION}s, M={GRID_POINTS}, "
        f"encoder_stride={encoder_temporal_stride}, seeds={seeds}"
    )
    print(
        f"[training_v4] loss groups: rec={lambda_rec}, op={lambda_op}, "
        f"phys={lambda_phys}, param={lambda_param}; pde_collocation=({pde_collocation_time}, {pde_collocation_x}); "
        f"group_ramp_epochs={group_ramp_epochs}"
    )
    print(
        f"[training_v4] sparse aux: "
        f"nibp={lambda_nibp} full_epoch={nibp_full_epoch}; "
        f"co_sup={lambda_co_supervised} start_epoch={co_supervised_start_epoch} full_epoch={co_supervised_full_epoch}; "
        f"cvp={lambda_cvp} full_epoch={cvp_full_epoch}; "
        f"tau_dia={lambda_tau_dia} start_epoch={tau_dia_start_epoch} full_epoch={tau_dia_full_epoch}"
    )
    print(f"[training_v4] emit tau targets: {EMIT_TAU_TARGETS}")
    print(f"[training_v4] EMA decay: {ema_decay}")
    print(
        f"[training_v4] diastolic Qin: weight={w_dia_qin}, ratio_tol={dia_qin_ratio_tol}, "
        f"sys_end={dia_qin_sys_frac_end}, dia_start={dia_qin_dia_frac_start}"
    )
    print(f"[training_v4] ABP residual regularization weight: {w_abp_residual_reg}")
    print(
        f"[training_v4] secondary weights: qalign={w_qalign}, qvar={w_qvar}, "
        f"qtransport={w_qtransport}, pressure_aux={w_pressure_aux}, "
        f"flow_support={w_flow_support}, prior={w_prior}, abp_stats={w_abp_stats}"
    )
    print(
        "[training_v4] curriculum: "
        f"phase=1-{PHASE_PRETRAIN_EPOCHS}, "
        f"recon={PHASE_PRETRAIN_EPOCHS + 1}-{RECON_END_EPOCH}, "
        f"tau={RECON_END_EPOCH + 1}-{TAU_END_EPOCH}, "
        f"r2={TAU_END_EPOCH + 1}-{R2_END_EPOCH}, "
        f"joint={R2_END_EPOCH + 1}-{N_EPOCHS}; "
        f"wk_delta_initial={wk_delta_initial_scale}, wk_delta_full_epoch={wk_delta_full_epoch}"
    )
    print(f"[training_v4] milestone epochs: {MILESTONE_EPOCHS if MILESTONE_EPOCHS else 'none'}")

    all_hist = {}
    tau_target_cfg = TauDecayTargetConfig(min_tau_sec=TAU_MIN_SEC, max_tau_sec=TAU_MAX_SEC)

    for seed in seeds:
        print(f"\n==================== SEED {seed} ====================")
        seed_everything(seed, deterministic=False)

        g = torch.Generator()
        g.manual_seed(seed)

        ds = MaterializedVitalDBWaveformDataset(
            metadata_csv=train_meta_csv,
            input_signals=["II", "PLETH"],
            output_signals=["ABP"],
            meta_fields=("subject_id", "record_id", "hadm_id"),
            chunk_duration=CHUNK_DURATION,
            forecast_duration=0.0,
            M=GRID_POINTS,
            normalize_t=True,
            shuffle=True,
            buffer_size=BUFFER_SIZE,
            emit_t=False,
            emit_x_locs=False,
            emit_coords=False,
            emit_phase_targets=True,
            emit_beat_bounds=True,
            emit_tau_targets=EMIT_TAU_TARGETS,
            tau_target_config=tau_target_cfg,
            arrow_use_threads=ARROW_USE_THREADS,
        )
        loader_kwargs = {
            "batch_size": BATCH_SIZE,
            "collate_fn": ds.collate_fn,
            "num_workers": NUM_WORKERS,
            "pin_memory": (PIN_MEMORY and DEVICE.type == "cuda"),
            "persistent_workers": (PERSISTENT_WORKERS and NUM_WORKERS > 0),
            "worker_init_fn": seed_worker,
            "generator": g,
        }
        if NUM_WORKERS > 0:
            loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR
            loader_kwargs["multiprocessing_context"] = dataloader_worker_context()
        dl = DataLoader(ds, **loader_kwargs)

        eval_ds = MaterializedVitalDBWaveformDataset(
            metadata_csv=eval_meta_csv,
            input_signals=["II", "PLETH"],
            output_signals=["ABP"],
            meta_fields=("subject_id", "record_id", "hadm_id"),
            chunk_duration=CHUNK_DURATION,
            forecast_duration=0.0,
            M=GRID_POINTS,
            normalize_t=True,
            shuffle=False,
            buffer_size=EVAL_BUFFER_SIZE,
            emit_t=False,
            emit_x_locs=False,
            emit_coords=False,
            emit_phase_targets=True,
            emit_beat_bounds=True,
            emit_tau_targets=EMIT_TAU_TARGETS,
            tau_target_config=tau_target_cfg,
            arrow_use_threads=ARROW_USE_THREADS,
        )
        eval_dl = DataLoader(
            eval_ds,
            batch_size=BATCH_SIZE,
            collate_fn=eval_ds.collate_fn,
            num_workers=0,
            pin_memory=(PIN_MEMORY and DEVICE.type == "cuda"),
        )
        reference_batch = _batch_to_cpu(next(iter(eval_dl)))

        try:
            loader_len = len(dl)
            print("len(dl) =", loader_len)
        except TypeError:
            loader_len = None
            print("len(dl) is not defined (IterableDataset)")

        train_steps_per_epoch = MAX_STEPS_PER_EPOCH
        if loader_len is not None:
            train_steps_per_epoch = min(MAX_STEPS_PER_EPOCH, max(1, loader_len))

        total_steps_budget = max(1, N_EPOCHS * train_steps_per_epoch)
        effective_warmup_steps = min(WARMUP_STEPS, total_steps_budget)
        print(f"[training_v4] total_steps = {N_EPOCHS} x {train_steps_per_epoch} = {total_steps_budget}")

        milestone_epochs_for_run = [ep for ep in MILESTONE_EPOCHS if ep <= N_EPOCHS]

        def epoch_end_callback(*, epoch, model, ema, history, metrics, wk_epoch_summary):
            del metrics
            if epoch not in milestone_epochs_for_run:
                return
            ckpt_path = _save_training_snapshot(
                epoch=epoch,
                seed=seed,
                artifact_tag=artifact_tag,
                train_mode=TRAIN_MODE,
                manifest_csv=train_meta_csv,
                model=model,
                ema=ema,
                history=history,
                wk_epoch_summary=wk_epoch_summary,
            )
            print(f"[training_v4] Saved milestone checkpoint: {ckpt_path}")

        model, ema, hist = train_pinn_deeponet(
            dl,
            co_prior_map=co_prior_map,
            default_co_ml_s=85.0,
            n_epochs=N_EPOCHS,
            lr=1e-4,
            device=DEVICE,
            nx=16,
            encoder_temporal_stride=encoder_temporal_stride,
            operator_time_points=GRID_POINTS,
            grad_clip=1.0,
            phase_pretrain_epochs=PHASE_PRETRAIN_EPOCHS,
            use_amp=USE_AMP,
            max_steps_per_epoch=train_steps_per_epoch,
            warmup_steps=effective_warmup_steps,
            min_lr_ratio=0.01,
            ema_decay=ema_decay,
            lambda_rec=lambda_rec,
            lambda_op=lambda_op,
            lambda_phys=lambda_phys,
            lambda_param=lambda_param,
            lambda_co=lambda_co,
            lambda_co_supervised=lambda_co_supervised,
            lambda_nibp=lambda_nibp,
            lambda_cvp=lambda_cvp,
            lambda_tau_dia=lambda_tau_dia,
            w_beat=0.5,
            w_abp_stats=w_abp_stats,
            w_inlet=0.0,
            w_wk=0.1,
            w_rtot=0.5,
            w_pc_periodic=0.1,
            w_flow_smooth=0.12,
            w_latent_smooth=0.05,
            w_qalign=w_qalign,
            w_qvar=w_qvar,
            w_qtransport=w_qtransport,
            w_dia_qin=w_dia_qin,
            dia_qin_sys_frac_end=dia_qin_sys_frac_end,
            dia_qin_dia_frac_start=dia_qin_dia_frac_start,
            dia_qin_ratio_tol=dia_qin_ratio_tol,
            w_flow_support=w_flow_support,
            w_pressure_aux=w_pressure_aux,
            w_abp_residual_reg=w_abp_residual_reg,
            w_subject_param_consistency=0.05,
            qalign_min_lag_frac=0.05,
            qalign_max_lag_frac=0.24,
            w_pde_max=0.05,
            pde_collocation_time=pde_collocation_time,
            pde_collocation_x=pde_collocation_x,
            group_ramp_epochs=group_ramp_epochs,
            w_prior=w_prior,
            recon_end_epoch=RECON_END_EPOCH,
            tau_end_epoch=TAU_END_EPOCH,
            r2_end_epoch=R2_END_EPOCH,
            wk_delta_initial_scale=wk_delta_initial_scale,
            wk_delta_full_epoch=wk_delta_full_epoch,
            nibp_full_epoch=nibp_full_epoch,
            co_supervised_start_epoch=co_supervised_start_epoch,
            co_supervised_full_epoch=co_supervised_full_epoch,
            cvp_full_epoch=cvp_full_epoch,
            tau_dia_start_epoch=tau_dia_start_epoch,
            tau_dia_full_epoch=tau_dia_full_epoch,
            epoch_end_callback=epoch_end_callback,
            eval_dataloader=eval_dl,
            eval_max_steps=EVAL_MAX_STEPS,
            eval_every_n_epochs=EVAL_EVERY_N_EPOCHS,
            non_blocking=NON_BLOCKING,
        )

        all_hist[seed] = hist

        os.makedirs("runs", exist_ok=True)
        reference_params = _unwrap_compiled_model(model).get_windkessel_params()
        wk_epoch_summary = hist["wk_epoch_summary"][-1] if hist.get("wk_epoch_summary") else {}
        save_dict = {
            "seed": seed,
            "train_mode": TRAIN_MODE,
            "manifest_csv": train_meta_csv,
            "eval_manifest_csv": eval_meta_csv,
            "model_state": export_model_state_dict(model),
            "history": checkpoint_history(hist),
            "windkessel_reference_params": reference_params,
            "windkessel_reference_params_note": (
                "Reference WK parameters implied by wk_param_head bias only; "
                "not the inferred patient/window-specific WK distribution."
            ),
            "windkessel_epoch_summary": wk_epoch_summary,
            "windkessel_params": reference_params,
            "windkessel_params_note": (
                "DEPRECATED: use windkessel_reference_params. "
                "This is not the patient/window-specific inferred WK distribution."
            ),
        }
        if ema is not None:
            save_dict["ema_state"] = export_ema_state_dict(ema)
        run_path = f"runs/run_seed_{seed:02d}_{artifact_tag}.pt"
        torch.save(save_dict, run_path)
        print(f"[training_v4] Saved final checkpoint: {run_path}")

        # Save best-validation-model checkpoint if validation was run
        best_state = hist.get("best_model_state")
        if best_state is not None:
            best_save = {
                "seed": seed,
                "train_mode": TRAIN_MODE,
                "manifest_csv": train_meta_csv,
                "eval_manifest_csv": eval_meta_csv,
                "model_state": best_state,
                "best_epoch": hist["best_epoch"],
                "best_val_score": hist["best_val_score"],
                "best_model_metric": hist["best_model_metric"],
                "history": checkpoint_history(hist),
            }
            best_ema = hist.get("best_ema_state")
            if best_ema is not None:
                best_save["ema_state"] = best_ema
            best_path = f"runs/run_seed_{seed:02d}_{artifact_tag}_best.pt"
            torch.save(best_save, best_path)
            print(
                f"[training_v4] Saved best checkpoint: {best_path} "
                f"(epoch {hist['best_epoch']}, "
                f"{hist['best_model_metric']}={hist['best_val_score']:.4f})"
            )

        visualize_results(
            model,
            hist,
            reference_batch,
            device=DEVICE,
            outdir=f"figs_seed_{artifact_tag}_{seed:02d}",
            ema=ema,
            operator_time_points=GRID_POINTS,
        )

        del eval_dl, eval_ds, dl, ds
