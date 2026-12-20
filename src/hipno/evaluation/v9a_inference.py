"""Strict shared inference utilities for training_v9_tauA artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Collection

import numpy as np
import torch

from hipno.models import training_v9_tauA as v9a


TAU_CHECKPOINT_ARCHITECTURE = "training_v9_tau_slow_wk_routed"
TAU_CHECKPOINT_VARIANT = "training_v9_tauA_slow_wk_routed_morphology_external"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_list(value: Any, n: int, *, key: str) -> list[Any]:
    if value is None:
        raise KeyError(f"Batch is missing required field {key!r}.")
    if torch.is_tensor(value):
        result = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, np.ndarray):
        result = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        result = list(value)
    else:
        result = [value]
    if len(result) != n:
        raise RuntimeError(f"Field {key!r} has length {len(result)}, expected {n}.")
    return result


def tensor_1d(
    batch: dict[str, Any],
    key: str,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    value = batch.get(key)
    if value is None:
        raise KeyError(f"Batch is missing required tensor field {key!r}.")
    if torch.is_tensor(value):
        result = value.to(device=device, dtype=dtype).reshape(-1)
    else:
        result = torch.as_tensor(as_list(value, n, key=key), device=device, dtype=dtype).reshape(-1)
    if result.numel() != n:
        raise RuntimeError(f"Tensor field {key!r} has {result.numel()} values, expected {n}.")
    return result


def bool_1d(batch: dict[str, Any], key: str, n: int, device: torch.device) -> torch.Tensor:
    value = batch.get(key)
    if value is None:
        raise KeyError(f"Batch is missing required boolean field {key!r}.")
    if torch.is_tensor(value):
        raw = value.to(device=device).reshape(-1)
        if raw.dtype == torch.bool:
            result = raw
        else:
            if raw.is_floating_point() and not bool(torch.isfinite(raw).all().item()):
                raise ValueError(f"Boolean field {key!r} contains non-finite values.")
            if not bool(((raw == 0) | (raw == 1)).all().item()):
                raise ValueError(f"Boolean field {key!r} must contain only booleans or numeric 0/1.")
            result = raw.bool()
    else:
        parsed: list[bool] = []
        for item in as_list(value, n, key=key):
            if isinstance(item, np.generic):
                item = item.item()
            if isinstance(item, bool):
                parsed.append(item)
            elif isinstance(item, (int, float)) and math.isfinite(float(item)) and float(item) in {0.0, 1.0}:
                parsed.append(bool(item))
            elif isinstance(item, str) and item.strip().lower() in {"true", "false"}:
                parsed.append(item.strip().lower() == "true")
            else:
                raise ValueError(
                    f"Boolean field {key!r} must contain only booleans, numeric 0/1, "
                    f"or true/false strings; got {item!r}."
                )
        result = torch.as_tensor(parsed, device=device, dtype=torch.bool)
    if result.numel() != n:
        raise RuntimeError(f"Boolean field {key!r} has {result.numel()} values, expected {n}.")
    return result


def nibp_valid_mask(batch: dict[str, Any], n: int) -> torch.Tensor:
    device = torch.device("cpu")
    dtype = torch.float32
    sbp = tensor_1d(batch, "nibp_sbp_label", n, device, dtype)
    dbp = tensor_1d(batch, "nibp_dbp_label", n, device, dtype)
    map_value = tensor_1d(batch, "nibp_map_label", n, device, dtype)
    delta = tensor_1d(batch, "nearest_nibp_delta_sec", n, device, dtype)
    valid = bool_1d(batch, "nibp_valid", n, device)
    finite = (
        torch.isfinite(sbp)
        & torch.isfinite(dbp)
        & torch.isfinite(map_value)
        & torch.isfinite(delta)
    )
    inconsistent = valid & ~finite
    if bool(inconsistent.any().item()):
        rows = torch.nonzero(inconsistent, as_tuple=False).reshape(-1).tolist()
        raise ValueError(
            "Rows declared nibp_valid=True must have finite SBP, DBP, MAP, and "
            f"nearest-NIBP delta values; inconsistent rows={rows[:8]}."
        )
    return valid


def select_batch_rows(batch: dict[str, Any], keep: torch.Tensor, n: int) -> dict[str, Any]:
    keep = keep.detach().cpu().reshape(-1).bool()
    if keep.numel() != n:
        raise RuntimeError(f"Selection mask has {keep.numel()} values, expected {n}.")
    indices = torch.nonzero(keep, as_tuple=False).reshape(-1)
    selected: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == n:
            selected[key] = value.index_select(0, indices.to(value.device))
        elif isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == n:
            selected[key] = value[indices.numpy()]
        elif isinstance(value, list) and len(value) == n:
            selected[key] = [value[int(index)] for index in indices.tolist()]
        elif isinstance(value, tuple) and len(value) == n:
            selected[key] = tuple(value[int(index)] for index in indices.tolist())
        else:
            selected[key] = value
    return selected


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda")
    if name == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested but is unavailable.")
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {name!r}.")


def load_checkpoint_state(
    checkpoint: dict[str, Any],
    state_name: str,
    *,
    parameter_names: Collection[str] | None = None,
) -> dict[str, torch.Tensor]:
    model_state = checkpoint.get("model_state")
    if not isinstance(model_state, dict):
        raise TypeError("Checkpoint model_state must be a state-dict mapping.")
    if state_name == "model":
        return model_state
    if state_name != "ema":
        raise ValueError(f"Unsupported checkpoint state {state_name!r}.")
    ema_state = checkpoint.get("ema_state")
    if not isinstance(ema_state, dict):
        raise TypeError("EMA evaluation requires checkpoint ema_state to be a state-dict mapping.")
    if parameter_names is None:
        raise ValueError("EMA evaluation requires the model's exact parameter-name collection.")
    expected_keys = set(parameter_names)
    observed_keys = set(ema_state)
    if observed_keys != expected_keys:
        missing = sorted(expected_keys - observed_keys)
        unexpected = sorted(observed_keys - expected_keys)
        raise RuntimeError(
            "EMA state must cover every model parameter exactly; "
            f"missing={missing}, unexpected={unexpected}."
        )
    merged = dict(model_state)
    for key, value in ema_state.items():
        if key not in merged:
            raise KeyError(f"EMA key {key!r} is absent from model_state.")
        if tuple(value.shape) != tuple(merged[key].shape):
            raise RuntimeError(
                f"EMA shape mismatch for {key!r}: {tuple(value.shape)} versus {tuple(merged[key].shape)}."
            )
        merged[key] = value
    return merged


def validate_v9a_checkpoint(
    checkpoint: dict[str, Any],
    state: dict[str, torch.Tensor],
) -> None:
    architecture = checkpoint.get("architecture")
    if architecture != TAU_CHECKPOINT_ARCHITECTURE:
        raise RuntimeError(
            f"Checkpoint architecture is {architecture!r}, expected {TAU_CHECKPOINT_ARCHITECTURE!r}."
        )
    variant = checkpoint.get("training_variant")
    if variant != TAU_CHECKPOINT_VARIANT:
        raise RuntimeError(
            f"Checkpoint training_variant is {variant!r}, expected {TAU_CHECKPOINT_VARIANT!r}."
        )
    required = (
        "direct_blend_alpha",
        "direct_abp_head.net.0.weight",
        "nibp_conditioner.encoder.0.weight",
        "wk_param_head.0.weight",
    )
    missing = [key for key in required if key not in state]
    if missing:
        raise RuntimeError(f"Checkpoint is missing required v9A state keys: {missing}")


def json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return json_clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(json_clean(payload), indent=2) + "\n", encoding="utf-8")
