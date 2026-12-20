#!/usr/bin/env python3
"""Compare HIPNO and INN-PAR on the provenance-locked seed 42 cohort.

The script first validates the historical 14-window cohort's original
``plot_summary.json`` binding (checkpoint, state, test metadata, endpoint, and
selection CSV), recovers every materialized window by an exact identity plus
start/end match, and reproduces the historical 10 s HIPNO metrics. INN-PAR is
loaded only after all 14 HIPNO provenance checks pass.

HIPNO receives the complete 10 s ECG/PPG window on its 250-point operator grid.
INN-PAR receives the first 5 s of the exact same raw PPG window, resampled to
125 Hz (625 points) and augmented with the gradient channel used in training.
Only the first 5 s are plotted and scored on a shared 125 Hz display grid.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hipno.models import training_v9_core as v9c
from hipno.models import training_v9_tauA as v9a
from hipno.data.dataset_vitaldb4 import MaterializedVitalDBWaveformDataset
from hipno.evaluation.v9a_inference import load_checkpoint_state, validate_v9a_checkpoint


EXPECTED_WINDOWS = 14
EXPECTED_GROUP_COUNTS = {"best": 10, "middle": 2, "worst": 2}
COHORT_EXPECTED_PATIENTS = {"seed42": 6}
COHORT_ORDER = ("seed42",)
HIPNO_GRID_POINTS = 250
CHUNK_DURATION_SEC = 10.0
DISPLAY_DURATION_SEC = 5.0
INNPAR_FS_HZ = 125.0
INNPAR_SIGNAL_LENGTH = 625
HIPNO_HIDDEN_DIM = 256
HIPNO_LATENT_DIM = 64
HIPNO_NX = 16
HIPNO_ENCODER_TEMPORAL_STRIDE = 1
INPUT_SIGNALS = ("II", "PLETH")
PPG_CHANNEL_INDEX = INPUT_SIGNALS.index("PLETH")
AXES_FONT_SIZE = 14
DEFAULT_AUDIT_MAE_ATOL = 0.02
DEFAULT_AUDIT_RMSE_ATOL = 0.02
DEFAULT_AUDIT_R_ATOL = 0.002


@dataclass(frozen=True)
class CohortSpec:
    label: str
    hipno_checkpoint: Path
    selection_summary_json: Path
    selected_csv: Path
    expected_patients: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit and plot the historical seed42 fixed waveform cohort "
            "against the INN-PAR checkpoint."
        )
    )
    parser.add_argument("--seed42_ckpt", required=True)
    parser.add_argument("--seed42_selection_summary_json", required=True)
    parser.add_argument("--seed42_selected_csv", required=True)
    parser.add_argument("--innpar_ckpt", required=True)
    parser.add_argument("--meta_csv", required=True)
    parser.add_argument("--innpar_repo", default="INNPAR-PPG2ABP")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--hipno_state", choices=("ema", "model"), default="ema")
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--amp", type=int, choices=(0, 1), default=1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--arrow_use_threads", type=int, choices=(0, 1), default=0)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--audit_mae_atol", type=float, default=DEFAULT_AUDIT_MAE_ATOL)
    parser.add_argument("--audit_rmse_atol", type=float, default=DEFAULT_AUDIT_RMSE_ATOL)
    parser.add_argument("--audit_r_atol", type=float, default=DEFAULT_AUDIT_R_ATOL)
    return parser.parse_args()


def _require_file(path: str | Path, name: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {name}: {resolved}")
    return resolved


def _require_dir(path: str | Path, name: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Missing {name}: {resolved}")
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_same_regular_file(observed: Path, expected: Path, name: str) -> None:
    if not observed.is_file() or not expected.is_file():
        raise FileNotFoundError(
            f"{name} requires two existing regular files: observed={observed}, expected={expected}."
        )
    if not os.path.samefile(observed, expected):
        raise ValueError(f"{name} mismatch: observed={observed}, expected={expected}.")


def _load_and_validate_selection_summary(
    summary_path: Path,
    *,
    selected_csv: Path,
    hipno_checkpoint: Path,
    meta_csv: Path,
    checkpoint_state: str,
) -> dict[str, Any]:
    if not os.path.samefile(summary_path.parent, selected_csv.parent):
        raise ValueError(
            "Selection summary and selected CSV must be in the same historical output directory: "
            f"summary={summary_path}, selected={selected_csv}."
        )
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if not isinstance(summary, dict):
        raise TypeError(f"Selection summary must be a JSON object: {summary_path}")

    required = {
        "checkpoint",
        "checkpoint_state",
        "meta_csv",
        "split",
        "abp_endpoint",
        "dt_units",
        "n_plots",
        "selected_csv",
    }
    missing = sorted(required - set(summary))
    if missing:
        raise ValueError(f"Selection summary is missing required fields {missing}: {summary_path}")

    historical_checkpoint = _require_file(summary["checkpoint"], "historical HIPNO checkpoint")
    historical_meta_csv = _require_file(summary["meta_csv"], "historical test metadata CSV")
    _require_same_regular_file(
        hipno_checkpoint,
        historical_checkpoint,
        "HIPNO checkpoint versus historical plot summary",
    )
    _require_same_regular_file(
        meta_csv,
        historical_meta_csv,
        "test metadata versus historical plot summary",
    )

    expected_scalars = {
        "checkpoint_state": checkpoint_state,
        "split": "test",
        "abp_endpoint": "blend",
        "dt_units": "seconds",
        "n_plots": EXPECTED_WINDOWS,
    }
    for key, expected in expected_scalars.items():
        observed = summary[key]
        if observed != expected:
            raise ValueError(
                f"Historical selection summary field {key!r} mismatch: "
                f"observed={observed!r}, expected={expected!r}."
            )

    recorded_selected = Path(str(summary["selected_csv"]))
    if recorded_selected.is_absolute():
        recorded_selected = _require_file(recorded_selected, "historical selected-window CSV")
        _require_same_regular_file(
            selected_csv,
            recorded_selected,
            "selected CSV versus historical plot summary",
        )
    else:
        expected_tail = (selected_csv.parent.name, selected_csv.name)
        if len(recorded_selected.parts) < 2 or tuple(recorded_selected.parts[-2:]) != expected_tail:
            raise ValueError(
                "Historical relative selected_csv path does not identify the supplied sibling CSV: "
                f"recorded={recorded_selected}, expected suffix={expected_tail}."
            )

    return summary


def _canonical_id(value: Any) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "nan"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
        number = float(value)
        return str(int(number)) if number.is_integer() else format(number, ".17g")
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return "nan"
    return text


def _window_identity(subject_id: Any, record_id: Any, clean_window_order: Any) -> tuple[str, str, int]:
    order = float(clean_window_order)
    if not math.isfinite(order) or not order.is_integer():
        raise ValueError(f"clean_window_order must be an integer, got {clean_window_order!r}.")
    return _canonical_id(subject_id), _canonical_id(record_id), int(order)


def _load_fixed_selection(path: Path, expected_patients: int) -> pd.DataFrame:
    if expected_patients <= 0:
        raise ValueError(f"expected_patients must be positive, got {expected_patients}.")
    frame = pd.read_csv(path)
    required = {
        "plot_index",
        "fit_group",
        "fit_rank",
        "subject_id",
        "record_id",
        "clean_window_order",
        "start",
        "end",
        "abp_endpoint",
        "abp_mae",
        "abp_rmse",
        "abp_corr",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Fixed selection CSV is missing columns: {missing}")
    if len(frame) != EXPECTED_WINDOWS:
        raise ValueError(f"Expected exactly {EXPECTED_WINDOWS} selected windows, found {len(frame)}.")

    frame = frame.copy()
    frame["plot_index"] = pd.to_numeric(frame["plot_index"], errors="raise").astype(int)
    if sorted(frame["plot_index"].tolist()) != list(range(1, EXPECTED_WINDOWS + 1)):
        raise ValueError("plot_index must contain each integer from 1 through 14 exactly once.")
    frame["fit_group"] = frame["fit_group"].astype(str)
    observed_groups = frame.groupby("fit_group", dropna=False).size().to_dict()
    if observed_groups != EXPECTED_GROUP_COUNTS:
        raise ValueError(
            f"Fixed cohort group counts changed: observed={observed_groups}, "
            f"expected={EXPECTED_GROUP_COUNTS}."
        )
    endpoints = set(frame["abp_endpoint"].astype(str))
    if endpoints != {"blend"}:
        raise ValueError(f"The fixed cohort must come from HIPNO blend selection; found {sorted(endpoints)}.")

    identities = [
        _window_identity(row.subject_id, row.record_id, row.clean_window_order)
        for row in frame.itertuples(index=False)
    ]
    if len(set(identities)) != EXPECTED_WINDOWS:
        raise ValueError("Fixed selection contains duplicate subject/record/window identities.")
    frame["_identity"] = identities
    frame["_subject_key"] = [identity[0] for identity in identities]
    frame["_record_key"] = [identity[1] for identity in identities]
    if frame["_subject_key"].nunique() != expected_patients:
        raise ValueError(
            f"Expected exactly {expected_patients} patients, found {frame['_subject_key'].nunique()}."
        )
    return frame.sort_values("plot_index", kind="mergesort").reset_index(drop=True)


def _write_filtered_metadata(meta_path: Path, selected: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    meta = pd.read_csv(meta_path)
    required = {"subject_id", "record_id", "parquet", "fs", "n_selected_windows", "n_rows"}
    missing = sorted(required - set(meta.columns))
    if missing:
        raise ValueError(f"Test metadata is missing columns required for strict record filtering: {missing}")

    meta = meta.copy()
    meta["_subject_key"] = meta["subject_id"].map(_canonical_id)
    meta["_record_key"] = meta["record_id"].map(_canonical_id)
    selected_pairs = set(zip(selected["_subject_key"], selected["_record_key"]))
    meta_pairs = list(zip(meta["_subject_key"], meta["_record_key"]))
    filtered = meta.loc[[pair in selected_pairs for pair in meta_pairs]].copy()
    observed_pairs = set(zip(filtered["_subject_key"], filtered["_record_key"]))
    missing_pairs = sorted(selected_pairs - observed_pairs)
    if missing_pairs:
        raise ValueError(f"Selected records are absent from test metadata: {missing_pairs}")

    resolved_parquets: list[str] = []
    missing_parquets: list[str] = []
    for raw_path in filtered["parquet"].astype(str):
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = (meta_path.parent / path).resolve()
        if not path.is_file():
            missing_parquets.append(str(path))
        resolved_parquets.append(str(path))
    if missing_parquets:
        raise FileNotFoundError(
            "Filtered test metadata references missing parquet files; first missing path="
            f"{missing_parquets[0]}"
        )

    filtered["parquet"] = resolved_parquets
    filtered = filtered.drop(columns=["_subject_key", "_record_key"])
    filtered.to_csv(out_path, index=False)
    return filtered


def _resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
        return torch.device("cuda")
    if name == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested but is unavailable.")
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {name!r}")


def _make_dataset(meta_csv: Path, arrow_use_threads: bool) -> MaterializedVitalDBWaveformDataset:
    return MaterializedVitalDBWaveformDataset(
        metadata_csv=str(meta_csv),
        input_signals=list(INPUT_SIGNALS),
        output_signals=["ABP"],
        meta_fields=("subject_id", "record_id", "hadm_id"),
        chunk_duration=CHUNK_DURATION_SEC,
        forecast_duration=0.0,
        M=HIPNO_GRID_POINTS,
        normalize_t=True,
        shuffle=False,
        buffer_size=1,
        emit_t=False,
        emit_x_locs=False,
        emit_coords=False,
        emit_phase_targets=False,
        emit_beat_bounds=False,
        emit_tau_targets=False,
        emit_matched_events=False,
        arrow_use_threads=arrow_use_threads,
    )


def _as_list(value: Any, n: int, key: str) -> list[Any]:
    if value is None:
        raise KeyError(f"Batch is missing {key!r}.")
    if torch.is_tensor(value):
        result = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, np.ndarray):
        result = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        result = list(value)
    else:
        result = [value]
    if len(result) != n:
        raise RuntimeError(f"Batch field {key!r} has {len(result)} rows, expected {n}.")
    return result


def _select_batch_rows(batch: dict[str, Any], indices: list[int], n: int) -> dict[str, Any]:
    index_tensor = torch.as_tensor(indices, dtype=torch.long)
    selected: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == n:
            selected[key] = value.index_select(0, index_tensor.to(value.device))
        elif isinstance(value, np.ndarray) and value.ndim > 0 and int(value.shape[0]) == n:
            selected[key] = value[np.asarray(indices, dtype=int)]
        elif isinstance(value, list) and len(value) == n:
            selected[key] = [value[index] for index in indices]
        elif isinstance(value, tuple) and len(value) == n:
            selected[key] = tuple(value[index] for index in indices)
        else:
            selected[key] = value
    return selected


def _load_hipno(path: Path, state_name: str, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"HIPNO checkpoint must be a dictionary, got {type(checkpoint)!r}.")
    model = v9a.DirectWaveformDeepONet1DFlowPINN(
        hidden_dim=HIPNO_HIDDEN_DIM,
        latent_dim=HIPNO_LATENT_DIM,
        nx=HIPNO_NX,
        encoder_temporal_stride=HIPNO_ENCODER_TEMPORAL_STRIDE,
    )
    state = load_checkpoint_state(
        checkpoint,
        state_name,
        parameter_names=dict(model.named_parameters()),
    )
    validate_v9a_checkpoint(checkpoint, state)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint


def _load_module(module_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python module from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_innpar(checkpoint_path: Path, repo: Path, device: torch.device):
    network_path = _require_file(repo / "network.py", "INN-PAR network.py")
    network = _load_module(network_path, "_fixed_window_innpar_network")
    model = network.INNPAR()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise TypeError("INN-PAR final.pth must contain a non-empty PyTorch state_dict.")
    non_tensor = [key for key, value in state.items() if not torch.is_tensor(value)]
    if non_tensor:
        raise TypeError(f"INN-PAR checkpoint is not a pure state_dict; non-tensor keys={non_tensor[:8]}.")
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, network_path


def _resample_window(signal: np.ndarray, target_length: int) -> np.ndarray:
    signal = np.asarray(signal)
    if signal.ndim != 1 or signal.size < 2:
        raise ValueError(f"Expected a 1D signal with at least two points, got {signal.shape}.")
    if not np.isfinite(signal).all():
        raise ValueError("Signal contains non-finite values.")
    source_pos = np.linspace(0.0, 1.0, num=signal.size, endpoint=False, dtype=np.float64)
    target_pos = np.linspace(0.0, 1.0, num=target_length, endpoint=False, dtype=np.float64)
    return np.interp(target_pos, source_pos, signal).astype(np.float32, copy=False)


def _innpar_input(ppg_625: np.ndarray) -> torch.Tensor:
    ppg = torch.from_numpy(np.asarray(ppg_625, dtype=np.float32).copy()).unsqueeze(0)
    kernel = torch.tensor([[[-1.0, 0.0, 1.0]]], dtype=torch.float32)
    gradient = F.conv1d(ppg.unsqueeze(0), kernel, padding=1).squeeze(0)
    two_channel = torch.cat((ppg, gradient), dim=0)
    remainder = int(two_channel.shape[-1]) % 4
    if remainder:
        two_channel = F.pad(two_channel, (0, 4 - remainder), mode="constant", value=0.0)
    return two_channel


def _waveform_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if prediction.shape != reference.shape or prediction.ndim != 1:
        raise ValueError(f"Metric arrays must be matching 1D arrays, got {prediction.shape} and {reference.shape}.")
    if prediction.size < 6 or not np.isfinite(prediction).all() or not np.isfinite(reference).all():
        raise ValueError("Metric arrays require at least six finite paired samples.")
    error = prediction - reference
    pred_sd = float(np.std(prediction))
    ref_sd = float(np.std(reference))
    correlation = float(np.corrcoef(prediction, reference)[0, 1]) if pred_sd > 0.0 and ref_sd > 0.0 else float("nan")
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "bias": float(np.mean(error)),
        "r": correlation,
        "pred_sbp": float(np.max(prediction)),
        "pred_dbp": float(np.min(prediction)),
        "pred_map": float(np.mean(prediction)),
        "true_sbp": float(np.max(reference)),
        "true_dbp": float(np.min(reference)),
        "true_map": float(np.mean(reference)),
    }


def _historical_hipno_metrics(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    prediction = prediction.float().reshape(-1)
    reference = reference.float().reshape(-1)
    mask = mask.bool().reshape(-1)
    if prediction.shape != reference.shape or mask.shape != reference.shape:
        raise ValueError(
            "Historical HIPNO metric tensors must have identical 1D shapes: "
            f"pred={tuple(prediction.shape)}, ref={tuple(reference.shape)}, mask={tuple(mask.shape)}."
        )
    if int(mask.sum().item()) < 6:
        raise ValueError("Historical HIPNO metrics require at least six valid ABP samples.")
    if not bool(torch.isfinite(prediction[mask]).all().item()):
        raise ValueError("HIPNO prediction contains non-finite values on valid samples.")
    if not bool(torch.isfinite(reference[mask]).all().item()):
        raise ValueError("ABP reference contains non-finite values on valid samples.")

    error = (prediction - reference).masked_fill(~mask, 0.0)
    denominator = mask.float().sum()
    mae = error.abs().sum() / denominator
    rmse = torch.sqrt(error.pow(2).sum() / denominator)

    pred_valid = prediction[mask]
    ref_valid = reference[mask]
    pred_centered = pred_valid - pred_valid.mean()
    ref_centered = ref_valid - ref_valid.mean()
    pred_norm = pred_centered.pow(2).sum()
    ref_norm = ref_centered.pow(2).sum()
    if float(pred_norm.detach().cpu()) == 0.0 or float(ref_norm.detach().cpu()) == 0.0:
        correlation = float("nan")
    else:
        correlation = float(
            (pred_centered * ref_centered)
            .sum()
            .div(torch.sqrt(pred_norm * ref_norm))
            .detach()
            .cpu()
        )
    return {
        "mae": float(mae.detach().cpu()),
        "rmse": float(rmse.detach().cpu()),
        "r": correlation,
    }


def _metric_audit_pass(observed: float, expected: float, atol: float) -> bool:
    return bool(
        math.isfinite(observed)
        and math.isfinite(expected)
        and math.isclose(observed, expected, rel_tol=0.0, abs_tol=atol)
    )


def _slug(value: Any) -> str:
    return "".join(character if character.isalnum() or character in {"-", "_"} else "_" for character in str(value))


def _build_single_figure(row: dict[str, Any], waveform: dict[str, np.ndarray]):
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    ax.plot(waveform["time_sec"], waveform["true_abp"], color="black", linewidth=1.5, label="Observed ABP")
    ax.plot(waveform["time_sec"], waveform["hipno_abp"], color="#0072B2", linewidth=1.25, label="HIPNO")
    ax.plot(waveform["time_sec"], waveform["innpar_abp"], color="#D55E00", linewidth=1.15, label="INN-PAR")
    ax.set_xlim(0.0, DISPLAY_DURATION_SEC)
    ax.set_xlabel("Time (s)", fontsize=AXES_FONT_SIZE)
    ax.set_ylabel("ABP (mmHg)", fontsize=AXES_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=AXES_FONT_SIZE)
    ax.grid(True, color="#D9D9D9", linewidth=0.6)
    group_label = str(row["fit_group"]).capitalize()
    ax.set_title(
        f"{str(row['cohort'])} | {int(row['plot_index']):02d} | "
        f"{group_label} {int(row['fit_rank'])} | "
        f"Patient {row['subject_id']} | {row['record_id']}\n"
        f"MAE: HIPNO {float(row['hipno_mae_5s']):.2f}, INN-PAR {float(row['innpar_mae_5s']):.2f} mmHg",
        fontsize=10,
    )
    ax.legend(loc="upper right", frameon=False, ncol=3)
    fig.tight_layout()
    return fig


def _plot_one(row: dict[str, Any], waveform: dict[str, np.ndarray], out_stem: Path, dpi: int) -> list[Path]:
    fig = _build_single_figure(row, waveform)
    import matplotlib.pyplot as plt

    outputs = [out_stem.with_suffix(".png"), out_stem.with_suffix(".pdf")]
    fig.savefig(outputs[0], dpi=int(dpi), bbox_inches="tight", facecolor="white")
    fig.savefig(outputs[1], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return outputs


def _plot_contact_sheet(
    cohort: str,
    rows: list[dict[str, Any]],
    waveforms: dict[tuple[str, str, str, int], dict[str, np.ndarray]],
    out_path: Path,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    ncols = 2
    nrows = int(math.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.2, 2.55 * nrows), squeeze=False)
    handles = None
    labels = None
    for ax, row in zip(axes.reshape(-1), rows):
        identity = (
            cohort,
            *_window_identity(row["subject_id"], row["record_id"], row["clean_window_order"]),
        )
        waveform = waveforms[identity]
        ax.plot(waveform["time_sec"], waveform["true_abp"], color="black", linewidth=1.15, label="Observed ABP")
        ax.plot(waveform["time_sec"], waveform["hipno_abp"], color="#0072B2", linewidth=1.0, label="HIPNO")
        ax.plot(waveform["time_sec"], waveform["innpar_abp"], color="#D55E00", linewidth=0.95, label="INN-PAR")
        ax.set_xlim(0.0, DISPLAY_DURATION_SEC)
        ax.grid(True, color="#D9D9D9", linewidth=0.5)
        ax.set_title(
            f"{int(row['plot_index']):02d} | {str(row['fit_group']).capitalize()} {int(row['fit_rank'])} | "
            f"Patient {row['subject_id']} | MAE H/I {float(row['hipno_mae_5s']):.2f}/{float(row['innpar_mae_5s']):.2f}",
            fontsize=9,
        )
        ax.set_xlabel("Time (s)", fontsize=AXES_FONT_SIZE)
        ax.set_ylabel("ABP (mmHg)", fontsize=AXES_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=AXES_FONT_SIZE)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
    for ax in axes.reshape(-1)[len(rows) :]:
        ax.axis("off")
    if handles is not None:
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.997))
    fig.suptitle(f"{cohort}: fixed test windows", fontsize=AXES_FONT_SIZE, y=1.012)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _write_multipage_pdf(
    rows: list[dict[str, Any]],
    waveforms: dict[tuple[str, str, str, int], dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(out_path) as pdf:
        for row in rows:
            key = (
                str(row["cohort"]),
                *_window_identity(row["subject_id"], row["record_id"], row["clean_window_order"]),
            )
            fig = _build_single_figure(row, waveforms[key])
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)


def _json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _selected_descriptive_summary(metrics: pd.DataFrame, prefix: str) -> dict[str, float]:
    summary: dict[str, float] = {}
    for metric in ("mae", "rmse", "bias", "r"):
        values = pd.to_numeric(metrics[f"{prefix}_{metric}_5s"], errors="raise").to_numpy(dtype=float)
        summary[metric] = float(np.mean(values)) if np.isfinite(values).all() else float("nan")
    return summary


def _recover_hipno_cohort(
    spec: CohortSpec,
    *,
    selected: pd.DataFrame,
    filtered_meta_path: Path,
    audit_path: Path,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    checkpoint_state: str,
    batch_size: int,
    num_workers: int,
    arrow_use_threads: bool,
    audit_tolerances: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, Any], pd.DataFrame]:
    hipno, checkpoint = _load_hipno(spec.hipno_checkpoint, checkpoint_state, device)
    dataset = _make_dataset(filtered_meta_path, arrow_use_threads)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=dataset.collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    selected_by_identity = {
        identity: row
        for identity, row in zip(selected["_identity"], selected.to_dict(orient="records"))
    }
    recovered_by_identity: dict[tuple[str, str, int], dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    common_time = np.arange(INNPAR_SIGNAL_LENGTH, dtype=np.float64) / INNPAR_FS_HZ

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            raw_batch_size = int(batch["input"].shape[0])
            subjects = _as_list(batch.get("subject_id"), raw_batch_size, "subject_id")
            records = _as_list(batch.get("record_id"), raw_batch_size, "record_id")
            orders = _as_list(batch.get("clean_window_order"), raw_batch_size, "clean_window_order")
            identities = [
                _window_identity(subjects[index], records[index], orders[index])
                for index in range(raw_batch_size)
            ]
            wanted_indices = [
                index for index, identity in enumerate(identities) if identity in selected_by_identity
            ]
            if not wanted_indices:
                continue

            selected_batch = _select_batch_rows(batch, wanted_indices, raw_batch_size)
            wanted_identities = [identities[index] for index in wanted_indices]
            duplicates = [identity for identity in wanted_identities if identity in recovered_by_identity]
            if duplicates:
                raise RuntimeError(
                    f"{spec.label}: selected window appeared more than once in materialized data: {duplicates[0]}"
                )

            raw_input_cpu = selected_batch["input"]
            raw_output_cpu = selected_batch["output"]
            raw_mask_cpu = selected_batch["output_mask"]
            if raw_input_cpu.ndim != 3 or int(raw_input_cpu.shape[-1]) != len(INPUT_SIGNALS):
                raise RuntimeError(f"Unexpected raw input shape: {tuple(raw_input_cpu.shape)}")
            if raw_output_cpu.ndim != 2 or raw_mask_cpu.shape != raw_output_cpu.shape:
                raise RuntimeError(
                    f"Unexpected raw ABP/mask shapes: {tuple(raw_output_cpu.shape)}, {tuple(raw_mask_cpu.shape)}"
                )

            x = raw_input_cpu.to(device)
            y = raw_output_cpu.to(device)
            mask = raw_mask_cpu.to(device)
            selected_batch_size = int(x.shape[0])
            source_length = int(x.shape[1])
            raw_dt = v9c._broadcast_dt(
                selected_batch["dt"], selected_batch_size, source_length, device, x.dtype
            )
            raw_dt = v9c._calibrate_dt(raw_dt)
            x_grid, y_grid, mask_grid, dt_grid = v9c._resample_to_operator_grid(
                x, y, mask, raw_dt, HIPNO_GRID_POINTS
            )
            nibp_features = v9a._nibp_features_from_batch(
                selected_batch,
                device=device,
                dtype=x_grid.dtype,
                require_all_valid=True,
            )
            amp_context = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
            with amp_context:
                hipno_prediction, _, _ = hipno(
                    x_grid,
                    dt_seconds=dt_grid,
                    nibp_features=nibp_features,
                )
            hipno_bt = v9c._to_bt2d(hipno_prediction).float()
            true_bt = v9c._to_bt2d(y_grid).float()
            hipno_bt, true_bt, aligned_mask = v9c._align_bt(hipno_bt, true_bt, mask_grid)

            starts = _as_list(selected_batch.get("start"), selected_batch_size, "start")
            ends = _as_list(selected_batch.get("end"), selected_batch_size, "end")
            dt_values = selected_batch["dt"].detach().cpu().reshape(-1).numpy().astype(np.float64)
            if dt_values.size != selected_batch_size:
                raise RuntimeError(
                    f"Expected {selected_batch_size} scalar dt values, found {dt_values.size}."
                )

            for row_index, identity in enumerate(wanted_identities):
                selection_row = selected_by_identity[identity]
                observed_start = float(starts[row_index])
                observed_end = float(ends[row_index])
                expected_start = float(selection_row["start"])
                expected_end = float(selection_row["end"])
                if not math.isclose(observed_start, expected_start, rel_tol=0.0, abs_tol=1e-6):
                    raise RuntimeError(
                        f"{spec.label}: start mismatch for {identity}: "
                        f"materialized={observed_start}, selection={expected_start}."
                    )
                if not math.isclose(observed_end, expected_end, rel_tol=0.0, abs_tol=1e-6):
                    raise RuntimeError(
                        f"{spec.label}: end mismatch for {identity}: "
                        f"materialized={observed_end}, selection={expected_end}."
                    )

                dt_seconds = float(dt_values[row_index])
                if not math.isfinite(dt_seconds) or dt_seconds <= 0.0:
                    raise RuntimeError(f"{spec.label}: invalid source dt for {identity}: {dt_seconds}")
                source_fs = 1.0 / dt_seconds
                expected_source_length = int(round(source_fs * CHUNK_DURATION_SEC))
                first_five_length = int(round(source_fs * DISPLAY_DURATION_SEC))
                if source_length != expected_source_length:
                    raise RuntimeError(
                        f"{spec.label}: source length mismatch for {identity}: observed={source_length}, "
                        f"expected={expected_source_length} from fs={source_fs:.9g}."
                    )
                if first_five_length <= 1 or first_five_length > source_length:
                    raise RuntimeError(
                        f"{spec.label}: invalid first-5-s source length for {identity}: {first_five_length}"
                    )
                if not bool(raw_mask_cpu[row_index, :first_five_length].all().item()):
                    raise RuntimeError(
                        f"{spec.label}: first 5 s ABP target has invalid samples for {identity}."
                    )

                ppg_raw = raw_input_cpu[row_index, :first_five_length, PPG_CHANNEL_INDEX].numpy()
                true_raw = raw_output_cpu[row_index, :first_five_length].numpy()
                ppg_common = _resample_window(ppg_raw, INNPAR_SIGNAL_LENGTH)
                true_common = _resample_window(true_raw, INNPAR_SIGNAL_LENGTH)

                hipno_dt = float(dt_grid[row_index, 0, 0].detach().cpu())
                hipno_time = np.arange(HIPNO_GRID_POINTS, dtype=np.float64) * hipno_dt
                if common_time[-1] > hipno_time[-1]:
                    raise RuntimeError(
                        f"{spec.label}: HIPNO grid does not cover the first 5 s for {identity}."
                    )
                hipno_full = hipno_bt[row_index].detach().cpu().numpy().astype(np.float64)
                hipno_common = np.interp(common_time, hipno_time, hipno_full).astype(np.float32)
                reproduced = _historical_hipno_metrics(
                    hipno_bt[row_index],
                    true_bt[row_index],
                    aligned_mask[row_index],
                )
                historical = {
                    "mae": float(selection_row["abp_mae"]),
                    "rmse": float(selection_row["abp_rmse"]),
                    "r": float(selection_row["abp_corr"]),
                }
                audit_passes = {
                    metric: _metric_audit_pass(
                        reproduced[metric], historical[metric], audit_tolerances[metric]
                    )
                    for metric in ("mae", "rmse", "r")
                }
                audit_row = {
                    "cohort": spec.label,
                    "plot_index": int(selection_row["plot_index"]),
                    "subject_id": identity[0],
                    "record_id": identity[1],
                    "clean_window_order": identity[2],
                    "selection_start": expected_start,
                    "materialized_start": observed_start,
                    "selection_end": expected_end,
                    "materialized_end": observed_end,
                    "identity_and_time_match": True,
                }
                for metric in ("mae", "rmse", "r"):
                    audit_row[f"historical_{metric}_10s"] = historical[metric]
                    audit_row[f"reproduced_{metric}_10s"] = reproduced[metric]
                    audit_row[f"abs_delta_{metric}_10s"] = abs(
                        reproduced[metric] - historical[metric]
                    )
                    audit_row[f"{metric}_audit_atol"] = audit_tolerances[metric]
                    audit_row[f"{metric}_audit_pass"] = audit_passes[metric]
                audit_row["all_audit_checks_pass"] = bool(all(audit_passes.values()))
                audit_rows.append(audit_row)

                recovered_by_identity[identity] = {
                    "cohort": spec.label,
                    "identity": identity,
                    "selection": selection_row,
                    "ppg_common": ppg_common,
                    "true_common": true_common,
                    "hipno_common": hipno_common,
                    "source_fs_hz": source_fs,
                    "reproduced_10s": reproduced,
                }

            print(
                f"[hipno audit] cohort={spec.label} batch={batch_idx} "
                f"recovered={len(recovered_by_identity)}/{EXPECTED_WINDOWS}",
                flush=True,
            )
            if len(recovered_by_identity) == EXPECTED_WINDOWS:
                break

    audit = pd.DataFrame(audit_rows)
    if not audit.empty:
        audit = audit.sort_values("plot_index", kind="mergesort").reset_index(drop=True)
    audit.to_csv(audit_path, index=False)

    missing_identities = sorted(set(selected_by_identity) - set(recovered_by_identity))
    if missing_identities:
        raise RuntimeError(
            f"{spec.label}: failed to recover {len(missing_identities)} selected windows; "
            f"first missing={missing_identities[0]}. Partial audit: {audit_path}"
        )
    if len(audit) != EXPECTED_WINDOWS:
        raise RuntimeError(
            f"{spec.label}: expected {EXPECTED_WINDOWS} audit rows, found {len(audit)}: {audit_path}"
        )
    failed = audit.loc[~audit["all_audit_checks_pass"].astype(bool)]
    if not failed.empty:
        maxima = {
            metric: float(audit[f"abs_delta_{metric}_10s"].max())
            for metric in ("mae", "rmse", "r")
        }
        raise RuntimeError(
            f"{spec.label}: HIPNO metric reproduction failed for {len(failed)}/{EXPECTED_WINDOWS} "
            f"windows; max absolute deltas={maxima}. INN-PAR was not loaded. Audit: {audit_path}"
        )

    recovered = [
        recovered_by_identity[identity]
        for identity in selected.sort_values("plot_index", kind="mergesort")["_identity"]
    ]
    checkpoint_info = {
        "path": str(spec.hipno_checkpoint),
        "sha256": _sha256(spec.hipno_checkpoint),
        "state": checkpoint_state,
        "architecture": checkpoint.get("architecture"),
        "training_variant": checkpoint.get("training_variant"),
    }
    del hipno
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return recovered, checkpoint_info, audit


def _run_innpar(
    recovered: list[dict[str, Any]],
    *,
    checkpoint_path: Path,
    repo: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[Path, list[dict[str, Any]]]:
    innpar, network_path = _load_innpar(checkpoint_path, repo, device)
    with torch.no_grad():
        for start in range(0, len(recovered), batch_size):
            batch_rows = recovered[start : start + batch_size]
            inputs = torch.stack(
                [_innpar_input(row["ppg_common"]) for row in batch_rows], dim=0
            ).to(device)
            output = innpar(inputs)
            if output.ndim != 3 or int(output.shape[0]) != len(batch_rows) or int(output.shape[1]) < 1:
                raise RuntimeError(f"Unexpected INN-PAR output shape: {tuple(output.shape)}")
            if int(output.shape[-1]) < INNPAR_SIGNAL_LENGTH:
                raise RuntimeError(
                    f"INN-PAR output is shorter than {INNPAR_SIGNAL_LENGTH}: {tuple(output.shape)}"
                )
            prediction = output[:, 0, :INNPAR_SIGNAL_LENGTH].float().detach().cpu().numpy()
            for row, values in zip(batch_rows, prediction):
                values = values.astype(np.float32, copy=False)
                if not np.isfinite(values).all():
                    raise RuntimeError(
                        f"INN-PAR produced non-finite ABP for {row['cohort']} {row['identity']}."
                    )
                row["innpar_common"] = values
    return network_path, recovered


def _materialize_metrics_and_waveforms(
    recovered: list[dict[str, Any]],
    waveform_dir: Path,
) -> tuple[pd.DataFrame, dict[tuple[str, str, str, int], dict[str, np.ndarray]]]:
    common_time = (np.arange(INNPAR_SIGNAL_LENGTH, dtype=np.float64) / INNPAR_FS_HZ).astype(
        np.float32
    )
    metric_rows: list[dict[str, Any]] = []
    waveforms: dict[tuple[str, str, str, int], dict[str, np.ndarray]] = {}
    for recovered_row in recovered:
        cohort = str(recovered_row["cohort"])
        identity = recovered_row["identity"]
        selection = recovered_row["selection"]
        true_common = recovered_row["true_common"]
        hipno_common = recovered_row["hipno_common"]
        innpar_common = recovered_row["innpar_common"]
        hipno_metrics = _waveform_metrics(hipno_common, true_common)
        innpar_metrics = _waveform_metrics(innpar_common, true_common)
        waveform = {
            "time_sec": common_time,
            "true_abp": true_common,
            "hipno_abp": hipno_common,
            "innpar_abp": innpar_common,
        }
        waveform_key = (cohort, *identity)
        waveforms[waveform_key] = waveform
        npz_path = waveform_dir / f"{cohort}_{int(selection['plot_index']):02d}.npz"
        np.savez_compressed(npz_path, **waveform)

        row: dict[str, Any] = {
            "cohort": cohort,
            "plot_index": int(selection["plot_index"]),
            "fit_group": str(selection["fit_group"]),
            "fit_rank": int(selection["fit_rank"]),
            "subject_id": identity[0],
            "record_id": identity[1],
            "clean_window_order": identity[2],
            "start": float(selection["start"]),
            "display_end": float(selection["start"]) + DISPLAY_DURATION_SEC,
            "source_fs_hz": float(recovered_row["source_fs_hz"]),
            "selection_hipno_mae_10s": float(selection["abp_mae"]),
            "selection_hipno_rmse_10s": float(selection["abp_rmse"]),
            "selection_hipno_r_10s": float(selection["abp_corr"]),
            "reproduced_hipno_mae_10s": float(recovered_row["reproduced_10s"]["mae"]),
            "reproduced_hipno_rmse_10s": float(recovered_row["reproduced_10s"]["rmse"]),
            "reproduced_hipno_r_10s": float(recovered_row["reproduced_10s"]["r"]),
            "waveform_npz": str(npz_path),
        }
        row.update({f"hipno_{key}_5s": value for key, value in hipno_metrics.items()})
        row.update({f"innpar_{key}_5s": value for key, value in innpar_metrics.items()})
        metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    order_map = {label: index for index, label in enumerate(COHORT_ORDER)}
    metrics["_cohort_order"] = metrics["cohort"].map(order_map)
    metrics = metrics.sort_values(
        ["_cohort_order", "plot_index"], kind="mergesort"
    ).drop(columns="_cohort_order").reset_index(drop=True)
    return metrics, waveforms


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0 or args.dpi <= 0:
        raise ValueError("batch_size and dpi must be positive; num_workers must be non-negative.")
    audit_tolerances = {
        "mae": float(args.audit_mae_atol),
        "rmse": float(args.audit_rmse_atol),
        "r": float(args.audit_r_atol),
    }
    if any(not math.isfinite(value) or value < 0.0 for value in audit_tolerances.values()):
        raise ValueError(f"Audit tolerances must be finite and non-negative: {audit_tolerances}")

    meta_csv = _require_file(args.meta_csv, "test metadata CSV")
    specs = [
        CohortSpec(
            label="seed42",
            hipno_checkpoint=_require_file(args.seed42_ckpt, "seed42 HIPNO checkpoint"),
            selection_summary_json=_require_file(
                args.seed42_selection_summary_json, "seed42 plot_summary.json"
            ),
            selected_csv=_require_file(args.seed42_selected_csv, "seed42 selected-window CSV"),
            expected_patients=COHORT_EXPECTED_PATIENTS["seed42"],
        ),
    ]
    out_dir = Path(args.out_dir).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_root = out_dir / "audits"
    waveform_dir = out_dir / "waveforms"
    figure_dir = out_dir / "figures"
    audit_root.mkdir()
    waveform_dir.mkdir()
    figure_dir.mkdir()

    existing_dt_units = os.getenv("PINN_DT_UNITS", "").strip().lower()
    if existing_dt_units and existing_dt_units not in {"seconds", "second", "sec", "s"}:
        raise RuntimeError(
            "MaterializedVitalDBWaveformDataset emits dt in seconds, but PINN_DT_UNITS is set to "
            f"{existing_dt_units!r}. Unset it or set it to seconds."
        )
    os.environ["PINN_DT_UNITS"] = "seconds"
    device = _resolve_device(args.device)
    use_amp = bool(args.amp) and device.type == "cuda"
    amp_dtype = v9c.resolve_amp_dtype(device) if use_amp else torch.float32

    all_recovered: list[dict[str, Any]] = []
    cohort_manifest: dict[str, Any] = {}
    for spec in specs:
        selection_summary = _load_and_validate_selection_summary(
            spec.selection_summary_json,
            selected_csv=spec.selected_csv,
            hipno_checkpoint=spec.hipno_checkpoint,
            meta_csv=meta_csv,
            checkpoint_state=args.hipno_state,
        )
        selected = _load_fixed_selection(spec.selected_csv, spec.expected_patients)
        cohort_audit_dir = audit_root / spec.label
        cohort_audit_dir.mkdir()
        filtered_meta_path = cohort_audit_dir / "fixed_cohort_testing_meta.csv"
        filtered_meta = _write_filtered_metadata(meta_csv, selected, filtered_meta_path)
        audit_path = cohort_audit_dir / "hipno_selection_provenance_audit.csv"
        recovered, checkpoint_info, audit = _recover_hipno_cohort(
            spec,
            selected=selected,
            filtered_meta_path=filtered_meta_path,
            audit_path=audit_path,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            checkpoint_state=args.hipno_state,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            arrow_use_threads=bool(args.arrow_use_threads),
            audit_tolerances=audit_tolerances,
        )
        all_recovered.extend(recovered)
        cohort_manifest[spec.label] = {
            "n_windows": EXPECTED_WINDOWS,
            "n_patients": spec.expected_patients,
            "historical_plot_summary_json": str(spec.selection_summary_json),
            "historical_plot_summary_json_sha256": _sha256(spec.selection_summary_json),
            "historical_checkpoint_path": str(Path(selection_summary["checkpoint"])),
            "checkpoint_path_matches_historical_summary": True,
            "historical_checkpoint_sha256_available": False,
            "current_checkpoint": checkpoint_info,
            "selected_csv": str(spec.selected_csv),
            "selected_csv_sha256": _sha256(spec.selected_csv),
            "filtered_test_meta_csv": str(filtered_meta_path),
            "n_filtered_metadata_rows": int(len(filtered_meta)),
            "provenance_audit_csv": str(audit_path),
            "provenance_audit_passed_windows": int(
                audit["all_audit_checks_pass"].astype(bool).sum()
            ),
            "max_abs_metric_delta": {
                metric: float(audit[f"abs_delta_{metric}_10s"].max())
                for metric in ("mae", "rmse", "r")
            },
        }

    if len(all_recovered) != EXPECTED_WINDOWS * len(COHORT_ORDER):
        raise RuntimeError(
            f"Expected {EXPECTED_WINDOWS * len(COHORT_ORDER)} provenance-audited windows, "
            f"found {len(all_recovered)}. INN-PAR was not loaded."
        )
    print("[hipno audit] all 14 windows passed; loading INN-PAR only now", flush=True)
    innpar_ckpt = _require_file(args.innpar_ckpt, "INN-PAR checkpoint")
    innpar_repo = _require_dir(args.innpar_repo, "INN-PAR source directory")
    innpar_network_path, all_recovered = _run_innpar(
        all_recovered,
        checkpoint_path=innpar_ckpt,
        repo=innpar_repo,
        device=device,
        batch_size=int(args.batch_size),
    )
    metrics, waveforms = _materialize_metrics_and_waveforms(all_recovered, waveform_dir)
    metrics_path = out_dir / "fixed14_window_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    individual_plot_paths: list[str] = []
    rendered_rows = metrics.to_dict(orient="records")
    for row in rendered_rows:
        key = (
            str(row["cohort"]),
            *_window_identity(row["subject_id"], row["record_id"], row["clean_window_order"]),
        )
        stem = (
            f"{row['cohort']}_{int(row['plot_index']):02d}_{row['fit_group']}_"
            f"{int(row['fit_rank']):02d}_sid{_slug(row['subject_id'])}_"
            f"rec{_slug(row['record_id'])}_win{int(row['clean_window_order'])}"
        )
        outputs = _plot_one(row, waveforms[key], figure_dir / stem, int(args.dpi))
        individual_plot_paths.extend(str(path) for path in outputs)

    contact_paths: dict[str, dict[str, str]] = {}
    for cohort in COHORT_ORDER:
        cohort_rows = metrics.loc[metrics["cohort"] == cohort].to_dict(orient="records")
        contact_png = figure_dir / f"{cohort}_contact_sheet.png"
        _plot_contact_sheet(cohort, cohort_rows, waveforms, contact_png, int(args.dpi))
        contact_paths[cohort] = {
            "png": str(contact_png),
            "pdf": str(contact_png.with_suffix(".pdf")),
        }
    multipage_pdf = figure_dir / "seed42_all_14_windows.pdf"
    _write_multipage_pdf(rendered_rows, waveforms, multipage_pdf)

    selection_warning = (
        "The 14-window cohort was selected previously using seed42 HIPNO 10 s ABP MAE "
        "(10 best, 2 middle, 2 worst). These are fixed qualitative examples, not an unbiased "
        "test cohort; aggregate values are descriptive only."
    )
    historical_integrity_limitation = (
        "The historical plot_summary.json did not store a checkpoint SHA256 value. "
        "This run verifies current-file path identity, checkpoint state, test metadata, exact "
        "window identity/start/end, and per-window 10 s metric reproduction, but cannot prove "
        "historical checkpoint byte identity cryptographically."
    )
    descriptive_by_cohort: dict[str, Any] = {}
    for cohort in COHORT_ORDER:
        cohort_metrics = metrics.loc[metrics["cohort"] == cohort]
        descriptive_by_cohort[cohort] = {
            "hipno": _selected_descriptive_summary(cohort_metrics, "hipno"),
            "innpar": _selected_descriptive_summary(cohort_metrics, "innpar"),
        }
    manifest = {
        "selection_warning": selection_warning,
        "historical_integrity_limitation": historical_integrity_limitation,
        "execution_order": [
            "validate historical plot-summary bindings",
            "recover exact materialized windows",
            "reproduce all historical 10 s HIPNO metrics",
            "load INN-PAR after all HIPNO audits pass",
            "infer and plot paired first-5-s waveforms",
        ],
        "innpar_loaded_only_after_all_hipno_audits_passed": True,
        "cohorts": cohort_manifest,
        "audit_absolute_tolerances": audit_tolerances,
        "innpar_checkpoint": str(innpar_ckpt),
        "innpar_checkpoint_sha256": _sha256(innpar_ckpt),
        "innpar_network_py": str(innpar_network_path),
        "innpar_network_py_sha256": _sha256(innpar_network_path),
        "test_meta_csv": str(meta_csv),
        "test_meta_csv_sha256": _sha256(meta_csv),
        "protocol": {
            "hipno_input": "complete 10 s ECG + PPG materialized window",
            "hipno_operator_grid_points": HIPNO_GRID_POINTS,
            "hipno_endpoint": "blend",
            "innpar_input": "first 5 s raw PPG from the exact same materialized window",
            "innpar_resampling": (
                "numpy linear interpolation with endpoint=False, identical to the 5 s launcher"
            ),
            "innpar_target_fs_hz": INNPAR_FS_HZ,
            "innpar_signal_length": INNPAR_SIGNAL_LENGTH,
            "innpar_channels": [
                "PLETH",
                "conv1d([-1,0,1], padding=1) PLETH gradient",
            ],
            "innpar_normalization": "none",
            "model_output_calibration_or_postprocessing": "none",
            "display_interval": "[window start, window start + 5 s)",
            "comparison_grid": "125 Hz, 625 points",
            "hipno_display_alignment": (
                "linear interpolation of the full 10 s HIPNO output onto the 125 Hz display grid"
            ),
            "reference_abp": (
                "first 5 s raw materialized ABP resampled by the same endpoint=False interpolation"
            ),
        },
        "runtime": {
            "device": str(device),
            "hipno_amp_enabled": use_amp,
            "hipno_amp_dtype": str(amp_dtype),
            "innpar_amp_enabled": False,
            "batch_size": int(args.batch_size),
            "num_workers": int(args.num_workers),
        },
        "descriptive_fixed_selection_means": descriptive_by_cohort,
        "metrics_csv": str(metrics_path),
        "figures_directory": str(figure_dir),
        "individual_plot_files": individual_plot_paths,
        "contact_sheets": contact_paths,
        "combined_14_page_pdf": str(multipage_pdf),
    }
    manifest_path = out_dir / "comparison_manifest.json"
    manifest_path.write_text(
        json.dumps(_json_clean(manifest), indent=2) + "\n", encoding="utf-8"
    )

    print(f"[saved] {metrics_path}")
    print(f"[saved] all plot files under {figure_dir}")
    print(f"[saved] {multipage_pdf}")
    print(f"[saved] {manifest_path}")
    print(f"[selection warning] {selection_warning}")


if __name__ == "__main__":
    main()
