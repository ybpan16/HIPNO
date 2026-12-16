#!/usr/bin/env python3
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.signal import butter, filtfilt, find_peaks
from torch.utils.data import IterableDataset, get_worker_info

# -----------------------------------------------------------------------------
# VitalDB-specific dataset for II + PLETH -> ABP training windows.
#
# dataset_vitaldb3.py extends dataset_vitaldb2.py with explicit ECG waveform-quality QC.
# It keeps the same external sample/collate interface used by version41/42:
#   input, output, output_mask, dt, r_peaks, optional phase_ref/phase_mask,
#   optional beat_bounds, optional t/x_locs/coords.
#
# Design rules:
# - no silent fallback to looser rules
# - no postprocessing repair of invalid windows
# - window selection is based on explicit physiological waveform criteria
# - if a required signal/assumption is absent, fail loudly
# -----------------------------------------------------------------------------

DEFAULT_CHUNK_DURATION = 4.0
DEFAULT_MATERIALIZED_CHUNK_DURATION = 10.0
DEFAULT_FORECAST_DURATION = 0.0
DEFAULT_SPATIAL_LENGTH = 0.25
DEFAULT_M = 64
MATERIALIZED_NIBP_LABEL_COLUMNS = (
    "nibp_sbp_label",
    "nibp_dbp_label",
    "nibp_map_label",
    "nibp_valid",
    "nearest_nibp_delta_sec",
)
MATERIALIZED_LABEL_SUFFIXES = (
    "_label_source",
    "_min_finite_fraction",
    "_finite_fraction",
    "_label",
    "_valid",
)


def _streaming_arrow_dependencies():
    try:
        import polars as pl
        import pyarrow.dataset as pds
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "StreamingArrowWaveformDataset requires polars and pyarrow.dataset. "
            "MaterializedVitalDBWaveformDataset does not require polars; use the "
            "materialized loader for training_v3.py."
        ) from exc
    return pl, pds


@dataclass(frozen=True)
class VitalWindowCriteria:
    # Basic finite/entropy checks
    min_valid_ratio: float = 0.98
    min_unique_values: int = 32
    min_duration_sec: float = 4.0

    # ECG/ABP/PLETH beat requirements for 4s windows
    min_ecg_beats: int = 3
    min_abp_beats: int = 3
    min_pleth_beats: int = 3

    # Heart-rate and rhythm consistency
    min_hr_bpm: float = 45.0
    max_hr_bpm: float = 180.0
    max_rr_cv: float = 0.35
    max_abp_ibi_cv: float = 0.40
    max_pleth_ibi_cv: float = 0.45
    max_beat_count_mismatch: int = 1

    # ECG waveform quality checks: reject discontinuous or strongly nonstationary ECG input.
    # These criteria only decide whether a window is eligible; they do not repair ECG.
    max_ecg_robust_range: float = 3.0
    max_ecg_adjacent_step: float = 1.5
    max_ecg_adjacent_step_mad: float = 20.0
    ecg_baseline_block_sec: float = 0.25
    max_ecg_baseline_step: float = 1.0
    max_ecg_baseline_step_mad: float = 8.0

    # ECG-to-ABP beat matching. The matched ECG peaks, not the raw detector
    # output, define r_peaks/phase targets for model training.
    min_matched_ecg_abp_beats: int = 3
    min_ecg_abp_match_fraction: float = 0.75
    min_ecg_abp_lag_sec: float = 0.05
    max_ecg_abp_lag_sec: float = 0.45
    max_ecg_abp_lag_cv: float = 0.35

    # PLETH pulsatility
    min_pleth_spread: float = 1e-3

    # ABP physiologic ranges, computed beatwise where possible
    min_abp_pp_mmHg: float = 15.0
    max_abp_pp_mmHg: float = 130.0
    max_abp_pp_cv: float = 0.65
    min_sbp_mmHg: float = 70.0
    max_sbp_mmHg: float = 220.0
    min_dbp_mmHg: float = 30.0
    max_dbp_mmHg: float = 140.0
    min_map_mmHg: float = 50.0
    max_map_mmHg: float = 160.0

    # Artifact checks: reject discontinuous steps and long digital plateaus.
    # These are not repairs; they are explicit waveform-validity criteria.
    max_adjacent_abp_step_mmHg: float = 30.0
    max_near_flat_fraction: float = 0.80
    near_flat_diff_mmHg: float = 1e-3


def build_coords(dt: float, T: int, M: int, L: float = DEFAULT_SPATIAL_LENGTH, normalize_t: bool = True):
    t = torch.arange(T, dtype=torch.float32).unsqueeze(1) * float(dt)
    if normalize_t:
        t = t / float(t[-1].clamp(min=1e-6))
    x_locs = torch.linspace(0.0, float(L), int(M), dtype=torch.float32).unsqueeze(1)
    x_grid = x_locs.repeat(1, T).T.unsqueeze(-1)
    t_grid = t.repeat(1, M).unsqueeze(-1)
    coords = torch.cat([x_grid, t_grid], dim=-1)
    return t, x_locs, coords


def _safe_float(x, default=None):
    if x is None:
        return default
    if isinstance(x, (np.floating, float, int)):
        return float(x)
    s = str(x).strip()
    return default if s == "" else float(s)


def _float_or_nan_scalar(value) -> float:
    try:
        out = _safe_float(value, default=float("nan"))
    except (TypeError, ValueError):
        return float("nan")
    return float(out) if np.isfinite(out) else float("nan")


def _truthy_scalar(value) -> bool:
    if value is None:
        raise ValueError("Validity flags must not be missing.")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        if int(value) in {0, 1}:
            return bool(int(value))
        raise ValueError(f"Validity flags must be binary 0/1; got {value!r}.")
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            raise ValueError(f"Validity flags must be finite binary 0/1; got {value!r}.")
        if float(value) in {0.0, 1.0}:
            return bool(int(value))
        raise ValueError(f"Validity flags must be binary 0/1; got {value!r}.")
    text = str(value).strip().lower()
    if text in {"0", "false"}:
        return False
    if text in {"1", "true"}:
        return True
    raise ValueError(
        "Validity flags must be bool, binary 0/1, or true/false strings; "
        f"got {value!r}."
    )


def _is_materialized_label_column(name: str) -> bool:
    text = str(name)
    if text in MATERIALIZED_NIBP_LABEL_COLUMNS:
        return True
    if text == "qc_valid":
        return False
    return text.endswith(MATERIALIZED_LABEL_SUFFIXES)


def _materialized_label_columns(names: Iterable[str]) -> list[str]:
    return sorted(str(name) for name in names if _is_materialized_label_column(str(name)))


def _is_label_source_key(name: str) -> bool:
    return str(name).endswith("_label_source")


def _is_label_valid_key(name: str) -> bool:
    text = str(name)
    return text == "nibp_valid" or text.endswith("_valid")


def _is_materialized_optional_label_key(name: str) -> bool:
    text = str(name)
    return text == "co_ref_l_min" or _is_materialized_label_column(text)


def _missing_materialized_label_value(name: str):
    if _is_label_source_key(name):
        return ""
    if _is_label_valid_key(name):
        return torch.tensor(False, dtype=torch.bool)
    return torch.tensor(float("nan"), dtype=torch.float32)


def _normalize_local_r_peaks(peaks, T: int):
    if peaks is None:
        return []
    if torch.is_tensor(peaks):
        peaks = peaks.detach().cpu().tolist()
    return sorted({int(p) for p in peaks if 0 <= int(p) < int(T)})


def _build_local_beat_bounds(peaks, T: int):
    norm = _normalize_local_r_peaks(peaks, T)
    return [(norm[k], norm[k + 1]) for k in range(len(norm) - 1) if norm[k + 1] > norm[k]]


def _build_phase_ref_from_local_r_peaks(r_peaks_list, T: int):
    B = len(r_peaks_list)
    phi_ref = torch.zeros(B, T, 1, dtype=torch.float32)
    phi_mask = torch.zeros(B, T, dtype=torch.bool)
    idx = torch.arange(T, dtype=torch.float32)
    for b, peaks in enumerate(r_peaks_list):
        norm = _normalize_local_r_peaks(peaks, T)
        if len(norm) < 2:
            continue
        for k in range(len(norm) - 1):
            p0, p1 = norm[k], norm[k + 1]
            if p1 <= p0:
                continue
            m = (idx >= float(p0)) & (idx <= float(p1))
            frac = (idx[m] - float(p0)) / float(p1 - p0)
            phi_ref[b, m, 0] = 2.0 * math.pi * (k + frac)
            phi_mask[b, m] = True
    return phi_ref, phi_mask


def _build_phase_ref_single_from_local_r_peaks(peaks, T: int):
    phi_ref, phi_mask = _build_phase_ref_from_local_r_peaks([peaks], T)
    return phi_ref[0], phi_mask[0]


@dataclass(frozen=True)
class TauDecayTargetConfig:
    """Quality-gated ABP-derived target for post-notch diastolic runoff tau."""

    min_valid_beats: int = 3
    min_segment_sec: float = 0.18
    notch_search_start_sec: float = 0.08
    diastolic_start_margin_sec: float = 0.03
    diastolic_end_margin_sec: float = 0.05
    min_decay_drop_mmHg: float = 3.0
    min_log_fit_r2: float = 0.70
    min_tau_sec: float = 0.30
    max_tau_sec: float = 2.50
    min_notch_prominence_mmHg: float = 1.0
    notch_prominence_fraction: float = 0.03
    p_inf_grid_size: int = 64
    p_inf_min_mmHg: float = 0.0
    p_inf_margin_mmHg: float = 1.0
    min_tau_obs_se: float = 1e-3


def _empty_tau_decay_target() -> dict[str, Any]:
    return {
        "tau_obs": float("nan"),
        "tau_obs_log": float("nan"),
        "tau_obs_se": float("nan"),
        "tau_weight": 0.0,
        "tau_valid": False,
        "n_tau_beats": 0,
        "tau_fit_r2": float("nan"),
    }


def _fit_log_decay_tau_profile(
    pressure: np.ndarray,
    fs: float,
    cfg: TauDecayTargetConfig,
) -> dict[str, float] | None:
    p = np.asarray(pressure, dtype=np.float64)
    if p.ndim != 1 or p.size < max(3, int(round(cfg.min_segment_sec * fs))):
        return None
    if not np.isfinite(p).all():
        return None
    if float(p[0] - p[-1]) < cfg.min_decay_drop_mmHg:
        return None

    p_min = float(np.min(p))
    p_inf_hi = p_min - cfg.p_inf_margin_mmHg
    if not np.isfinite(p_inf_hi) or p_inf_hi <= cfg.p_inf_min_mmHg:
        return None
    grid_size = int(cfg.p_inf_grid_size)
    if grid_size < 8:
        raise ValueError("TauDecayTargetConfig.p_inf_grid_size must be at least 8.")

    t = np.arange(p.size, dtype=np.float64) / float(fs)
    t = t - t[0]
    t_centered = t - float(np.mean(t))
    sxx = float(np.sum(t_centered * t_centered))
    if not np.isfinite(sxx) or sxx <= 0.0:
        return None

    best: dict[str, float] | None = None
    for p_inf in np.linspace(float(cfg.p_inf_min_mmHg), p_inf_hi, grid_size, dtype=np.float64):
        shifted = p - float(p_inf)
        if np.any(shifted <= 0.0) or not np.isfinite(shifted).all():
            continue
        y = np.log(shifted)
        y_mean = float(np.mean(y))
        y_centered = y - y_mean
        slope = float(np.sum(t_centered * y_centered) / sxx)
        if not np.isfinite(slope) or slope >= 0.0:
            continue
        tau = -1.0 / slope
        if not (cfg.min_tau_sec <= tau <= cfg.max_tau_sec):
            continue

        intercept = y_mean - slope * float(np.mean(t))
        y_hat = intercept + slope * t
        resid = y - y_hat
        ss_res = float(np.sum(resid * resid))
        ss_tot = float(np.sum(y_centered * y_centered))
        if not np.isfinite(ss_tot) or ss_tot <= 0.0:
            continue
        r2 = 1.0 - ss_res / ss_tot
        if not np.isfinite(r2) or r2 < cfg.min_log_fit_r2:
            continue

        dof = max(1, p.size - 2)
        slope_se = math.sqrt(max(ss_res / float(dof), 0.0) / sxx)
        se_log_tau = slope_se / max(abs(slope), 1e-12)
        if not np.isfinite(se_log_tau) or se_log_tau <= 0.0:
            continue

        candidate = {
            "tau": float(tau),
            "log_tau": float(math.log(tau)),
            "se_log_tau": float(max(se_log_tau, cfg.min_tau_obs_se)),
            "r2": float(r2),
            "p_inf": float(p_inf),
        }
        if best is None or candidate["r2"] > best["r2"]:
            best = candidate
    return best


def _detect_dicrotic_notch_index(
    abp: np.ndarray,
    peak_idx: int,
    next_trough_idx: int,
    fs: float,
    pulse_pressure: float,
    cfg: TauDecayTargetConfig,
) -> int | None:
    x = np.asarray(abp, dtype=np.float64)
    search_start = int(peak_idx) + int(round(cfg.notch_search_start_sec * fs))
    search_end = int(next_trough_idx) - int(round(cfg.diastolic_start_margin_sec * fs))
    if search_end <= search_start + 2:
        return None

    segment = x[search_start:search_end]
    if segment.size < 3 or not np.isfinite(segment).all():
        return None
    prominence = max(
        float(cfg.min_notch_prominence_mmHg),
        float(cfg.notch_prominence_fraction) * max(float(pulse_pressure), 0.0),
    )
    notch_rel, _ = find_peaks(-segment, prominence=prominence)
    if notch_rel.size == 0:
        return None
    return int(search_start + int(notch_rel[0]))


def estimate_window_tau_decay_target(
    abp: np.ndarray,
    matched_abp_peaks: np.ndarray,
    abp_troughs: np.ndarray,
    fs: float,
    cfg: TauDecayTargetConfig = TauDecayTargetConfig(),
) -> dict[str, Any]:
    x = np.asarray(abp, dtype=np.float64)
    peaks = np.asarray(matched_abp_peaks, dtype=np.int64)
    troughs = np.asarray(abp_troughs, dtype=np.int64)
    if x.ndim != 1 or not np.isfinite(x).all() or peaks.size == 0 or troughs.size == 0:
        return _empty_tau_decay_target()

    log_tau: list[float] = []
    se_log_tau: list[float] = []
    fit_r2: list[float] = []

    start_margin = int(round(cfg.diastolic_start_margin_sec * fs))
    end_margin = int(round(cfg.diastolic_end_margin_sec * fs))
    min_segment = max(3, int(round(cfg.min_segment_sec * fs)))

    for prev_trough, peak, next_trough in _pair_abp_cycles(peaks, troughs):
        if not (0 <= prev_trough < peak < next_trough <= x.size):
            continue
        pulse_pressure = float(x[peak] - min(x[prev_trough], x[next_trough]))
        if not np.isfinite(pulse_pressure) or pulse_pressure <= 0.0:
            continue
        notch = _detect_dicrotic_notch_index(
            x,
            peak_idx=peak,
            next_trough_idx=next_trough,
            fs=fs,
            pulse_pressure=pulse_pressure,
            cfg=cfg,
        )
        if notch is None:
            continue
        dia_start = int(notch) + start_margin
        dia_end = int(next_trough) - end_margin
        if dia_end - dia_start < min_segment:
            continue
        fit = _fit_log_decay_tau_profile(x[dia_start:dia_end], fs=fs, cfg=cfg)
        if fit is None:
            continue
        log_tau.append(fit["log_tau"])
        se_log_tau.append(fit["se_log_tau"])
        fit_r2.append(fit["r2"])

    if len(log_tau) < int(cfg.min_valid_beats):
        return _empty_tau_decay_target()

    z = np.asarray(log_tau, dtype=np.float64)
    se = np.asarray(se_log_tau, dtype=np.float64)
    r2 = np.asarray(fit_r2, dtype=np.float64)
    finite = np.isfinite(z) & np.isfinite(se) & (se > 0.0) & np.isfinite(r2)
    if int(np.sum(finite)) < int(cfg.min_valid_beats):
        return _empty_tau_decay_target()

    z = z[finite]
    se = se[finite]
    r2 = r2[finite]
    weights = 1.0 / np.square(np.maximum(se, cfg.min_tau_obs_se))
    mean_log_tau = float(np.sum(weights * z) / np.sum(weights))
    estimate_se = math.sqrt(float(1.0 / np.sum(weights)))
    if z.size > 1:
        within_window_se = float(np.std(z, ddof=1) / math.sqrt(float(z.size)))
        estimate_se = max(estimate_se, within_window_se)
    estimate_se = float(max(estimate_se, cfg.min_tau_obs_se))
    tau_obs = float(math.exp(mean_log_tau))
    if not (cfg.min_tau_sec <= tau_obs <= cfg.max_tau_sec):
        return _empty_tau_decay_target()

    return {
        "tau_obs": tau_obs,
        "tau_obs_log": mean_log_tau,
        "tau_obs_se": estimate_se,
        "tau_weight": 1.0,
        "tau_valid": True,
        "n_tau_beats": int(z.size),
        "tau_fit_r2": float(np.median(r2)),
    }


def criteria_for_duration(duration_sec: float, min_valid_ratio: float = 0.98) -> VitalWindowCriteria:
    base = VitalWindowCriteria(
        min_valid_ratio=float(min_valid_ratio),
        min_duration_sec=float(duration_sec),
    )
    min_beats = max(3, int(math.floor(float(duration_sec) * float(base.min_hr_bpm) / 60.0)))
    return replace(
        base,
        min_duration_sec=float(duration_sec),
        min_ecg_beats=min_beats,
        min_abp_beats=min_beats,
        min_pleth_beats=min_beats,
        min_matched_ecg_abp_beats=min_beats,
    )


def _bandpass_filter_ecg(ecg: np.ndarray, fs: float) -> np.ndarray:
    if fs <= 40.0:
        raise ValueError(f"VitalDB ECG detector expects fs > 40 Hz, got {fs}.")
    nyq = 0.5 * fs
    lo = 5.0 / nyq
    hi = 18.0 / nyq
    if not (0.0 < lo < hi < 1.0):
        raise ValueError(f"Invalid ECG bandpass bounds for fs={fs}: lo={lo}, hi={hi}.")
    b, a = butter(2, [lo, hi], btype="bandpass")
    return filtfilt(b, a, ecg)


def _robust_zscore(x: np.ndarray) -> np.ndarray | None:
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if not np.isfinite(mad) or mad <= 0.0:
        return None
    return (x - med) / (1.4826 * mad)


def _event_interval_quality(events: np.ndarray, fs: float, criteria: VitalWindowCriteria, max_cv: float) -> bool:
    events = np.asarray(events, dtype=np.int64)
    if events.size < 3:
        return False
    ibi_sec = np.diff(events).astype(np.float64) / float(fs)
    if ibi_sec.size < 2 or not np.isfinite(ibi_sec).all():
        return False
    hr_bpm = 60.0 / np.median(ibi_sec)
    if not (criteria.min_hr_bpm <= hr_bpm <= criteria.max_hr_bpm):
        return False
    cv = float(np.std(ibi_sec) / max(np.mean(ibi_sec), 1e-6))
    return cv <= max_cv


def detect_r_peaks_ecg(ecg: np.ndarray, fs: float) -> np.ndarray:
    ecg = np.asarray(ecg, dtype=np.float64)
    if ecg.ndim != 1 or ecg.size < max(32, int(fs)):
        return np.empty(0, dtype=np.int64)
    if not np.isfinite(ecg).all():
        return np.empty(0, dtype=np.int64)

    xf = _bandpass_filter_ecg(ecg, fs)
    z = _robust_zscore(xf)
    if z is None:
        return np.empty(0, dtype=np.int64)
    min_dist = max(1, int(fs * 60.0 / 220.0))
    peaks, _ = find_peaks(z, distance=min_dist, prominence=1.0)
    return np.asarray(peaks, dtype=np.int64)


def detect_abp_peaks_and_troughs(abp: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    abp = np.asarray(abp, dtype=np.float64)
    if abp.ndim != 1 or abp.size < max(32, int(fs)):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if not np.isfinite(abp).all():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    q25, q75 = np.percentile(abp, [25.0, 75.0])
    iqr = float(q75 - q25)
    if not np.isfinite(iqr) or iqr <= 0.0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    min_dist = max(1, int(fs * 60.0 / 220.0))
    prominence = max(6.0, 0.25 * iqr)
    peaks, _ = find_peaks(abp, distance=min_dist, prominence=prominence)
    troughs, _ = find_peaks(-abp, distance=min_dist, prominence=prominence * 0.75)
    return np.asarray(peaks, dtype=np.int64), np.asarray(troughs, dtype=np.int64)


def detect_pleth_peaks(pleth: np.ndarray, fs: float) -> np.ndarray:
    x = np.asarray(pleth, dtype=np.float64)
    if x.ndim != 1 or x.size < max(32, int(fs)):
        return np.empty(0, dtype=np.int64)
    if not np.isfinite(x).all():
        return np.empty(0, dtype=np.int64)
    z = _robust_zscore(x)
    if z is None:
        return np.empty(0, dtype=np.int64)
    min_dist = max(1, int(fs * 60.0 / 220.0))
    peaks, _ = find_peaks(z, distance=min_dist, prominence=0.8)
    return np.asarray(peaks, dtype=np.int64)


def _basic_signal_quality(x: np.ndarray, criteria: VitalWindowCriteria) -> bool:
    s = np.asarray(x)
    if s.ndim != 1 or s.size == 0:
        return False
    finite = np.isfinite(s)
    if finite.mean() < criteria.min_valid_ratio:
        return False
    s2 = s[finite]
    if np.unique(s2).size < criteria.min_unique_values:
        return False
    return True


def _abp_artifact_quality(abp: np.ndarray, criteria: VitalWindowCriteria) -> bool:
    x = np.asarray(abp, dtype=np.float64)
    dx = np.diff(x)
    if dx.size == 0 or not np.isfinite(dx).all():
        return False
    if float(np.max(np.abs(dx))) > criteria.max_adjacent_abp_step_mmHg:
        return False
    near_flat = np.abs(dx) <= criteria.near_flat_diff_mmHg
    if float(np.mean(near_flat)) > criteria.max_near_flat_fraction:
        return False
    return True


def _ecg_artifact_quality(ecg: np.ndarray, fs: float, criteria: VitalWindowCriteria) -> bool:
    """Explicit ECG waveform-quality criteria for accepted training windows.

    This function rejects ECG windows with discontinuous raw-signal jumps or
    large low-frequency baseline steps. It does not modify, denoise, or repair
    the ECG; it only determines whether the window is eligible.
    """
    x = np.asarray(ecg, dtype=np.float64)
    if x.ndim != 1 or x.size < max(32, int(fs)) or not np.isfinite(x).all():
        return False

    robust_range = float(np.percentile(x, 99.0) - np.percentile(x, 1.0))
    if not np.isfinite(robust_range) or robust_range > criteria.max_ecg_robust_range:
        return False

    dx = np.diff(x)
    if dx.size == 0 or not np.isfinite(dx).all():
        return False
    dx_med = float(np.median(dx))
    dx_mad = float(np.median(np.abs(dx - dx_med)))
    dx_scale = 1.4826 * dx_mad
    adjacent_threshold = max(criteria.max_ecg_adjacent_step, criteria.max_ecg_adjacent_step_mad * dx_scale)
    if float(np.max(np.abs(dx))) > adjacent_threshold:
        return False

    block = max(3, int(round(criteria.ecg_baseline_block_sec * fs)))
    n_blocks = x.size // block
    if n_blocks >= 3:
        trimmed = x[: n_blocks * block].reshape(n_blocks, block)
        block_medians = np.median(trimmed, axis=1)
        dbase = np.diff(block_medians)
        if dbase.size == 0 or not np.isfinite(dbase).all():
            return False
        dbase_med = float(np.median(dbase))
        dbase_mad = float(np.median(np.abs(dbase - dbase_med)))
        dbase_scale = 1.4826 * dbase_mad
        baseline_threshold = max(
            criteria.max_ecg_baseline_step,
            criteria.max_ecg_baseline_step_mad * dbase_scale,
        )
        if float(np.max(np.abs(dbase))) > baseline_threshold:
            return False

    return True


def _pair_abp_cycles(peaks: np.ndarray, troughs: np.ndarray) -> list[tuple[int, int, int]]:
    peaks = np.asarray(peaks, dtype=np.int64)
    troughs = np.asarray(troughs, dtype=np.int64)
    cycles: list[tuple[int, int, int]] = []
    for p in peaks:
        prev_candidates = troughs[troughs < p]
        next_candidates = troughs[troughs > p]
        if prev_candidates.size == 0 or next_candidates.size == 0:
            continue
        prev_t = int(prev_candidates[-1])
        next_t = int(next_candidates[0])
        if prev_t < int(p) < next_t:
            cycles.append((prev_t, int(p), next_t))
    return cycles



def match_ecg_to_abp_peaks(
    r_peaks: np.ndarray,
    abp_peaks: np.ndarray,
    fs: float,
    criteria: VitalWindowCriteria,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Monotone one-to-one ECG-to-ABP beat matching.

    A valid arterial systolic peak is expected to occur after the ECG R peak
    within a physiologically explicit pulse-transit/pressure-upstroke window.
    The returned ECG peaks are the only peaks used downstream for phase targets
    and beat bounds.
    """
    r = np.asarray(r_peaks, dtype=np.int64)
    a = np.asarray(abp_peaks, dtype=np.int64)
    if r.size == 0 or a.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f

    lag_min = int(round(criteria.min_ecg_abp_lag_sec * fs))
    lag_max = int(round(criteria.max_ecg_abp_lag_sec * fs))
    if lag_min < 0 or lag_max <= lag_min:
        raise ValueError(
            "Invalid ECG-ABP lag window: "
            f"min={criteria.min_ecg_abp_lag_sec}, max={criteria.max_ecg_abp_lag_sec}."
        )

    matched_r: list[int] = []
    matched_a: list[int] = []
    lags_sec: list[float] = []
    j = 0
    for rp in r:
        while j < a.size and a[j] < rp + lag_min:
            j += 1
        if j >= a.size:
            break
        candidate = int(a[j])
        if candidate <= rp + lag_max:
            matched_r.append(int(rp))
            matched_a.append(candidate)
            lags_sec.append((candidate - int(rp)) / float(fs))
            j += 1

    return (
        np.asarray(matched_r, dtype=np.int64),
        np.asarray(matched_a, dtype=np.int64),
        np.asarray(lags_sec, dtype=np.float64),
    )


def _matched_lag_quality(lags_sec: np.ndarray, criteria: VitalWindowCriteria) -> bool:
    lags = np.asarray(lags_sec, dtype=np.float64)
    if lags.size < criteria.min_matched_ecg_abp_beats:
        return False
    if not np.isfinite(lags).all():
        return False
    if np.any(lags < criteria.min_ecg_abp_lag_sec) or np.any(lags > criteria.max_ecg_abp_lag_sec):
        return False
    if lags.size >= 3:
        cv = float(np.std(lags) / max(np.mean(lags), 1e-6))
        if cv > criteria.max_ecg_abp_lag_cv:
            return False
    return True


def _validate_matched_abp_cycles(
    abp: np.ndarray,
    matched_abp_peaks: np.ndarray,
    abp_troughs: np.ndarray,
    criteria: VitalWindowCriteria,
) -> bool:
    """Validate SBP/DBP/PP only on ECG-matched ABP cycles."""
    x = np.asarray(abp, dtype=np.float64)
    peaks = np.asarray(matched_abp_peaks, dtype=np.int64)
    troughs = np.asarray(abp_troughs, dtype=np.int64)
    if peaks.size < criteria.min_matched_ecg_abp_beats or troughs.size == 0:
        return False

    cycles = _pair_abp_cycles(peaks, troughs)
    if len(cycles) < criteria.min_matched_ecg_abp_beats:
        return False

    prev_troughs = np.asarray([c[0] for c in cycles], dtype=np.int64)
    peak_idx = np.asarray([c[1] for c in cycles], dtype=np.int64)
    next_troughs = np.asarray([c[2] for c in cycles], dtype=np.int64)

    sbp = x[peak_idx]
    dbp_pre = x[prev_troughs]
    dbp_post = x[next_troughs]
    dbp = np.minimum(dbp_pre, dbp_post)
    pp = sbp - dbp

    if np.any(sbp < criteria.min_sbp_mmHg) or np.any(sbp > criteria.max_sbp_mmHg):
        return False
    if np.any(dbp < criteria.min_dbp_mmHg) or np.any(dbp > criteria.max_dbp_mmHg):
        return False
    if np.any(pp < criteria.min_abp_pp_mmHg) or np.any(pp > criteria.max_abp_pp_mmHg):
        return False
    pp_cv = float(np.std(pp) / max(np.mean(pp), 1e-6))
    if pp_cv > criteria.max_abp_pp_cv:
        return False
    return True

def validate_ecg_window(ecg: np.ndarray, fs: float, criteria: VitalWindowCriteria) -> np.ndarray:
    r_peaks = detect_r_peaks_ecg(ecg, fs)
    if len(r_peaks) < criteria.min_ecg_beats:
        return np.empty(0, dtype=np.int64)
    if not _event_interval_quality(r_peaks, fs, criteria, criteria.max_rr_cv):
        return np.empty(0, dtype=np.int64)
    return r_peaks


def validate_pleth_window(pleth: np.ndarray, fs: float, criteria: VitalWindowCriteria) -> tuple[bool, np.ndarray]:
    x = np.asarray(pleth, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        return False, np.empty(0, dtype=np.int64)
    spread = float(np.percentile(x, 95.0) - np.percentile(x, 5.0))
    if spread < criteria.min_pleth_spread:
        return False, np.empty(0, dtype=np.int64)
    peaks = detect_pleth_peaks(x, fs)
    if len(peaks) < criteria.min_pleth_beats:
        return False, peaks
    if not _event_interval_quality(peaks, fs, criteria, criteria.max_pleth_ibi_cv):
        return False, peaks
    return True, peaks


def validate_abp_window(abp: np.ndarray, fs: float, criteria: VitalWindowCriteria) -> tuple[bool, np.ndarray, np.ndarray]:
    x = np.asarray(abp, dtype=np.float64)
    if x.ndim != 1 or x.size < max(32, int(fs)) or not np.isfinite(x).all():
        return False, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    mean_abp = float(np.mean(x))
    if not (criteria.min_map_mmHg <= mean_abp <= criteria.max_map_mmHg):
        return False, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if not _abp_artifact_quality(x, criteria):
        return False, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    peaks, troughs = detect_abp_peaks_and_troughs(x, fs)
    if len(peaks) < criteria.min_abp_beats or len(troughs) < criteria.min_abp_beats:
        return False, peaks, troughs
    if not _event_interval_quality(peaks, fs, criteria, criteria.max_abp_ibi_cv):
        return False, peaks, troughs

    cycles = _pair_abp_cycles(peaks, troughs)
    if len(cycles) < criteria.min_abp_beats:
        return False, peaks, troughs

    prev_troughs = np.asarray([c[0] for c in cycles], dtype=np.int64)
    peak_idx = np.asarray([c[1] for c in cycles], dtype=np.int64)
    next_troughs = np.asarray([c[2] for c in cycles], dtype=np.int64)

    sbp = x[peak_idx]
    dbp_pre = x[prev_troughs]
    dbp_post = x[next_troughs]
    dbp = np.minimum(dbp_pre, dbp_post)
    pp = sbp - dbp

    if np.any(sbp < criteria.min_sbp_mmHg) or np.any(sbp > criteria.max_sbp_mmHg):
        return False, peaks, troughs
    if np.any(dbp < criteria.min_dbp_mmHg) or np.any(dbp > criteria.max_dbp_mmHg):
        return False, peaks, troughs
    if np.any(pp < criteria.min_abp_pp_mmHg) or np.any(pp > criteria.max_abp_pp_mmHg):
        return False, peaks, troughs
    pp_cv = float(np.std(pp) / max(np.mean(pp), 1e-6))
    if pp_cv > criteria.max_abp_pp_cv:
        return False, peaks, troughs

    return True, peaks, troughs


class StreamingArrowWaveformDataset(IterableDataset):
    def __init__(
        self,
        metadata_csv: str,
        input_signals: Sequence[str],
        output_signals: Sequence[str],
        meta_fields=("subject_id", "hadm_id"),
        chunk_duration: float = DEFAULT_CHUNK_DURATION,
        forecast_duration: float = DEFAULT_FORECAST_DURATION,
        L: float = DEFAULT_SPATIAL_LENGTH,
        M: int = DEFAULT_M,
        validate_chunk_fn=None,
        shuffle: bool = True,
        normalize_t: bool = True,
        buffer_size: int = 4096,
        min_valid_ratio: float = 0.98,
        emit_t: bool = True,
        emit_x_locs: bool = True,
        emit_coords: bool = True,
        emit_phase_targets: bool = False,
        emit_beat_bounds: bool = False,
        precompute_global_r_peaks: bool = True,
        criteria: VitalWindowCriteria | None = None,
    ):
        super().__init__()
        if validate_chunk_fn is not None:
            raise ValueError("dataset_vitaldb3.py uses VitalWindowCriteria; validate_chunk_fn is not supported.")

        self.input_signals = list(input_signals)
        self.output_signals = list(output_signals)
        self.required_signals = self.input_signals + self.output_signals
        self.meta_fields = list(meta_fields)
        self.chunk_duration = float(chunk_duration)
        self.forecast_duration = float(forecast_duration)
        self.total_duration = self.chunk_duration + self.forecast_duration
        self.shuffle = bool(shuffle)
        self.buffer_size = int(buffer_size)
        self.M = int(M)
        self.L = float(L)
        self.normalize_t = bool(normalize_t)
        self.min_valid_ratio = float(min_valid_ratio)
        self.emit_t = bool(emit_t)
        self.emit_x_locs = bool(emit_x_locs)
        self.emit_coords = bool(emit_coords)
        self.emit_phase_targets = bool(emit_phase_targets)
        self.emit_beat_bounds = bool(emit_beat_bounds)
        self.precompute_global_r_peaks = bool(precompute_global_r_peaks)
        self.criteria = criteria or VitalWindowCriteria(min_valid_ratio=self.min_valid_ratio)

        df = pd.read_csv(metadata_csv)
        if "parquet" not in df.columns:
            raise RuntimeError("metadata_csv must include a 'parquet' column.")
        self.paths = [os.path.abspath(p) for p in df["parquet"].tolist()]

        if len(self.output_signals) != 1:
            raise ValueError("dataset_vitaldb3.py expects exactly one output waveform (ABP).")
        if "II" not in self.input_signals:
            raise ValueError("dataset_vitaldb3.py requires ECG lead 'II' in input_signals.")
        if "PLETH" not in self.input_signals:
            raise ValueError("dataset_vitaldb3.py requires 'PLETH' in input_signals.")
        if self.output_signals[0] != "ABP":
            raise ValueError("dataset_vitaldb3.py expects output_signals=['ABP'] for VitalDB ART windows.")

    def __iter__(self):
        pl, pds = _streaming_arrow_dependencies()
        worker = get_worker_info()
        if worker is None:
            worker_id = 0
            num_workers = 1
            rng = random
        else:
            worker_id = worker.id
            num_workers = worker.num_workers
            rng = random.Random(torch.initial_seed() + worker_id)

        dataset = pds.dataset(self.paths, format="parquet")
        fragments = list(dataset.get_fragments())
        if self.shuffle:
            rng.shuffle(fragments)
        fragments = fragments[worker_id::num_workers]

        def gen() -> Iterable[dict]:
            for fragment in fragments:
                cols = self.required_signals + self.meta_fields + ["timestamp", "fs"]
                scanner = fragment.scanner(columns=cols)
                for rb in scanner.to_batches():
                    df = pl.from_arrow(rb)
                    if df.height == 0:
                        continue

                    fs = _safe_float(df["fs"][0], default=None)
                    if fs is None or not np.isfinite(fs) or fs <= 1.0:
                        raise ValueError(f"Invalid sampling rate in fragment {fragment}: fs={fs}")
                    dt = 1.0 / float(fs)

                    total_size = int(round(self.total_duration / dt))
                    chunk_size = int(round(self.chunk_duration / dt))
                    if total_size < int(round(self.criteria.min_duration_sec * fs)):
                        raise ValueError("Configured total window is shorter than VitalDB validation assumptions.")
                    if chunk_size <= 0 or df.height < total_size:
                        continue

                    n_chunks = ((df.height - total_size) // chunk_size) + 1
                    if n_chunks <= 0:
                        continue

                    sig_cols = [c for c in self.required_signals if c in df.columns]
                    missing = [c for c in self.required_signals if c not in sig_cols]
                    if missing:
                        raise ValueError(f"Missing required waveform columns {missing} in fragment {fragment}")
                    df = df.with_columns([pl.col(c).cast(pl.Float32) for c in sig_cols])

                    signal_np = {c: np.ascontiguousarray(df[c].to_numpy(), dtype=np.float32) for c in self.required_signals}
                    input_full = np.ascontiguousarray(
                        np.stack([signal_np[c] for c in self.input_signals], axis=1), dtype=np.float32
                    )
                    output_full = np.ascontiguousarray(
                        np.stack([signal_np[c] for c in self.output_signals], axis=1), dtype=np.float32
                    )

                    need_coords = self.emit_t or self.emit_x_locs or self.emit_coords
                    if need_coords:
                        t_vec, x_locs, coords = build_coords(
                            dt=dt, T=total_size, M=self.M, L=self.L, normalize_t=self.normalize_t
                        )
                    else:
                        t_vec = x_locs = coords = None

                    global_r_peaks = np.empty(0, dtype=np.int64)
                    if self.precompute_global_r_peaks:
                        global_r_peaks = detect_r_peaks_ecg(signal_np["II"].astype(np.float64, copy=False), fs=fs)

                    base_metainfo = {}
                    for k in self.meta_fields:
                        if k in df.columns and df[k].count() > 0:
                            base_metainfo[k] = df[k][0]

                    ts = df["timestamp"].to_numpy()

                    for i in range(n_chunks):
                        s0 = i * chunk_size
                        s1 = s0 + total_size
                        ok, local_r_peaks, matched_abp_peaks, ecg_abp_lags_sec = self._validate_window_arrays(
                            signal_np, s0, s1, fs, global_r_peaks
                        )
                        if not ok:
                            continue

                        input_np = input_full[s0:s1]
                        output_np = output_full[s0:s1, 0]
                        out_mask = np.isfinite(output_np)
                        if not out_mask.all():
                            continue

                        window_metainfo = dict(base_metainfo)
                        window_metainfo["start"] = ts[s0]
                        window_metainfo["end"] = ts[s1 - 1]

                        sample = {
                            "input": torch.from_numpy(input_np.astype(np.float32, copy=False)),
                            "output": torch.from_numpy(output_np.astype(np.float32, copy=False)),
                            "output_mask": torch.from_numpy(out_mask.astype(np.bool_, copy=False)),
                            "dt": torch.tensor(dt, dtype=torch.float32),
                            "r_peaks": torch.from_numpy(local_r_peaks.astype(np.int64, copy=False)),
                            "matched_abp_peaks": torch.from_numpy(matched_abp_peaks.astype(np.int64, copy=False)),
                            "ecg_abp_lags_sec": torch.from_numpy(ecg_abp_lags_sec.astype(np.float32, copy=False)),
                            **window_metainfo,
                        }
                        if self.emit_beat_bounds:
                            sample["beat_bounds"] = _build_local_beat_bounds(local_r_peaks, total_size)
                        if self.emit_phase_targets:
                            phase_ref, phase_mask = _build_phase_ref_single_from_local_r_peaks(local_r_peaks, total_size)
                            sample["phase_ref"] = phase_ref
                            sample["phase_mask"] = phase_mask
                        if self.emit_t:
                            sample["t"] = t_vec
                        if self.emit_x_locs:
                            sample["x_locs"] = x_locs
                        if self.emit_coords:
                            sample["coords"] = coords
                        yield sample

        return self._shuffle_buffer(gen()) if self.shuffle else gen()

    def _shuffle_buffer(self, generator: Iterable[dict]):
        buf = []
        for item in generator:
            buf.append(item)
            if len(buf) >= self.buffer_size:
                idx = random.randint(0, len(buf) - 1)
                yield buf[idx]
                buf[idx] = buf[-1]
                buf.pop()
        random.shuffle(buf)
        for item in buf:
            yield item

    def _reject_window(self) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
        return (
            False,
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    def _validate_window_arrays(
        self,
        signal_np: dict,
        s0: int,
        s1: int,
        fs: float,
        global_r_peaks: np.ndarray | None,
    ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
        for col in self.required_signals:
            s = signal_np[col][s0:s1]
            if not _basic_signal_quality(s, self.criteria):
                return self._reject_window()
            finite = np.isfinite(s)
            if finite.sum() < int(self.criteria.min_duration_sec * fs * self.criteria.min_valid_ratio):
                return self._reject_window()

        ecg = signal_np["II"][s0:s1].astype(np.float64, copy=False)
        pleth = signal_np["PLETH"][s0:s1].astype(np.float64, copy=False)
        abp = signal_np["ABP"][s0:s1].astype(np.float64, copy=False)

        if not _ecg_artifact_quality(ecg, fs, self.criteria):
            return self._reject_window()

        if global_r_peaks is not None and global_r_peaks.size > 0:
            in_window = (global_r_peaks >= s0) & (global_r_peaks < s1)
            raw_local_r_peaks = (global_r_peaks[in_window] - s0).astype(np.int64, copy=False)
            if len(raw_local_r_peaks) < self.criteria.min_ecg_beats:
                return self._reject_window()
        else:
            raw_local_r_peaks = validate_ecg_window(ecg, fs, self.criteria)
            if raw_local_r_peaks.size == 0:
                return self._reject_window()

        if not _event_interval_quality(raw_local_r_peaks, fs, self.criteria, self.criteria.max_rr_cv):
            return self._reject_window()

        pleth_ok, pleth_peaks = validate_pleth_window(pleth, fs, self.criteria)
        if not pleth_ok:
            return self._reject_window()

        abp_ok, abp_peaks, abp_troughs = validate_abp_window(abp, fs, self.criteria)
        if not abp_ok:
            return self._reject_window()

        matched_r_peaks, matched_abp_peaks, ecg_abp_lags_sec = match_ecg_to_abp_peaks(
            raw_local_r_peaks, abp_peaks, fs, self.criteria
        )
        if matched_r_peaks.size < self.criteria.min_matched_ecg_abp_beats:
            return self._reject_window()

        denom = max(1, min(len(raw_local_r_peaks), len(abp_peaks)))
        match_fraction = matched_r_peaks.size / float(denom)
        if match_fraction < self.criteria.min_ecg_abp_match_fraction:
            return self._reject_window()

        if not _event_interval_quality(matched_r_peaks, fs, self.criteria, self.criteria.max_rr_cv):
            return self._reject_window()
        if not _matched_lag_quality(ecg_abp_lags_sec, self.criteria):
            return self._reject_window()
        if not _validate_matched_abp_cycles(abp, matched_abp_peaks, abp_troughs, self.criteria):
            return self._reject_window()

        if abs(len(matched_r_peaks) - len(pleth_peaks)) > self.criteria.max_beat_count_mismatch:
            return self._reject_window()

        return True, matched_r_peaks, matched_abp_peaks, ecg_abp_lags_sec

    def collate_fn(self, batch):
        if len(batch) == 0:
            return {}
        collated = {}
        keys = list(dict.fromkeys(k for item in batch for k in item.keys()))
        no_stack = {"r_peaks", "matched_abp_peaks", "ecg_abp_lags_sec", "beat_bounds", "start", "end"}
        no_stack.update(self.meta_fields)
        for k in keys:
            vals = [
                b.get(k, _missing_materialized_label_value(k))
                if _is_materialized_optional_label_key(k)
                else b[k]
                for b in batch
            ]
            if _is_label_source_key(k):
                collated[k] = vals
            elif (k not in no_stack) and torch.is_tensor(vals[0]):
                collated[k] = torch.stack(vals, dim=0)
            else:
                collated[k] = vals
        return collated


class MaterializedVitalDBWaveformDataset(IterableDataset):
    """Read clean windows produced by vitaldb_clean.py materialize.

    The materialized shard contract is one contiguous block per clean window,
    identified by the constant per-row clean_window_order column. This dataset
    does not repeat eligibility QC or repair rejected windows. Matched ECG/ABP
    events are derived only when explicitly requested by a phase, beat, or tau
    target path; waveform-only inference can omit that unrelated computation.
    """

    def __init__(
        self,
        metadata_csv: str,
        input_signals: Sequence[str],
        output_signals: Sequence[str],
        meta_fields=("subject_id", "hadm_id"),
        chunk_duration: float = DEFAULT_MATERIALIZED_CHUNK_DURATION,
        forecast_duration: float = DEFAULT_FORECAST_DURATION,
        L: float = DEFAULT_SPATIAL_LENGTH,
        M: int = DEFAULT_M,
        shuffle: bool = True,
        normalize_t: bool = True,
        buffer_size: int = 256,
        min_valid_ratio: float = 0.98,
        emit_t: bool = True,
        emit_x_locs: bool = True,
        emit_coords: bool = True,
        emit_phase_targets: bool = False,
        emit_beat_bounds: bool = False,
        emit_tau_targets: bool = False,
        emit_matched_events: bool = True,
        tau_target_config: TauDecayTargetConfig | None = None,
        criteria: VitalWindowCriteria | None = None,
        arrow_use_threads: bool = False,
        materialized_label_fields: Sequence[str] | None = None,
    ):
        super().__init__()
        self.input_signals = list(input_signals)
        self.output_signals = list(output_signals)
        self.required_signals = self.input_signals + self.output_signals
        self.meta_fields = list(meta_fields)
        self.chunk_duration = float(chunk_duration)
        self.forecast_duration = float(forecast_duration)
        self.shuffle = bool(shuffle)
        self.buffer_size = int(buffer_size)
        self.M = int(M)
        self.L = float(L)
        self.normalize_t = bool(normalize_t)
        self.min_valid_ratio = float(min_valid_ratio)
        self.emit_t = bool(emit_t)
        self.emit_x_locs = bool(emit_x_locs)
        self.emit_coords = bool(emit_coords)
        self.emit_phase_targets = bool(emit_phase_targets)
        self.emit_beat_bounds = bool(emit_beat_bounds)
        self.emit_tau_targets = bool(emit_tau_targets)
        self.emit_matched_events = bool(emit_matched_events)
        if materialized_label_fields is None:
            self.materialized_label_fields = None
        else:
            requested_labels = tuple(dict.fromkeys(str(name) for name in materialized_label_fields))
            invalid_labels = [name for name in requested_labels if not _is_materialized_label_column(name)]
            if invalid_labels:
                raise ValueError(
                    "materialized_label_fields contains non-label columns: "
                    f"{invalid_labels}."
                )
            self.materialized_label_fields = requested_labels
        self.tau_target_config = tau_target_config or TauDecayTargetConfig()
        self.arrow_use_threads = bool(arrow_use_threads)
        self.criteria = criteria or criteria_for_duration(
            duration_sec=self.chunk_duration,
            min_valid_ratio=self.min_valid_ratio,
        )

        if self.forecast_duration != 0.0:
            raise ValueError("MaterializedVitalDBWaveformDataset expects forecast_duration=0.0.")
        if self.chunk_duration <= 0.0:
            raise ValueError("chunk_duration must be positive.")
        if (
            self.emit_phase_targets or self.emit_beat_bounds or self.emit_tau_targets
        ) and not self.emit_matched_events:
            raise ValueError(
                "phase, beat-bound, and tau targets require emit_matched_events=True."
            )
        if len(self.output_signals) != 1:
            raise ValueError("MaterializedVitalDBWaveformDataset expects exactly one output waveform (ABP).")
        if "II" not in self.input_signals:
            raise ValueError("MaterializedVitalDBWaveformDataset requires ECG lead 'II' in input_signals.")
        if "PLETH" not in self.input_signals:
            raise ValueError("MaterializedVitalDBWaveformDataset requires 'PLETH' in input_signals.")
        if self.output_signals[0] != "ABP":
            raise ValueError("MaterializedVitalDBWaveformDataset expects output_signals=['ABP'].")

        meta_path = os.path.abspath(metadata_csv)
        meta_dir = os.path.dirname(meta_path)
        df = pd.read_csv(meta_path)
        required = {"parquet", "fs", "n_selected_windows", "n_rows"}
        missing = required - set(df.columns)
        if missing:
            raise RuntimeError(f"materialized metadata_csv is missing columns: {sorted(missing)}")
        if df.empty:
            raise RuntimeError("materialized metadata_csv contains no shards.")

        shards: list[dict[str, Any]] = []
        for row_idx, row in enumerate(df.to_dict(orient="records")):
            raw_path = str(row["parquet"]).strip()
            if not raw_path:
                raise ValueError(f"Empty parquet path in materialized metadata row {row_idx}.")
            path = raw_path if os.path.isabs(raw_path) else os.path.abspath(os.path.join(meta_dir, raw_path))
            fs = float(row["fs"])
            n_selected = int(row["n_selected_windows"])
            n_rows = int(row["n_rows"])
            if not np.isfinite(fs) or fs <= 1.0:
                raise ValueError(f"Invalid fs in materialized metadata row {row_idx}: {row['fs']}")
            if n_selected <= 0:
                raise ValueError(f"Invalid n_selected_windows in materialized metadata row {row_idx}: {n_selected}")
            if n_rows <= 0:
                raise ValueError(f"Invalid n_rows in materialized metadata row {row_idx}: {n_rows}")
            shards.append(
                {
                    "path": os.path.abspath(path),
                    "fs": fs,
                    "n_selected_windows": n_selected,
                    "n_rows": n_rows,
                    "row_idx": row_idx,
                }
            )
        self.shards = shards
        self._length = int(sum(row["n_selected_windows"] for row in self.shards))

    def __len__(self):
        return self._length

    def __iter__(self):
        worker = get_worker_info()
        if worker is None:
            worker_id = 0
            num_workers = 1
            rng = random
        else:
            worker_id = worker.id
            num_workers = worker.num_workers
            rng = random.Random(torch.initial_seed() + worker_id)

        shards = list(self.shards)
        if self.shuffle:
            rng.shuffle(shards)
        shards = shards[worker_id::num_workers]

        def gen() -> Iterable[dict]:
            for shard in shards:
                yield from self._iter_shard(shard)

        return self._shuffle_buffer(gen(), rng) if self.shuffle else gen()

    def _read_shard_table(self, shard: dict[str, Any]):
        path = shard["path"]
        parquet = pq.ParquetFile(path, memory_map=True)
        names = set(parquet.schema_arrow.names)
        label_columns = (
            _materialized_label_columns(names)
            if self.materialized_label_fields is None
            else list(self.materialized_label_fields)
        )
        columns = list(
            dict.fromkeys(
                self.required_signals
                + self.meta_fields
                + ["timestamp", "fs", "clean_window_order"]
                + label_columns
            )
        )
        missing = [c for c in columns if c not in names]
        if missing:
            raise ValueError(f"Materialized shard {path} is missing required columns: {missing}")
        return parquet.read(columns=columns, use_threads=self.arrow_use_threads)

    @staticmethod
    def _column_numpy(table, name: str) -> np.ndarray:
        return table.column(name).combine_chunks().to_numpy(zero_copy_only=False)

    @classmethod
    def _numeric_column(cls, table, name: str, dtype) -> np.ndarray:
        return np.ascontiguousarray(cls._column_numpy(table, name), dtype=dtype)

    @staticmethod
    def _scalar_at(values: np.ndarray, idx: int):
        value = values[int(idx)]
        if isinstance(value, np.generic):
            return value.item()
        return value

    @staticmethod
    def _source_string_at(values: np.ndarray, idx: int) -> str:
        value = MaterializedVitalDBWaveformDataset._scalar_at(values, idx)
        if value is None:
            return ""
        text = str(value)
        return "" if text.lower() in {"", "nan", "none", "null", "<na>"} else text

    def _add_window_labels(self, sample: dict[str, Any], label_np: dict[str, np.ndarray], idx: int) -> None:
        for col, values in label_np.items():
            if _is_label_source_key(col):
                sample[col] = self._source_string_at(values, idx)
            elif _is_label_valid_key(col):
                sample[col] = torch.tensor(_truthy_scalar(self._scalar_at(values, idx)), dtype=torch.bool)
            else:
                sample[col] = torch.tensor(
                    _float_or_nan_scalar(self._scalar_at(values, idx)),
                    dtype=torch.float32,
                )

        if "co_label" in sample:
            co_value = sample["co_label"]
            valid = bool(torch.isfinite(co_value).item())
            if "co_valid" in sample:
                valid = valid and bool(sample["co_valid"].item())
            sample["co_ref_l_min"] = (
                co_value.clone().detach()
                if valid
                else torch.tensor(float("nan"), dtype=torch.float32)
            )

    def _window_segments(self, orders: np.ndarray, shard: dict[str, Any]) -> list[tuple[int, int]]:
        if orders.ndim != 1 or orders.size == 0:
            raise ValueError(f"Materialized shard {shard['path']} has no clean_window_order values.")
        changes = np.flatnonzero(orders[1:] != orders[:-1]) + 1
        starts = np.concatenate([np.asarray([0], dtype=np.int64), changes.astype(np.int64)])
        ends = np.concatenate([changes.astype(np.int64), np.asarray([orders.size], dtype=np.int64)])
        if starts.size != int(shard["n_selected_windows"]):
            raise ValueError(
                f"Materialized shard {shard['path']} contains {starts.size} clean-window blocks; "
                f"metadata declares {shard['n_selected_windows']}."
            )
        return [(int(s), int(e)) for s, e in zip(starts, ends)]

    def _derive_targets(
        self,
        *,
        ecg: np.ndarray,
        abp: np.ndarray,
        fs: float,
        shard_path: str,
        clean_window_order: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raw_r_peaks = validate_ecg_window(ecg, fs, self.criteria)
        if raw_r_peaks.size == 0:
            raise ValueError(
                f"Could not derive ECG phase targets for clean_window_order={clean_window_order} "
                f"in {shard_path}."
            )

        abp_ok, abp_peaks, abp_troughs = validate_abp_window(abp, fs, self.criteria)
        if not abp_ok:
            raise ValueError(
                f"Could not derive ABP matched peaks for clean_window_order={clean_window_order} "
                f"in {shard_path}."
            )

        matched_r_peaks, matched_abp_peaks, ecg_abp_lags_sec = match_ecg_to_abp_peaks(
            raw_r_peaks, abp_peaks, fs, self.criteria
        )
        if matched_r_peaks.size < self.criteria.min_matched_ecg_abp_beats:
            raise ValueError(
                f"Matched ECG-ABP beat count is below criteria for clean_window_order={clean_window_order} "
                f"in {shard_path}: {matched_r_peaks.size}."
            )

        denom = max(1, min(len(raw_r_peaks), len(abp_peaks)))
        match_fraction = matched_r_peaks.size / float(denom)
        if match_fraction < self.criteria.min_ecg_abp_match_fraction:
            raise ValueError(
                f"Matched ECG-ABP fraction is below criteria for clean_window_order={clean_window_order} "
                f"in {shard_path}: {match_fraction:.6f}."
            )
        if not _event_interval_quality(matched_r_peaks, fs, self.criteria, self.criteria.max_rr_cv):
            raise ValueError(
                f"Matched ECG intervals fail criteria for clean_window_order={clean_window_order} "
                f"in {shard_path}."
            )
        if not _matched_lag_quality(ecg_abp_lags_sec, self.criteria):
            raise ValueError(
                f"Matched ECG-ABP lags fail criteria for clean_window_order={clean_window_order} "
                f"in {shard_path}."
            )
        if not _validate_matched_abp_cycles(abp, matched_abp_peaks, abp_troughs, self.criteria):
            raise ValueError(
                f"Matched ABP cycles fail criteria for clean_window_order={clean_window_order} "
                f"in {shard_path}."
            )
        return matched_r_peaks, matched_abp_peaks, abp_troughs, ecg_abp_lags_sec

    def _iter_shard(self, shard: dict[str, Any]) -> Iterable[dict]:
        table = self._read_shard_table(shard)
        if int(table.num_rows) != int(shard["n_rows"]):
            raise ValueError(
                f"Materialized shard row count mismatch for {shard['path']}: "
                f"read {table.num_rows}, metadata declares {shard['n_rows']}."
            )

        fs_col = self._numeric_column(table, "fs", np.float32)
        fs = float(fs_col[0])
        if not np.isfinite(fs) or fs <= 1.0:
            raise ValueError(f"Invalid fs in materialized shard {shard['path']}: {fs}")
        if not np.allclose(fs_col, fs, rtol=0.0, atol=1e-4):
            raise ValueError(f"Materialized shard {shard['path']} contains non-constant fs values.")
        if abs(fs - float(shard["fs"])) > 1e-4:
            raise ValueError(
                f"Materialized shard fs mismatch for {shard['path']}: "
                f"metadata={shard['fs']}, parquet={fs}."
            )
        del fs_col

        dt = 1.0 / fs
        expected_T = int(round(fs * self.chunk_duration))
        if expected_T <= 0:
            raise ValueError(f"Invalid expected window length for fs={fs}, chunk_duration={self.chunk_duration}.")

        orders = self._numeric_column(table, "clean_window_order", np.int64)
        segments = self._window_segments(orders, shard)
        signal_np = {
            col: self._numeric_column(table, col, np.float32)
            for col in self.required_signals
        }
        timestamps = self._column_numpy(table, "timestamp")
        meta_np = {field: self._column_numpy(table, field) for field in self.meta_fields}
        label_np = {
            col: self._column_numpy(table, col)
            for col in _materialized_label_columns(table.column_names)
        }

        # Free the PyArrow table now — all data is in numpy arrays
        del table

        need_coords = self.emit_t or self.emit_x_locs or self.emit_coords
        coord_cache: dict[int, tuple[Any, Any, Any]] = {}

        for s0, s1 in segments:
            T = int(s1 - s0)
            clean_order = int(orders[s0])
            if T != expected_T:
                raise ValueError(
                    f"Materialized clean_window_order={clean_order} in {shard['path']} has {T} rows; "
                    f"expected {expected_T} from fs={fs} and chunk_duration={self.chunk_duration}."
                )
            for col in self.required_signals:
                if not np.isfinite(signal_np[col][s0:s1]).all():
                    raise ValueError(
                        f"Materialized clean_window_order={clean_order} in {shard['path']} "
                        f"contains non-finite values in {col}."
                    )

            if self.emit_matched_events:
                ecg = signal_np["II"][s0:s1].astype(np.float64, copy=False)
                abp = signal_np["ABP"][s0:s1].astype(np.float64, copy=False)
                r_peaks, matched_abp_peaks, abp_troughs, ecg_abp_lags_sec = (
                    self._derive_targets(
                        ecg=ecg,
                        abp=abp,
                        fs=fs,
                        shard_path=shard["path"],
                        clean_window_order=clean_order,
                    )
                )

            input_np = np.ascontiguousarray(
                np.stack([signal_np[c][s0:s1] for c in self.input_signals], axis=1),
                dtype=np.float32,
            )
            output_np = np.array(signal_np[self.output_signals[0]][s0:s1], dtype=np.float32, copy=True)
            out_mask = np.isfinite(output_np)

            sample = {
                "input": torch.from_numpy(input_np),
                "output": torch.from_numpy(output_np),
                "output_mask": torch.from_numpy(out_mask.astype(np.bool_, copy=False)),
                "dt": torch.tensor(dt, dtype=torch.float32),
                "start": self._scalar_at(timestamps, s0),
                "end": self._scalar_at(timestamps, s1 - 1),
                "clean_window_order": clean_order,
            }
            if self.emit_matched_events:
                sample["r_peaks"] = torch.from_numpy(
                    r_peaks.astype(np.int64, copy=False)
                )
                sample["matched_abp_peaks"] = torch.from_numpy(
                    matched_abp_peaks.astype(np.int64, copy=False)
                )
                sample["ecg_abp_lags_sec"] = torch.from_numpy(
                    ecg_abp_lags_sec.astype(np.float32, copy=False)
                )
            for field, values in meta_np.items():
                sample[field] = self._scalar_at(values, s0)
            self._add_window_labels(sample, label_np, s0)
            if self.emit_tau_targets:
                tau_target = estimate_window_tau_decay_target(
                    abp=abp,
                    matched_abp_peaks=matched_abp_peaks,
                    abp_troughs=abp_troughs,
                    fs=fs,
                    cfg=self.tau_target_config,
                )
                sample["tau_obs"] = torch.tensor(float(tau_target["tau_obs"]), dtype=torch.float32)
                sample["tau_obs_log"] = torch.tensor(float(tau_target["tau_obs_log"]), dtype=torch.float32)
                sample["tau_obs_se"] = torch.tensor(float(tau_target["tau_obs_se"]), dtype=torch.float32)
                sample["tau_weight"] = torch.tensor(float(tau_target["tau_weight"]), dtype=torch.float32)
                sample["tau_valid"] = torch.tensor(bool(tau_target["tau_valid"]), dtype=torch.bool)
                sample["n_tau_beats"] = torch.tensor(int(tau_target["n_tau_beats"]), dtype=torch.int64)
                sample["tau_fit_r2"] = torch.tensor(float(tau_target["tau_fit_r2"]), dtype=torch.float32)
            if self.emit_beat_bounds:
                sample["beat_bounds"] = _build_local_beat_bounds(r_peaks, T)
            if self.emit_phase_targets:
                phase_ref, phase_mask = _build_phase_ref_single_from_local_r_peaks(r_peaks, T)
                sample["phase_ref"] = phase_ref
                sample["phase_mask"] = phase_mask
            if need_coords:
                if T not in coord_cache:
                    coord_cache[T] = build_coords(
                        dt=dt,
                        T=T,
                        M=self.M,
                        L=self.L,
                        normalize_t=self.normalize_t,
                    )
                t_vec, x_locs, coords = coord_cache[T]
                if self.emit_t:
                    sample["t"] = t_vec
                if self.emit_x_locs:
                    sample["x_locs"] = x_locs
                if self.emit_coords:
                    sample["coords"] = coords
            yield sample

    def _shuffle_buffer(self, generator: Iterable[dict], rng):
        if self.buffer_size <= 1:
            yield from generator
            return
        buf = []
        for item in generator:
            buf.append(item)
            if len(buf) >= self.buffer_size:
                idx = rng.randint(0, len(buf) - 1)
                yield buf[idx]
                buf[idx] = buf[-1]
                buf.pop()
        rng.shuffle(buf)
        for item in buf:
            yield item

    def collate_fn(self, batch):
        if len(batch) == 0:
            return {}
        collated = {}
        keys = list(dict.fromkeys(k for item in batch for k in item.keys()))
        no_stack = {
            "r_peaks",
            "matched_abp_peaks",
            "ecg_abp_lags_sec",
            "beat_bounds",
            "start",
            "end",
            "clean_window_order",
        }
        no_stack.update(self.meta_fields)
        for k in keys:
            vals = [
                b.get(k, _missing_materialized_label_value(k))
                if _is_materialized_optional_label_key(k)
                else b[k]
                for b in batch
            ]
            if _is_label_source_key(k):
                collated[k] = vals
            elif (k not in no_stack) and torch.is_tensor(vals[0]):
                collated[k] = torch.stack(vals, dim=0)
            else:
                collated[k] = vals
        return collated


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    meta_csv = os.getenv("VITALDB_META_CSV", "").strip()
    if not meta_csv:
        raise RuntimeError(
            "Set VITALDB_META_CSV to an existing materialized training metadata CSV."
        )
    ds = StreamingArrowWaveformDataset(
        metadata_csv=meta_csv,
        input_signals=["II", "PLETH"],
        output_signals=["ABP"],
        chunk_duration=4.0,
        forecast_duration=0.0,
        M=64,
        normalize_t=True,
        shuffle=True,
        buffer_size=256,
        emit_t=False,
        emit_x_locs=False,
        emit_coords=False,
        emit_phase_targets=True,
        emit_beat_bounds=True,
    )
    dl = DataLoader(ds, batch_size=4, num_workers=0, collate_fn=ds.collate_fn)
    batch = next(iter(dl))
    print("keys:", batch.keys())
    print("input:", batch["input"].shape)
    print("output:", batch["output"].shape)
    print("mask:", batch["output_mask"].shape)
    print("dt:", batch["dt"].shape, batch["dt"][0].item())
    print("r_peaks lens:", [len(r) for r in batch["r_peaks"]])
    print("matched_abp_peaks lens:", [len(p) for p in batch["matched_abp_peaks"]])
