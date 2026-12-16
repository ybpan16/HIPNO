"""Explicit controls for matched v9-A retraining experiments.

This module uses only the standard library so launch plans can be inspected
without importing PyTorch or accessing clinical data.
"""
from __future__ import annotations

import math
from collections.abc import Mapping


PHYSICS_DEFAULTS = {
    "PINN_W_COUPLE": 10.0,
    "PINN_W_WK": 0.1,
    "PINN_W_RTOT": 0.5,
    "PINN_W_PC_PERIODIC": 0.1,
    "PINN_W_PDE_MAX": 0.05,
}
VARIANT_DISABLED = {
    "full": (),
    "no_nibp_loss": ("PINN_LAMBDA_NIBP",),
    "no_prior_penalties": ("PINN_W_PRIOR", "PINN_LAMBDA_PV_ANCHOR", "PINN_LAMBDA_QSCALE_GAUGE"),
    "joint_from_start_no_distillation": ("PINN_LAMBDA_DISTILL",),
    "no_pde": ("PINN_W_PDE_MAX",),
    "no_wk_losses": (
        "PINN_W_COUPLE", "PINN_W_WK", "PINN_W_RTOT", "PINN_W_PC_PERIODIC",
    ),
    "no_direct_tau": ("PINN_LAMBDA_TAU_DIA",),
    "no_distillation": ("PINN_LAMBDA_DISTILL",),
}
DESCRIPTIONS = {
    "full": "Full staged reference, retrained in the same code and environment.",
    "no_nibp_loss": "Remove cuff loss only; retain cuff inputs, cuff validity rules, and all other objectives.",
    "no_prior_penalties": "Remove soft WK priors/barriers, Pv anchor and Qscale gauge penalty; retain structural positivity, C=1 gauge, and within-patient consistency.",
    "joint_from_start_no_distillation": "Compare ONLY with staged no_distillation: final joint objectives, alpha and WK adaptation from block 1; no frozen teacher in either run. Same LR schedule, total steps and checkpoint eligibility.",
    "no_pde": "Remove PDE residual penalties; retain WK losses and periodicity.",
    "no_wk_losses": (
        "Remove coupling, WK boundary residual, total-resistance balance, and "
        "capacitive-pressure periodicity losses. Retain the WK rollout, PDE, "
        "mass balance, smoothing, and proximal-pressure supervision."
    ),
    "no_direct_tau": (
        "Remove direct log-tau supervision. Retain morphology tau supervision, "
        "WK rollout detachment, and parameter regularization. This is not "
        "training without all tau-proxy supervision."
    ),
    "no_distillation": (
        "Remove frozen-teacher MSE; retain the four-stage schedule, supervised "
        "pressure reconstruction, and model architecture."
    ),
}


def nonnegative_weight(env: Mapping[str, str], name: str, default: float) -> float:
    value = float(env.get(name, str(default)))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}.")
    return value


def resolve_controls(env: Mapping[str, str]) -> dict:
    variant = env.get("PINN_ABLATION_VARIANT", "").strip()
    if variant and variant not in VARIANT_DISABLED:
        raise ValueError(f"Unknown ablation variant: {variant!r}")
    defaults = {
        **PHYSICS_DEFAULTS,
        "PINN_LAMBDA_TAU_DIA": 0.25,
        "PINN_LAMBDA_TAU_MORPH": 0.50,
        "PINN_LAMBDA_DISTILL": 2.0,
        "PINN_LAMBDA_NIBP": 0.03,
        "PINN_W_PRIOR": 0.75,
        "PINN_LAMBDA_PV_ANCHOR": 0.10,
        "PINN_LAMBDA_QSCALE_GAUGE": 0.10,
    }
    weights = {k: nonnegative_weight(env, k, v) for k, v in defaults.items()}
    if weights["PINN_LAMBDA_TAU_DIA"] == 0 and variant != "no_direct_tau":
        raise ValueError("Zero direct-tau weight requires the explicit no_direct_tau ablation.")
    if weights["PINN_LAMBDA_TAU_MORPH"] <= 0:
        raise ValueError("These experiments retain positive morphology supervision.")
    minimum_text = env.get("PINN_BEST_MODEL_MIN_EPOCH", "").strip()
    minimum = int(minimum_text) if minimum_text else None
    if minimum is not None and minimum < 1:
        raise ValueError("PINN_BEST_MODEL_MIN_EPOCH must be positive.")
    if variant:
        expected = {**defaults, "PINN_LAMBDA_TAU_DIA": 1.0}
        for name in VARIANT_DISABLED[variant]:
            expected[name] = 0.0
        mismatches = {k: (weights[k], v) for k, v in expected.items() if weights[k] != v}
        if mismatches:
            raise ValueError(f"Unexpected loss changes for {variant}: actual/expected={mismatches}")
        if minimum != 61:
            raise ValueError("All matched experiments select checkpoints from block 61 onward.")
        if env.get("PINN_TAU_DIA_START_EPOCH") != "60":
            raise ValueError("The matched protocol requires PINN_TAU_DIA_START_EPOCH=60.")
    mode = env.get("PINN_CURRICULUM_MODE", "staged")
    expected_mode = "joint_from_start" if variant == "joint_from_start_no_distillation" else "staged"
    if mode != expected_mode:
        raise ValueError(f"Curriculum mode {mode!r} does not match variant {variant!r}.")
    return {
        "curriculum_mode": mode,
        "comparison_reference": "no_distillation" if mode == "joint_from_start" else "full",
        "variant": variant or "standard",
        "description": DESCRIPTIONS.get(variant, "Standard training path."),
        "disabled_terms": list(VARIANT_DISABLED.get(variant, ())),
        "weights": weights,
        "best_model_min_epoch": minimum,
        "checkpoint_metric": "val_tau_log_mae",
    }


def checkpoint_eligible(
    metric: str, epoch: int, direct_tau_weight: float, minimum_epoch: int | None,
) -> bool:
    if minimum_epoch is not None:
        return epoch >= minimum_epoch
    # Preserve historical behavior for the ordinary training entry point.
    return metric not in {"val_tau_log_mae", "val_tau_mae"} or direct_tau_weight > 0
