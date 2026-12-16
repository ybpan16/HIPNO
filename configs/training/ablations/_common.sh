#!/usr/bin/env bash
# Fixed reference training protocol. EPOCH variables denote 9000-batch blocks.
# Source through the supplied runner so previous PINN_* variables cannot leak in.
if [[ -z "${PROJECT_DIR:-}" ]]; then
  echo "PROJECT_DIR must identify HIPNO_full." >&2
  return 2
fi
source "${PROJECT_DIR}/configs/training/v9_tauA_seed42_fold000.sh"
export PINN_W_COUPLE="10.0"
export PINN_W_WK="0.1"
export PINN_W_RTOT="0.5"
export PINN_W_PC_PERIODIC="0.1"
export PINN_W_PDE_MAX="0.05"
export PINN_BEST_MODEL_MIN_EPOCH="61"
export PINN_EVAL_MAX_STEPS="500"
export PINN_EVAL_EVERY_N_EPOCHS="1"

export PINN_CURRICULUM_MODE="staged"
