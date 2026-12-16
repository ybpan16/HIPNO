#!/usr/bin/env bash
source "${PROJECT_DIR}/configs/training/ablations/_common.sh"
export PINN_ABLATION_VARIANT="no_wk_losses"
export PINN_W_COUPLE="0.0"
export PINN_W_WK="0.0"
export PINN_W_RTOT="0.0"
export PINN_W_PC_PERIODIC="0.0"
export PINN_ARTIFACT_TAG="v9_A_fold000_no_wk_losses"
