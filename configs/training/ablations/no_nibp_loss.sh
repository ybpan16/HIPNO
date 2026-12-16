#!/usr/bin/env bash
source "${PROJECT_DIR}/configs/training/ablations/_common.sh"
export PINN_ABLATION_VARIANT="no_nibp_loss"
export PINN_ARTIFACT_TAG="v9_A_fold000_no_nibp_loss"
export PINN_LAMBDA_NIBP="0"
