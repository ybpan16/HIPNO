#!/usr/bin/env bash
source "${PROJECT_DIR}/configs/training/ablations/_common.sh"
export PINN_ABLATION_VARIANT="no_direct_tau"
export PINN_LAMBDA_TAU_DIA="0.0"
export PINN_ARTIFACT_TAG="v9_A_fold000_no_direct_tau"
