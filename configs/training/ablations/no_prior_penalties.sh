#!/usr/bin/env bash
source "${PROJECT_DIR}/configs/training/ablations/_common.sh"
export PINN_ABLATION_VARIANT="no_prior_penalties"
export PINN_ARTIFACT_TAG="v9_A_fold000_no_prior_penalties"
export PINN_W_PRIOR="0"
export PINN_LAMBDA_PV_ANCHOR="0"
export PINN_LAMBDA_QSCALE_GAUGE="0"
