#!/usr/bin/env bash
source "${PROJECT_DIR}/configs/training/ablations/_common.sh"
export PINN_ABLATION_VARIANT="no_distillation"
export PINN_LAMBDA_DISTILL="0.0"
export PINN_ARTIFACT_TAG="v9_A_fold000_no_distillation"
