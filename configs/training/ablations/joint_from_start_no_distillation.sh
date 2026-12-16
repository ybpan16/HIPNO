#!/usr/bin/env bash
source "${PROJECT_DIR}/configs/training/ablations/_common.sh"
export PINN_ABLATION_VARIANT="joint_from_start_no_distillation"
export PINN_ARTIFACT_TAG="v9_A_fold000_joint_from_start_no_distillation"
export PINN_LAMBDA_DISTILL="0"
export PINN_CURRICULUM_MODE="joint_from_start"
