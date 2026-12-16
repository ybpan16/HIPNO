#!/usr/bin/env bash
# Source this from the extracted bundle root after replacing the morphology path.
export HIPNO_ABLATION_HOST_DIR="$PWD"
# These two historical locations must still exist on the Slurm HOST.
export HIPNO_ABLATION_DATA_HOST=/data/shared73/datasets/vitaldb
export HIPNO_ABLATION_IMAGE=/data/shared73/projects/yunbei/pinn_abp/containers/nvidia+pytorch+26.04-py3.sqsh
# The old log records the CONTAINER path only:
# /workspace/projects/pinn_abp/cache/tau_morph/fold_000_training_M250.parquet
# Replace the following with the real absolute HOST path; it is not included in this bundle.
export HIPNO_ABLATION_MORPH_HOST=/REPLACE_WITH_REAL_HOST_PATH/fold_000_training_M250.parquet
export HIPNO_ABLATION_SEED=42
export HIPNO_ABLATION_MODE=preflight
export HIPNO_PYTHON=python
