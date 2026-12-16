#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 6 ]]; then echo "Expected variant, mode, seed, data, cache and run name." >&2; exit 2; fi
variant="$1"; mode="$2"; seed="$3"; data="$4"; cache="$5"; run_name="$6"
case "$variant" in full|no_pde|no_wk_losses|no_direct_tau|no_distillation|no_nibp_loss|no_prior_penalties|joint_from_start_no_distillation) ;; *) echo "Unknown experiment." >&2; exit 2 ;; esac
case "$mode" in train|preflight) ;; *) echo "Mode must be train or preflight." >&2; exit 2 ;; esac
: "${SLURM_JOB_ID:?A Slurm job is required.}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must supply exactly one visible CUDA device.}"
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^([0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)$ ]]; then
  echo "Expected one Slurm-assigned CUDA identifier; got: $CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd -P)"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
echo "[hipno-slurm] variant=$variant mode=$mode seed=$seed CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE:-unset}"
args=(--gpu "$CUDA_VISIBLE_DEVICES" --seed "$seed" --data-root "$data" --morph-cache "$cache" --output-root "$PROJECT_DIR/ablation_outputs" --run-name "$run_name")
if [[ "$mode" == preflight ]]; then args+=(--preflight); fi
# The trainer checks exactly one visible CUDA device and BF16 support before training.
# Passing Slurm's existing value preserves it; do not replace it with a physical index.
exec bash "$PROJECT_DIR/scripts/training/ablations/run_${variant}.sh" "${args[@]}"
