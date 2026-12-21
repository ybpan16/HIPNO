#!/bin/bash
#SBATCH --partition=batch
#SBATCH --job-name=pinn_v9_tau_vitaldb
#SBATCH --array=0-4%2
#SBATCH --gres=mps:1
#SBATCH --mem=40G
#SBATCH --output=logs/slurm/slurm-%x-%A_%a.out
#SBATCH --error=logs/slurm/slurm-%x-%A_%a.err

set -Eeuo pipefail

# This wrapper runs on the Slurm host.
# Scope: Slurm metadata, host/container paths, data mounts, and srun.
# Training hyperparameters live in scripts/training/run_v9_tau_vitaldb.sh or are passed
# through the environment with sbatch --export.

section() {
  echo "--------------------------------------------------------------------"
  echo "$1"
  echo "--------------------------------------------------------------------"
}

export_default() {
  local name="$1"
  local default="$2"
  if [[ -z "${!name:-}" ]]; then
    export "$name=$default"
  fi
}

HOST_PROJECT_DIR="${HOST_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
CONTAINER_PROJECT_DIR="${CONTAINER_PROJECT_DIR:-/workspace/HIPNO}"
ABP_CONTAINER_IMAGE="${ABP_CONTAINER_IMAGE:-$HOST_PROJECT_DIR/containers/nvidia+pytorch+26.04-py3.sqsh}"
mkdir -p "$HOST_PROJECT_DIR/logs/slurm" "$HOST_PROJECT_DIR/logs/train" "$HOST_PROJECT_DIR/runs"
cd "$HOST_PROJECT_DIR"

wrapper_log="$HOST_PROJECT_DIR/logs/slurm/wrapper-v9-tau-${SLURM_JOB_ID:-nojob}_${SLURM_ARRAY_TASK_ID:-0}.log"
wrapper_err="$HOST_PROJECT_DIR/logs/slurm/wrapper-v9-tau-${SLURM_JOB_ID:-nojob}_${SLURM_ARRAY_TASK_ID:-0}.err"
exec > >(tee -a "$wrapper_log") 2> >(tee -a "$wrapper_err" >&2)
trap 'rc=$?; echo "[slurm-wrapper] FAILED rc=$rc at $(date) line=$LINENO"; exit "$rc"' ERR

# ---------------------------------------------------------------------
# Slurm / container runtime
# ---------------------------------------------------------------------
export CUDA_MPS_PIPE_DIRECTORY=/var/run/nvidia-mps
export PROJECT_DIR="$CONTAINER_PROJECT_DIR"
export_default PINN_TRAINING_SCRIPT "src/hipno/models/training_v9_tau.py"
if [[ "$PINN_TRAINING_SCRIPT" != */* ]]; then
  export PINN_TRAINING_SCRIPT="src/hipno/models/$PINN_TRAINING_SCRIPT"
fi

enroot_job_dir="${SLURM_TMPDIR:-/tmp}/enroot-${USER}-${SLURM_JOB_ID:-manual}-${SLURM_ARRAY_TASK_ID:-0}"
export XDG_RUNTIME_DIR="$enroot_job_dir/xdg-runtime"
export ENROOT_RUNTIME_PATH="${ENROOT_RUNTIME_PATH:-$enroot_job_dir/runtime}"
export ENROOT_DATA_PATH="${ENROOT_DATA_PATH:-$enroot_job_dir/data}"
mkdir -p "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"

# ---------------------------------------------------------------------
# Host data root and container mounts
# ---------------------------------------------------------------------
export VITALDB_HOST_ROOT="${VITALDB_HOST_ROOT:-${VITALDB_DATA_ROOT:-$HOST_PROJECT_DIR/data/vitaldb}}"
VITALDB_REAL_ROOT="$(readlink -f "$VITALDB_HOST_ROOT" 2>/dev/null || printf '%s' "$VITALDB_HOST_ROOT")"
export VITALDB_REAL_ROOT
export VITALDB_DATA_ROOT="${VITALDB_CONTAINER_ROOT:-/data_73/vitaldb}"
export_default PINN_DATA_ROOT "$VITALDB_DATA_ROOT/materialized_vitaldb_kfold"
export_default MPLBACKEND "Agg"
export_default MPLCONFIGDIR "$PROJECT_DIR/.cache/matplotlib"
mkdir -p "$HOST_PROJECT_DIR/.cache/matplotlib"

export_default PINN_FOLD_INDEX "${SLURM_ARRAY_TASK_ID:-0}"
printf -v PINN_FOLD_DIR "fold_%03d" "$PINN_FOLD_INDEX"
export PINN_FOLD_DIR

container_mounts="$HOST_PROJECT_DIR:$CONTAINER_PROJECT_DIR,$VITALDB_REAL_ROOT:$VITALDB_DATA_ROOT"
if [[ "$VITALDB_REAL_ROOT" != "$VITALDB_DATA_ROOT" ]]; then
  container_mounts="$container_mounts,$VITALDB_REAL_ROOT:$VITALDB_REAL_ROOT"
fi
if [[ "$VITALDB_HOST_ROOT" != "$VITALDB_REAL_ROOT" && "$VITALDB_HOST_ROOT" != "$VITALDB_DATA_ROOT" ]]; then
  container_mounts="$container_mounts,$VITALDB_REAL_ROOT:$VITALDB_HOST_ROOT"
fi

# ---------------------------------------------------------------------
# Audit printout
# ---------------------------------------------------------------------
echo "===================================================================="
echo " Slurm wrapper for v9 tau training"
echo " Job ID: ${SLURM_JOB_ID:-unknown}"
echo " Array task: ${SLURM_ARRAY_TASK_ID:-0}"
echo " User: ${SLURM_JOB_USER:-$(whoami)}"
echo " Submit dir: ${SLURM_SUBMIT_DIR:-$(pwd)}"
echo " Hostname: $(hostname)"
echo " Start: $(date)"
echo "===================================================================="

section "Slurm / Host"
echo "Host project dir: $HOST_PROJECT_DIR"
echo "Container project dir: $PROJECT_DIR"
echo "Wrapper log: $wrapper_log"
echo "Wrapper err: $wrapper_err"
echo "XDG_RUNTIME_DIR: $XDG_RUNTIME_DIR"
echo "ENROOT_RUNTIME_PATH: $ENROOT_RUNTIME_PATH"
echo "ENROOT_DATA_PATH: $ENROOT_DATA_PATH"

section "Container / Data Mounts"
echo "VITALDB_HOST_ROOT: $VITALDB_HOST_ROOT"
echo "VITALDB_REAL_ROOT: $VITALDB_REAL_ROOT"
echo "VITALDB_DATA_ROOT in container: $VITALDB_DATA_ROOT"
echo "PINN_DATA_ROOT in container: $PINN_DATA_ROOT"
echo "Container mounts: $container_mounts"

section "Training Pass-through"
echo "PINN_TRAINING_SCRIPT: $PINN_TRAINING_SCRIPT"
echo "PINN_FOLD_INDEX: $PINN_FOLD_INDEX"
echo "PINN_FOLD_DIR: $PINN_FOLD_DIR"
echo "PINN_ARTIFACT_TAG: ${PINN_ARTIFACT_TAG:-auto in run script}"
echo "PINN_EPOCHS: ${PINN_EPOCHS:-auto in run script}"
echo "PINN_MILESTONE_EPOCHS: ${PINN_MILESTONE_EPOCHS:-auto in run script}"
echo "PINN_MILESTONE_EPOCHS_LIST: ${PINN_MILESTONE_EPOCHS_LIST:-unset}"
echo "PINN_TAU_MORPH_SEGMENTS_TEMPLATE: ${PINN_TAU_MORPH_SEGMENTS_TEMPLATE:-unset}"

section "Host Checks"
ls -ld "$HOST_PROJECT_DIR" "$HOST_PROJECT_DIR/logs" "$HOST_PROJECT_DIR/logs/slurm" "$HOST_PROJECT_DIR/logs/train" "$HOST_PROJECT_DIR/runs"
ls -lh "$HOST_PROJECT_DIR/$PINN_TRAINING_SCRIPT" "$HOST_PROJECT_DIR/scripts/training/run_v9_tau_vitaldb.sh"
ls -ld "$VITALDB_HOST_ROOT" "$VITALDB_REAL_ROOT" "$VITALDB_REAL_ROOT/materialized_vitaldb_kfold"
ls -lh "$VITALDB_REAL_ROOT/materialized_vitaldb_kfold/meta/$PINN_FOLD_DIR/training_meta.csv" \
       "$VITALDB_REAL_ROOT/materialized_vitaldb_kfold/meta/$PINN_FOLD_DIR/validation_meta.csv"

# ---------------------------------------------------------------------
# Launch container job
# ---------------------------------------------------------------------
section "srun"
srun --output="$HOST_PROJECT_DIR/logs/slurm/srun-v9-tau-${SLURM_JOB_ID:-nojob}_${SLURM_ARRAY_TASK_ID:-0}.out" \
     --error="$HOST_PROJECT_DIR/logs/slurm/srun-v9-tau-${SLURM_JOB_ID:-nojob}_${SLURM_ARRAY_TASK_ID:-0}.err" \
     --container-image="$ABP_CONTAINER_IMAGE" \
     --container-mounts="$container_mounts" \
     --container-writable \
     --container-remap-root \
     bash "$PROJECT_DIR/scripts/training/run_v9_tau_vitaldb.sh"

echo "===================================================================="
echo " Slurm job finished at: $(date)"
echo " Checkpoints should be under: $HOST_PROJECT_DIR/runs"
echo " Train logs should be under: $HOST_PROJECT_DIR/logs/train"
echo "===================================================================="
