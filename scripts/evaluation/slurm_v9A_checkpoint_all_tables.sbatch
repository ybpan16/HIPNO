#!/bin/bash
#SBATCH --partition=batch
#SBATCH --job-name=v9A_seed42_tables
#SBATCH --gres=mps:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/v9A_seed42_tables-%j.out
#SBATCH --error=logs/slurm/v9A_seed42_tables-%j.err

set -Eeuo pipefail

report_failure() {
  local rc=$?
  local line=${1:-unknown}
  echo "[slurm-v9A-table-rebuild] FAILED rc=$rc line=$line at $(date)"
  if [[ -n "${srun_out:-}" && -f "$srun_out" ]]; then
    tail -n 160 "$srun_out"
  fi
  if [[ -n "${srun_err:-}" && -f "$srun_err" ]]; then
    tail -n 160 "$srun_err"
  fi
  exit "$rc"
}
trap 'report_failure "$LINENO"' ERR

HOST_PROJECT_DIR="${HOST_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
CONTAINER_PROJECT_DIR="${CONTAINER_PROJECT_DIR:-/workspace/HIPNO}"
VITALDB_HOST_ROOT="${VITALDB_HOST_ROOT:-${VITALDB_DATA_ROOT:-$HOST_PROJECT_DIR/data/vitaldb}}"
VITALDB_CONTAINER_ROOT="${VITALDB_CONTAINER_ROOT:-/data_73/vitaldb}"
ABP_CONTAINER_IMAGE="${ABP_CONTAINER_IMAGE:-$HOST_PROJECT_DIR/containers/nvidia+pytorch+26.04-py3.sqsh}"

CHECKPOINT_RELATIVE="${CHECKPOINT_RELATIVE:-runs/full_seed_42/run_seed_42_v9_A_nibp_fold_00_rerun_seed0_best.pt}"
CHECKPOINT_HOST="${CHECKPOINT_HOST:-$HOST_PROJECT_DIR/$CHECKPOINT_RELATIVE}"
CHECKPOINT_CONTAINER="${CHECKPOINT_CONTAINER:-$CONTAINER_PROJECT_DIR/$CHECKPOINT_RELATIVE}"
RESULT_TAG="${RESULT_TAG:-v9_A_tau_rerun_seed42_best}"
EXPECTED_CHECKPOINT_SEED="${EXPECTED_CHECKPOINT_SEED:-42}"
CHECKPOINT_STATE="${CHECKPOINT_STATE:-ema}"
V9_TABLE_STAGES="${V9_TABLE_STAGES:-evaluate,attach_co,tau_tables,co_calibration,co_diagnostics,counterfactual,bootstrap_ci,reconstruction}"
ALLOW_OVERWRITE="${ALLOW_OVERWRITE:-0}"

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "[error] Missing $label: $path" >&2
    exit 2
  fi
}

require_file "$HOST_PROJECT_DIR/scripts/evaluation/run_v9A_checkpoint_all_tables.sh" "table rebuild run script"
require_file "$CHECKPOINT_HOST" "v9-A checkpoint"
require_file "$VITALDB_HOST_ROOT/materialized_vitaldb_kfold/meta/fold_000/training_meta.csv" "training metadata"
require_file "$VITALDB_HOST_ROOT/materialized_vitaldb_kfold/meta/fold_000/validation_meta.csv" "validation metadata"
require_file "$VITALDB_HOST_ROOT/materialized_vitaldb_kfold/meta/fold_000/testing_meta.csv" "test metadata"
require_file "$VITALDB_HOST_ROOT/vitaldb_patient_ehr.csv" "VitalDB patient EHR table"
require_file "$ABP_CONTAINER_IMAGE" "PyTorch container image"

mkdir -p "$HOST_PROJECT_DIR/logs/slurm"
cd "$HOST_PROJECT_DIR"

export CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-/var/run/nvidia-mps}"
export PROJECT_DIR="$CONTAINER_PROJECT_DIR"
export VITALDB_DATA_ROOT="$VITALDB_CONTAINER_ROOT"
export CHECKPOINT="$CHECKPOINT_CONTAINER"
export RESULT_TAG EXPECTED_CHECKPOINT_SEED CHECKPOINT_STATE V9_TABLE_STAGES ALLOW_OVERWRITE
export PINN_DT_UNITS=seconds

enroot_job_dir="${SLURM_TMPDIR:-/tmp}/enroot-${USER}-${SLURM_JOB_ID:-manual}-v9A-seed42-tables"
export XDG_RUNTIME_DIR="$enroot_job_dir/xdg-runtime"
export ENROOT_RUNTIME_PATH="${ENROOT_RUNTIME_PATH:-$enroot_job_dir/runtime}"
export ENROOT_DATA_PATH="${ENROOT_DATA_PATH:-$enroot_job_dir/data}"
mkdir -p "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"

echo "===================================================================="
echo " Slurm v9-A seed42 checkpoint-dependent table rebuild"
echo " Job ID: ${SLURM_JOB_ID:-unknown}"
echo " Host: $(hostname)"
echo " Host project: $HOST_PROJECT_DIR"
echo " Container project: $CONTAINER_PROJECT_DIR"
echo " Checkpoint host: $CHECKPOINT_HOST"
echo " Checkpoint container: $CHECKPOINT_CONTAINER"
echo " Result tag: $RESULT_TAG"
echo " Stages: $V9_TABLE_STAGES"
echo " Container image: $ABP_CONTAINER_IMAGE"
echo " Start: $(date)"
echo "===================================================================="

container_mounts="$HOST_PROJECT_DIR:$CONTAINER_PROJECT_DIR,$VITALDB_HOST_ROOT:$VITALDB_CONTAINER_ROOT"
if [[ "$VITALDB_HOST_ROOT" != "$VITALDB_CONTAINER_ROOT" ]]; then
  container_mounts="$container_mounts,$VITALDB_HOST_ROOT:$VITALDB_HOST_ROOT"
fi
srun_out="$HOST_PROJECT_DIR/logs/slurm/v9A-seed42-tables-srun-${SLURM_JOB_ID:-nojob}.out"
srun_err="$HOST_PROJECT_DIR/logs/slurm/v9A-seed42-tables-srun-${SLURM_JOB_ID:-nojob}.err"

srun --output="$srun_out" \
     --error="$srun_err" \
     --container-image="$ABP_CONTAINER_IMAGE" \
     --container-mounts="$container_mounts" \
     --container-writable \
     --container-remap-root \
     bash -lc '
       set -Eeuo pipefail
       cd "$PROJECT_DIR"
       echo "[container] python=$(command -v python)"
       python --version
       python - <<PY
import torch
print("[container] torch", torch.__version__)
print("[container] cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in the table rebuild container")
print("[container] cuda_device", torch.cuda.get_device_name(0))
PY
       bash "$PROJECT_DIR/scripts/evaluation/run_v9A_checkpoint_all_tables.sh"
     '

echo "===================================================================="
echo " v9-A table rebuild finished at $(date)"
echo " Output manifest: $HOST_PROJECT_DIR/rebuild_manifests/$RESULT_TAG/output_manifest_${SLURM_JOB_ID:-full}.json"
echo "===================================================================="
