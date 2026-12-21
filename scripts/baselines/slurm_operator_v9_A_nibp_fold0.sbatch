#!/bin/bash
#SBATCH --partition=batch
#SBATCH --job-name=operator_v9A_f0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=mps:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/operator_v9A_f0-%j.out
#SBATCH --error=logs/slurm/operator_v9A_f0-%j.err

set -Eeuo pipefail

# Slurm resources and container setup only; benchmark configuration belongs to the run script.

report_failure() {
  local rc=$?
  local line=${1:-unknown}
  echo "[slurm-operator-v9A] FAILED rc=$rc at $(date) line=$line"
  if [[ -n "${srun_out:-}" && -f "$srun_out" ]]; then
    echo "--------------------------------------------------------------------"
    echo "Tail of srun stdout: $srun_out"
    tail -n 120 "$srun_out"
  fi
  if [[ -n "${srun_err:-}" && -f "$srun_err" ]]; then
    echo "--------------------------------------------------------------------"
    echo "Tail of srun stderr: $srun_err"
    tail -n 120 "$srun_err"
  fi
  exit "$rc"
}
trap 'report_failure "$LINENO"' ERR

HOST_HOME="${HOME:?HOME is required}"
HOST_PROJECT_DIR="${HOST_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
CONTAINER_PROJECT_DIR="${CONTAINER_PROJECT_DIR:-/workspace/HIPNO}"
VITALDB_HOST_ROOT="${VITALDB_HOST_ROOT:-${VITALDB_DATA_ROOT:-$HOST_PROJECT_DIR/data/vitaldb}}"
VITALDB_CONTAINER_ROOT="${VITALDB_CONTAINER_ROOT:-/data_73/vitaldb}"
ABP_CONTAINER_IMAGE="${ABP_CONTAINER_IMAGE:-$HOST_PROJECT_DIR/containers/nvidia+pytorch+26.04-py3.sqsh}"

if [[ ! -d "$HOST_PROJECT_DIR" ]]; then
  echo "[error] Missing host project directory: $HOST_PROJECT_DIR" >&2
  exit 2
fi
HOST_PROJECT_DIR="$(cd "$HOST_PROJECT_DIR" && pwd -P)"

mkdir -p "$HOST_PROJECT_DIR/logs/slurm" "$HOST_PROJECT_DIR/logs/baselines"
cd "$HOST_PROJECT_DIR"

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "[error] Missing $label: $path" >&2
    exit 2
  fi
}

require_dir() {
  local path="$1"
  local label="$2"
  if [[ ! -d "$path" ]]; then
    echo "[error] Missing $label: $path" >&2
    exit 2
  fi
}

require_file "$HOST_PROJECT_DIR/scripts/baselines/run_operator_v9_A_nibp_fold0.sh" "operator v9A run script"
require_file "$ABP_CONTAINER_IMAGE" "container image"
require_dir "$VITALDB_HOST_ROOT" "VitalDB data root"

export PROJECT_DIR="$CONTAINER_PROJECT_DIR"
export VITALDB_DATA_ROOT="$VITALDB_CONTAINER_ROOT"
export CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-/var/run/nvidia-mps}"

enroot_job_dir="${SLURM_TMPDIR:-/tmp}/enroot-${USER}-${SLURM_JOB_ID:-manual}-operator-v9A-fold0"
export XDG_RUNTIME_DIR="$enroot_job_dir/xdg-runtime"
export ENROOT_RUNTIME_PATH="${ENROOT_RUNTIME_PATH:-$enroot_job_dir/runtime}"
export ENROOT_DATA_PATH="${ENROOT_DATA_PATH:-$enroot_job_dir/data}"
mkdir -p "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"

echo "===================================================================="
echo " Slurm operator v9-A NIBP fold 0"
echo " Job ID: ${SLURM_JOB_ID:-unknown}"
echo " Host: $(hostname)"
echo " Host project: $HOST_PROJECT_DIR"
echo " Container project: $CONTAINER_PROJECT_DIR"
echo " VitalDB host root: $VITALDB_HOST_ROOT"
echo " VitalDB container root: $VITALDB_CONTAINER_ROOT"
echo " Container image: $ABP_CONTAINER_IMAGE"
echo " Start: $(date)"
echo "===================================================================="

container_mounts="$HOST_PROJECT_DIR:$CONTAINER_PROJECT_DIR,$VITALDB_HOST_ROOT:$VITALDB_CONTAINER_ROOT,$VITALDB_HOST_ROOT:$VITALDB_HOST_ROOT"
srun_out="$HOST_PROJECT_DIR/logs/slurm/operator-v9A-srun-${SLURM_JOB_ID:-nojob}.out"
srun_err="$HOST_PROJECT_DIR/logs/slurm/operator-v9A-srun-${SLURM_JOB_ID:-nojob}.err"

srun --output="$srun_out" \
     --error="$srun_err" \
     --container-image="$ABP_CONTAINER_IMAGE" \
     --container-mounts="$container_mounts" \
     --container-writable \
     --container-remap-root \
     bash -lc '
       set -Eeuo pipefail
       cd "$PROJECT_DIR"
       test -f scripts/baselines/run_operator_v9_A_nibp_fold0.sh

       echo "[container-preflight] hostname=$(hostname)"
       echo "[container-preflight] python=$(command -v python)"
       python --version
       python - <<PY
import torch

print("[container-preflight] torch", torch.__version__)
print("[container-preflight] cuda_available", torch.cuda.is_available())
print("[container-preflight] cuda_device_count", torch.cuda.device_count())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available to PyTorch in this Slurm container.")
torch.empty(1, device="cuda:0")
print("[container-preflight] cuda_device", torch.cuda.get_device_name(0))
PY

       exec bash scripts/baselines/run_operator_v9_A_nibp_fold0.sh
     '

echo "===================================================================="
echo " Slurm operator v9-A job finished at: $(date)"
echo " Application logs: $HOST_PROJECT_DIR/logs/baselines"
echo "===================================================================="
