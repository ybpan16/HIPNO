#!/bin/bash
#SBATCH --partition=batch
#SBATCH --job-name=inn_par_vdb_f0_5s
#SBATCH --gres=mps:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/slurm/slurm-%x-%j.out
#SBATCH --error=logs/slurm/slurm-%x-%j.err

set -Eeuo pipefail

report_failure() {
  local rc=$?
  local line=${1:-unknown}
  echo "[slurm-inn-par-5s] FAILED rc=$rc at $(date) line=$line"
  if [[ -n "${srun_out:-}" && -f "$srun_out" ]]; then
    echo "--------------------------------------------------------------------"
    echo "Tail of srun stdout: $srun_out"
    tail -n 160 "$srun_out"
  fi
  if [[ -n "${srun_err:-}" && -f "$srun_err" ]]; then
    echo "--------------------------------------------------------------------"
    echo "Tail of srun stderr: $srun_err"
    tail -n 160 "$srun_err"
  fi
  exit "$rc"
}
trap 'report_failure "$LINENO"' ERR

HOST_PROJECT_DIR="${HOST_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
CONTAINER_PROJECT_DIR="${CONTAINER_PROJECT_DIR:-/workspace/HIPNO}"
if [[ ! -f "$HOST_PROJECT_DIR/scripts/baselines/run_abp_baselines_vitaldb_fold0.sh" ]]; then
  echo "[error] Missing scripts/baselines/run_abp_baselines_vitaldb_fold0.sh under HOST_PROJECT_DIR=$HOST_PROJECT_DIR" >&2
  exit 2
fi
mkdir -p "$HOST_PROJECT_DIR/logs/slurm" "$HOST_PROJECT_DIR/logs/baselines" "$HOST_PROJECT_DIR/results/baselines/server_runs_vitaldb"
cd "$HOST_PROJECT_DIR"

wrapper_log="$HOST_PROJECT_DIR/logs/slurm/inn-par-5s-wrapper-${SLURM_JOB_ID:-nojob}.log"
wrapper_err="$HOST_PROJECT_DIR/logs/slurm/inn-par-5s-wrapper-${SLURM_JOB_ID:-nojob}.err"
exec > >(tee -a "$wrapper_log") 2> >(tee -a "$wrapper_err" >&2)

export CUDA_MPS_PIPE_DIRECTORY=/var/run/nvidia-mps
export PROJECT_DIR="$CONTAINER_PROJECT_DIR"

enroot_job_dir="${SLURM_TMPDIR:-/tmp}/enroot-${USER}-${SLURM_JOB_ID:-manual}-inn-par-5s-fold0"
export XDG_RUNTIME_DIR="$enroot_job_dir/xdg-runtime"
export ENROOT_RUNTIME_PATH="${ENROOT_RUNTIME_PATH:-$enroot_job_dir/runtime}"
export ENROOT_DATA_PATH="${ENROOT_DATA_PATH:-$enroot_job_dir/data}"
mkdir -p "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"

VITALDB_HOST_ROOT="${VITALDB_HOST_ROOT:-${VITALDB_DATA_ROOT:-$HOST_PROJECT_DIR/data/vitaldb}}"
export VITALDB_HOST_ROOT

VITALDB_CONTAINER_ROOT="${VITALDB_CONTAINER_ROOT:-/data_73/vitaldb}"
export VITALDB_CONTAINER_ROOT
export VITALDB_DATA_ROOT="$VITALDB_CONTAINER_ROOT"
export PINN_DATA_ROOT="$VITALDB_CONTAINER_ROOT/materialized_vitaldb_kfold"

export ABP_BASELINES_FOLD_INDEX="${ABP_BASELINES_FOLD_INDEX:-0}"
export ABP_BASELINES_METHODS="inn_par"
export ABP_BASELINES_RESET_TABLE="${ABP_BASELINES_RESET_TABLE:-0}"
export ABP_BASELINES_REBUILD_MANIFESTS="${ABP_BASELINES_REBUILD_MANIFESTS:-1}"
export ABP_BASELINES_BOOTSTRAP_SAMPLES="${ABP_BASELINES_BOOTSTRAP_SAMPLES:-5000}"
export ABP_BASELINES_RUN_LOG="${ABP_BASELINES_RUN_LOG:-$CONTAINER_PROJECT_DIR/logs/baselines/inn_par_fold000_5s.log}"
export ABP_CONTAINER_IMAGE="${ABP_CONTAINER_IMAGE:-$HOST_PROJECT_DIR/containers/nvidia+pytorch+26.04-py3.sqsh}"

export INN_PAR_REPO="${INN_PAR_REPO:-$CONTAINER_PROJECT_DIR/INNPAR-PPG2ABP}"
export INN_PAR_SEED="${INN_PAR_SEED:-1}"
export INN_PAR_TARGET_FS_HZ="${INN_PAR_TARGET_FS_HZ:-125}"
export INN_PAR_WINDOW_SEC="${INN_PAR_WINDOW_SEC:-5}"
export INN_PAR_STEP_SEC="${INN_PAR_STEP_SEC:-5}"
export INN_PAR_SIGNAL_LENGTH="${INN_PAR_SIGNAL_LENGTH:-625}"
export INN_PAR_DEVICE="${INN_PAR_DEVICE:-cuda}"
export INN_PAR_RUN_NAME="${INN_PAR_RUN_NAME:-inn_par_seed${INN_PAR_SEED}_5s}"
export INN_PAR_MAX_STEP="${INN_PAR_MAX_STEP:-500}"
export INN_PAR_TRAIN_BATCH_SIZE="${INN_PAR_TRAIN_BATCH_SIZE:-128}"
export INN_PAR_TEST_BATCH_SIZE="${INN_PAR_TEST_BATCH_SIZE:-1}"
export INN_PAR_LR="${INN_PAR_LR:-1.0e-4}"
export INN_PAR_NUM_WORKERS="${INN_PAR_NUM_WORKERS:-12}"
export INN_PAR_CHECKPOINT_INTERVAL="${INN_PAR_CHECKPOINT_INTERVAL:-10}"

echo "===================================================================="
echo " Slurm INN-PAR VitalDB fold 0 5s wrapper"
echo " Job ID: ${SLURM_JOB_ID:-unknown}"
echo " Host project dir: $HOST_PROJECT_DIR"
echo " Container project dir: $PROJECT_DIR"
echo " Hostname: $(hostname)"
echo " VITALDB_HOST_ROOT: $VITALDB_HOST_ROOT"
echo " VITALDB_CONTAINER_ROOT: $VITALDB_CONTAINER_ROOT"
echo " VITALDB_DATA_ROOT: $VITALDB_DATA_ROOT"
echo " PINN_DATA_ROOT: $PINN_DATA_ROOT"
echo " ABP_BASELINES_METHODS: $ABP_BASELINES_METHODS"
echo " ABP_BASELINES_RUN_LOG: $ABP_BASELINES_RUN_LOG"
echo " ABP_CONTAINER_IMAGE: $ABP_CONTAINER_IMAGE"
echo " INN_PAR_REPO: $INN_PAR_REPO"
echo " INN_PAR_SEED: $INN_PAR_SEED"
echo " INN_PAR_TARGET_FS_HZ: $INN_PAR_TARGET_FS_HZ"
echo " INN_PAR_WINDOW_SEC: $INN_PAR_WINDOW_SEC"
echo " INN_PAR_STEP_SEC: $INN_PAR_STEP_SEC"
echo " INN_PAR_SIGNAL_LENGTH: $INN_PAR_SIGNAL_LENGTH"
echo " INN_PAR_DEVICE: $INN_PAR_DEVICE"
echo " INN_PAR_RUN_NAME: $INN_PAR_RUN_NAME"
echo " Wrapper log: $wrapper_log"
echo " Wrapper err: $wrapper_err"
echo " Start: $(date)"
echo "===================================================================="

ls -ld "$HOST_PROJECT_DIR" "$HOST_PROJECT_DIR/logs" "$HOST_PROJECT_DIR/logs/slurm" "$HOST_PROJECT_DIR/logs/baselines"
ls -ld "$VITALDB_HOST_ROOT" "$VITALDB_HOST_ROOT/materialized_vitaldb_kfold"
ls -lh "$VITALDB_HOST_ROOT/materialized_vitaldb_kfold/meta/fold_000/training_meta.csv" \
       "$VITALDB_HOST_ROOT/materialized_vitaldb_kfold/meta/fold_000/validation_meta.csv" \
       "$VITALDB_HOST_ROOT/materialized_vitaldb_kfold/meta/fold_000/testing_meta.csv"

if [[ ! -f "$ABP_CONTAINER_IMAGE" ]]; then
  echo "[error] Missing container image on compute node $(hostname): $ABP_CONTAINER_IMAGE" >&2
  echo "[error] Set ABP_CONTAINER_IMAGE to a .sqsh path visible from the compute node." >&2
  exit 2
fi

container_mounts="$HOST_PROJECT_DIR:$CONTAINER_PROJECT_DIR,$HOST_PROJECT_DIR:$HOST_PROJECT_DIR,$VITALDB_HOST_ROOT:$VITALDB_CONTAINER_ROOT,$VITALDB_HOST_ROOT:$VITALDB_HOST_ROOT"
echo " Container mounts: $container_mounts"

srun_out="$HOST_PROJECT_DIR/logs/slurm/inn-par-5s-srun-${SLURM_JOB_ID:-nojob}.out"
srun_err="$HOST_PROJECT_DIR/logs/slurm/inn-par-5s-srun-${SLURM_JOB_ID:-nojob}.err"

srun --output="$srun_out" \
     --error="$srun_err" \
     --container-image="$ABP_CONTAINER_IMAGE" \
     --container-mounts="$container_mounts" \
     --container-writable \
     --container-remap-root \
     bash -lc '
       set -Eeuo pipefail
       echo "[container-preflight] hostname=$(hostname)"
       echo "[container-preflight] PROJECT_DIR=${PROJECT_DIR:-unset}"
       echo "[container-preflight] VITALDB_DATA_ROOT=${VITALDB_DATA_ROOT:-unset}"
       ls -ld "$PROJECT_DIR" "$VITALDB_DATA_ROOT" "$PINN_DATA_ROOT"
       test -f "$PROJECT_DIR/scripts/baselines/run_abp_baselines_vitaldb_fold0.sh"
       test -f "$PROJECT_DIR/src/hipno/baselines/cli.py"
       echo "[container-preflight] INN_PAR_REPO=${INN_PAR_REPO:-unset}"
       test -f "$INN_PAR_REPO/network.py"
       test -f "$INN_PAR_REPO/data.py"
       test -f "$INN_PAR_REPO/losses.py"
       test -f "$INN_PAR_REPO/utils.py"
       python - <<PY
import pandas as pd
import pyarrow
import torch
print("[container-preflight] pandas", pd.__version__)
print("[container-preflight] pyarrow", pyarrow.__version__)
print("[container-preflight] torch", torch.__version__)
print("[container-preflight] cuda_available", torch.cuda.is_available())
print("[container-preflight] cuda_device_count", torch.cuda.device_count())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available to PyTorch in this Slurm container.")
print("[container-preflight] cuda_device", torch.cuda.get_device_name(0))
PY
       bash "$PROJECT_DIR/scripts/baselines/run_abp_baselines_vitaldb_fold0.sh"
     '

echo "===================================================================="
echo " Slurm INN-PAR 5s job finished at: $(date)"
echo " Results under: $HOST_PROJECT_DIR/results/baselines/server_runs_vitaldb/fold_000/$INN_PAR_RUN_NAME"
echo "===================================================================="
