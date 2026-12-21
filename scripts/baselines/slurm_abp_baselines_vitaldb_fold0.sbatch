#!/bin/bash
#SBATCH --partition=batch
#SBATCH --job-name=abp_vdb_f0
#SBATCH --gres=mps:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/slurm/slurm-%x-%j.out
#SBATCH --error=logs/slurm/slurm-%x-%j.err

set -Eeuo pipefail

report_failure() {
  local rc=$?
  local line=${1:-unknown}
  echo "[slurm-abp-baselines] FAILED rc=$rc at $(date) line=$line"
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
if [[ ! -f "$HOST_PROJECT_DIR/scripts/baselines/run_abp_baselines_vitaldb_fold0.sh" ]]; then
  echo "[error] Missing scripts/baselines/run_abp_baselines_vitaldb_fold0.sh under HOST_PROJECT_DIR=$HOST_PROJECT_DIR" >&2
  exit 2
fi
mkdir -p "$HOST_PROJECT_DIR/logs/slurm" "$HOST_PROJECT_DIR/logs/baselines" "$HOST_PROJECT_DIR/results/baselines/server_runs_vitaldb"
cd "$HOST_PROJECT_DIR"

wrapper_log="$HOST_PROJECT_DIR/logs/slurm/abp-baselines-wrapper-${SLURM_JOB_ID:-nojob}.log"
wrapper_err="$HOST_PROJECT_DIR/logs/slurm/abp-baselines-wrapper-${SLURM_JOB_ID:-nojob}.err"
exec > >(tee -a "$wrapper_log") 2> >(tee -a "$wrapper_err" >&2)

export CUDA_MPS_PIPE_DIRECTORY=/var/run/nvidia-mps
export PROJECT_DIR="$CONTAINER_PROJECT_DIR"

enroot_job_dir="${SLURM_TMPDIR:-/tmp}/enroot-${USER}-${SLURM_JOB_ID:-manual}-abp-baselines-fold0"
# Do not inherit login-node XDG_RUNTIME_DIR such as /run/user/$UID.  On
# compute nodes that path may not exist and users cannot create it.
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
export ABP_BASELINES_METHODS="${ABP_BASELINES_METHODS:-ppg2abp}"
export ABP_BASELINES_RESET_TABLE="${ABP_BASELINES_RESET_TABLE:-0}"
export ABP_BASELINES_RUN_LOG="${ABP_BASELINES_RUN_LOG:-$CONTAINER_PROJECT_DIR/logs/baselines/abp_baselines_fold000.log}"
export ABP_BASELINES_PREFLIGHT_ONLY="${ABP_BASELINES_PREFLIGHT_ONLY:-0}"
export ABP_CONTAINER_IMAGE="${ABP_CONTAINER_IMAGE:-$HOST_PROJECT_DIR/containers/nvidia+pytorch+26.04-py3.sqsh}"
export OPERATOR_CHECKPOINT="${OPERATOR_CHECKPOINT:-}"
export OPERATOR_RUN_NAME="${OPERATOR_RUN_NAME:-operator_checkpoint}"
export OPERATOR_LABEL="${OPERATOR_LABEL:-PINN operator}"
export OPERATOR_MODEL_MODULE="${OPERATOR_MODEL_MODULE:-}"
export OPERATOR_DATASET_BACKEND="${OPERATOR_DATASET_BACKEND:-materialized_vitaldb}"
export OPERATOR_STATE="${OPERATOR_STATE:-ema}"
export OPERATOR_DEVICE="${OPERATOR_DEVICE:-cuda:0}"
export OPERATOR_BATCH_SIZE="${OPERATOR_BATCH_SIZE:-64}"
export OPERATOR_NUM_WORKERS="${OPERATOR_NUM_WORKERS:-0}"
export OPERATOR_CHUNK_DURATION="${OPERATOR_CHUNK_DURATION:-10.0}"
export OPERATOR_GRID_POINTS="${OPERATOR_GRID_POINTS:-250}"
export OPERATOR_TIME_POINTS="${OPERATOR_TIME_POINTS:-250}"
export OPERATOR_NX="${OPERATOR_NX:-16}"
export OPERATOR_ENCODER_TEMPORAL_STRIDE="${OPERATOR_ENCODER_TEMPORAL_STRIDE:-1}"
export OPERATOR_MIN_VALID_RATIO="${OPERATOR_MIN_VALID_RATIO:-0.98}"
export OPERATOR_BUFFER_SIZE="${OPERATOR_BUFFER_SIZE:-64}"
export OPERATOR_MAX_WINDOWS="${OPERATOR_MAX_WINDOWS:-}"
export OPERATOR_USE_NIBP_INPUT="${OPERATOR_USE_NIBP_INPUT:-}"
export OPERATOR_REQUIRE_NIBP_INPUT_VALID="${OPERATOR_REQUIRE_NIBP_INPUT_VALID:-0}"
export PPG2ABP_REPO="${PPG2ABP_REPO:-$CONTAINER_PROJECT_DIR/PPG2ABP}"
export PPG2ABP_EPOCHS_STAGE1="${PPG2ABP_EPOCHS_STAGE1:-100}"
export PPG2ABP_EPOCHS_STAGE2="${PPG2ABP_EPOCHS_STAGE2:-100}"
export PPG2ABP_BATCH_SIZE_STAGE1="${PPG2ABP_BATCH_SIZE_STAGE1:-256}"
export PPG2ABP_BATCH_SIZE_STAGE2="${PPG2ABP_BATCH_SIZE_STAGE2:-192}"
export PPG2ABP_TARGET_FS_HZ="${PPG2ABP_TARGET_FS_HZ:-125}"
export PPG2ABP_WINDOW_SEC="${PPG2ABP_WINDOW_SEC:-10}"
export PPG2ABP_STEP_SEC="${PPG2ABP_STEP_SEC:-5}"
export PPG2ABP_MODEL_INPUT_LENGTH="${PPG2ABP_MODEL_INPUT_LENGTH:-1024}"
export PPG2ABP_RUN_NAME="${PPG2ABP_RUN_NAME:-ppg2abp_seed00}"
export INN_PAR_REPO="${INN_PAR_REPO:-$CONTAINER_PROJECT_DIR/INNPAR-PPG2ABP}"
export INN_PAR_SEED="${INN_PAR_SEED:-1}"
export INN_PAR_TARGET_FS_HZ="${INN_PAR_TARGET_FS_HZ:-125}"
export INN_PAR_WINDOW_SEC="${INN_PAR_WINDOW_SEC:-10}"
export INN_PAR_STEP_SEC="${INN_PAR_STEP_SEC:-10}"
export INN_PAR_SIGNAL_LENGTH="${INN_PAR_SIGNAL_LENGTH:-1250}"
export INN_PAR_DEVICE="${INN_PAR_DEVICE:-cuda}"
export INN_PAR_RUN_NAME="${INN_PAR_RUN_NAME:-inn_par_seed${INN_PAR_SEED}_10s}"
export PAPAGEI_REPO="${PAPAGEI_REPO:-}"
export PAPAGEI_WEIGHTS_PATH="${PAPAGEI_WEIGHTS_PATH:-}"
export PAPAGEI_RUN_NAME="${PAPAGEI_RUN_NAME:-papagei_seed${PAPAGEI_SEED:-2025}}"
export PAPAGEI_LABEL="${PAPAGEI_LABEL:-PaPaGei}"
export PAPAGEI_BATCH_SIZE="${PAPAGEI_BATCH_SIZE:-256}"
export PAPAGEI_DEVICE="${PAPAGEI_DEVICE:-cuda}"
export PAPAGEI_OUTPUT_IDX="${PAPAGEI_OUTPUT_IDX:-0}"
export PAPAGEI_N_JOBS="${PAPAGEI_N_JOBS:--1}"
export PAPAGEI_SEED="${PAPAGEI_SEED:-2025}"
export PAPAGEI_INCLUDE_VAL_IN_FIT="${PAPAGEI_INCLUDE_VAL_IN_FIT:-true}"

echo "===================================================================="
echo " Slurm ABP baselines fold 0 wrapper"
echo " Job ID: ${SLURM_JOB_ID:-unknown}"
echo " Host project dir: $HOST_PROJECT_DIR"
echo " Container project dir: $PROJECT_DIR"
echo " Hostname: $(hostname)"
echo " VITALDB_HOST_ROOT: $VITALDB_HOST_ROOT"
echo " VITALDB_CONTAINER_ROOT: $VITALDB_CONTAINER_ROOT"
echo " VITALDB_DATA_ROOT: $VITALDB_DATA_ROOT"
echo " PINN_DATA_ROOT: $PINN_DATA_ROOT"
echo " ABP_BASELINES_FOLD_INDEX: $ABP_BASELINES_FOLD_INDEX"
echo " ABP_BASELINES_METHODS: $ABP_BASELINES_METHODS"
echo " ABP_BASELINES_RESET_TABLE: $ABP_BASELINES_RESET_TABLE"
echo " ABP_BASELINES_RUN_LOG: $ABP_BASELINES_RUN_LOG"
echo " ABP_BASELINES_PREFLIGHT_ONLY: $ABP_BASELINES_PREFLIGHT_ONLY"
echo " ABP_CONTAINER_IMAGE: $ABP_CONTAINER_IMAGE"
echo " OPERATOR_CHECKPOINT: ${OPERATOR_CHECKPOINT:-unset}"
echo " OPERATOR_RUN_NAME: $OPERATOR_RUN_NAME"
echo " OPERATOR_LABEL: $OPERATOR_LABEL"
echo " OPERATOR_MODEL_MODULE: $OPERATOR_MODEL_MODULE"
echo " OPERATOR_DATASET_BACKEND: $OPERATOR_DATASET_BACKEND"
echo " OPERATOR_STATE: $OPERATOR_STATE"
echo " OPERATOR_DEVICE: $OPERATOR_DEVICE"
echo " OPERATOR_BATCH_SIZE: $OPERATOR_BATCH_SIZE"
echo " OPERATOR_NUM_WORKERS: $OPERATOR_NUM_WORKERS"
echo " OPERATOR_CHUNK_DURATION: $OPERATOR_CHUNK_DURATION"
echo " OPERATOR_GRID_POINTS: $OPERATOR_GRID_POINTS"
echo " OPERATOR_TIME_POINTS: ${OPERATOR_TIME_POINTS:-unset}"
echo " OPERATOR_NX: $OPERATOR_NX"
echo " OPERATOR_ENCODER_TEMPORAL_STRIDE: $OPERATOR_ENCODER_TEMPORAL_STRIDE"
echo " OPERATOR_MIN_VALID_RATIO: $OPERATOR_MIN_VALID_RATIO"
echo " OPERATOR_BUFFER_SIZE: $OPERATOR_BUFFER_SIZE"
echo " OPERATOR_MAX_WINDOWS: ${OPERATOR_MAX_WINDOWS:-unset}"
echo " OPERATOR_USE_NIBP_INPUT: ${OPERATOR_USE_NIBP_INPUT:-unset}"
echo " OPERATOR_REQUIRE_NIBP_INPUT_VALID: $OPERATOR_REQUIRE_NIBP_INPUT_VALID"
echo " PPG2ABP_REPO: ${PPG2ABP_REPO:-unset}"
echo " PPG2ABP_EPOCHS_STAGE1: $PPG2ABP_EPOCHS_STAGE1"
echo " PPG2ABP_EPOCHS_STAGE2: $PPG2ABP_EPOCHS_STAGE2"
echo " PPG2ABP_BATCH_SIZE_STAGE1: $PPG2ABP_BATCH_SIZE_STAGE1"
echo " PPG2ABP_BATCH_SIZE_STAGE2: $PPG2ABP_BATCH_SIZE_STAGE2"
echo " PPG2ABP_TARGET_FS_HZ: $PPG2ABP_TARGET_FS_HZ"
echo " PPG2ABP_WINDOW_SEC: $PPG2ABP_WINDOW_SEC"
echo " PPG2ABP_STEP_SEC: $PPG2ABP_STEP_SEC"
echo " PPG2ABP_MODEL_INPUT_LENGTH: $PPG2ABP_MODEL_INPUT_LENGTH"
echo " PPG2ABP_RUN_NAME: $PPG2ABP_RUN_NAME"
echo " INN_PAR_REPO: ${INN_PAR_REPO:-unset}"
echo " INN_PAR_SEED: $INN_PAR_SEED"
echo " INN_PAR_TARGET_FS_HZ: $INN_PAR_TARGET_FS_HZ"
echo " INN_PAR_WINDOW_SEC: $INN_PAR_WINDOW_SEC"
echo " INN_PAR_STEP_SEC: $INN_PAR_STEP_SEC"
echo " INN_PAR_SIGNAL_LENGTH: $INN_PAR_SIGNAL_LENGTH"
echo " INN_PAR_DEVICE: $INN_PAR_DEVICE"
echo " INN_PAR_RUN_NAME: $INN_PAR_RUN_NAME"
echo " PAPAGEI_REPO: ${PAPAGEI_REPO:-unset}"
echo " PAPAGEI_WEIGHTS_PATH: ${PAPAGEI_WEIGHTS_PATH:-unset}"
echo " PAPAGEI_RUN_NAME: $PAPAGEI_RUN_NAME"
echo " PAPAGEI_LABEL: $PAPAGEI_LABEL"
echo " PAPAGEI_BATCH_SIZE: $PAPAGEI_BATCH_SIZE"
echo " PAPAGEI_DEVICE: $PAPAGEI_DEVICE"
echo " PAPAGEI_OUTPUT_IDX: $PAPAGEI_OUTPUT_IDX"
echo " PAPAGEI_N_JOBS: $PAPAGEI_N_JOBS"
echo " PAPAGEI_SEED: $PAPAGEI_SEED"
echo " PAPAGEI_INCLUDE_VAL_IN_FIT: $PAPAGEI_INCLUDE_VAL_IN_FIT"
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

srun_out="$HOST_PROJECT_DIR/logs/slurm/abp-baselines-srun-${SLURM_JOB_ID:-nojob}.out"
srun_err="$HOST_PROJECT_DIR/logs/slurm/abp-baselines-srun-${SLURM_JOB_ID:-nojob}.err"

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
       export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
       if [[ ",${ABP_BASELINES_METHODS// /,}," == *",inn_par,"* || ",${ABP_BASELINES_METHODS// /,}," == *",operator,"* || ",${ABP_BASELINES_METHODS// /,}," == *",papagei,"* ]]; then
         python - <<PY
import torch
print("[container-preflight] torch", torch.__version__)
print("[container-preflight] cuda_available", torch.cuda.is_available())
print("[container-preflight] cuda_device_count", torch.cuda.device_count())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available to PyTorch in this Slurm container.")
print("[container-preflight] cuda_device", torch.cuda.get_device_name(0))
PY
       fi
       if [[ ",${ABP_BASELINES_METHODS// /,}," == *",operator,"* ]]; then
         echo "[container-preflight] OPERATOR_CHECKPOINT=${OPERATOR_CHECKPOINT:-unset}"
         test -n "$OPERATOR_CHECKPOINT"
         test -n "$OPERATOR_MODEL_MODULE"
         test -f "$OPERATOR_CHECKPOINT"
         test -f "${OPERATOR_EXPORT_SCRIPT:-$PROJECT_DIR/export_operator_predictions_v41.py}"
         python - <<PY
import importlib
import os
import torch
module_name = os.environ["OPERATOR_MODEL_MODULE"]
module = importlib.import_module(module_name)
print("[container-preflight] operator_model_module", module.__name__)
print("[container-preflight] operator_state", "${OPERATOR_STATE}")
supports_nibp = hasattr(module, "_nibp_features_from_batch")
requested_nibp = os.environ.get("OPERATOR_USE_NIBP_INPUT", "").strip().lower()
if supports_nibp and requested_nibp == "":
    raise SystemExit("OPERATOR_USE_NIBP_INPUT must be explicit for NIBP-conditioned operator modules.")
if requested_nibp not in {"", "1", "true", "yes", "0", "false", "no"}:
    raise SystemExit("OPERATOR_USE_NIBP_INPUT must be empty, 1/true/yes, or 0/false/no.")
require_nibp_valid = os.environ.get("OPERATOR_REQUIRE_NIBP_INPUT_VALID", "0").strip().lower()
if require_nibp_valid not in {"1", "true", "yes", "0", "false", "no"}:
    raise SystemExit("OPERATOR_REQUIRE_NIBP_INPUT_VALID must be 1/true/yes or 0/false/no.")
if require_nibp_valid in {"1", "true", "yes"} and requested_nibp not in {"1", "true", "yes"}:
    raise SystemExit("OPERATOR_REQUIRE_NIBP_INPUT_VALID requires OPERATOR_USE_NIBP_INPUT=1.")
ckpt = torch.load("${OPERATOR_CHECKPOINT}", map_location="cpu", weights_only=False)
print("[container-preflight] operator_checkpoint_epoch", ckpt.get("epoch"))
print("[container-preflight] operator_checkpoint_seed", ckpt.get("seed"))
if "${OPERATOR_STATE}" not in {"model", "ema"}:
    raise SystemExit("OPERATOR_STATE must be model or ema.")
if "${OPERATOR_STATE}" == "ema" and "ema_state" not in ckpt:
    raise SystemExit("OPERATOR_STATE=ema but checkpoint has no ema_state.")
PY
       fi
       if [[ ",${ABP_BASELINES_METHODS// /,}," == *",inn_par,"* ]]; then
         echo "[container-preflight] INN_PAR_REPO=${INN_PAR_REPO:-unset}"
         test -f "$INN_PAR_REPO/network.py"
         test -f "$INN_PAR_REPO/data.py"
         test -f "$INN_PAR_REPO/losses.py"
         test -f "$INN_PAR_REPO/utils.py"
       fi
       if [[ ",${ABP_BASELINES_METHODS// /,}," == *",ppg2abp,"* ]]; then
         echo "[container-preflight] PPG2ABP_REPO=${PPG2ABP_REPO:-unset}"
         test -f "$PPG2ABP_REPO/codes/models.py"
         test -f "$PPG2ABP_REPO/codes/helper_functions.py"
         test -f "$PPG2ABP_REPO/codes/metrics.py"
         python - <<PY
import tensorflow as tf
import keras
print("[container-preflight] tensorflow", tf.__version__)
print("[container-preflight] keras", keras.__version__)
print("[container-preflight] tf_built_with_cuda", tf.test.is_built_with_cuda())
print("[container-preflight] tf_gpus", tf.config.list_physical_devices("GPU"))
if not tf.config.list_physical_devices("GPU"):
    raise SystemExit("TensorFlow cannot see a GPU in this Slurm container.")
PY
       fi
       if [[ ",${ABP_BASELINES_METHODS// /,}," == *",papagei,"* ]]; then
         echo "[container-preflight] PAPAGEI_REPO=${PAPAGEI_REPO:-unset}"
         echo "[container-preflight] PAPAGEI_WEIGHTS_PATH=${PAPAGEI_WEIGHTS_PATH:-unset}"
         test -n "$PAPAGEI_REPO"
         test -n "$PAPAGEI_WEIGHTS_PATH"
         test -d "$PAPAGEI_REPO"
         test -f "$PAPAGEI_WEIGHTS_PATH"
         python - <<PY
import scipy
print("[container-preflight] scipy", scipy.__version__)
PY
       fi
       case "${ABP_BASELINES_PREFLIGHT_ONLY:-0}" in
         1|true|yes)
           echo "[container-preflight] ABP_BASELINES_PREFLIGHT_ONLY=1; exiting before benchmark run."
           exit 0
           ;;
         0|false|no)
           ;;
         *)
           echo "[error] ABP_BASELINES_PREFLIGHT_ONLY must be 1/true/yes or 0/false/no." >&2
           exit 2
           ;;
       esac
       bash "$PROJECT_DIR/scripts/baselines/run_abp_baselines_vitaldb_fold0.sh"
     '

echo "===================================================================="
echo " Slurm ABP baselines job finished at: $(date)"
echo " Results under: $HOST_PROJECT_DIR/results/baselines/server_runs_vitaldb/fold_000"
echo "===================================================================="
