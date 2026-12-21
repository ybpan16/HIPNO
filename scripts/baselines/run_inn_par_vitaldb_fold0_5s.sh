#!/bin/bash
set -Eeuo pipefail
trap 'rc=$?; echo "[run-inn-par-5s] FAILED rc=$rc at $(date) line=$LINENO"; exit "$rc"' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_DIR"

if [[ ! -f src/hipno/baselines/run_inn_par_vitaldb_fold0_5s.py ]]; then
  echo "[error] Missing src/hipno/baselines/run_inn_par_vitaldb_fold0_5s.py under PROJECT_DIR=$PROJECT_DIR" >&2
  exit 2
fi

if [[ -n "${VENV_PATH:-}" ]]; then
  # shellcheck source=/dev/null
  source "$VENV_PATH/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p logs/baselines results/baselines/server_runs_vitaldb

ABP_BASELINES_FOLD_INDEX="${ABP_BASELINES_FOLD_INDEX:-0}"
printf -v FOLD_DIR "fold_%03d" "$ABP_BASELINES_FOLD_INDEX"

VITALDB_ROOT="${VITALDB_ROOT:-${VITALDB_DATA_ROOT:-$PROJECT_DIR/data/vitaldb}}"
INN_PAR_REPO="${INN_PAR_REPO:-$PROJECT_DIR/INNPAR-PPG2ABP}"
INN_PAR_SEED="${INN_PAR_SEED:-1}"
INN_PAR_RUNROOT="${INN_PAR_RUNROOT:-$PROJECT_DIR/results/baselines/server_runs_vitaldb/$FOLD_DIR}"
INN_PAR_RUN_NAME="${INN_PAR_RUN_NAME:-inn_par_seed${INN_PAR_SEED}_5s}"
INN_PAR_TABLE_CSV="${INN_PAR_TABLE_CSV:-$INN_PAR_RUNROOT/patient_table_rows.csv}"

INN_PAR_TARGET_FS_HZ="${INN_PAR_TARGET_FS_HZ:-125}"
INN_PAR_WINDOW_SEC="${INN_PAR_WINDOW_SEC:-5}"
INN_PAR_STEP_SEC="${INN_PAR_STEP_SEC:-5}"
INN_PAR_SIGNAL_LENGTH="${INN_PAR_SIGNAL_LENGTH:-625}"

INN_PAR_MAX_STEP="${INN_PAR_MAX_STEP:-500}"
INN_PAR_TRAIN_BATCH_SIZE="${INN_PAR_TRAIN_BATCH_SIZE:-128}"
INN_PAR_TEST_BATCH_SIZE="${INN_PAR_TEST_BATCH_SIZE:-1}"
INN_PAR_LR="${INN_PAR_LR:-1.0e-4}"
INN_PAR_NUM_WORKERS="${INN_PAR_NUM_WORKERS:-12}"
INN_PAR_CHECKPOINT_INTERVAL="${INN_PAR_CHECKPOINT_INTERVAL:-10}"
INN_PAR_DEVICE="${INN_PAR_DEVICE:-cuda}"
INN_PAR_BOOTSTRAP_SAMPLES="${INN_PAR_BOOTSTRAP_SAMPLES:-5000}"
INN_PAR_BOOTSTRAP_SEED="${INN_PAR_BOOTSTRAP_SEED:-2025}"
INN_PAR_LABEL="${INN_PAR_LABEL:-INN-PAR 5s VitalDB train}"
INN_PAR_PATIENT_METRICS_CHUNK_SIZE="${INN_PAR_PATIENT_METRICS_CHUNK_SIZE:-2048}"

run_log="${INN_PAR_RUN_LOG:-$PROJECT_DIR/logs/baselines/inn_par_vitaldb_${FOLD_DIR}_5s_$(date +%Y%m%d_%H%M%S).log}"
mkdir -p "$(dirname "$run_log")" "$INN_PAR_RUNROOT"

extra_args=()
if [[ -n "${INN_PAR_TRAIN_META:-}" ]]; then
  extra_args+=(--train-meta "$INN_PAR_TRAIN_META")
fi
if [[ -n "${INN_PAR_VAL_META:-}" ]]; then
  extra_args+=(--val-meta "$INN_PAR_VAL_META")
fi
if [[ -n "${INN_PAR_TEST_META:-}" ]]; then
  extra_args+=(--test-meta "$INN_PAR_TEST_META")
fi
if [[ "${INN_PAR_OVERWRITE_TABLE:-0}" == "1" ]]; then
  extra_args+=(--overwrite-table)
fi
case "${INN_PAR_PIN_MEMORY:-}" in
  1|true|TRUE|yes|YES) extra_args+=(--pin-memory) ;;
  0|false|FALSE|no|NO) extra_args+=(--no-pin-memory) ;;
  "") ;;
  *)
    echo "[error] INN_PAR_PIN_MEMORY must be empty, 1, or 0; got $INN_PAR_PIN_MEMORY" >&2
    exit 2
    ;;
esac

{
  echo "===================================================================="
  echo " INN-PAR VitalDB fold 0 5s benchmark"
  echo " Project: $PROJECT_DIR"
  echo " Host: $(hostname)"
  echo " Start: $(date)"
  echo " Python: $(command -v "$PYTHON_BIN")"
  "$PYTHON_BIN" --version
  echo " Fold dir: $FOLD_DIR"
  echo " VitalDB root: $VITALDB_ROOT"
  echo " INN_PAR_REPO: $INN_PAR_REPO"
  echo " INN_PAR_RUNROOT: $INN_PAR_RUNROOT"
  echo " INN_PAR_RUN_NAME: $INN_PAR_RUN_NAME"
  echo " INN_PAR_TABLE_CSV: $INN_PAR_TABLE_CSV"
  echo " Window: ${INN_PAR_WINDOW_SEC}s, step ${INN_PAR_STEP_SEC}s, length $INN_PAR_SIGNAL_LENGTH at ${INN_PAR_TARGET_FS_HZ} Hz"
  echo " Training: max_step=$INN_PAR_MAX_STEP batch=$INN_PAR_TRAIN_BATCH_SIZE lr=$INN_PAR_LR workers=$INN_PAR_NUM_WORKERS device=$INN_PAR_DEVICE seed=$INN_PAR_SEED"
  echo " Bootstrap samples: $INN_PAR_BOOTSTRAP_SAMPLES"
  echo " Run log: $run_log"
  echo "===================================================================="

  "$PYTHON_BIN" src/hipno/baselines/run_inn_par_vitaldb_fold0_5s.py \
    --project-dir "$PROJECT_DIR" \
    --vitaldb-root "$VITALDB_ROOT" \
    --fold-index "$ABP_BASELINES_FOLD_INDEX" \
    --run-root "$INN_PAR_RUNROOT" \
    --run-name "$INN_PAR_RUN_NAME" \
    --table-csv "$INN_PAR_TABLE_CSV" \
    --upstream-repo "$INN_PAR_REPO" \
    --target-fs-hz "$INN_PAR_TARGET_FS_HZ" \
    --window-sec "$INN_PAR_WINDOW_SEC" \
    --step-sec "$INN_PAR_STEP_SEC" \
    --signal-length "$INN_PAR_SIGNAL_LENGTH" \
    --max-step "$INN_PAR_MAX_STEP" \
    --train-batch-size "$INN_PAR_TRAIN_BATCH_SIZE" \
    --test-batch-size "$INN_PAR_TEST_BATCH_SIZE" \
    --lr "$INN_PAR_LR" \
    --num-workers "$INN_PAR_NUM_WORKERS" \
    --checkpoint-interval "$INN_PAR_CHECKPOINT_INTERVAL" \
    --device "$INN_PAR_DEVICE" \
    --seed "$INN_PAR_SEED" \
    --bootstrap-samples "$INN_PAR_BOOTSTRAP_SAMPLES" \
    --bootstrap-seed "$INN_PAR_BOOTSTRAP_SEED" \
    --patient-metrics-chunk-size "$INN_PAR_PATIENT_METRICS_CHUNK_SIZE" \
    --label "$INN_PAR_LABEL" \
    ${extra_args[@]+"${extra_args[@]}"}

  echo "===================================================================="
  echo " Finished at: $(date)"
  echo "===================================================================="
} 2>&1 | tee "$run_log"
