#!/bin/bash
set -Eeuo pipefail

# Benchmark inputs and execution only; Slurm resources and mounts belong to the wrapper.
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VITALDB_DATA_ROOT="${VITALDB_DATA_ROOT:-$PROJECT_DIR/data/vitaldb}"

OPERATOR_RUN_NAME="${OPERATOR_RUN_NAME:-operator_v9_A_nibp_seed0_ep080}"
OPERATOR_LABEL="${OPERATOR_LABEL:-PINN operator v9-A NIBP seed0 ep080}"
OPERATOR_STATE="${OPERATOR_STATE:-ema}"
OPERATOR_CHECKPOINT="${OPERATOR_CHECKPOINT:-$PROJECT_DIR/runs/run_seed_00_v9_A_nibp_fold_00_seed0_ep080_v9meta.pt}"
OPERATOR_TEST_META="${OPERATOR_TEST_META:-$VITALDB_DATA_ROOT/materialized_vitaldb_kfold/meta/fold_000/testing_meta.csv}"

OPERATOR_RUNROOT="${OPERATOR_RUNROOT:-$PROJECT_DIR/results/baselines/server_runs_vitaldb/fold_000}"
OPERATOR_RUN_DIR="${OPERATOR_RUN_DIR:-$OPERATOR_RUNROOT/$OPERATOR_RUN_NAME}"
OPERATOR_TABLE_CSV="${OPERATOR_TABLE_CSV:-$OPERATOR_RUNROOT/patient_table_rows.csv}"
OPERATOR_LOG_PATH="${OPERATOR_LOG_PATH:-$PROJECT_DIR/logs/baselines/${OPERATOR_RUN_NAME}.log}"

OPERATOR_DEVICE="${OPERATOR_DEVICE:-cuda:0}"
OPERATOR_BATCH_SIZE="${OPERATOR_BATCH_SIZE:-64}"
OPERATOR_NUM_WORKERS="${OPERATOR_NUM_WORKERS:-0}"
OPERATOR_CHUNK_DURATION="${OPERATOR_CHUNK_DURATION:-10.0}"
OPERATOR_GRID_POINTS="${OPERATOR_GRID_POINTS:-250}"
OPERATOR_TIME_POINTS="${OPERATOR_TIME_POINTS:-250}"
OPERATOR_NX="${OPERATOR_NX:-16}"
OPERATOR_ENCODER_TEMPORAL_STRIDE="${OPERATOR_ENCODER_TEMPORAL_STRIDE:-1}"
OPERATOR_MIN_VALID_RATIO="${OPERATOR_MIN_VALID_RATIO:-0.98}"
OPERATOR_BUFFER_SIZE="${OPERATOR_BUFFER_SIZE:-64}"
OPERATOR_BOOTSTRAP_SAMPLES="${OPERATOR_BOOTSTRAP_SAMPLES:-5000}"

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PINN_DT_UNITS=seconds

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "[error] Missing $label: $path" >&2
    exit 2
  fi
}

require_file "$PROJECT_DIR/src/hipno/baselines/operator_v9_A_nibp_fold0.py" "operator v9A benchmark entry point"
require_file "$PROJECT_DIR/src/hipno/models/training_v9_core.py" "training_v9_core model helpers"
require_file "$PROJECT_DIR/src/hipno/models/training_v9_tauA.py" "training_v9_tauA model module"
require_file "$OPERATOR_CHECKPOINT" "operator v9A checkpoint"
require_file "$OPERATOR_TEST_META" "VitalDB fold 0 test metadata"

mkdir -p "$OPERATOR_RUN_DIR" "$(dirname "$OPERATOR_TABLE_CSV")" "$(dirname "$OPERATOR_LOG_PATH")"

{
  echo "===================================================================="
  echo " VitalDB fold 0 operator v9-A NIBP benchmark"
  echo " Host: $(hostname)"
  echo " Start: $(date)"
  echo " Project: $PROJECT_DIR"
  echo " Test meta: $OPERATOR_TEST_META"
  echo " Checkpoint: $OPERATOR_CHECKPOINT"
  echo " Run dir: $OPERATOR_RUN_DIR"
  echo " Table CSV: $OPERATOR_TABLE_CSV"
  echo " Label: $OPERATOR_LABEL"
  echo " Checkpoint state: $OPERATOR_STATE"
  echo " Device: $OPERATOR_DEVICE"
  echo " Batch size / workers: $OPERATOR_BATCH_SIZE / $OPERATOR_NUM_WORKERS"
  echo " Chunk / grid / operator points: $OPERATOR_CHUNK_DURATION / $OPERATOR_GRID_POINTS / $OPERATOR_TIME_POINTS"
  echo " NX / encoder stride: $OPERATOR_NX / $OPERATOR_ENCODER_TEMPORAL_STRIDE"
  echo " Minimum valid ratio / buffer: $OPERATOR_MIN_VALID_RATIO / $OPERATOR_BUFFER_SIZE"
  echo " Bootstrap samples: $OPERATOR_BOOTSTRAP_SAMPLES"
  echo " PINN_DT_UNITS: $PINN_DT_UNITS"
  echo " Python: $(command -v python)"
  python --version
  echo "===================================================================="

  python "$PROJECT_DIR/src/hipno/baselines/operator_v9_A_nibp_fold0.py" \
    --checkpoint "$OPERATOR_CHECKPOINT" \
    --test-manifest "$OPERATOR_TEST_META" \
    --run-dir "$OPERATOR_RUN_DIR" \
    --table-csv "$OPERATOR_TABLE_CSV" \
    --label "$OPERATOR_LABEL" \
    --state "$OPERATOR_STATE" \
    --device "$OPERATOR_DEVICE" \
    --batch-size "$OPERATOR_BATCH_SIZE" \
    --num-workers "$OPERATOR_NUM_WORKERS" \
    --chunk-duration "$OPERATOR_CHUNK_DURATION" \
    --grid-points "$OPERATOR_GRID_POINTS" \
    --operator-time-points "$OPERATOR_TIME_POINTS" \
    --nx "$OPERATOR_NX" \
    --encoder-temporal-stride "$OPERATOR_ENCODER_TEMPORAL_STRIDE" \
    --min-valid-ratio "$OPERATOR_MIN_VALID_RATIO" \
    --buffer-size "$OPERATOR_BUFFER_SIZE" \
    --bootstrap-samples "$OPERATOR_BOOTSTRAP_SAMPLES"

  echo "===================================================================="
  echo " Finished: $(date)"
  echo " Results: $OPERATOR_RUN_DIR"
  echo " Table CSV: $OPERATOR_TABLE_CSV"
  echo "===================================================================="
} 2>&1 | tee "$OPERATOR_LOG_PATH"
