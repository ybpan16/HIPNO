#!/bin/bash
set -Eeuo pipefail
trap 'rc=$?; echo "[run-abp-baselines] FAILED rc=$rc at $(date) line=$LINENO"; exit "$rc"' ERR

# Runs on the server host or inside the Enroot/Pyxis PyTorch container.
# Fold 0 metadata paths:
#   $VITALDB_DATA_ROOT/materialized_vitaldb_kfold/meta/fold_000/{training,validation,testing}_meta.csv

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_DIR"
if [[ ! -f src/hipno/baselines/cli.py ]]; then
  echo "[error] Missing src/hipno/baselines/cli.py under PROJECT_DIR=$PROJECT_DIR" >&2
  exit 2
fi
mkdir -p logs/baselines results/baselines/server_runs_vitaldb

export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

export VITALDB_DATA_ROOT="${VITALDB_DATA_ROOT:-$PROJECT_DIR/data/vitaldb}"
export PINN_DATA_ROOT="${PINN_DATA_ROOT:-$VITALDB_DATA_ROOT/materialized_vitaldb_kfold}"
export ABP_BASELINES_FOLD_INDEX="${ABP_BASELINES_FOLD_INDEX:-${PINN_FOLD_INDEX:-0}}"
printf -v ABP_BASELINES_FOLD_DIR "fold_%03d" "$ABP_BASELINES_FOLD_INDEX"
export ABP_BASELINES_FOLD_DIR

ABP_BASELINES_METHODS="${ABP_BASELINES_METHODS:-ptt_based}"
ABP_BASELINES_METHODS="${ABP_BASELINES_METHODS// /,}"
export ABP_BASELINES_METHODS
export ABP_BASELINES_RUNROOT="${ABP_BASELINES_RUNROOT:-$PROJECT_DIR/results/baselines/server_runs_vitaldb/$ABP_BASELINES_FOLD_DIR}"
export ABP_BASELINES_MANIFEST_DIR="${ABP_BASELINES_MANIFEST_DIR:-$ABP_BASELINES_RUNROOT/manifests}"
export ABP_BASELINES_EXPORT_DIR="${ABP_BASELINES_EXPORT_DIR:-$ABP_BASELINES_RUNROOT/exports}"
export ABP_BASELINES_TABLE_CSV="${ABP_BASELINES_TABLE_CSV:-$ABP_BASELINES_RUNROOT/patient_table_rows.csv}"
export ABP_BASELINES_BOOTSTRAP_SAMPLES="${ABP_BASELINES_BOOTSTRAP_SAMPLES:-2000}"
export ABP_BASELINES_RESET_TABLE="${ABP_BASELINES_RESET_TABLE:-1}"
export ABP_BASELINES_REBUILD_MANIFESTS="${ABP_BASELINES_REBUILD_MANIFESTS:-1}"
export PTT_MIN_FINITE_SEGMENT_SEC="${PTT_MIN_FINITE_SEGMENT_SEC:-10.0}"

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

export PPG2ABP_EPOCHS_STAGE1="${PPG2ABP_EPOCHS_STAGE1:-100}"
export PPG2ABP_EPOCHS_STAGE2="${PPG2ABP_EPOCHS_STAGE2:-100}"
export PPG2ABP_BATCH_SIZE_STAGE1="${PPG2ABP_BATCH_SIZE_STAGE1:-256}"
export PPG2ABP_BATCH_SIZE_STAGE2="${PPG2ABP_BATCH_SIZE_STAGE2:-192}"
export PPG2ABP_TARGET_FS_HZ="${PPG2ABP_TARGET_FS_HZ:-125}"
export PPG2ABP_WINDOW_SEC="${PPG2ABP_WINDOW_SEC:-10}"
export PPG2ABP_STEP_SEC="${PPG2ABP_STEP_SEC:-5}"
export PPG2ABP_MODEL_INPUT_LENGTH="${PPG2ABP_MODEL_INPUT_LENGTH:-1024}"
export PPG2ABP_REPO="${PPG2ABP_REPO:-$PROJECT_DIR/PPG2ABP}"
export PPG2ABP_RUN_NAME="${PPG2ABP_RUN_NAME:-ppg2abp_seed00}"

export INN_PAR_MAX_STEP="${INN_PAR_MAX_STEP:-500}"
export INN_PAR_TRAIN_BATCH_SIZE="${INN_PAR_TRAIN_BATCH_SIZE:-128}"
export INN_PAR_TEST_BATCH_SIZE="${INN_PAR_TEST_BATCH_SIZE:-1}"
export INN_PAR_LR="${INN_PAR_LR:-1.0e-4}"
export INN_PAR_NUM_WORKERS="${INN_PAR_NUM_WORKERS:-12}"
export INN_PAR_CHECKPOINT_INTERVAL="${INN_PAR_CHECKPOINT_INTERVAL:-10}"
export INN_PAR_SEED="${INN_PAR_SEED:-1}"
export INN_PAR_TARGET_FS_HZ="${INN_PAR_TARGET_FS_HZ:-125}"
export INN_PAR_WINDOW_SEC="${INN_PAR_WINDOW_SEC:-10}"
export INN_PAR_STEP_SEC="${INN_PAR_STEP_SEC:-10}"
export INN_PAR_SIGNAL_LENGTH="${INN_PAR_SIGNAL_LENGTH:-1250}"
export INN_PAR_DEVICE="${INN_PAR_DEVICE:-cuda}"
export INN_PAR_RUN_NAME="${INN_PAR_RUN_NAME:-inn_par_seed${INN_PAR_SEED}_10s}"
export INN_PAR_REPO="${INN_PAR_REPO:-$PROJECT_DIR/INNPAR-PPG2ABP}"

export PAPAGEI_BATCH_SIZE="${PAPAGEI_BATCH_SIZE:-256}"
export PAPAGEI_DEVICE="${PAPAGEI_DEVICE:-cuda}"
export PAPAGEI_OUTPUT_IDX="${PAPAGEI_OUTPUT_IDX:-0}"
export PAPAGEI_N_JOBS="${PAPAGEI_N_JOBS:--1}"
export PAPAGEI_SEED="${PAPAGEI_SEED:-2025}"
export PAPAGEI_RUN_NAME="${PAPAGEI_RUN_NAME:-papagei_seed${PAPAGEI_SEED}}"
export PAPAGEI_LABEL="${PAPAGEI_LABEL:-PaPaGei}"
export PAPAGEI_INCLUDE_VAL_IN_FIT="${PAPAGEI_INCLUDE_VAL_IN_FIT:-true}"

meta_dir="$PINN_DATA_ROOT/meta/$ABP_BASELINES_FOLD_DIR"
train_meta="${ABP_BASELINES_TRAIN_META_CSV:-$meta_dir/training_meta.csv}"
val_meta="${ABP_BASELINES_VAL_META_CSV:-$meta_dir/validation_meta.csv}"
test_meta="${ABP_BASELINES_TEST_META_CSV:-$meta_dir/testing_meta.csv}"

unified_train="$ABP_BASELINES_MANIFEST_DIR/unified_train.csv"
unified_val="$ABP_BASELINES_MANIFEST_DIR/unified_val.csv"
unified_test="$ABP_BASELINES_MANIFEST_DIR/unified_test.csv"

run_log="${ABP_BASELINES_RUN_LOG:-$PROJECT_DIR/logs/baselines/abp_baselines_${ABP_BASELINES_FOLD_DIR}_$(date +%Y%m%d_%H%M%S).log}"
mkdir -p "$ABP_BASELINES_RUNROOT" "$ABP_BASELINES_MANIFEST_DIR" "$ABP_BASELINES_EXPORT_DIR" "$(dirname "$run_log")"

contains_method() {
  local needle="$1"
  case ",$ABP_BASELINES_METHODS," in
    *",$needle,"*) return 0 ;;
    *) return 1 ;;
  esac
}

validate_methods() {
  local method
  IFS=',' read -r -a methods <<< "$ABP_BASELINES_METHODS"
  for method in "${methods[@]}"; do
    case "$method" in
      ptt_based|ppg2abp|inn_par|papagei|operator) ;;
      "")
        echo "[error] Empty method in ABP_BASELINES_METHODS=$ABP_BASELINES_METHODS" >&2
        exit 2
        ;;
      *)
        echo "[error] Unsupported method for this runner: $method" >&2
        echo "[error] Supported methods: ptt_based,ppg2abp,inn_par,papagei,operator" >&2
        exit 2
        ;;
    esac
  done
}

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

require_env_dir() {
  local name="$1"
  local path="${!name:-}"
  if [[ -z "$path" ]]; then
    echo "[error] Missing required environment variable: $name" >&2
    exit 2
  fi
  require_dir "$path" "$name"
}

require_env_file() {
  local name="$1"
  local path="${!name:-}"
  if [[ -z "$path" ]]; then
    echo "[error] Missing required environment variable: $name" >&2
    exit 2
  fi
  require_file "$path" "$name"
}

require_env_value() {
  local name="$1"
  local value="${!name:-}"
  if [[ -z "$value" ]]; then
    echo "[error] Missing required environment variable: $name" >&2
    exit 2
  fi
}

patient_metrics_csv_args=()
next_patient_metrics_csv_args() {
  patient_metrics_csv_args=()
  if [[ "${ABP_BASELINES_RESET_TABLE:-0}" == "1" ]]; then
    patient_metrics_csv_args=(--overwrite-csv)
    export ABP_BASELINES_RESET_TABLE=0
  fi
}

build_and_validate_manifests() {
  if [[ "$ABP_BASELINES_REBUILD_MANIFESTS" == "1" ]]; then
    python -m hipno.baselines.cli build-unified-manifest \
      --manifest "$train_meta" \
      --split train \
      --source vitaldb \
      --output "$unified_train"

    python -m hipno.baselines.cli build-unified-manifest \
      --manifest "$val_meta" \
      --split val \
      --source vitaldb \
      --output "$unified_val"

    python -m hipno.baselines.cli build-unified-manifest \
      --manifest "$test_meta" \
      --split test \
      --source vitaldb \
      --output "$unified_test"
  fi

  python -m hipno.baselines.cli validate-unified-manifest --manifest "$unified_train"
  python -m hipno.baselines.cli validate-unified-manifest --manifest "$unified_val"
  python -m hipno.baselines.cli validate-unified-manifest --manifest "$unified_test"
}

run_ptt_based() {
  local run_dir="$ABP_BASELINES_RUNROOT/ptt_based"
  mkdir -p "$run_dir"

  python -m hipno.baselines.cli run-ptt-benchmark \
    --train-manifest "$unified_train" \
    --val-manifest "$unified_val" \
    --test-manifest "$unified_test" \
    --output-dir "$run_dir" \
    --min-finite-segment-sec "$PTT_MIN_FINITE_SEGMENT_SEC"

  next_patient_metrics_csv_args
  python -m hipno.baselines.cli patient-metrics \
    --run-dir "$run_dir" \
    --method ptt_based \
    --label PTT-based \
    --bootstrap-samples "$ABP_BASELINES_BOOTSTRAP_SAMPLES" \
    --output-json "$run_dir/metrics/patient_metrics.json" \
    --output-csv "$ABP_BASELINES_TABLE_CSV" \
    "${patient_metrics_csv_args[@]}"
}

run_operator() {
  require_env_file OPERATOR_CHECKPOINT
  require_env_value OPERATOR_MODEL_MODULE
  require_file "${OPERATOR_EXPORT_SCRIPT:-$PROJECT_DIR/export_operator_predictions_v41.py}" "operator export script"

  local run_dir="$ABP_BASELINES_RUNROOT/$OPERATOR_RUN_NAME"
  local operator_time_args=()
  local max_window_args=()
  local nibp_args=()
  if [[ -n "${OPERATOR_TIME_POINTS:-}" ]]; then
    operator_time_args=(--operator-time-points "$OPERATOR_TIME_POINTS")
  fi
  if [[ -n "${OPERATOR_MAX_WINDOWS:-}" ]]; then
    max_window_args=(--max-windows "$OPERATOR_MAX_WINDOWS")
  fi
  case "${OPERATOR_USE_NIBP_INPUT,,}" in
    "")
      ;;
    1|true|yes)
      nibp_args+=(--use-nibp-input)
      ;;
    0|false|no)
      nibp_args+=(--no-use-nibp-input)
      ;;
    *)
      echo "[error] OPERATOR_USE_NIBP_INPUT must be empty, 1/true/yes, or 0/false/no." >&2
      exit 2
      ;;
  esac
  case "${OPERATOR_REQUIRE_NIBP_INPUT_VALID,,}" in
    1|true|yes)
      nibp_args+=(--require-nibp-input-valid)
      ;;
    0|false|no)
      ;;
    *)
      echo "[error] OPERATOR_REQUIRE_NIBP_INPUT_VALID must be 1/true/yes or 0/false/no." >&2
      exit 2
      ;;
  esac

  python "${OPERATOR_EXPORT_SCRIPT:-$PROJECT_DIR/export_operator_predictions_v41.py}" \
    --checkpoint "$OPERATOR_CHECKPOINT" \
    --test-manifest "$test_meta" \
    --output-dir "$run_dir" \
    --model-module "$OPERATOR_MODEL_MODULE" \
    --dataset-backend "$OPERATOR_DATASET_BACKEND" \
    --state "$OPERATOR_STATE" \
    --device "$OPERATOR_DEVICE" \
    --batch-size "$OPERATOR_BATCH_SIZE" \
    --num-workers "$OPERATOR_NUM_WORKERS" \
    --chunk-duration "$OPERATOR_CHUNK_DURATION" \
    --grid-points "$OPERATOR_GRID_POINTS" \
    "${operator_time_args[@]}" \
    --nx "$OPERATOR_NX" \
    --encoder-temporal-stride "$OPERATOR_ENCODER_TEMPORAL_STRIDE" \
    --min-valid-ratio "$OPERATOR_MIN_VALID_RATIO" \
    --buffer-size "$OPERATOR_BUFFER_SIZE" \
    "${nibp_args[@]}" \
    "${max_window_args[@]}"

  next_patient_metrics_csv_args
  python -m hipno.baselines.cli patient-metrics \
    --run-dir "$run_dir" \
    --method operator \
    --label "$OPERATOR_LABEL" \
    --bootstrap-samples "$ABP_BASELINES_BOOTSTRAP_SAMPLES" \
    --output-json "$run_dir/metrics/patient_metrics.json" \
    --output-csv "$ABP_BASELINES_TABLE_CSV" \
    "${patient_metrics_csv_args[@]}"
}

export_baseline_split() {
  local baseline="$1"
  local split="$2"
  local manifest="$3"
  local output_dir="$4"
  python -m hipno.baselines.cli export-baseline-view \
    --manifest "$manifest" \
    --baseline "$baseline" \
    --output-dir "$output_dir"
}

run_ppg2abp() {
  require_dir "${PPG2ABP_REPO:-}" "PPG2ABP_REPO"
  require_file "$PPG2ABP_REPO/codes/models.py" "PPG2ABP codes/models.py"
  require_file "$PPG2ABP_REPO/codes/helper_functions.py" "PPG2ABP codes/helper_functions.py"
  require_file "$PPG2ABP_REPO/codes/metrics.py" "PPG2ABP codes/metrics.py"

  local run_dir="$ABP_BASELINES_RUNROOT/$PPG2ABP_RUN_NAME"
  local train_export="$ABP_BASELINES_EXPORT_DIR/ppg2abp_train"
  local val_export="$ABP_BASELINES_EXPORT_DIR/ppg2abp_val"
  local test_export="$ABP_BASELINES_EXPORT_DIR/ppg2abp_test"

  export_baseline_split ppg2abp train "$unified_train" "$train_export"
  export_baseline_split ppg2abp val "$unified_val" "$val_export"
  export_baseline_split ppg2abp test "$unified_test" "$test_export"

  python -m hipno.baselines.cli prepare-ppg2abp-run \
    --export-manifest "$train_export/export_manifest.csv" \
    --export-manifest "$val_export/export_manifest.csv" \
    --export-manifest "$test_export/export_manifest.csv" \
    --output-dir "$run_dir" \
    --target-fs-hz "$PPG2ABP_TARGET_FS_HZ" \
    --window-sec "$PPG2ABP_WINDOW_SEC" \
    --step-sec "$PPG2ABP_STEP_SEC" \
    --model-input-length "$PPG2ABP_MODEL_INPUT_LENGTH"

  python -m hipno.baselines.cli run-ppg2abp-benchmark \
    --run-dir "$run_dir" \
    --upstream-repo "$PPG2ABP_REPO" \
    --epochs-stage1 "$PPG2ABP_EPOCHS_STAGE1" \
    --epochs-stage2 "$PPG2ABP_EPOCHS_STAGE2" \
    --batch-size-stage1 "$PPG2ABP_BATCH_SIZE_STAGE1" \
    --batch-size-stage2 "$PPG2ABP_BATCH_SIZE_STAGE2"

  next_patient_metrics_csv_args
  python -m hipno.baselines.cli patient-metrics \
    --run-dir "$run_dir" \
    --method ppg2abp \
    --label PPG2ABP \
    --bootstrap-samples "$ABP_BASELINES_BOOTSTRAP_SAMPLES" \
    --output-json "$run_dir/metrics/patient_metrics.json" \
    --output-csv "$ABP_BASELINES_TABLE_CSV" \
    "${patient_metrics_csv_args[@]}"
}

run_inn_par() {
  require_env_dir INN_PAR_REPO
  require_file "$INN_PAR_REPO/network.py" "INN-PAR network.py"
  require_file "$INN_PAR_REPO/data.py" "INN-PAR data.py"
  require_file "$INN_PAR_REPO/losses.py" "INN-PAR losses.py"
  require_file "$INN_PAR_REPO/utils.py" "INN-PAR utils.py"

  local run_dir="$ABP_BASELINES_RUNROOT/$INN_PAR_RUN_NAME"
  local train_export="$ABP_BASELINES_EXPORT_DIR/inn_par_train"
  local val_export="$ABP_BASELINES_EXPORT_DIR/inn_par_val"
  local test_export="$ABP_BASELINES_EXPORT_DIR/inn_par_test"

  export_baseline_split inn_par train "$unified_train" "$train_export"
  export_baseline_split inn_par val "$unified_val" "$val_export"
  export_baseline_split inn_par test "$unified_test" "$test_export"

  python -m hipno.baselines.cli prepare-inn-par-run \
    --export-manifest "$train_export/export_manifest.csv" \
    --export-manifest "$val_export/export_manifest.csv" \
    --export-manifest "$test_export/export_manifest.csv" \
    --output-dir "$run_dir" \
    --target-fs-hz "$INN_PAR_TARGET_FS_HZ" \
    --window-sec "$INN_PAR_WINDOW_SEC" \
    --step-sec "$INN_PAR_STEP_SEC" \
    --signal-length "$INN_PAR_SIGNAL_LENGTH"

  python -m hipno.baselines.cli run-inn-par-benchmark \
    --run-dir "$run_dir" \
    --upstream-repo "$INN_PAR_REPO" \
    --max-step "$INN_PAR_MAX_STEP" \
    --train-batch-size "$INN_PAR_TRAIN_BATCH_SIZE" \
    --test-batch-size "$INN_PAR_TEST_BATCH_SIZE" \
    --lr "$INN_PAR_LR" \
    --num-workers "$INN_PAR_NUM_WORKERS" \
    --checkpoint-interval "$INN_PAR_CHECKPOINT_INTERVAL" \
    --device "$INN_PAR_DEVICE" \
    --seed "$INN_PAR_SEED"

  next_patient_metrics_csv_args
  python -m hipno.baselines.cli patient-metrics \
    --run-dir "$run_dir" \
    --method inn_par \
    --label INN-PAR \
    --bootstrap-samples "$ABP_BASELINES_BOOTSTRAP_SAMPLES" \
    --output-json "$run_dir/metrics/patient_metrics.json" \
    --output-csv "$ABP_BASELINES_TABLE_CSV" \
    "${patient_metrics_csv_args[@]}"
}

run_papagei() {
  require_env_dir PAPAGEI_REPO
  require_env_file PAPAGEI_WEIGHTS_PATH

  local run_dir="$ABP_BASELINES_RUNROOT/$PAPAGEI_RUN_NAME"
  local train_export="$ABP_BASELINES_EXPORT_DIR/papagei_train"
  local val_export="$ABP_BASELINES_EXPORT_DIR/papagei_val"
  local test_export="$ABP_BASELINES_EXPORT_DIR/papagei_test"
  local include_val_args=()

  case "${PAPAGEI_INCLUDE_VAL_IN_FIT,,}" in
    1|true|yes)
      include_val_args=(--include-val-in-fit)
      ;;
    0|false|no)
      include_val_args=(--no-include-val-in-fit)
      ;;
    *)
      echo "[error] PAPAGEI_INCLUDE_VAL_IN_FIT must be 1/true/yes or 0/false/no." >&2
      exit 2
      ;;
  esac

  export_baseline_split papagei train "$unified_train" "$train_export"
  export_baseline_split papagei val "$unified_val" "$val_export"
  export_baseline_split papagei test "$unified_test" "$test_export"

  python -m hipno.baselines.cli prepare-papagei-run \
    --export-manifest "$train_export/export_manifest.csv" \
    --export-manifest "$val_export/export_manifest.csv" \
    --export-manifest "$test_export/export_manifest.csv" \
    --output-dir "$run_dir" \
    --upstream-repo "$PAPAGEI_REPO"

  python -m hipno.baselines.cli run-papagei-benchmark \
    --run-dir "$run_dir" \
    --upstream-repo "$PAPAGEI_REPO" \
    --weights-path "$PAPAGEI_WEIGHTS_PATH" \
    --batch-size "$PAPAGEI_BATCH_SIZE" \
    --device "$PAPAGEI_DEVICE" \
    --output-idx "$PAPAGEI_OUTPUT_IDX" \
    "${include_val_args[@]}" \
    --n-jobs "$PAPAGEI_N_JOBS" \
    --seed "$PAPAGEI_SEED"

  next_patient_metrics_csv_args
  python -m hipno.baselines.cli patient-metrics \
    --run-dir "$run_dir" \
    --method papagei \
    --label "$PAPAGEI_LABEL" \
    --bootstrap-samples "$ABP_BASELINES_BOOTSTRAP_SAMPLES" \
    --output-json "$run_dir/metrics/patient_metrics.json" \
    --output-csv "$ABP_BASELINES_TABLE_CSV" \
    "${patient_metrics_csv_args[@]}"
}

main() {
  {
    echo "===================================================================="
    echo " ABP baselines VitalDB k-fold run"
    echo " Project: $PROJECT_DIR"
    echo " Host: $(hostname)"
    echo " Start: $(date)"
    echo "===================================================================="
    echo "Python: $(command -v python)"
    python --version
    echo "Fold index: $ABP_BASELINES_FOLD_INDEX"
    echo "Fold dir: $ABP_BASELINES_FOLD_DIR"
    echo "Data root: $PINN_DATA_ROOT"
    echo "Train meta: $train_meta"
    echo "Val meta: $val_meta"
    echo "Test meta: $test_meta"
    echo "Methods: $ABP_BASELINES_METHODS"
    echo "PTT_MIN_FINITE_SEGMENT_SEC: $PTT_MIN_FINITE_SEGMENT_SEC"
    echo "OPERATOR_CHECKPOINT: ${OPERATOR_CHECKPOINT:-unset}"
    echo "OPERATOR_RUN_NAME: $OPERATOR_RUN_NAME"
    echo "OPERATOR_LABEL: $OPERATOR_LABEL"
    echo "OPERATOR_MODEL_MODULE: $OPERATOR_MODEL_MODULE"
    echo "OPERATOR_DATASET_BACKEND: $OPERATOR_DATASET_BACKEND"
    echo "OPERATOR_STATE: $OPERATOR_STATE"
    echo "OPERATOR_DEVICE: $OPERATOR_DEVICE"
    echo "OPERATOR_BATCH_SIZE: $OPERATOR_BATCH_SIZE"
    echo "OPERATOR_NUM_WORKERS: $OPERATOR_NUM_WORKERS"
    echo "OPERATOR_CHUNK_DURATION: $OPERATOR_CHUNK_DURATION"
    echo "OPERATOR_GRID_POINTS: $OPERATOR_GRID_POINTS"
    echo "OPERATOR_TIME_POINTS: ${OPERATOR_TIME_POINTS:-unset}"
    echo "OPERATOR_NX: $OPERATOR_NX"
    echo "OPERATOR_ENCODER_TEMPORAL_STRIDE: $OPERATOR_ENCODER_TEMPORAL_STRIDE"
    echo "OPERATOR_MIN_VALID_RATIO: $OPERATOR_MIN_VALID_RATIO"
    echo "OPERATOR_BUFFER_SIZE: $OPERATOR_BUFFER_SIZE"
    echo "OPERATOR_MAX_WINDOWS: ${OPERATOR_MAX_WINDOWS:-unset}"
    echo "OPERATOR_USE_NIBP_INPUT: ${OPERATOR_USE_NIBP_INPUT:-unset}"
    echo "OPERATOR_REQUIRE_NIBP_INPUT_VALID: $OPERATOR_REQUIRE_NIBP_INPUT_VALID"
    echo "PPG2ABP_REPO: ${PPG2ABP_REPO:-unset}"
    echo "PPG2ABP_TARGET_FS_HZ: $PPG2ABP_TARGET_FS_HZ"
    echo "PPG2ABP_WINDOW_SEC: $PPG2ABP_WINDOW_SEC"
    echo "PPG2ABP_STEP_SEC: $PPG2ABP_STEP_SEC"
    echo "PPG2ABP_MODEL_INPUT_LENGTH: $PPG2ABP_MODEL_INPUT_LENGTH"
    echo "PPG2ABP_RUN_NAME: $PPG2ABP_RUN_NAME"
    echo "INN_PAR_REPO: ${INN_PAR_REPO:-unset}"
    echo "INN_PAR_TARGET_FS_HZ: $INN_PAR_TARGET_FS_HZ"
    echo "INN_PAR_WINDOW_SEC: $INN_PAR_WINDOW_SEC"
    echo "INN_PAR_STEP_SEC: $INN_PAR_STEP_SEC"
    echo "INN_PAR_SIGNAL_LENGTH: $INN_PAR_SIGNAL_LENGTH"
    echo "INN_PAR_DEVICE: $INN_PAR_DEVICE"
    echo "INN_PAR_RUN_NAME: $INN_PAR_RUN_NAME"
    echo "PAPAGEI_REPO: ${PAPAGEI_REPO:-unset}"
    echo "PAPAGEI_WEIGHTS_PATH: ${PAPAGEI_WEIGHTS_PATH:-unset}"
    echo "PAPAGEI_RUN_NAME: $PAPAGEI_RUN_NAME"
    echo "PAPAGEI_LABEL: $PAPAGEI_LABEL"
    echo "PAPAGEI_INCLUDE_VAL_IN_FIT: $PAPAGEI_INCLUDE_VAL_IN_FIT"
    echo "PAPAGEI_BATCH_SIZE: $PAPAGEI_BATCH_SIZE"
    echo "PAPAGEI_DEVICE: $PAPAGEI_DEVICE"
    echo "PAPAGEI_OUTPUT_IDX: $PAPAGEI_OUTPUT_IDX"
    echo "PAPAGEI_N_JOBS: $PAPAGEI_N_JOBS"
    echo "PAPAGEI_SEED: $PAPAGEI_SEED"
    echo "Run root: $ABP_BASELINES_RUNROOT"
    echo "Table CSV: $ABP_BASELINES_TABLE_CSV"
    echo "Run log: $run_log"
    echo "--------------------------------------------------------------------"

    validate_methods
    require_file "$train_meta" "training metadata"
    require_file "$val_meta" "validation metadata"
    require_file "$test_meta" "testing metadata"

    build_and_validate_manifests

    if contains_method ptt_based; then
      run_ptt_based
    fi
    if contains_method operator; then
      run_operator
    fi
    if contains_method ppg2abp; then
      run_ppg2abp
    fi
    if contains_method inn_par; then
      run_inn_par
    fi
    if contains_method papagei; then
      run_papagei
    fi

    echo "--------------------------------------------------------------------"
    echo "Patient table:"
    cat "$ABP_BASELINES_TABLE_CSV"
    echo "===================================================================="
    echo " Finished at: $(date)"
    echo "===================================================================="
  } 2>&1 | tee "$run_log"
}

main "$@"
