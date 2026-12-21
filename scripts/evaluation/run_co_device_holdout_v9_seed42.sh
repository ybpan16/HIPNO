#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PINN_PROJECT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
VITALDB_DATA_ROOT="${VITALDB_DATA_ROOT:-$PROJECT_DIR/data/vitaldb}"
EVAL_DIR="${PINN_CO_EVAL_DIR:-${PROJECT_DIR}/eval_v9_A_tau_rerun_seed42_best}"
OUT_DIR="${PINN_CO_DEVICE_HOLDOUT_OUT_DIR:-${PROJECT_DIR}/co_device_holdout_v9_A_tau_rerun_seed42_matched_hr}"
FULL_METRICS_DIR="${PINN_CO_DEVICE_FULL_METRICS_OUT_DIR:-${OUT_DIR}_full_metrics_both_delay}"
EHR_CSV="${PINN_EHR_CSV:-${VITALDB_DATA_ROOT}/vitaldb_patient_ehr.csv}"
META_DIR="${PINN_META_DIR:-${VITALDB_DATA_ROOT}/materialized_vitaldb_kfold/meta/fold_000}"
LABEL_DIR="${PINN_CO_MATCHED_HR_DIR:-${EVAL_DIR}/co_matched_hr_labels}"
PYTHON_BIN="${PINN_PYTHON:-python}"
CHECKPOINT_ARGS=()
if [[ -n "${PINN_CO_CHECKPOINT_PATH:-}" ]]; then
  CHECKPOINT_ARGS=(--checkpoint_path "$PINN_CO_CHECKPOINT_PATH")
fi

TRAIN_CSV="${PINN_CO_TRAIN_CSV:-${LABEL_DIR}/training_window_metrics_with_co_matched_hr.csv}"
VALIDATION_CSV="${PINN_CO_VALIDATION_CSV:-${LABEL_DIR}/validation_window_metrics_with_co_matched_hr.csv}"
TEST_CSV="${PINN_CO_TEST_CSV:-${LABEL_DIR}/test_window_metrics_with_co_matched_hr.csv}"

mkdir -p "$LABEL_DIR"
if [[ "${PINN_CO_REBUILD_MATCHED_HR_LABELS:-0}" == "1" ]]; then
  "$PYTHON_BIN" "$PROJECT_DIR/src/hipno/data/attach_vitaldb_co_labels.py" \
    --window_csv "$EVAL_DIR/training/window_metrics.csv" \
    --meta_csv "$META_DIR/training_meta.csv" \
    ${CHECKPOINT_ARGS[@]+"${CHECKPOINT_ARGS[@]}"} \
    --out_csv "$TRAIN_CSV"
  "$PYTHON_BIN" "$PROJECT_DIR/src/hipno/data/attach_vitaldb_co_labels.py" \
    --window_csv "$EVAL_DIR/validation/window_metrics.csv" \
    --meta_csv "$META_DIR/validation_meta.csv" \
    ${CHECKPOINT_ARGS[@]+"${CHECKPOINT_ARGS[@]}"} \
    --out_csv "$VALIDATION_CSV"
  "$PYTHON_BIN" "$PROJECT_DIR/src/hipno/data/attach_vitaldb_co_labels.py" \
    --window_csv "$EVAL_DIR/test/window_metrics.csv" \
    --meta_csv "$META_DIR/testing_meta.csv" \
    ${CHECKPOINT_ARGS[@]+"${CHECKPOINT_ARGS[@]}"} \
    --out_csv "$TEST_CSV"
fi

for required_path in "$TRAIN_CSV" "$VALIDATION_CSV" "$TEST_CSV" "$EHR_CSV"; do
  if [[ ! -f "$required_path" ]]; then
    printf 'Missing required input: %s\n' "$required_path" >&2
    exit 1
  fi
done

DEVICE_CORE_OUTPUTS=(
  "$OUT_DIR/manifest.json"
  "$OUT_DIR/vigilance/heldout_window_predictions.csv"
  "$OUT_DIR/vigilance/point_metrics_by_split.csv"
  "$OUT_DIR/vigilance/patient_cluster_bootstrap_summary.csv"
  "$OUT_DIR/vigilance/patient_cluster_bootstrap_replicates.csv"
  "$OUT_DIR/cardioq/heldout_window_predictions.csv"
  "$OUT_DIR/cardioq/point_metrics_by_split.csv"
  "$OUT_DIR/cardioq/patient_cluster_bootstrap_summary.csv"
  "$OUT_DIR/cardioq/patient_cluster_bootstrap_replicates.csv"
  "$OUT_DIR/cardioq/heldout_adjacent_trend_pairs.csv"
)
DEVICE_FULL_OUTPUTS=(
  "$FULL_METRICS_DIR/full_metrics_manifest.json"
  "$FULL_METRICS_DIR/vigilance/point_metrics_full.csv"
  "$FULL_METRICS_DIR/vigilance/patient_cluster_bootstrap_full_summary.csv"
  "$FULL_METRICS_DIR/vigilance/patient_cluster_bootstrap_full_replicates.csv"
  "$FULL_METRICS_DIR/vigilance/vigilance_oracle_delay_matches.csv"
  "$FULL_METRICS_DIR/vigilance/heldout_window_predictions_with_oracle_refs.csv"
  "$FULL_METRICS_DIR/cardioq/point_metrics_full.csv"
  "$FULL_METRICS_DIR/cardioq/patient_cluster_bootstrap_full_summary.csv"
  "$FULL_METRICS_DIR/cardioq/patient_cluster_bootstrap_full_replicates.csv"
  "$FULL_METRICS_DIR/cardioq/cardioq_oracle_delay_matches.csv"
  "$FULL_METRICS_DIR/cardioq/heldout_window_predictions_with_oracle_refs.csv"
)

all_files_exist() {
  local path
  for path in "$@"; do
    [[ -f "$path" ]] || return 1
  done
}

any_file_exists() {
  local path
  for path in "$@"; do
    [[ -e "$path" ]] && return 0
  done
  return 1
}

if [[ "${PINN_CO_REUSE_CALIBRATION_OUTPUTS:-0}" == "1" ]] && \
   all_files_exist "${DEVICE_CORE_OUTPUTS[@]}"; then
  printf '[verified] reusing complete device-holdout calibration outputs in %s\n' "$OUT_DIR"
else
  if [[ "${PINN_CO_REUSE_CALIBRATION_OUTPUTS:-0}" == "1" ]] && \
     any_file_exists "${DEVICE_CORE_OUTPUTS[@]}"; then
    printf 'Refusing to reuse partial device-holdout calibration outputs in %s\n' "$OUT_DIR" >&2
    exit 1
  fi
  "$PYTHON_BIN" "$PROJECT_DIR/src/hipno/calibration/co_device_holdout_calibration.py" \
    --train_csv "$TRAIN_CSV" \
    --validation_csv "$VALIDATION_CSV" \
    --test_csv "$TEST_CSV" \
    --ehr_csv "$EHR_CSV" \
    --out_dir "$OUT_DIR" \
    --n_resamples "${PINN_CO_BOOTSTRAP_RESAMPLES:-2000}" \
    --seed "${PINN_CO_DEVICE_BOOTSTRAP_SEED:-20260720}" \
    --vigilance_delay_sec "${PINN_CO_VIGILANCE_DELAY_SEC:-420}" \
    --cardioq_delay_sec "${PINN_CO_CARDIOQ_DELAY_SEC:-420}" \
    --trend_exclusion_l_min "${PINN_CO_TREND_EXCLUSION_L_MIN:-0.5}" \
    --trend_max_order_gap 1 \
    --trend_max_time_gap_sec 60
fi

if [[ "${PINN_CO_REUSE_CALIBRATION_OUTPUTS:-0}" == "1" ]] && \
   all_files_exist "${DEVICE_FULL_OUTPUTS[@]}"; then
  printf '[verified] reusing complete device full-metrics outputs in %s\n' "$FULL_METRICS_DIR"
else
  if [[ "${PINN_CO_REUSE_CALIBRATION_OUTPUTS:-0}" == "1" ]] && \
     any_file_exists "${DEVICE_FULL_OUTPUTS[@]}"; then
    printf 'Refusing to reuse partial device full-metrics outputs in %s\n' "$FULL_METRICS_DIR" >&2
    exit 1
  fi
  "$PYTHON_BIN" "$PROJECT_DIR/src/hipno/calibration/recompute_co_device_holdout_full_metrics.py" \
    --input_dir "$OUT_DIR" \
    --out_dir "$FULL_METRICS_DIR" \
    --n_resamples "${PINN_CO_BOOTSTRAP_RESAMPLES:-2000}" \
    --seed "${PINN_CO_DEVICE_BOOTSTRAP_SEED:-20260720}" \
    --trend_exclusion_l_min "${PINN_CO_TREND_EXCLUSION_L_MIN:-0.5}" \
    --vigilance_delay_sec "${PINN_CO_VIGILANCE_DELAY_SEC:-420}" \
    --cardioq_delay_sec "${PINN_CO_CARDIOQ_DELAY_SEC:-420}"
fi
