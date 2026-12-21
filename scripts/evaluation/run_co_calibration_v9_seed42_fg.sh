#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PINN_PROJECT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
VITALDB_DATA_ROOT="${VITALDB_DATA_ROOT:-$PROJECT_DIR/data/vitaldb}"
EVAL_DIR="${PINN_CO_EVAL_DIR:-${PROJECT_DIR}/eval_v9_A_tau_rerun_seed42_best}"
OUT_DIR="${PINN_CO_FG_OUT_DIR:-${PROJECT_DIR}/co_calibration_v9_A_tau_rerun_seed42_FG_matched_hr}"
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

FG_CORE_OUTPUTS=(
  "$OUT_DIR/summary.json"
  "$OUT_DIR/metrics_long.csv"
  "$OUT_DIR/co_trend_pairs.csv"
  "$OUT_DIR/train_sv_temporal_predictions.csv"
  "$OUT_DIR/validation_sv_temporal_predictions.csv"
  "$OUT_DIR/test_sv_temporal_predictions.csv"
)
FG_BOOTSTRAP_OUTPUTS=(
  "$OUT_DIR/bootstrap/co_fg_agreement_bootstrap.csv"
  "$OUT_DIR/bootstrap/co_fg_agreement_bootstrap_samples.csv"
  "$OUT_DIR/bootstrap/co_fg_trend_bootstrap.csv"
  "$OUT_DIR/bootstrap/co_fg_trend_bootstrap_samples.csv"
  "$OUT_DIR/bootstrap/bootstrap_manifest.json"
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
   all_files_exist "${FG_CORE_OUTPUTS[@]}"; then
  printf '[verified] reusing complete F/G calibration outputs in %s\n' "$OUT_DIR"
else
  if [[ "${PINN_CO_REUSE_CALIBRATION_OUTPUTS:-0}" == "1" ]] && \
     any_file_exists "${FG_CORE_OUTPUTS[@]}"; then
    printf 'Refusing to reuse partial F/G calibration outputs in %s\n' "$OUT_DIR" >&2
    exit 1
  fi
  "$PYTHON_BIN" "$PROJECT_DIR/src/hipno/calibration/co_calibration_sv_temporal.py" \
    --train_csv "$TRAIN_CSV" \
    --eval_csv "validation=$VALIDATION_CSV" \
    --eval_csv "test=$TEST_CSV" \
    --ehr_csv "$EHR_CSV" \
    --device_column co_label_source \
    --alphas 0,0.0001,0.001,0.01,0.1,1,10 \
    --delta_weights 0.25,0.5,1,2,4 \
    --cv_folds 5 \
    --cv_delta_weight 1 \
    --temporal_max_gap_sec 60 \
    --trend_max_order_gap 1 \
    --out_dir "$OUT_DIR"
fi

if [[ "${PINN_CO_REUSE_CALIBRATION_OUTPUTS:-0}" == "1" ]] && \
   all_files_exist "${FG_BOOTSTRAP_OUTPUTS[@]}"; then
  printf '[verified] reusing complete F/G bootstrap outputs in %s/bootstrap\n' "$OUT_DIR"
else
  if [[ "${PINN_CO_REUSE_CALIBRATION_OUTPUTS:-0}" == "1" ]] && \
     any_file_exists "${FG_BOOTSTRAP_OUTPUTS[@]}"; then
    printf 'Refusing to reuse partial F/G bootstrap outputs in %s/bootstrap\n' "$OUT_DIR" >&2
    exit 1
  fi
  "$PYTHON_BIN" "$PROJECT_DIR/src/hipno/evaluation/bootstrap_co_sv_temporal.py" \
    --prediction_csv "$OUT_DIR/test_sv_temporal_predictions.csv" \
    --trend_pairs_csv "$OUT_DIR/co_trend_pairs.csv" \
    --n_resamples "${PINN_CO_BOOTSTRAP_RESAMPLES:-2000}" \
    --seed "${PINN_CO_BOOTSTRAP_SEED:-20260719}" \
    --trend_exclusion_l_min "${PINN_CO_TREND_EXCLUSION_L_MIN:-0.5}" \
    --out_dir "$OUT_DIR/bootstrap"
fi
