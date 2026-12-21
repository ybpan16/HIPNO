#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PINN_PROJECT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
VITALDB_DATA_ROOT="${VITALDB_DATA_ROOT:-$PROJECT_DIR/data/vitaldb}"
EVAL_DIR="${PINN_CO_EVAL_DIR:-${PROJECT_DIR}/eval_v9_A_tau_rerun_seed42_best}"
OUT_DIR="${PINN_CO_OUT_DIR:-${PROJECT_DIR}/co_calibration_v9_A_tau_rerun_seed42_ABCDE_matched_hr}"
EHR_CSV="${PINN_EHR_CSV:-${VITALDB_DATA_ROOT}/vitaldb_patient_ehr.csv}"
META_DIR="${PINN_META_DIR:-${VITALDB_DATA_ROOT}/materialized_vitaldb_kfold/meta/fold_000}"
LABEL_DIR="${PINN_CO_MATCHED_HR_DIR:-${EVAL_DIR}/co_matched_hr_labels}"
PYTHON_BIN="${PINN_PYTHON:-python}"
CHECKPOINT_ARGS=()
REUSE_ARGS=()
if [[ -n "${PINN_CO_CHECKPOINT_PATH:-}" ]]; then
  CHECKPOINT_ARGS=(--checkpoint_path "$PINN_CO_CHECKPOINT_PATH")
fi
if [[ "${PINN_CO_REUSE_CALIBRATION_OUTPUTS:-0}" == "1" ]]; then
  REUSE_ARGS=(--reuse_existing)
fi

TRAIN_CSV="${PINN_CO_TRAIN_CSV:-${LABEL_DIR}/training_window_metrics_with_co_matched_hr.csv}"
VALIDATION_CSV="${PINN_CO_VALIDATION_CSV:-${LABEL_DIR}/validation_window_metrics_with_co_matched_hr.csv}"
TEST_CSV="${PINN_CO_TEST_CSV:-${LABEL_DIR}/test_window_metrics_with_co_matched_hr.csv}"

mkdir -p "$LABEL_DIR"

if [[ "${PINN_CO_REBUILD_MATCHED_HR_LABELS:-1}" == "1" ]]; then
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

"$PYTHON_BIN" "$PROJECT_DIR/src/hipno/calibration/co_calibration.py" \
  --train_csv "$TRAIN_CSV" \
  --eval_csv "validation=$VALIDATION_CSV" \
  --eval_csv "test=$TEST_CSV" \
  --ehr_csv "$EHR_CSV" \
  --device_column co_label_source \
  --alphas 0,0.001,0.01,0.1,1,10,100 \
  --huber_alphas 0.001,0.01,0.1,1,10,100 \
  --huber_epsilons 1.35,1.5,2.0 \
  --cv_folds 5 \
  ${REUSE_ARGS[@]+"${REUSE_ARGS[@]}"} \
  --out_dir "$OUT_DIR"

ABC_COMPLETE_OUTPUTS=(
  "$OUT_DIR/co_calibration_abcde_patient_table.csv"
  "$OUT_DIR/co_calibration_abcde_patient_table.md"
  "$OUT_DIR/co_calibration_de_multilevel_table.csv"
  "$OUT_DIR/co_calibration_de_multilevel_table.md"
  "$OUT_DIR/manuscript_tables/co_bootstrap_tables_manifest.json"
  "$OUT_DIR/robustness_trend/co_robustness_trend_summary.json"
  "$OUT_DIR/manuscript_tables/co_appendix_tables_manifest.json"
)
ABC_COMPLETE=1
for completed_path in "${ABC_COMPLETE_OUTPUTS[@]}"; do
  if [[ ! -f "$completed_path" ]]; then
    ABC_COMPLETE=0
    break
  fi
done
if [[ "${PINN_CO_REUSE_CALIBRATION_OUTPUTS:-0}" == "1" && "$ABC_COMPLETE" == "1" ]]; then
  printf '[verified] reusing complete A-E tables/bootstrap/robustness outputs in %s\n' "$OUT_DIR"
  exit 0
fi

"$PYTHON_BIN" "$PROJECT_DIR/src/hipno/reporting/make_co_calibration_abcde_table.py" \
  --metrics_csv "$OUT_DIR/metrics_long.csv" \
  --out_dir "$OUT_DIR"

"$PYTHON_BIN" "$PROJECT_DIR/src/hipno/reporting/make_co_bootstrap_manuscript_tables.py" \
  --prediction_csv "validation=$OUT_DIR/validation_calibrated_window_predictions.csv" \
  --prediction_csv "test=$OUT_DIR/test_calibrated_window_predictions.csv" \
  --n_resamples "${PINN_CO_BOOTSTRAP_RESAMPLES:-2000}" \
  --seed "${PINN_CO_BOOTSTRAP_SEED:-20260717}" \
  --out_dir "$OUT_DIR/manuscript_tables"

"$PYTHON_BIN" "$PROJECT_DIR/src/hipno/calibration/analyze_co_validation_robustness_trend.py" \
  --prediction_csv "validation=$OUT_DIR/validation_calibrated_window_predictions.csv" \
  --prediction_csv "test=$OUT_DIR/test_calibrated_window_predictions.csv" \
  --models D,E \
  --plot_split test \
  --plot_models D,E \
  --out_dir "$OUT_DIR/robustness_trend"

"$PYTHON_BIN" "$PROJECT_DIR/src/hipno/reporting/make_co_appendix_tables.py" \
  --robustness_csv "$OUT_DIR/robustness_trend/co_robustness_metrics.csv" \
  --trendability_csv "$OUT_DIR/robustness_trend/co_trendability_metrics.csv" \
  --split test \
  --models D,E \
  --out_dir "$OUT_DIR/manuscript_tables"
