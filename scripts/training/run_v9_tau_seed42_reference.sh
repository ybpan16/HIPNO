#!/usr/bin/env bash
set -Eeuo pipefail

trap 'rc=$?; echo "[run-training] FAILED rc=$rc line=$LINENO" >&2; exit "$rc"' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
CONFIG_FILE="${PINN_CONFIG_FILE:-${PROJECT_DIR}/configs/training/v9_tauA_seed42_fold000.sh}"

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "[error] training configuration not found: $CONFIG_FILE" >&2
  exit 2
fi

export PROJECT_DIR
source "$CONFIG_FILE"

if [[ -z "${VITALDB_DATA_ROOT:-}" ]]; then
  echo "[error] Set VITALDB_DATA_ROOT to the authorized VitalDB working root." >&2
  echo "[example] VITALDB_DATA_ROOT=/path/to/vitaldb bash scripts/training/run_v9_tau_seed42_reference.sh" >&2
  exit 2
fi

cd "$PROJECT_DIR"
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${PROJECT_DIR}/.cache/matplotlib}"

export PINN_DATA_ROOT="${PINN_DATA_ROOT:-${VITALDB_DATA_ROOT}/materialized_vitaldb_kfold}"
export PINN_TRAINING_META_CSV="${PINN_TRAINING_META_CSV:-${PINN_DATA_ROOT}/meta/${PINN_FOLD_DIR}/training_meta.csv}"
export PINN_VALIDATION_META_CSV="${PINN_VALIDATION_META_CSV:-${PINN_DATA_ROOT}/meta/${PINN_FOLD_DIR}/validation_meta.csv}"
export PINN_MATERIALIZED_WINDOWS_MANIFEST="${PINN_MATERIALIZED_WINDOWS_MANIFEST:-${PINN_DATA_ROOT}/${PINN_FOLD_DIR}/materialized_windows_manifest.csv}"
export PINN_SELECTED_WINDOWS_CSV="${PINN_SELECTED_WINDOWS_CSV:-${VITALDB_DATA_ROOT}/split_vitaldb_kfold/fold_${PINN_FOLD_INDEX}/selected_windows.csv}"

mkdir -p \
  "${PROJECT_DIR}/runs" \
  "${PROJECT_DIR}/logs/train" \
  "$MPLCONFIGDIR"

require_file() {
  local name="$1"
  local path="$2"
  if [[ ! -f "$path" ]]; then
    echo "[error] ${name} not found: ${path}" >&2
    exit 2
  fi
}

require_file "training configuration" "$CONFIG_FILE"
require_file "training metadata" "$PINN_TRAINING_META_CSV"
require_file "validation metadata" "$PINN_VALIDATION_META_CSV"
require_file "materialized window manifest" "$PINN_MATERIALIZED_WINDOWS_MANIFEST"
require_file "selected-window manifest" "$PINN_SELECTED_WINDOWS_CSV"
require_file "tau morphology cache" "$PINN_TAU_MORPH_SEGMENTS"

RUN_LOG="${PINN_RUN_LOG:-${PROJECT_DIR}/logs/train/training_v9_tau_vitaldb_${PINN_FOLD_DIR}_$(date +%Y%m%d_%H%M%S).log}"

echo "===================================================================="
echo "HIPNO v9-A VitalDB training"
echo "Project:              $PROJECT_DIR"
echo "Configuration:        $CONFIG_FILE"
echo "Training metadata:    $PINN_TRAINING_META_CSV"
echo "Validation metadata:  $PINN_VALIDATION_META_CSV"
echo "Tau morphology cache: $PINN_TAU_MORPH_SEGMENTS"
echo "Run log:              $RUN_LOG"
echo "===================================================================="

python -c "import hipno.data.dataset_vitaldb4, hipno.models.training_v9_core, hipno.models.training_v9_tauA; print('[preflight] package imports OK')"

if [[ "${PINN_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  echo "[preflight] complete; training was not started"
  exit 0
fi

python -u -m hipno.training.train_v9_tau_a 2>&1 | tee "$RUN_LOG"

echo "[run-training] finished"
echo "[run-training] checkpoints: ${PROJECT_DIR}/runs"
echo "[run-training] log: $RUN_LOG"
