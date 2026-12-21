#!/bin/bash
set -Eeuo pipefail
trap 'rc=$?; echo "[run-training] FAILED rc=$rc at $(date) line=$LINENO"; exit "$rc"' ERR

# This script runs inside the Enroot/Pyxis container.
# Scope: data paths, PINN training hyperparameters, preflight, and Python launch.
# Slurm/container resource settings belong in slurm_training_v9_tau_vitaldb.sbatch.

section() {
  echo "--------------------------------------------------------------------"
  echo "$1"
  echo "--------------------------------------------------------------------"
}

export_default() {
  local name="$1"
  local default="$2"
  if [[ -z "${!name:-}" ]]; then
    export "$name=$default"
  fi
}

normalize_epoch_list() {
  local raw="$1"
  raw="${raw//:/,}"
  raw="${raw//;/,}"
  raw="${raw// /,}"
  raw="${raw//,,/,}"
  raw="${raw#,}"
  raw="${raw%,}"
  printf '%s' "$raw"
}

export PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_DIR"
mkdir -p runs logs/train logs/slurm wandb tensorboard

# ---------------------------------------------------------------------
# Runtime paths
# ---------------------------------------------------------------------
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:${PYTHONPATH}}"
export WANDB_DIR="${WANDB_DIR:-$PROJECT_DIR/wandb}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-$PROJECT_DIR/tensorboard}"
export HF_HOME="${HF_HOME:-$PROJECT_DIR/.cache/huggingface}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PROJECT_DIR/.cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

# ---------------------------------------------------------------------
# Data split
# ---------------------------------------------------------------------
export_default PINN_TRAINING_SCRIPT "src/hipno/models/training_v9_tau.py"
if [[ "$PINN_TRAINING_SCRIPT" != */* ]]; then
  export PINN_TRAINING_SCRIPT="src/hipno/models/$PINN_TRAINING_SCRIPT"
fi
export_default VITALDB_DATA_ROOT "$PROJECT_DIR/data/vitaldb"
export_default PINN_DATA_ROOT "$VITALDB_DATA_ROOT/materialized_vitaldb_kfold"
export_default PINN_FOLD_INDEX "${SLURM_ARRAY_TASK_ID:-0}"
export_default PINN_EVAL_SPLIT "validation"
export_default PINN_DT_UNITS "seconds"

fold_dir=""
if [[ -n "${PINN_FOLD_DIR:-}" ]]; then
  fold_dir="$PINN_FOLD_DIR"
elif [[ -n "${PINN_FOLD_INDEX:-${PINN_FOLD_ID:-}}" ]]; then
  fold_raw="${PINN_FOLD_INDEX:-${PINN_FOLD_ID:-}}"
  printf -v fold_dir "fold_%03d" "$fold_raw"
fi
export PINN_FOLD_DIR="${PINN_FOLD_DIR:-$fold_dir}"

meta_path_for_split() {
  local split="$1"
  if [[ -n "${PINN_FOLD_DIR:-}" ]]; then
    printf "%s/meta/%s/%s_meta.csv" "$PINN_DATA_ROOT" "$PINN_FOLD_DIR" "$split"
  else
    printf "%s/meta/%s_meta.csv" "$PINN_DATA_ROOT" "$split"
  fi
}

manifest_path_default() {
  if [[ -n "${PINN_FOLD_DIR:-}" ]]; then
    printf "%s/%s/materialized_windows_manifest.csv" "$PINN_DATA_ROOT" "$PINN_FOLD_DIR"
  else
    printf "%s/materialized_windows_manifest.csv" "$PINN_DATA_ROOT"
  fi
}

train_meta_for_check="${PINN_TRAINING_META_CSV:-${PINN_TRAIN_META_CSV:-${PINN_META_CSV:-$(meta_path_for_split training)}}}"
case "$PINN_EVAL_SPLIT" in
  validation)
    eval_meta_for_check="${PINN_VALIDATION_META_CSV:-${PINN_VAL_META_CSV:-${PINN_EVAL_META_CSV:-$(meta_path_for_split validation)}}}"
    ;;
  testing)
    eval_meta_for_check="${PINN_TESTING_META_CSV:-${PINN_TEST_META_CSV:-${PINN_EVAL_META_CSV:-$(meta_path_for_split testing)}}}"
    ;;
  *)
    eval_meta_for_check="${PINN_EVAL_META_CSV:-$(meta_path_for_split "$PINN_EVAL_SPLIT")}"
    ;;
esac
export_default PINN_MATERIALIZED_WINDOWS_MANIFEST "$(manifest_path_default)"
export_default PINN_SELECTED_WINDOWS_CSV "$VITALDB_DATA_ROOT/split_vitaldb_kfold/fold_${PINN_FOLD_INDEX}/selected_windows.csv"

# ---------------------------------------------------------------------
# DataLoader / grid
# ---------------------------------------------------------------------
export_default PINN_CHUNK_DURATION "10"
export_default PINN_GRID_POINTS "250"
export_default PINN_BATCH_SIZE "16"
export_default PINN_NUM_WORKERS "0"
export_default PINN_PREFETCH_FACTOR "1"
export_default PINN_PIN_MEMORY "0"
export_default PINN_ARROW_USE_THREADS "0"

# ---------------------------------------------------------------------
# Schedule / checkpoints
# ---------------------------------------------------------------------
export_default PINN_EPOCHS "100"
export_default PINN_SKIP_FINAL_VIS "1"
export_default PINN_MAX_STEPS "9000"
export_default PINN_WARMUP_STEPS "3000"
export_default PINN_PHASE_PRETRAIN_EPOCHS "8"
export_default PINN_WAVEFORM_END_EPOCH "40"
export_default PINN_PHYSICS_END_EPOCH "80"
export_default PINN_PHYSICS_WARM_END_EPOCH "55"
export_default PINN_GROUP_RAMP_EPOCHS "15"
export_default PINN_WK_DELTA_INITIAL_SCALE "0.02"
export_default PINN_WK_DELTA_FULL_EPOCH "$PINN_PHYSICS_END_EPOCH"
export_default PINN_DIRECT_ALPHA_PHYSICS_START "0.95"
export_default PINN_DIRECT_ALPHA_PHYSICS_WARM_END "0.80"
export_default PINN_DIRECT_ALPHA_PHYSICS_END "0.60"
export_default PINN_DIRECT_ALPHA_JOINT "0.45"
export_default PINN_DIRECT_ALPHA_JOINT_RAMP_EPOCHS "20"
export_default PINN_MILESTONE_EPOCHS "1,8,20,40,55,80,100"

# Slurm --export uses comma as a separator. Use PINN_MILESTONE_EPOCHS_LIST=1:8:20
# when submitting through sbatch if you want a comma-free spelling.
if [[ -n "${PINN_MILESTONE_EPOCHS_LIST:-}" ]]; then
  export PINN_MILESTONE_EPOCHS="$(normalize_epoch_list "$PINN_MILESTONE_EPOCHS_LIST")"
else
  export PINN_MILESTONE_EPOCHS="$(normalize_epoch_list "$PINN_MILESTONE_EPOCHS")"
fi

# ---------------------------------------------------------------------
# Losses / supervision
# ---------------------------------------------------------------------
export_default PINN_SEEDS "10"
export_default PINN_LAMBDA_PHYS "0.20"
export_default PINN_LAMBDA_PARAM "0.05"
export_default PINN_LAMBDA_DISTILL "2.0"
export_default PINN_LAMBDA_CO "0.0"
export_default PINN_LAMBDA_CO_SUPERVISED "0.0"
export_default PINN_LAMBDA_NIBP "0.0"
export_default PINN_LAMBDA_CVP "0.0"
export_default PINN_REQUIRE_NIBP_INPUT_VALID "0"
export_default PINN_NIBP_FULL_EPOCH "$PINN_WAVEFORM_END_EPOCH"
export_default PINN_CO_SUPERVISED_START_EPOCH "$((PINN_WAVEFORM_END_EPOCH + 1))"
export_default PINN_CO_SUPERVISED_FULL_EPOCH "$PINN_PHYSICS_END_EPOCH"
export_default PINN_CVP_FULL_EPOCH "$PINN_PHYSICS_END_EPOCH"

# ---------------------------------------------------------------------
# Tau / morphology
# ---------------------------------------------------------------------
export_default PINN_LAMBDA_TAU_DIA "0.25"
export_default PINN_EMIT_TAU_TARGETS "1"
export_default PINN_TAU_DIA_START_EPOCH "$PINN_WAVEFORM_END_EPOCH"
export_default PINN_TAU_DIA_FULL_EPOCH "$PINN_PHYSICS_WARM_END_EPOCH"

training_script_base="$(basename "$PINN_TRAINING_SCRIPT")"
training_script_stem="${training_script_base%.py}"
export_default PINN_LAMBDA_TAU_MORPH "0.50"
case "$training_script_base" in
  training_v9_tauA.py)
    export_default PINN_LAMBDA_TAU_MORPH_INTERNAL "0.0"
    ;;
  training_v9_tauB.py)
    export_default PINN_LAMBDA_TAU_MORPH_INTERNAL "0.05"
    ;;
  *)
    export_default PINN_LAMBDA_TAU_MORPH_INTERNAL "0.0"
    ;;
esac
export_default PINN_TAU_MORPH_START_EPOCH "$PINN_TAU_DIA_START_EPOCH"
export_default PINN_TAU_MORPH_FULL_EPOCH "$PINN_TAU_DIA_FULL_EPOCH"
export_default PINN_TAU_MORPH_INTERNAL_DETACH_REF "1"
export_default PINN_TAU_MORPH_SEGMENTS ""
if [[ -z "${PINN_TAU_MORPH_SEGMENTS:-}" && -n "${PINN_TAU_MORPH_SEGMENTS_TEMPLATE:-}" ]]; then
  tau_morph_segments_from_template="$PINN_TAU_MORPH_SEGMENTS_TEMPLATE"
  tau_morph_segments_from_template="${tau_morph_segments_from_template//\{fold_dir\}/${PINN_FOLD_DIR:-holdout}}"
  tau_morph_segments_from_template="${tau_morph_segments_from_template//\{fold\}/${PINN_FOLD_DIR:-holdout}}"
  tau_morph_segments_from_template="${tau_morph_segments_from_template//\{script\}/$training_script_stem}"
  export PINN_TAU_MORPH_SEGMENTS="$tau_morph_segments_from_template"
fi

# ---------------------------------------------------------------------
# Slow WK gauges / waveform weights
# ---------------------------------------------------------------------
export_default PINN_ROUTE_SLOW_WK_ROLLOUT "1"
export_default PINN_LAMBDA_PV_ANCHOR "0.10"
export_default PINN_PV_ANCHOR_MMHG "5.0"
export_default PINN_PV_ANCHOR_SIGMA "3.0"
export_default PINN_LAMBDA_QSCALE_GAUGE "0.10"
export_default PINN_W_ABP_STATS "6.5"
export_default PINN_W_PRESSURE_AUX "0.25"
export_default PINN_W_PRIOR "0.75"

# ---------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------
export_default PINN_ARTIFACT_TAG "${training_script_stem}_${PINN_FOLD_DIR:-holdout}"
run_log="${PINN_RUN_LOG:-$PROJECT_DIR/logs/train/training_v9_tau_vitaldb_${PINN_FOLD_DIR:-holdout}_$(date +%Y%m%d_%H%M%S).log}"
touch "$PROJECT_DIR/logs/train/${PINN_ARTIFACT_TAG}.started"

# ---------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------
if [[ ! -f "$PINN_TRAINING_SCRIPT" ]]; then
  echo "[error] $PINN_TRAINING_SCRIPT not found under PROJECT_DIR=$PROJECT_DIR" >&2
  exit 2
fi
if [[ ! -f "$PROJECT_DIR/src/hipno/models/training_v9_core.py" ]]; then
  echo "[error] src/hipno/models/training_v9_core.py not found under PROJECT_DIR=$PROJECT_DIR; training_v9_tau imports v9 core helpers" >&2
  exit 2
fi
if [[ ! -f "$train_meta_for_check" ]]; then
  echo "[error] training metadata CSV not found: $train_meta_for_check" >&2
  echo "[hint] Set PINN_DATA_ROOT or PINN_TRAIN_META_CSV." >&2
  exit 2
fi
if [[ ! -f "$eval_meta_for_check" ]]; then
  echo "[error] eval metadata CSV not found: $eval_meta_for_check" >&2
  echo "[hint] Set PINN_EVAL_SPLIT/PINN_VAL_META_CSV/PINN_EVAL_META_CSV as needed." >&2
  exit 2
fi

echo "===================================================================="
echo " training_v9_tau VitalDB run"
echo " Project: $PROJECT_DIR"
echo " Training script: $PINN_TRAINING_SCRIPT"
echo " Host: $(hostname)"
echo " Start: $(date)"
echo "===================================================================="
section "Runtime"
echo "Python: $(command -v python)"
python --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true
echo "MPLCONFIGDIR=$MPLCONFIGDIR"

section "Data"
echo "Data root: $PINN_DATA_ROOT"
echo "Fold: ${PINN_FOLD_DIR:-holdout}"
echo "Train meta: $train_meta_for_check"
echo "Eval split: $PINN_EVAL_SPLIT"
echo "Eval meta: $eval_meta_for_check"
echo "Materialized manifest: $PINN_MATERIALIZED_WINDOWS_MANIFEST"
echo "Selected windows CSV: $PINN_SELECTED_WINDOWS_CSV"

section "Schedule / Checkpoints"
echo "Artifact tag: $PINN_ARTIFACT_TAG"
echo "Run log: $run_log"
echo "Epochs: $PINN_EPOCHS | Max steps: $PINN_MAX_STEPS | Warmup steps: $PINN_WARMUP_STEPS"
echo "Milestone epochs: $PINN_MILESTONE_EPOCHS"
echo "Stages: phase=1-$PINN_PHASE_PRETRAIN_EPOCHS | waveform=$((PINN_PHASE_PRETRAIN_EPOCHS + 1))-$PINN_WAVEFORM_END_EPOCH | physics_warm=$((PINN_WAVEFORM_END_EPOCH + 1))-$PINN_PHYSICS_WARM_END_EPOCH | physics_ramp=$((PINN_PHYSICS_WARM_END_EPOCH + 1))-$PINN_PHYSICS_END_EPOCH | joint=$((PINN_PHYSICS_END_EPOCH + 1))-$PINN_EPOCHS"
echo "Direct alpha: physics_start=$PINN_DIRECT_ALPHA_PHYSICS_START | physics_warm_end=$PINN_DIRECT_ALPHA_PHYSICS_WARM_END | physics_end=$PINN_DIRECT_ALPHA_PHYSICS_END | joint=$PINN_DIRECT_ALPHA_JOINT | joint_ramp=$PINN_DIRECT_ALPHA_JOINT_RAMP_EPOCHS"
echo "WK delta: initial=$PINN_WK_DELTA_INITIAL_SCALE | full_epoch=$PINN_WK_DELTA_FULL_EPOCH"
echo "Skip final visualization: $PINN_SKIP_FINAL_VIS"

section "Grid / Loader"
echo "PINN_DT_UNITS: $PINN_DT_UNITS"
echo "Chunk duration: $PINN_CHUNK_DURATION | Grid points: $PINN_GRID_POINTS"
echo "Batch: $PINN_BATCH_SIZE | Workers: $PINN_NUM_WORKERS | Prefetch: $PINN_PREFETCH_FACTOR | Pin memory: $PINN_PIN_MEMORY | Arrow threads: $PINN_ARROW_USE_THREADS"

section "Losses"
echo "Loss groups: phys=$PINN_LAMBDA_PHYS | param=$PINN_LAMBDA_PARAM | distill=$PINN_LAMBDA_DISTILL"
echo "NIBP aux: lambda=$PINN_LAMBDA_NIBP | full=$PINN_NIBP_FULL_EPOCH | require_all_valid=$PINN_REQUIRE_NIBP_INPUT_VALID"
echo "CO/CVP supervised: CO=$PINN_LAMBDA_CO | COsup=$PINN_LAMBDA_CO_SUPERVISED | CVP=$PINN_LAMBDA_CVP"
echo "Waveform weights: abp_stats=$PINN_W_ABP_STATS | pressure_aux=$PINN_W_PRESSURE_AUX | prior=$PINN_W_PRIOR"

section "Tau / Morphology"
echo "Tau dia: lambda=$PINN_LAMBDA_TAU_DIA | start=$PINN_TAU_DIA_START_EPOCH | full=$PINN_TAU_DIA_FULL_EPOCH | emit_targets=$PINN_EMIT_TAU_TARGETS"
echo "Tau morphology: A=$PINN_LAMBDA_TAU_MORPH | B_internal=$PINN_LAMBDA_TAU_MORPH_INTERNAL | start=$PINN_TAU_MORPH_START_EPOCH | full=$PINN_TAU_MORPH_FULL_EPOCH | detach_ref=$PINN_TAU_MORPH_INTERNAL_DETACH_REF"
echo "Tau morphology segments: ${PINN_TAU_MORPH_SEGMENTS:-online}"

section "Slow WK Gauges"
echo "Slow WK routing: detach_rollout=$PINN_ROUTE_SLOW_WK_ROLLOUT"
echo "Pv anchor: lambda=$PINN_LAMBDA_PV_ANCHOR | target=${PINN_PV_ANCHOR_MMHG} mmHg | sigma=$PINN_PV_ANCHOR_SIGMA"
echo "Qscale gauge: $PINN_LAMBDA_QSCALE_GAUGE"

if [[ "${PINN_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  python - "$train_meta_for_check" "$eval_meta_for_check" <<'PY' 2>&1 | tee "$run_log"
import importlib
import importlib.util
import os
import sys
import pandas as pd

print("[preflight] cwd:", os.getcwd())
print("[preflight] PROJECT_DIR:", os.getenv("PROJECT_DIR"))
for name in (
    "PINN_TRAINING_SCRIPT", "PINN_ARTIFACT_TAG", "PINN_MILESTONE_EPOCHS",
    "PINN_EPOCHS", "PINN_WAVEFORM_END_EPOCH", "PINN_PHYSICS_END_EPOCH",
    "PINN_DATA_ROOT", "PINN_FOLD_INDEX", "PINN_FOLD_DIR", "PINN_DT_UNITS",
):
    print(f"[preflight] {name}={os.getenv(name)}")
script_path = os.path.abspath(os.environ["PINN_TRAINING_SCRIPT"])
script_module = os.path.splitext(os.path.basename(script_path))[0]
if os.path.dirname(script_path) == os.path.abspath("src/hipno/models"):
    script_module = "hipno.models." + script_module
for name in ("hipno.data.dataset_vitaldb4", "hipno.models.training_v9_core", script_module):
    if name == script_module and not name.startswith("hipno.models."):
        spec = importlib.util.spec_from_file_location(name, script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(name)
    print(f"[preflight] imported {name} from:", getattr(module, "__file__", "unknown"))
for env_name in ("PINN_TRAIN_META_CSV", "PINN_VAL_META_CSV", "PINN_EVAL_META_CSV", "PINN_MATERIALIZED_WINDOWS_MANIFEST"):
    value = os.getenv(env_name)
    if value:
        print(f"[preflight] {env_name}={value} exists={os.path.exists(value)}")
for path in sys.argv[1:]:
    print(f"[preflight] meta {path} exists={os.path.exists(path)}")
    if os.path.exists(path):
        df = pd.read_csv(path, nrows=3)
        print(f"[preflight] {os.path.basename(path)} columns={list(df.columns)} rows_preview={len(df)}")
        for p in df.get("parquet", []).tolist()[:3]:
            print(f"[preflight] shard {p} exists={os.path.exists(str(p))}")
print("[preflight] OK")
PY
  exit "${PIPESTATUS[0]}"
fi

section "Launch"
python -u "$PINN_TRAINING_SCRIPT" 2>&1 | tee "$run_log"
touch "$PROJECT_DIR/logs/train/${PINN_ARTIFACT_TAG}.finished"

echo "===================================================================="
echo " Finished at: $(date)"
echo " Checkpoints are in: $PROJECT_DIR/runs"
echo " Figures are in: $PROJECT_DIR/figs_seed_${PINN_ARTIFACT_TAG}_*"
echo " Recent checkpoints:"
find "$PROJECT_DIR/runs" -maxdepth 1 -type f -name "run_seed_*${PINN_ARTIFACT_TAG}*.pt" -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -10 || true
echo "===================================================================="
