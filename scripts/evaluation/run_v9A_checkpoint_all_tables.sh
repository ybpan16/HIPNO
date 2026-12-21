#!/bin/bash
set -Eeuo pipefail

trap 'rc=$?; echo "[v9A-table-rebuild] FAILED rc=$rc line=$LINENO at $(date)"; exit "$rc"' ERR

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VITALDB_DATA_ROOT="${VITALDB_DATA_ROOT:-$PROJECT_DIR/data/vitaldb}"
CHECKPOINT="${CHECKPOINT:-$PROJECT_DIR/runs/full_seed_42/run_seed_42_v9_A_nibp_fold_00_rerun_seed0_best.pt}"
RESULT_TAG="${RESULT_TAG:-v9_A_tau_rerun_seed42_best}"
EXPECTED_CHECKPOINT_SEED="${EXPECTED_CHECKPOINT_SEED:-42}"
CHECKPOINT_STATE="${CHECKPOINT_STATE:-ema}"

GRID_POINTS="${GRID_POINTS:-250}"
CHUNK_DURATION="${CHUNK_DURATION:-10.0}"
NX="${NX:-16}"
HIDDEN_DIM="${HIDDEN_DIM:-256}"
LATENT_DIM="${LATENT_DIM:-64}"
ENCODER_TEMPORAL_STRIDE="${ENCODER_TEMPORAL_STRIDE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-4}"
COUNTERFACTUAL_DEVICE="${COUNTERFACTUAL_DEVICE:-cpu}"
COUNTERFACTUAL_AMP="${COUNTERFACTUAL_AMP:-0}"
BOOTSTRAP_RESAMPLES="${BOOTSTRAP_RESAMPLES:-300}"
BOOTSTRAP_SEED="${BOOTSTRAP_SEED:-20260702}"
OPERATOR_BOOTSTRAP_SAMPLES="${OPERATOR_BOOTSTRAP_SAMPLES:-5000}"
V9_TABLE_STAGES="${V9_TABLE_STAGES:-evaluate,attach_co,tau_tables,co_calibration,co_diagnostics,counterfactual,bootstrap_ci,reconstruction}"

META_DIR="$VITALDB_DATA_ROOT/materialized_vitaldb_kfold/meta/fold_000"
TRAIN_META="${TRAIN_META:-$META_DIR/training_meta.csv}"
VALIDATION_META="${VALIDATION_META:-$META_DIR/validation_meta.csv}"
TEST_META="${TEST_META:-$META_DIR/testing_meta.csv}"
EHR_CSV="${EHR_CSV:-$VITALDB_DATA_ROOT/vitaldb_patient_ehr.csv}"

EVAL_DIR="${EVAL_DIR:-$PROJECT_DIR/eval_$RESULT_TAG}"
CO_DIR="${CO_DIR:-$PROJECT_DIR/co_calibration_$RESULT_TAG}"
COUNTERFACTUAL_DIR="${COUNTERFACTUAL_DIR:-$PROJECT_DIR/counterfactual_${RESULT_TAG}_drug_motivated}"
CI_DIR="${CI_DIR:-$PROJECT_DIR/resampling_ci_$RESULT_TAG}"
OPERATOR_RUN_NAME="${OPERATOR_RUN_NAME:-operator_v9_A_nibp_rerun_seed42_best}"
OPERATOR_RUN_DIR="${OPERATOR_RUN_DIR:-$PROJECT_DIR/results/baselines/server_runs_vitaldb/fold_000/$OPERATOR_RUN_NAME}"
OPERATOR_TABLE_CSV="${OPERATOR_TABLE_CSV:-$PROJECT_DIR/results/baselines/server_runs_vitaldb/fold_000/${OPERATOR_RUN_NAME}_table_row.csv}"
REBUILD_MANIFEST_DIR="${REBUILD_MANIFEST_DIR:-$PROJECT_DIR/rebuild_manifests/$RESULT_TAG}"
RUN_INSTANCE="${RUN_INSTANCE:-${SLURM_JOB_ID:-full}}"
RUN_MANIFEST="$REBUILD_MANIFEST_DIR/run_manifest_${RUN_INSTANCE}.json"
OUTPUT_MANIFEST="$REBUILD_MANIFEST_DIR/output_manifest_${RUN_INSTANCE}.json"

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:${PYTHONPATH}}"
export PINN_DT_UNITS=seconds
export MPLCONFIGDIR="${MPLCONFIGDIR:-$REBUILD_MANIFEST_DIR/matplotlib_cache}"

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "[error] Missing $label: $path" >&2
    exit 2
  fi
}

guard_output() {
  local path="$1"
  if [[ -e "$path" ]]; then
    echo "[error] Output already exists: $path" >&2
    echo "[error] Use a new RESULT_TAG; this pipeline never overwrites prior results." >&2
    exit 2
  fi
}

stage_enabled() {
  local stage="$1"
  local compact="${V9_TABLE_STAGES// /}"
  [[ ",$compact," == *",$stage,"* ]]
}

validate_stages() {
  local compact="${V9_TABLE_STAGES// /}"
  local requested=()
  IFS=',' read -r -a requested <<< "$compact"
  local stage
  for stage in "${requested[@]}"; do
    case "$stage" in
      evaluate|attach_co|tau_tables|co_calibration|co_diagnostics|counterfactual|bootstrap_ci|reconstruction) ;;
      *)
        echo "[error] Unknown V9_TABLE_STAGES entry: $stage" >&2
        exit 2
        ;;
    esac
  done
}

validate_counterfactual_runtime() {
  case "$COUNTERFACTUAL_DEVICE" in
    cuda|cpu|mps) ;;
    *)
      echo "[error] COUNTERFACTUAL_DEVICE must be cuda, cpu, or mps: $COUNTERFACTUAL_DEVICE" >&2
      exit 2
      ;;
  esac
  case "$COUNTERFACTUAL_AMP" in
    0|1) ;;
    *)
      echo "[error] COUNTERFACTUAL_AMP must be 0 or 1: $COUNTERFACTUAL_AMP" >&2
      exit 2
      ;;
  esac
  if [[ "$COUNTERFACTUAL_AMP" == "1" && "$COUNTERFACTUAL_DEVICE" != "cuda" ]]; then
    echo "[error] COUNTERFACTUAL_AMP=1 requires COUNTERFACTUAL_DEVICE=cuda." >&2
    exit 2
  fi
}

for required_script in \
  src/hipno/evaluation/evaluate_v9_tau.py \
  src/hipno/data/attach_vitaldb_co_labels.py \
  src/hipno/reporting/make_tau_consistency_validation.py \
  src/hipno/reporting/make_tau_baseline_table.py \
  src/hipno/calibration/co_calibration.py \
  src/hipno/calibration/analyze_co_validation_robustness_trend.py \
  src/hipno/counterfactual/counterfactual_v9_drug_motivated.py \
  src/hipno/counterfactual/counterfactual_v9_protocol.py \
  src/hipno/reporting/make_counterfactual_paper_table.py \
  src/hipno/reporting/make_v9A_resampling_ci_tables.py \
  src/hipno/baselines/operator_v9_A_nibp_fold0.py \
  src/hipno/models/training_v9_tauA.py \
  src/hipno/evaluation/v9a_inference.py; do
  require_file "$PROJECT_DIR/$required_script" "$required_script"
done

require_file "$CHECKPOINT" "v9-A checkpoint"
require_file "$TRAIN_META" "training metadata"
require_file "$VALIDATION_META" "validation metadata"
require_file "$TEST_META" "test metadata"
require_file "$EHR_CSV" "VitalDB patient EHR table"
validate_stages
validate_counterfactual_runtime

mkdir -p "$REBUILD_MANIFEST_DIR" "$MPLCONFIGDIR"
guard_output "$RUN_MANIFEST"
guard_output "$OUTPUT_MANIFEST"

export PROJECT_DIR VITALDB_DATA_ROOT CHECKPOINT RESULT_TAG EXPECTED_CHECKPOINT_SEED CHECKPOINT_STATE
export GRID_POINTS CHUNK_DURATION NX HIDDEN_DIM LATENT_DIM ENCODER_TEMPORAL_STRIDE
export EVAL_BATCH_SIZE EVAL_NUM_WORKERS COUNTERFACTUAL_DEVICE BOOTSTRAP_RESAMPLES BOOTSTRAP_SEED
export COUNTERFACTUAL_AMP
export OPERATOR_BOOTSTRAP_SAMPLES V9_TABLE_STAGES TRAIN_META VALIDATION_META TEST_META EHR_CSV
export EVAL_DIR CO_DIR COUNTERFACTUAL_DIR CI_DIR OPERATOR_RUN_DIR OPERATOR_TABLE_CSV
export RUN_INSTANCE RUN_MANIFEST OUTPUT_MANIFEST

python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

keys = (
    "PROJECT_DIR", "VITALDB_DATA_ROOT", "CHECKPOINT", "RESULT_TAG",
    "EXPECTED_CHECKPOINT_SEED", "CHECKPOINT_STATE", "GRID_POINTS",
    "CHUNK_DURATION", "NX", "HIDDEN_DIM", "LATENT_DIM",
    "ENCODER_TEMPORAL_STRIDE", "EVAL_BATCH_SIZE", "EVAL_NUM_WORKERS",
    "COUNTERFACTUAL_DEVICE", "COUNTERFACTUAL_AMP", "BOOTSTRAP_RESAMPLES", "BOOTSTRAP_SEED",
    "OPERATOR_BOOTSTRAP_SAMPLES", "V9_TABLE_STAGES", "TRAIN_META",
    "VALIDATION_META", "TEST_META", "EHR_CSV", "EVAL_DIR", "CO_DIR",
    "COUNTERFACTUAL_DIR", "CI_DIR", "OPERATOR_RUN_DIR", "OPERATOR_TABLE_CSV",
)
project_dir = Path(os.environ["PROJECT_DIR"]).resolve()
pipeline_files = (
    "scripts/evaluation/run_v9A_checkpoint_all_tables.sh",
    "src/hipno/models/training_v9_core.py",
    "src/hipno/models/training_v9_tauA.py",
    "src/hipno/data/dataset_vitaldb4.py",
    "src/hipno/evaluation/v9a_inference.py",
    "src/hipno/evaluation/evaluate_v9_tau.py",
    "src/hipno/data/attach_vitaldb_co_labels.py",
    "src/hipno/reporting/make_tau_consistency_validation.py",
    "src/hipno/reporting/make_tau_baseline_table.py",
    "src/hipno/calibration/co_calibration.py",
    "src/hipno/calibration/analyze_co_validation_robustness_trend.py",
    "src/hipno/counterfactual/counterfactual_v9_protocol.py",
    "src/hipno/counterfactual/counterfactual_v9_drug_motivated.py",
    "src/hipno/reporting/make_counterfactual_paper_table.py",
    "src/hipno/reporting/make_v9A_resampling_ci_tables.py",
    "src/hipno/baselines/operator_v9_A_nibp_fold0.py",
    "src/hipno/baselines/patient_metrics.py",
)

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

pipeline_code = {}
for relative_path in pipeline_files:
    path = project_dir / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline code file is missing: {path}")
    pipeline_code[relative_path] = {
        "path": str(path),
        "sha256": sha256_file(path),
    }

manifest = {
    "status": "started",
    "purpose": "Rebuild all checkpoint-dependent v9-A paper table sources without modifying prior seed0 artifacts.",
    "parameters": {key: os.environ[key] for key in keys},
    "pipeline_code": pipeline_code,
}
path = Path(os.environ["RUN_MANIFEST"])
path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"[manifest] {path}")
PY

python - <<'PY'
import csv
import os
from pathlib import Path

import torch
from hipno.models import training_v9_tauA as v9a
from hipno.evaluation.v9a_inference import (
    TAU_CHECKPOINT_ARCHITECTURE, TAU_CHECKPOINT_VARIANT,
    load_checkpoint_state, validate_v9a_checkpoint,
)

checkpoint_path = Path(os.environ["CHECKPOINT"])
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
if not isinstance(checkpoint, dict):
    raise TypeError(f"Checkpoint must be a dict, got {type(checkpoint)!r}")
if checkpoint.get("architecture") != TAU_CHECKPOINT_ARCHITECTURE:
    raise RuntimeError(f"Unexpected architecture: {checkpoint.get('architecture')!r}")
variant = checkpoint.get("training_variant")
if variant != TAU_CHECKPOINT_VARIANT:
    raise RuntimeError(f"Checkpoint is not a v9-A training variant: {variant!r}")
expected_seed = int(os.environ["EXPECTED_CHECKPOINT_SEED"])
if int(checkpoint.get("seed", -1)) != expected_seed:
    raise RuntimeError(f"Checkpoint seed={checkpoint.get('seed')!r}, expected {expected_seed}")

kwargs = {
    "hidden_dim": int(os.environ["HIDDEN_DIM"]),
    "latent_dim": int(os.environ["LATENT_DIM"]),
    "nx": int(os.environ["NX"]),
    "encoder_temporal_stride": int(os.environ["ENCODER_TEMPORAL_STRIDE"]),
}
model = v9a.DirectWaveformDeepONet1DFlowPINN(**kwargs)

state_name = os.environ["CHECKPOINT_STATE"]
state = load_checkpoint_state(
    checkpoint,
    state_name,
    parameter_names=dict(model.named_parameters()),
)
validate_v9a_checkpoint(checkpoint, state)
model.load_state_dict(state, strict=True)
del model

for meta_name in ("TRAIN_META", "VALIDATION_META", "TEST_META"):
    meta_path = Path(os.environ[meta_name])
    with meta_path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    parquet_path = Path(str(row.get("parquet", "")))
    if not parquet_path.is_absolute():
        parquet_path = meta_path.parent / parquet_path
    if not parquet_path.is_file():
        raise FileNotFoundError(f"First parquet from {meta_name} is not readable: {parquet_path}")

print("[checkpoint] strict-load passed for training_v9_tauA")
print("[checkpoint] architecture", checkpoint.get("architecture"))
print("[checkpoint] training_variant", checkpoint.get("training_variant"))
print("[checkpoint] seed", checkpoint.get("seed"))
print("[checkpoint] epoch", checkpoint.get("epoch"))
print("[checkpoint] best_model_metric", checkpoint.get("best_model_metric"))
print("[checkpoint] best_model_metric_value", checkpoint.get("best_model_metric_value"))
PY

echo "===================================================================="
echo " v9-A checkpoint-dependent table rebuild"
echo " Checkpoint: $CHECKPOINT"
echo " State: $CHECKPOINT_STATE"
echo " Result tag: $RESULT_TAG"
echo " Stages: $V9_TABLE_STAGES"
echo " Grid/chunk: $GRID_POINTS / $CHUNK_DURATION s"
echo " Eval dir: $EVAL_DIR"
echo " CO dir: $CO_DIR"
echo " Counterfactual dir: $COUNTERFACTUAL_DIR"
echo " CI dir: $CI_DIR"
echo " Operator run dir: $OPERATOR_RUN_DIR"
echo " Start: $(date)"
echo "===================================================================="

meta_for_split() {
  case "$1" in
    training) printf '%s' "$TRAIN_META" ;;
    validation) printf '%s' "$VALIDATION_META" ;;
    test) printf '%s' "$TEST_META" ;;
  esac
}

if stage_enabled evaluate; then
  for split in training validation test; do
    split_dir="$EVAL_DIR/$split"
    guard_output "$split_dir/summary.json"
    python "$PROJECT_DIR/src/hipno/evaluation/evaluate_v9_tau.py" \
      --ckpt "$CHECKPOINT" \
      --meta_csv "$(meta_for_split "$split")" \
      --split "$split" \
      --state "$CHECKPOINT_STATE" \
      --out_dir "$split_dir" \
      --batch_size "$EVAL_BATCH_SIZE" \
      --num_workers "$EVAL_NUM_WORKERS" \
      --max_steps 0 \
      --device cuda \
      --dt_units seconds \
      --grid_points "$GRID_POINTS" \
      --chunk_duration "$CHUNK_DURATION" \
      --nx "$NX" \
      --hidden_dim "$HIDDEN_DIM" \
      --latent_dim "$LATENT_DIM" \
      --encoder_temporal_stride "$ENCODER_TEMPORAL_STRIDE" \
      --abp_endpoint blend \
      --nibp_mode valid_subset \
      --require_tau_targets 1 \
      --amp 1 \
      --arrow_use_threads 0
  done
fi

if stage_enabled attach_co; then
  for split in training validation test; do
    split_dir="$EVAL_DIR/$split"
    require_file "$split_dir/window_metrics.csv" "$split window metrics"
    guard_output "$split_dir/window_metrics_with_co.csv"
    python "$PROJECT_DIR/src/hipno/data/attach_vitaldb_co_labels.py" \
      --window_csv "$split_dir/window_metrics.csv" \
      --meta_csv "$(meta_for_split "$split")" \
      --out_csv "$split_dir/window_metrics_with_co.csv" \
      --min_co_l_min 1.0 \
      --max_co_l_min 15.0 \
      --arrow_use_threads 0
  done
fi

if stage_enabled tau_tables; then
  require_file "$EVAL_DIR/validation/summary.json" "validation summary"
  require_file "$EVAL_DIR/test/summary.json" "test summary"
  for output in \
    "$EVAL_DIR/tau_consistency/main_table_tau_consistency.csv" \
    "$EVAL_DIR/tau_consistency/main_table_tau_consistency_rounded.csv" \
    "$EVAL_DIR/tau_consistency/main_table_tau_consistency.md" \
    "$EVAL_DIR/tau_consistency/main_table_tau_consistency.tex" \
    "$EVAL_DIR/tau_consistency/tau_bin_metrics.csv" \
    "$EVAL_DIR/tau_consistency/tau_bin_metrics.md" \
    "$EVAL_DIR/tau_consistency/tau_sensitivity_metrics.csv" \
    "$EVAL_DIR/tau_consistency/tau_sensitivity_metrics.md" \
    "$EVAL_DIR/tau_consistency/fig_tau_consistency_validation.png" \
    "$EVAL_DIR/tau_consistency/fig_tau_consistency_validation.pdf" \
    "$EVAL_DIR/tau_consistency/fig_tau_calibration_validation.png" \
    "$EVAL_DIR/tau_consistency/fig_tau_calibration_validation.pdf" \
    "$EVAL_DIR/tau_consistency/fig_tau_consistency_test.png" \
    "$EVAL_DIR/tau_consistency/fig_tau_consistency_test.pdf" \
    "$EVAL_DIR/tau_consistency/fig_tau_calibration_test.png" \
    "$EVAL_DIR/tau_consistency/fig_tau_calibration_test.pdf" \
    "$EVAL_DIR/tau_consistency/manifest.json" \
    "$EVAL_DIR/tau_baselines/tau_baseline_comparison.csv" \
    "$EVAL_DIR/tau_baselines/tau_baseline_comparison_rounded.csv" \
    "$EVAL_DIR/tau_baselines/tau_baseline_comparison.md" \
    "$EVAL_DIR/tau_baselines/tau_baseline_comparison.tex" \
    "$EVAL_DIR/tau_baselines/manifest.json"; do
    guard_output "$output"
  done
  python "$PROJECT_DIR/src/hipno/reporting/make_tau_consistency_validation.py" \
    --eval_dir "$EVAL_DIR" \
    --out_dir "$EVAL_DIR/tau_consistency" \
    --splits validation,test
  python "$PROJECT_DIR/src/hipno/reporting/make_tau_baseline_table.py" \
    --eval_dir "$EVAL_DIR" \
    --out_dir "$EVAL_DIR/tau_baselines" \
    --splits validation,test \
    --prior_split validation
fi

if stage_enabled co_calibration; then
  require_file "$EVAL_DIR/training/window_metrics_with_co.csv" "training CO analysis table"
  require_file "$EVAL_DIR/validation/window_metrics_with_co.csv" "validation CO analysis table"
  require_file "$EVAL_DIR/test/window_metrics_with_co.csv" "test CO analysis table"
  guard_output "$CO_DIR/metrics_long.csv"
  guard_output "$CO_DIR/summary.json"
  python "$PROJECT_DIR/src/hipno/calibration/co_calibration.py" \
    --train_csv "$EVAL_DIR/training/window_metrics_with_co.csv" \
    --eval_csv "validation=$EVAL_DIR/validation/window_metrics_with_co.csv" \
    --eval_csv "test=$EVAL_DIR/test/window_metrics_with_co.csv" \
    --ehr_csv "$EHR_CSV" \
    --out_dir "$CO_DIR" \
    --alphas 0,0.001,0.01,0.1,1,10,100 \
    --huber_alphas 0.001,0.01,0.1,1,10,100 \
    --huber_epsilons 1.35,1.5,2.0 \
    --cv_folds 5
fi

if stage_enabled co_diagnostics; then
  require_file "$CO_DIR/train_calibrated_window_predictions.csv" "calibrated training predictions"
  require_file "$CO_DIR/validation_calibrated_window_predictions.csv" "calibrated validation predictions"
  require_file "$CO_DIR/test_calibrated_window_predictions.csv" "calibrated test predictions"
  for output in \
    "$CO_DIR/robustness_trend/co_robustness_metrics.csv" \
    "$CO_DIR/robustness_trend/co_trend_pairs.csv" \
    "$CO_DIR/robustness_trend/co_trendability_metrics.csv" \
    "$CO_DIR/robustness_trend/co_robustness_trend_summary.json" \
    "$CO_DIR/robustness_trend/figures/four_quadrant_test_model_D.png" \
    "$CO_DIR/robustness_trend/figures/four_quadrant_test_model_E.png"; do
    guard_output "$output"
  done
  python "$PROJECT_DIR/src/hipno/calibration/analyze_co_validation_robustness_trend.py" \
    --prediction_csv "train=$CO_DIR/train_calibrated_window_predictions.csv" \
    --prediction_csv "validation=$CO_DIR/validation_calibrated_window_predictions.csv" \
    --prediction_csv "test=$CO_DIR/test_calibrated_window_predictions.csv" \
    --out_dir "$CO_DIR/robustness_trend" \
    --models D,E \
    --plot_split test \
    --plot_models D,E
fi

if stage_enabled counterfactual; then
  require_file "$CO_DIR/test_calibrated_window_predictions.csv" "calibrated test predictions"
  require_file "$CO_DIR/summary.json" "CO calibration identity summary"
  guard_output "$COUNTERFACTUAL_DIR/counterfactual_summary.csv"
  guard_output "$COUNTERFACTUAL_DIR/paper_tables/counterfactual_paper_table_manifest.json"
  python "$PROJECT_DIR/src/hipno/counterfactual/counterfactual_v9_drug_motivated.py" \
    --ckpt "$CHECKPOINT" \
    --meta_csv "$TEST_META" \
    --calibrated_co_csv "$CO_DIR/test_calibrated_window_predictions.csv" \
    --co_calibration_summary_json "$CO_DIR/summary.json" \
    --state "$CHECKPOINT_STATE" \
    --out_dir "$COUNTERFACTUAL_DIR" \
    --device "$COUNTERFACTUAL_DEVICE" \
    --dt_units seconds \
    --batch_size 16 \
    --num_workers 0 \
    --max_steps 0 \
    --grid_points "$GRID_POINTS" \
    --chunk_duration "$CHUNK_DURATION" \
    --nx "$NX" \
    --hidden_dim "$HIDDEN_DIM" \
    --latent_dim "$LATENT_DIM" \
    --encoder_temporal_stride "$ENCODER_TEMPORAL_STRIDE" \
    --amp "$COUNTERFACTUAL_AMP" \
    --arrow_use_threads 0 \
    --make_plots 1
  python "$PROJECT_DIR/src/hipno/reporting/make_counterfactual_paper_table.py" \
    --counterfactual_dir "$COUNTERFACTUAL_DIR" \
    --out_dir "$COUNTERFACTUAL_DIR/paper_tables"
fi

if stage_enabled bootstrap_ci; then
  require_file "$EVAL_DIR/validation/window_metrics.csv" "validation tau metrics"
  require_file "$EVAL_DIR/test/window_metrics.csv" "test tau metrics"
  require_file "$CO_DIR/validation_calibrated_window_predictions.csv" "calibrated validation predictions"
  require_file "$CO_DIR/test_calibrated_window_predictions.csv" "calibrated test predictions"
  require_file "$COUNTERFACTUAL_DIR/counterfactual_window_responses.csv" "counterfactual source table"
  guard_output "$CI_DIR/manifest.json"
  python "$PROJECT_DIR/src/hipno/reporting/make_v9A_resampling_ci_tables.py" \
    --tau_dir "$EVAL_DIR" \
    --co_dir "$CO_DIR" \
    --counterfactual_dir "$COUNTERFACTUAL_DIR" \
    --out_dir "$CI_DIR" \
    --splits validation,test \
    --co_models A,B,C,D,E \
    --n_resamples "$BOOTSTRAP_RESAMPLES" \
    --seed "$BOOTSTRAP_SEED" \
    --ci 95
fi

if stage_enabled reconstruction; then
  guard_output "$OPERATOR_RUN_DIR/metrics/patient_metrics.json"
  guard_output "$OPERATOR_TABLE_CSV"
  guard_output "$OPERATOR_RUN_DIR/operator_export_summary.json"
  guard_output "$OPERATOR_RUN_DIR/prepared_data/operator_benchmark_config.json"
  guard_output "$OPERATOR_RUN_DIR/prepared_data/windows_manifest.csv"
  guard_output "$OPERATOR_RUN_DIR/predictions/test_predictions_manifest.json"
  guard_output "$OPERATOR_RUN_DIR/predictions/y_true.npy"
  guard_output "$OPERATOR_RUN_DIR/predictions/y_pred.npy"
  guard_output "$OPERATOR_RUN_DIR/predictions/output_mask.npy"
  python "$PROJECT_DIR/src/hipno/baselines/operator_v9_A_nibp_fold0.py" \
    --checkpoint "$CHECKPOINT" \
    --test-manifest "$TEST_META" \
    --run-dir "$OPERATOR_RUN_DIR" \
    --table-csv "$OPERATOR_TABLE_CSV" \
    --label "HIPNO v9-A rerun seed42 best" \
    --state "$CHECKPOINT_STATE" \
    --device cuda:0 \
    --batch-size 64 \
    --num-workers 0 \
    --chunk-duration "$CHUNK_DURATION" \
    --grid-points "$GRID_POINTS" \
    --operator-time-points "$GRID_POINTS" \
    --nx "$NX" \
    --encoder-temporal-stride "$ENCODER_TEMPORAL_STRIDE" \
    --min-valid-ratio 0.98 \
    --buffer-size 64 \
    --bootstrap-samples "$OPERATOR_BOOTSTRAP_SAMPLES"
fi

python - <<'PY'
import json
import os
from pathlib import Path

stage_outputs = {
    "evaluate": [
        Path(os.environ["EVAL_DIR"]) / split / name
        for split in ("training", "validation", "test")
        for name in ("window_metrics.csv", "patient_metrics.csv", "summary.json")
    ],
    "attach_co": [
        Path(os.environ["EVAL_DIR"]) / split / "window_metrics_with_co.csv"
        for split in ("training", "validation", "test")
    ],
    "tau_tables": [
        Path(os.environ["EVAL_DIR"]) / subdir / name
        for subdir, names in {
            "tau_consistency": (
                "main_table_tau_consistency.csv",
                "main_table_tau_consistency_rounded.csv",
                "main_table_tau_consistency.md",
                "main_table_tau_consistency.tex",
                "tau_bin_metrics.csv",
                "tau_bin_metrics.md",
                "tau_sensitivity_metrics.csv",
                "tau_sensitivity_metrics.md",
                "fig_tau_consistency_validation.png",
                "fig_tau_consistency_validation.pdf",
                "fig_tau_calibration_validation.png",
                "fig_tau_calibration_validation.pdf",
                "fig_tau_consistency_test.png",
                "fig_tau_consistency_test.pdf",
                "fig_tau_calibration_test.png",
                "fig_tau_calibration_test.pdf",
                "manifest.json",
            ),
            "tau_baselines": (
                "tau_baseline_comparison.csv",
                "tau_baseline_comparison_rounded.csv",
                "tau_baseline_comparison.md",
                "tau_baseline_comparison.tex",
                "manifest.json",
            ),
        }.items()
        for name in names
    ],
    "co_calibration": [
        Path(os.environ["CO_DIR"]) / "metrics_long.csv",
        Path(os.environ["CO_DIR"]) / "train_calibrated_window_predictions.csv",
        Path(os.environ["CO_DIR"]) / "validation_calibrated_window_predictions.csv",
        Path(os.environ["CO_DIR"]) / "test_calibrated_window_predictions.csv",
        Path(os.environ["CO_DIR"]) / "summary.json",
    ],
    "co_diagnostics": [
        Path(os.environ["CO_DIR"]) / "robustness_trend" / "co_robustness_metrics.csv",
        Path(os.environ["CO_DIR"]) / "robustness_trend" / "co_trendability_metrics.csv",
        Path(os.environ["CO_DIR"]) / "robustness_trend" / "co_trend_pairs.csv",
        Path(os.environ["CO_DIR"]) / "robustness_trend" / "co_robustness_trend_summary.json",
        Path(os.environ["CO_DIR"]) / "robustness_trend" / "figures" / "four_quadrant_test_model_D.png",
        Path(os.environ["CO_DIR"]) / "robustness_trend" / "figures" / "four_quadrant_test_model_E.png",
    ],
    "counterfactual": [
        Path(os.environ["COUNTERFACTUAL_DIR"]) / "counterfactual_summary.csv",
        Path(os.environ["COUNTERFACTUAL_DIR"]) / "counterfactual_summary.json",
        Path(os.environ["COUNTERFACTUAL_DIR"]) / "counterfactual_scenarios.csv",
        Path(os.environ["COUNTERFACTUAL_DIR"]) / "counterfactual_window_responses.csv",
        Path(os.environ["COUNTERFACTUAL_DIR"]) / "drug_motivated_response_heatmap.png",
        Path(os.environ["COUNTERFACTUAL_DIR"]) / "paper_tables" / "counterfactual_paper_table.csv",
        Path(os.environ["COUNTERFACTUAL_DIR"]) / "paper_tables" / "counterfactual_paper_table.md",
        Path(os.environ["COUNTERFACTUAL_DIR"]) / "paper_tables" / "counterfactual_paper_table.tex",
        Path(os.environ["COUNTERFACTUAL_DIR"]) / "paper_tables" / "counterfactual_paper_table_manifest.json",
    ],
    "bootstrap_ci": [
        Path(os.environ["CI_DIR"]) / "tau_consistency_patient_bootstrap_ci.csv",
        Path(os.environ["CI_DIR"]) / "co_validation_patient_bootstrap_ci.csv",
        Path(os.environ["CI_DIR"]) / "counterfactual_patient_bootstrap_ci.csv",
        Path(os.environ["CI_DIR"]) / "manifest.json",
    ],
    "reconstruction": [
        Path(os.environ["OPERATOR_RUN_DIR"]) / "metrics" / "patient_metrics.json",
        Path(os.environ["OPERATOR_TABLE_CSV"]),
        Path(os.environ["OPERATOR_RUN_DIR"]) / "operator_export_summary.json",
        Path(os.environ["OPERATOR_RUN_DIR"]) / "prepared_data" / "operator_benchmark_config.json",
        Path(os.environ["OPERATOR_RUN_DIR"]) / "prepared_data" / "windows_manifest.csv",
        Path(os.environ["OPERATOR_RUN_DIR"]) / "predictions" / "test_predictions_manifest.json",
        Path(os.environ["OPERATOR_RUN_DIR"]) / "predictions" / "y_true.npy",
        Path(os.environ["OPERATOR_RUN_DIR"]) / "predictions" / "y_pred.npy",
        Path(os.environ["OPERATOR_RUN_DIR"]) / "predictions" / "output_mask.npy",
    ],
}
selected = [stage.strip() for stage in os.environ["V9_TABLE_STAGES"].replace(" ", "").split(",") if stage.strip()]
missing = [str(path) for stage in selected for path in stage_outputs[stage] if not path.is_file()]
if missing:
    raise FileNotFoundError("Missing expected outputs:\n" + "\n".join(missing))

outputs = {stage: [str(path) for path in stage_outputs[stage]] for stage in selected}
table_source_paths = {
    "tau_consistency": Path(os.environ["EVAL_DIR"]) / "tau_consistency" / "main_table_tau_consistency.csv",
    "tau_sensitivity": Path(os.environ["EVAL_DIR"]) / "tau_consistency" / "tau_sensitivity_metrics.csv",
    "tau_baseline": Path(os.environ["EVAL_DIR"]) / "tau_baselines" / "tau_baseline_comparison.csv",
    "co_validation_model_d": Path(os.environ["CO_DIR"]) / "metrics_long.csv",
    "co_calibrator_ablation_A_to_E": Path(os.environ["CO_DIR"]) / "metrics_long.csv",
    "co_robustness_model_d": Path(os.environ["CO_DIR"]) / "robustness_trend" / "co_robustness_metrics.csv",
    "co_trendability": Path(os.environ["CO_DIR"]) / "robustness_trend" / "co_trendability_metrics.csv",
    "counterfactual_clinical": Path(os.environ["COUNTERFACTUAL_DIR"]) / "paper_tables" / "counterfactual_paper_table.csv",
    "reconstruction_HIPNO_row": Path(os.environ["OPERATOR_TABLE_CSV"]),
    "confidence_intervals": Path(os.environ["CI_DIR"]),
}
manifest = {
    "status": "completed",
    "checkpoint": os.environ["CHECKPOINT"],
    "checkpoint_state": os.environ["CHECKPOINT_STATE"],
    "result_tag": os.environ["RESULT_TAG"],
    "stages": selected,
    "pipeline_code": json.loads(Path(os.environ["RUN_MANIFEST"]).read_text(encoding="utf-8"))["pipeline_code"],
    "outputs": outputs,
    "manuscript_table_sources": {
        name: {"path": str(path), "exists": path.exists()}
        for name, path in table_source_paths.items()
    },
    "not_rebuilt": {
        "data_efficiency_ablation": "Requires its own 10%, 25%, and 50% training checkpoints; it is not determined by this single best checkpoint.",
        "reconstruction_baseline_rows": "Checkpoint-independent baseline rows are preserved; only the HIPNO row is recomputed.",
    },
}
output_path = Path(os.environ["OUTPUT_MANIFEST"])
output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

run_path = Path(os.environ["RUN_MANIFEST"])
run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
run_manifest["status"] = "completed"
run_manifest["output_manifest"] = str(output_path)
run_path.write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
print(f"[verified] {output_path}")
PY

echo "===================================================================="
echo " Completed v9-A table rebuild at $(date)"
echo " Output manifest: $OUTPUT_MANIFEST"
echo "===================================================================="
