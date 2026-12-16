#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=hipno_extra_seeds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=mps:1
#SBATCH --mem=40G
#SBATCH --array=0-5%5
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

# Copy this ONE new file into the root of the existing hipno_ablation bundle.
# Submit with bash run_extra_seeds.sbatch [Slurm options], NOT submit.sh all.
# New independent seeds: 0,1,2,3,4,5. Seed 42 is never selected or resumed.
# Every task runs the existing full model and its seed42 reference configuration.
# Source/configuration definitions are unchanged. Default mode starts training;
# the existing trainer performs data/CUDA checks before each training run.
# --preflight requests checks only. --dry-run does not submit or create logs.
# Resource defaults follow the old seed42 Slurm wrapper; mps:1 is not an
# exclusive GPU guarantee. Actual concurrency depends on available resources.
# Historical full shell environment was not saved, so exact recovery of every
# unlogged setting is not established. All six new runs share the same settings.
set -euo pipefail

fail() { echo "[hipno-seeds] $*" >&2; exit 2; }

# sbatch copies this file to a spool directory; use the exported bundle path here.
if [[ "${1:-}" == --slurm-task ]]; then
    shift
    [[ $# -eq 0 ]] || fail "Unexpected task arguments."
    : "${SLURM_JOB_ID:?This mode requires Slurm.}"
    : "${SLURM_ARRAY_JOB_ID:?This mode requires a Slurm array.}"
    : "${HIPNO_ABLATION_HOST_DIR:?Bundle path was not exported.}"
    : "${HIPNO_EXTRA_SEEDS_MODE:?Submission mode was not exported.}"
    case "$HIPNO_EXTRA_SEEDS_MODE" in train|preflight) ;; *) fail "Invalid mode." ;; esac
    case "${SLURM_ARRAY_TASK_ID:-}" in
        [0-5]) export HIPNO_ABLATION_SEED="$SLURM_ARRAY_TASK_ID" ;;
        *) fail "Array task must be 0..5; seed 42 is excluded." ;;
    esac
    export HIPNO_ABLATION_MODE="$HIPNO_EXTRA_SEEDS_MODE"
    echo "[hipno-seeds] full model; new seed=$HIPNO_ABLATION_SEED; mode=$HIPNO_ABLATION_MODE; array=$SLURM_ARRAY_JOB_ID"
    exec bash "$HIPNO_ABLATION_HOST_DIR/scripts/slurm/_run_job.sh" full
fi

if [[ -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
    fail "Submit from the host using bash run_extra_seeds.sbatch; do not call sbatch on this file directly."
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SCRIPT_FILE="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
mode=train
parallel=5
dry_run=0
options=(--parsable --export=ALL)
for arg in "$@"; do
    case "$arg" in
        --help|-h)
            echo "Usage: bash run_extra_seeds.sbatch [--preflight] [--dry-run] [--parallel=1..6] [--nodelist=NODE] [--mem=14G] [Slurm resource options]"
            echo "Always submits all six new seeds 0..5 using the full seed42 reference configuration. Default: training, at most five concurrent tasks."
            exit 0 ;;
        --preflight) mode=preflight ;;
        --dry-run) dry_run=1 ;;
        --parallel=[1-6]) parallel="${arg#--parallel=}" ;;
        --partition=?*|--gres=?*|--nodelist=?*|--mem=?*|--time=?*|--cpus-per-task=?*|--account=?*|--qos=?*|--constraint=?*|--dependency=?*|--test-only)
            options+=("$arg") ;;
        *) fail "Unsupported option: $arg. Use --option=value; seeds, fold and loss configuration are fixed." ;;
    esac
done

# Defaults are explicit historical locations, never a search for a substitute.
# Existing explicit host data/image/cache values are respected.
export HIPNO_ABLATION_HOST_DIR="$SCRIPT_DIR"
export HIPNO_ABLATION_DATA_HOST="${HIPNO_ABLATION_DATA_HOST:-/data/shared73/datasets/vitaldb}"
export HIPNO_ABLATION_IMAGE="${HIPNO_ABLATION_IMAGE:-/data/shared73/projects/yunbei/pinn_abp/containers/nvidia+pytorch+26.04-py3.sqsh}"
export HIPNO_ABLATION_MORPH_HOST="${HIPNO_ABLATION_MORPH_HOST:-$HOME/projects/pinn_abp/cache/tau_morph/fold_000_training_M250.parquet}"
export HIPNO_ABLATION_SEED=0
export HIPNO_ABLATION_MODE="$mode"
export HIPNO_EXTRA_SEEDS_MODE="$mode"
[[ -s "$SCRIPT_DIR/scripts/slurm/_settings.sh" ]] || fail "Place this file in the existing hipno_ablation bundle root beside src/, configs/ and scripts/."
source "$SCRIPT_DIR/scripts/slurm/_settings.sh"
hipno_validate_settings
for required in scripts/slurm/_run_job.sh scripts/slurm/_container_entry.sh scripts/training/ablations/run_full.sh configs/training/ablations/full.sh configs/training/ablations/_common.sh configs/training/v9_tauA_seed42_fold000.sh; do
    [[ -s "$SCRIPT_DIR/$required" ]] || fail "Required bundle file missing: $required"
done

log_dir="$SCRIPT_DIR/logs/slurm"
command=(sbatch "${options[@]}" --array="0-5%$parallel" --chdir="$SCRIPT_DIR" --output="$log_dir/%x-%A_%a.out" --error="$log_dir/%x-%A_%a.err" "$SCRIPT_FILE" --slurm-task)
echo "[hipno-seeds] NEW seeds=0,1,2,3,4,5; full model; mode=$mode; maximum concurrent tasks=$parallel" >&2
echo "[hipno-seeds] Every seed uses 140 blocks x 9000 steps, batch size 16 and the staged seed42 reference configuration." >&2
echo "[hipno-seeds] Outputs: $SCRIPT_DIR/ablation_outputs/full/seed_<0..5>/slurm_<job>_<task>/" >&2
if (( dry_run )); then
    printf '%q ' "${command[@]}"; printf '\n'
    exit 0
fi
command -v sbatch >/dev/null || fail "sbatch is unavailable; run on the Slurm host."
mkdir -p "$log_dir"
exec "${command[@]}"
