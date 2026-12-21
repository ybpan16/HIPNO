#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export HIPNO_ABLATION_HOST_DIR="${HIPNO_ABLATION_HOST_DIR:-$(cd "$SCRIPT_DIR/../../.." && pwd -P)}"
source "$SCRIPT_DIR/_settings.sh"
if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/ablations/slurm/submit.sh VARIANT|all [--dry-run] [--array=0-3%4] [Slurm resource options]" >&2
  exit 2
fi
target="$1"; shift
case "$target" in full|no_pde|no_wk_losses|no_direct_tau|no_distillation|no_nibp_loss|no_prior_penalties|joint_from_start_no_distillation|all) ;; *) hipno_fail "Unknown experiment: $target" ;; esac
dry_run=0
options=(--parsable --export=ALL)
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=1 ;;
    --array=*)
      [[ "$target" == all ]] || hipno_fail "Array options are only supported for all."
      case "${arg#--array=}" in '0-3%4'|'4-7%4'|'0-7%4') ;; *) hipno_fail "Use --array=0-3%4, 4-7%4 or 0-7%4 (at most four tasks)." ;; esac
      options+=("$arg") ;;
    --partition=?*|--gres=?*|--nodelist=?*|--mem=?*|--time=?*|--cpus-per-task=?*|--account=?*|--qos=?*|--constraint=?*|--dependency=?*|--test-only) options+=("$arg") ;;
    *) hipno_fail "Unsupported option: $arg. Use --option=value; no GPU IDs or trainer flags belong here." ;;
  esac
done
hipno_validate_settings
[[ "$HIPNO_ABLATION_HOST_DIR/scripts/ablations/slurm" == "$SCRIPT_DIR" ]] || hipno_fail "HOST_DIR differs from the bundle containing this submit script."
log_dir="$HIPNO_ABLATION_HOST_DIR/logs/slurm"
command=(sbatch --chdir="$HIPNO_ABLATION_HOST_DIR" --output="$log_dir/%x-%A_%a.out" --error="$log_dir/%x-%A_%a.err" "${options[@]}" "$SCRIPT_DIR/$target.sbatch")
echo "[hipno-slurm] target=$target mode=$HIPNO_ABLATION_MODE seed=$HIPNO_ABLATION_SEED" >&2
if (( dry_run )); then
  printf '%q ' "${command[@]}"; printf '\n'
  exit 0
fi
command -v sbatch >/dev/null || hipno_fail "sbatch is unavailable. Submit from the Slurm host, not the training container."
# Slurm opens logs before the job script runs, so create their parent first.
mkdir -p "$log_dir"
exec "${command[@]}"
