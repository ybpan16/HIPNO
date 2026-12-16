#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$SCRIPT_DIR/_settings.sh"
: "${SLURM_JOB_ID:?This wrapper requires a Slurm allocation.}"
[[ $# -eq 1 ]] || hipno_fail "Expected exactly one experiment."
variant="$1"
case "$variant" in full|no_pde|no_wk_losses|no_direct_tau|no_distillation|no_nibp_loss|no_prior_penalties|joint_from_start_no_distillation) ;; *) hipno_fail "Unknown experiment: $variant" ;; esac
hipno_validate_settings
command -v srun >/dev/null || hipno_fail "srun is unavailable."
container_project=/workspace/projects/pinn_abp
container_data=/data/shared73/datasets/vitaldb
data_real="$(cd "$HIPNO_ABLATION_DATA_HOST" && pwd -P)"
morph_parent="$(cd "$(dirname "$HIPNO_ABLATION_MORPH_HOST")" && pwd -P)"
morph_name="$(basename "$HIPNO_ABLATION_MORPH_HOST")"
mounts="$HIPNO_ABLATION_HOST_DIR:$container_project"
# Retain both historical dataset aliases and the explicit host path so absolute
# Parquet paths inside existing manifests continue to resolve; never rewrite CSVs.
mounts+=",$data_real:$container_data:ro,$data_real:/data_73/vitaldb:ro"
for destination in "$HIPNO_ABLATION_DATA_HOST" "$data_real"; do
  if [[ "$destination" != "$container_data" && "$destination" != /data_73/vitaldb ]]; then
    case ",$mounts," in *",$data_real:$destination:ro,"*) ;; *) mounts+=",$data_real:$destination:ro" ;; esac
  fi
done
mounts+=",$morph_parent:/hipno_inputs/morph:ro"
run_name="slurm_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-single}"
runtime_root="${SLURM_TMPDIR:-/tmp}/hipno-enroot-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-single}"
export XDG_RUNTIME_DIR="$runtime_root/xdg-runtime"
export ENROOT_RUNTIME_PATH="$runtime_root/runtime"
export ENROOT_DATA_PATH="$runtime_root/data"
mkdir -p "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
# Historical MPS pipe location. CUDA visibility and active-thread limits remain
# controlled by Slurm; no hard-coded physical GPU IDs and no second MPS daemon.
export CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-/var/run/nvidia-mps}"
export SLURM_EXPORT_ENV=ALL
echo "[hipno-slurm] job=$SLURM_JOB_ID array=${SLURM_ARRAY_TASK_ID:-none} variant=$variant mode=$HIPNO_ABLATION_MODE seed=$HIPNO_ABLATION_SEED"
echo "[hipno-slurm] image=$HIPNO_ABLATION_IMAGE"
echo "[hipno-slurm] mounts=$mounts"
echo "[hipno-slurm] output=$HIPNO_ABLATION_HOST_DIR/ablation_outputs/$variant/seed_$HIPNO_ABLATION_SEED/$run_name"
# exec propagates srun failure to the Slurm job; no background training is used.
exec srun --ntasks=1 --kill-on-bad-exit=1 \
  --container-image="$HIPNO_ABLATION_IMAGE" \
  --container-mounts="$mounts" \
  --container-workdir="$container_project" \
  --container-writable --container-remap-root \
  bash "$container_project/scripts/slurm/_container_entry.sh" \
  "$variant" "$HIPNO_ABLATION_MODE" "$HIPNO_ABLATION_SEED" \
  "$container_data" "/hipno_inputs/morph/$morph_name" "$run_name"
