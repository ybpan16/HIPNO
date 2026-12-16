#!/usr/bin/env bash
# Shared launcher for the three approved seed42 ablations. No submission occurs here.
set -euo pipefail
fail() { echo "[seed42-ablation] ERROR: $*" >&2; exit 2; }
variant="${1:-}"; [[ $# -gt 0 ]] && shift
case "$variant" in no_direct_tau|no_distillation|joint_from_start) ;; *) fail "Unknown variant." ;; esac
mode=run
case "${1:-}" in "") ;; --check) mode=check ;; --print-config) mode=config ;; *) fail "Use --check or --print-config; submit Slurm resource options to sbatch." ;; esac
[[ $# -le 1 ]] || fail "Unexpected extra arguments."
project_host="${HOST_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d "$project_host" ]] || fail "Original project directory missing: $project_host"
project_host="$(cd "$project_host" && pwd -P)"
data_host="${VITALDB_HOST_ROOT:-/data/shared73/datasets/vitaldb}"
support=rebuttal_evaluation_20261001
driver="$project_host/$support/run_seed42_ablation.py"
[[ -s "$driver" ]] || fail "Upload the companion run_seed42_ablation.py."
command -v python3 >/dev/null || fail "Python 3.10+ is needed for host preflight."
if [[ "$mode" == config ]]; then
    exec python3 -B "$driver" --variant "$variant" --project "$project_host" --data-root "$data_host" --mode config
fi
[[ -d "$data_host" ]] || fail "Data directory missing: $data_host"
data_real="$(cd "$data_host" && pwd -P)"
python3 -B "$driver" --variant "$variant" --project "$project_host" --data-root "$data_real" --mode check
[[ "$mode" != check ]] || exit 0
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || fail "Submit with sbatch; --check does not train."
[[ "${SLURM_RESTART_COUNT:-0}" == 0 ]] || fail "Requeued job rejected to avoid overwrite."
[[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || fail "These files are individual seed42 jobs, not arrays."
image_path=/data/shared73/projects/yunbei/pinn_abp/containers/nvidia+pytorch+26.04-py3.sqsh
[[ -s "$image_path" ]] || fail "Original container image missing: $image_path"
command -v srun >/dev/null || fail "srun unavailable."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONPATH=/workspace/projects/pinn_abp
export CUDA_MPS_PIPE_DIRECTORY=/var/run/nvidia-mps
runtime="${SLURM_TMPDIR:-/tmp}/enroot-${USER:-user}-${SLURM_JOB_ID}-${variant}"
export XDG_RUNTIME_DIR="$runtime/xdg" ENROOT_RUNTIME_PATH="$runtime/runtime" ENROOT_DATA_PATH="$runtime/data"
mkdir -p "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
mounts="$project_host:/workspace/projects/pinn_abp,$data_real:/data_73/vitaldb,$data_real:$data_real"
if [[ "$data_host" != "$data_real" && "$data_host" != /data_73/vitaldb ]]; then
    mounts="$mounts,$data_real:$data_host"
fi
run_variant="$variant"
if [[ "$variant" == joint_from_start ]]; then run_variant=joint_from_start_no_distillation; fi
export HIPNO_ABLATION_VARIANT="$variant" HIPNO_ABLATION_RUN_VARIANT="$run_variant"
tag="v9_A_nibp_fold_00_${run_variant}_seed42_job${SLURM_JOB_ID}"
echo "[seed42-ablation] Variant: $variant; seed42; 140 x 9000 steps; NIBP loss retained."
echo "[seed42-ablation] Log: $project_host/logs/train/$tag.log"
echo "[seed42-ablation] Best: $project_host/runs/run_seed_42_${tag}_best.pt"
echo "[seed42-ablation] Audit: $project_host/$support/ablation_runs/$tag/run_manifest.json"
echo "[seed42-ablation] Historical full launch environment was not completely recorded; see manifest limitations."
exec srun --container-image="$image_path" --container-mounts="$mounts" \
    --container-writable --container-remap-root bash -c '
set -euo pipefail
cd /workspace/projects/pinn_abp
export MPLCONFIGDIR="/tmp/mpl-seed42-$SLURM_JOB_ID"
tag="v9_A_nibp_fold_00_${HIPNO_ABLATION_RUN_VARIANT}_seed42_job${SLURM_JOB_ID}"
log="/workspace/projects/pinn_abp/logs/train/$tag.log"
[[ ! -e "$log" ]] || { echo "Refusing to overwrite $log" >&2; exit 2; }
mkdir -p /workspace/projects/pinn_abp/logs/train
python -u -B rebuttal_evaluation_20261001/run_seed42_ablation.py \
    --variant "$HIPNO_ABLATION_VARIANT" --project /workspace/projects/pinn_abp \
    --data-root /data_73/vitaldb --mode run 2>&1 | tee "$log"
'
