#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=seed_tau_pressure
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=mps:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# Run from the ORIGINAL pinn_abp root. Only tau and pressure, complete test then training.
# bash rebuttal_evaluation_20261001/run_seed_evaluation_20261012.sbatch --inventory
# bash rebuttal_evaluation_20261001/run_seed_evaluation_20261012.sbatch --check --checkpoint REAL_PATH --expected-seed N --run-id full_seedN
# sbatch rebuttal_evaluation_20261001/run_seed_evaluation_20261012.sbatch --checkpoint REAL_PATH --expected-seed N --run-id full_seedN
# Slurm resource options go BEFORE this filename. mps:1 does not reserve an exclusive GPU.
set -euo pipefail
fail() { echo "[seed-eval] ERROR: $*" >&2; exit 2; }
mode=run
checkpoint_host=
expected_seed=
run_id=
inspect=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --inventory) [[ "$mode" == run ]] || fail "Only one mode permitted"; mode=inventory; shift ;;
        --check) [[ "$mode" == run ]] || fail "Only one mode permitted"; mode=check; shift ;;
        --inspect-checkpoints) inspect=1; shift ;;
        --checkpoint) [[ $# -ge 2 ]] || fail "Missing checkpoint argument"; checkpoint_host="$2"; shift 2 ;;
        --expected-seed) [[ $# -ge 2 ]] || fail "Missing seed argument"; expected_seed="$2"; shift 2 ;;
        --run-id) [[ $# -ge 2 ]] || fail "Missing run id argument"; run_id="$2"; shift 2 ;;
        --help|-h) sed -n '13,18p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) fail "Unsupported argument: $1" ;;
    esac
done
project_host="${HOST_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d "$project_host" ]] || fail "Missing original project directory: $project_host"
project_host="$(cd "$project_host" && pwd -P)"
support=rebuttal_evaluation_20261001
helper="$project_host/$support/seed_evaluation_20261012.py"
[[ -s "$helper" ]] || fail "Upload the companion seed_evaluation_20261012.py into the same directory"
if [[ "$mode" == inventory ]]; then
    [[ -z "$checkpoint_host$expected_seed$run_id" ]] || fail "Inventory takes no checkpoint/seed/run-id"
    if [[ "$inspect" == 1 ]]; then
        exec python3 -B "$helper" inventory --project "$project_host" --inspect-checkpoints
    fi
    exec python3 -B "$helper" inventory --project "$project_host"
fi
[[ "$inspect" == 0 ]] || fail "--inspect-checkpoints applies only to --inventory"
[[ "$expected_seed" =~ ^(0|[1-9][0-9]*)$ ]] || fail "Specify checkpoint metadata seed as a nonnegative integer"
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ ]] || fail "Specify a safe --run-id"
[[ -n "$checkpoint_host" ]] || fail "Specify an explicit --checkpoint path from the inventory"
[[ "$checkpoint_host" == /* ]] || checkpoint_host="$project_host/$checkpoint_host"
[[ -f "$checkpoint_host" ]] || fail "Checkpoint missing: $checkpoint_host"
checkpoint_host="$(python3 -B -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$checkpoint_host")"
[[ "$checkpoint_host" == "$project_host/"* ]] || fail "Checkpoint lies outside the original project mount"
data_host="${VITALDB_HOST_ROOT:-/data/shared73/datasets/vitaldb}"
[[ -d "$data_host" ]] || fail "Data directory missing: $data_host"
data_real="$(cd "$data_host" && pwd -P)"
image_path="${HIPNO_EVALUATION_IMAGE:-/data/shared73/projects/yunbei/pinn_abp/containers/nvidia+pytorch+26.04-py3.sqsh}"
[[ -s "$image_path" ]] || fail "Original PyTorch image missing: $image_path"
python3 -B "$helper" check --project "$project_host" --checkpoint "$checkpoint_host" \
    --expected-seed "$expected_seed" --run-id "$run_id" --data-root "$data_real"
[[ "$mode" != check ]] || exit 0
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || fail "Submit with sbatch; full evaluation must not run on the login node"
[[ "${SLURM_RESTART_COUNT:-0}" == 0 ]] || fail "Requeued job rejected to avoid overwrite"
command -v srun >/dev/null || fail "srun unavailable"
for variable in $(compgen -A variable PINN_); do unset "$variable"; done
export PINN_DT_UNITS=seconds PINN_AMP_DTYPE=bfloat16
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONPATH=/workspace/projects/pinn_abp
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export CUDA_MPS_PIPE_DIRECTORY=/var/run/nvidia-mps
runtime="${SLURM_TMPDIR:-/tmp}/enroot-${USER:-user}-${SLURM_JOB_ID}-seed-eval"
export XDG_RUNTIME_DIR="$runtime/xdg" ENROOT_RUNTIME_PATH="$runtime/runtime" ENROOT_DATA_PATH="$runtime/data"
mkdir -p "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
mounts="$project_host:/workspace/projects/pinn_abp,$data_real:/data_73/vitaldb,$data_real:$data_real"
if [[ "$data_host" != "$data_real" && "$data_host" != /data_73/vitaldb ]]; then
    mounts="$mounts,$data_real:$data_host"
fi
checkpoint_container="/workspace/projects/pinn_abp/${checkpoint_host#"$project_host/"}"
out_container="/workspace/projects/pinn_abp/$support/seed_tau_pressure_20261012/${run_id}_job${SLURM_JOB_ID}"
export HIPNO_SEED_EVAL_CHECKPOINT="$checkpoint_container"
export HIPNO_SEED_EVAL_SEED="$expected_seed" HIPNO_SEED_EVAL_RUN_ID="$run_id"
export HIPNO_SEED_EVAL_OUT="$out_container" HIPNO_SEED_EVAL_JOB_ID="$SLURM_JOB_ID"
echo "[seed-eval] Results: $project_host/$support/seed_tau_pressure_20261012/${run_id}_job${SLURM_JOB_ID}"
echo "[seed-eval] EMA; complete test then training; no step limit; 5000 patient bootstrap; no CO"
exec srun --container-image="$image_path" --container-mounts="$mounts" \
    --container-writable --container-remap-root bash -c '
set -euo pipefail
cd /workspace/projects/pinn_abp
export MPLCONFIGDIR="/tmp/mpl-seed-eval-$HIPNO_SEED_EVAL_JOB_ID"
python -u -B rebuttal_evaluation_20261001/seed_evaluation_20261012.py run \
    --project /workspace/projects/pinn_abp --data-root /data_73/vitaldb \
    --checkpoint "$HIPNO_SEED_EVAL_CHECKPOINT" --expected-seed "$HIPNO_SEED_EVAL_SEED" \
    --run-id "$HIPNO_SEED_EVAL_RUN_ID" --out "$HIPNO_SEED_EVAL_OUT"
'
