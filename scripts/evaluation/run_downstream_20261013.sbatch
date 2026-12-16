#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=hipno_downstream
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=12:00:00
#SBATCH --chdir=/data/shared73/projects/yunbei/PINN
#SBATCH --output=/data/shared73/projects/yunbei/PINN/pinn_abp/rebuttal/logs/%x-%j.out
#SBATCH --error=/data/shared73/projects/yunbei/PINN/pinn_abp/rebuttal/logs/%x-%j.err

# Upload this file and its two Python companions to:
# ~/projects/PINN/pinn_abp/rebuttal/scripts/
# --check only reads existing inputs and prints the plan.
# --stage analysis/test uses existing exports and needs no GPU allocation.
# --stage inference/both requires a GPU allocation, e.g. sbatch --gres=mps:1 ...
# Slurm options go BEFORE this filename. No jobs are submitted by this script.
set -euo pipefail
fail() { echo "[downstream] ERROR: $*" >&2; exit 2; }
usage() {
    cat <<'HELP'
Usage: run_downstream_20261013.sbatch --run-key KEY [--check]
       [--stage inference|analysis|both|test] [--mode tau|co|both]
       [--reuse-dir EXISTING_NEW_JOB_DIRECTORY]

KEY: full_seed42, full_seed0..5, no_direct_tau_seed42,
     no_distillation_seed42, no_nibp_loss_seed42.
Defaults: --stage both --mode both.
--check is read-only. Run actual work through sbatch.
inference/both: request a GPU with sbatch --gres=mps:1 before the filename.
analysis: CPU only; all required exports must already be available.
test: CPU only; --mode tau; verify and summarize existing test, pair B against full42.
Original code, checkpoints and existing results remain in ~/projects/pinn_abp.
New results, logs and runtime files are confined to ~/projects/PINN.
HELP
}
action=run
run_key=
stage=both
analysis=both
reuse_dir=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check) [[ "$action" == run ]] || fail "Duplicate --check"; action=check; shift ;;
        --run-key|--stage|--mode|--reuse-dir)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "Missing value for $1"
            case "$1" in
                --run-key) [[ -z "$run_key" ]] || fail "Duplicate --run-key"; run_key="$2" ;;
                --stage) stage="$2" ;;
                --mode) analysis="$2" ;;
                --reuse-dir) [[ -z "$reuse_dir" ]] || fail "Duplicate --reuse-dir"; reuse_dir="$2" ;;
            esac
            shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) fail "Unsupported argument: $1. Slurm options belong BEFORE this filename." ;;
    esac
done
case "$run_key" in
    full_seed42|full_seed[0-5]|no_direct_tau_seed42|no_distillation_seed42|no_nibp_loss_seed42) ;;
    *) fail "Provide one supported --run-key (see --help)." ;;
esac
case "$stage" in inference|analysis|both|test) ;; *) fail "--stage must be inference, analysis, both or test" ;; esac
case "$analysis" in tau|co|both) ;; *) fail "--mode must be tau, co or both" ;; esac
command -v python3 >/dev/null || fail "python3 is unavailable"
canonical_dir() {
    [[ -d "$1" ]] || fail "Missing directory: $1"
    (cd "$1" && pwd -P)
}
project_host="$(canonical_dir "${HOST_PROJECT_DIR:-$HOME/projects/pinn_abp}")"
pinn_root="$(canonical_dir "${HIPNO_PINN_ROOT:-$HOME/projects/PINN}")"
data_host="${VITALDB_HOST_ROOT:-/data/shared73/datasets/vitaldb}"
data_real="$(canonical_dir "$data_host")"
[[ "$project_host" != "$pinn_root" && "$project_host" != "$pinn_root/"* && "$pinn_root" != "$project_host/"* ]] || fail "Old project and PINN must be separate directory trees"
[[ -s "$project_host/evaluate_v9_tau.py" ]] || fail "Original evaluate_v9_tau.py is missing"
# Slurm copies this script to its spool: BASH_SOURCE is not the upload directory.
support="$pinn_root/pinn_abp/rebuttal/scripts"
helper="$support/prepare_downstream_20261013.py"
python3 -B - "$pinn_root" "$support" <<'PY'
from pathlib import Path
import sys
root, support = map(Path, sys.argv[1:])
for name in ('prepare_downstream_20261013.py', 'downstream_tables_20261013.py', 'run_downstream_20261013.sbatch'):
    path = support / name
    if not path.is_file() or not path.stat().st_size or not path.resolve().is_relative_to(root):
        raise SystemExit(f'Missing companion or path outside PINN: {path}')
PY
if [[ -n "$reuse_dir" ]]; then
    reuse_dir="$(canonical_dir "$reuse_dir")"
    [[ "$reuse_dir" == "$pinn_root/"* ]] || fail "--reuse-dir must be an existing new job directory inside PINN"
fi
args=(--project "$project_host" --pinn-root "$pinn_root" --run-key "$run_key" --analysis "$analysis" --stage "$stage" --data-root "$data_real")
[[ -z "$reuse_dir" ]] || args+=(--reuse-dir "$reuse_dir")
python3 -B "$helper" resume-check "${args[@]}"
[[ "$action" != check ]] || exit 0
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || fail "Submit actual work with sbatch; use --check on the login node"
[[ "${SLURM_RESTART_COUNT:-0}" == 0 ]] || fail "Automatic requeue rejected; use a new job and --reuse-dir for verified completed outputs"
command -v scontrol >/dev/null || fail "scontrol is unavailable"
command -v srun >/dev/null || fail "srun is unavailable"
# Slurm opens these files before this script starts. Defaults above are inside
# PINN; reject any user override outside PINN before creating runtime files.
job_info="$(scontrol show job "$SLURM_JOB_ID" -o)"
python3 -B - "$pinn_root" "$job_info" <<'PY'
from pathlib import Path
import re
import sys
root = Path(sys.argv[1])
info = sys.argv[2]
for field in ('StdOut', 'StdErr'):
    found = re.search(r'(?:^|\s)' + field + r'=(.*?)(?=\s[A-Za-z][A-Za-z0-9_]*=|$)', info)
    if not found:
        raise SystemExit(f'Cannot verify Slurm {field}; stopping before runtime creation')
    path = Path(found.group(1))
    if not path.is_absolute() or not path.resolve().is_relative_to(root):
        raise SystemExit(f'Slurm {field} must be inside PINN: {path}')
PY
image_path="${HIPNO_EVALUATION_IMAGE:-$project_host/containers/nvidia+pytorch+26.04-py3.sqsh}"
[[ -s "$image_path" ]] || fail "Original PyTorch image missing: $image_path"
runtime="$pinn_root/pinn_abp/internal/cache/seed_evaluation/job${SLURM_JOB_ID}"
out="$pinn_root/pinn_abp/rebuttal/results/seed_evaluation/$run_key/job${SLURM_JOB_ID}"
python3 -B - "$pinn_root" "$runtime" "$out" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
for name in sys.argv[2:]:
    path = Path(name)
    if not path.resolve().is_relative_to(root):
        raise SystemExit(f'Output/runtime path escapes PINN: {path}')
    if path.exists() or path.is_symlink():
        raise SystemExit(f'Will not overwrite existing output/runtime: {path}')
PY
# No /tmp or $HOME cache fallback. HOME itself is never changed.
for variable in $(compgen -A variable PINN_); do unset "$variable"; done
export PINN_AMP_DTYPE=bfloat16 PINN_DT_UNITS=seconds
# Existing system MPS service only; do not create or modify this directory.
export CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-/var/run/nvidia-mps}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONPATH=/workspace/projects/pinn_abp
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_RUNTIME_DIR="$runtime/xdg-runtime" XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config" XDG_DATA_HOME="$runtime/share"
export ENROOT_RUNTIME_PATH="$runtime/enroot-runtime" ENROOT_DATA_PATH="$runtime/enroot-data"
export ENROOT_CACHE_PATH="$runtime/enroot-cache" ENROOT_CONFIG_PATH="$runtime/enroot-config" ENROOT_TEMP_PATH="$runtime/tmp"
export ENROOT_MAX_PROCESSORS="${SLURM_CPUS_PER_TASK:-2}"
export MPLCONFIGDIR="$runtime/matplotlib" TORCH_HOME="$runtime/torch"
export TORCHINDUCTOR_CACHE_DIR="$runtime/torchinductor" TRITON_CACHE_DIR="$runtime/triton"
export CUDA_CACHE_PATH="$runtime/cuda" NUMBA_CACHE_DIR="$runtime/numba" HF_HOME="$runtime/huggingface" PIP_CACHE_DIR="$runtime/pip"
umask 077
mkdir -p "$TMPDIR" "$XDG_RUNTIME_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" \
    "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_CONFIG_PATH" \
    "$MPLCONFIGDIR" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
    "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" "$HF_HOME" "$PIP_CACHE_DIR"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
for path in "$project_host" "$pinn_root" "$data_real" "$data_host" "$runtime"; do
    [[ "$path" != *","* && "$path" != *":"* && "$path" != *$'\n'* ]] || fail "Unsupported character in container mount path: $path"
done
mounts="$project_host:/workspace/projects/pinn_abp:ro,$project_host:$project_host:ro,$pinn_root:$pinn_root,$data_real:/data_73/vitaldb:ro,$data_real:$data_real:ro,$TMPDIR:/tmp"
if [[ "$data_host" != "$data_real" && "$data_host" != /data_73/vitaldb ]]; then mounts="$mounts,$data_real:$data_host:ro"; fi
container_env=PINN_AMP_DTYPE,PINN_DT_UNITS,CUDA_MPS_PIPE_DIRECTORY,PYTHONDONTWRITEBYTECODE,PYTHONUNBUFFERED,PYTHONPATH,MPLBACKEND,OMP_NUM_THREADS,MKL_NUM_THREADS,OPENBLAS_NUM_THREADS,TMPDIR,TMP,TEMP,XDG_RUNTIME_DIR,XDG_CACHE_HOME,XDG_CONFIG_HOME,XDG_DATA_HOME,MPLCONFIGDIR,TORCH_HOME,TORCHINDUCTOR_CACHE_DIR,TRITON_CACHE_DIR,CUDA_CACHE_PATH,NUMBA_CACHE_DIR,HF_HOME,PIP_CACHE_DIR
container_args=(--project /workspace/projects/pinn_abp --pinn-root "$pinn_root" --run-key "$run_key" --analysis "$analysis" --stage "$stage" --data-root /data_73/vitaldb --out "$out")
[[ -z "$reuse_dir" ]] || container_args+=(--reuse-dir "$reuse_dir")
echo "[downstream] Run: $run_key; stage=$stage; analysis=$analysis"
echo "[downstream] Results: $out"
echo "[downstream] Runtime: $runtime"
echo "[downstream] Existing project and data are mounted read-only. Completed exports are verified before reuse."
exec srun --container-image="$image_path" --container-mounts="$mounts" \
    --container-workdir="$pinn_root" --container-readonly --container-remap-root \
    --no-container-mount-home --container-env="$container_env" \
    bash -c '
set -euo pipefail
helper="$1"; stage="$2"; shift 2
if [[ "$stage" != analysis && "$stage" != test ]]; then
    python -B -c '\''import torch; assert torch.cuda.is_available(), "A GPU is required: submit inference/both with sbatch --gres=mps:1"; assert torch.cuda.is_bf16_supported(), "Original bf16 evaluation requires a supporting GPU"; print("GPU", torch.cuda.get_device_name(0))'\''
fi
exec python -u -B "$helper" resume-run "$@"
' downstream "$helper" "$stage" "${container_args[@]}"
