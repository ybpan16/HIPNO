#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=no_distillation_seed6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=4-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --nodelist=dgit00038673
#SBATCH --chdir=/data/shared73/projects/yunbei/PINN
#SBATCH --output=/data/shared73/projects/yunbei/PINN/pinn_abp/rebuttal/logs/no_distillation_seed6-%j.out
#SBATCH --error=/data/shared73/projects/yunbei/PINN/pinn_abp/rebuttal/logs/no_distillation_seed6-%j.err

# Upload beside run_no_distillation_seed.py in PINN/pinn_abp/rebuttal/scripts.
# bash this_file --check: read-only source/configuration/data checks.
# sbatch this_file: one whole GPU; other jobs may use separate CPUs on the node.
# No whole-node --exclusive and no dependency on the CPU evaluation job.
# 96 hours is a Slurm time limit, not a completion guarantee. A saved best
# checkpoint alone does not prove that all 140 training blocks completed.
set -euo pipefail
fail() { echo "[no-distillation] ERROR: $*" >&2; exit 2; }
seed=6
expected_node=dgit00038673
check_only=0
if [[ $# == 1 && "$1" == --check ]]; then
    check_only=1
elif [[ $# == 1 && ( "$1" == --help || "$1" == -h ) ]]; then
    echo "bash $0 --check   # read-only checks"
    echo "sbatch $0         # seed $seed; one whole GPU on $expected_node; CPU jobs may coexist; maximum 96h"
    echo "The time limit is not a finish-time promise. A best checkpoint is not proof of completed training."
    exit 0
elif [[ $# != 0 ]]; then
    fail "Only --check or --help is accepted; Slurm options go before the filename"
fi
command -v python3 >/dev/null || fail "python3 is unavailable"
canonical_dir() { [[ -d "$1" ]] || fail "Missing directory: $1"; (cd "$1" && pwd -P); }
project_host="$(canonical_dir "${HOST_PROJECT_DIR:-$HOME/projects/pinn_abp}")"
pinn_root="$(canonical_dir "${HIPNO_PINN_ROOT:-$HOME/projects/PINN}")"
data_host="${VITALDB_HOST_ROOT:-/data/shared73/datasets/vitaldb}"
data_real="$(canonical_dir "$data_host")"
[[ "$project_host" != "$pinn_root" && "$project_host" != "$pinn_root/"* && "$pinn_root" != "$project_host/"* ]] || fail "Original project and PINN must be separate directory trees"
helper="$pinn_root/pinn_abp/rebuttal/scripts/run_no_distillation_seed.py"
python3 -B - "$pinn_root" "$helper" <<'PY'
from pathlib import Path
import sys
root, helper = map(Path, sys.argv[1:])
if not helper.is_file() or not helper.stat().st_size or not helper.resolve().is_relative_to(root):
    raise SystemExit(f'Missing helper, or helper resolves outside PINN: {helper}')
PY
python3 -B "$helper" --mode check --seed "$seed" --project "$project_host" --pinn-root "$pinn_root" --data-root "$data_real"
[[ "$check_only" == 0 ]] || exit 0
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || fail "Submit training with sbatch; use --check on the login node"
[[ "${SLURM_RESTART_COUNT:-0}" == 0 ]] || fail "Automatic requeue rejected; an interrupted run must be reviewed before restart"
command -v scontrol >/dev/null || fail "scontrol is unavailable"
command -v srun >/dev/null || fail "srun is unavailable"
job_info="$(scontrol show job "$SLURM_JOB_ID" -dd -o)"
python3 -B - "$pinn_root" "$expected_node" "$job_info" <<'PY'
from pathlib import Path
import json
import os
import re
import sys
root = Path(sys.argv[1])
expected_node = sys.argv[2]
fields = {k:v.strip() for k,v in re.findall(r'(?:^|\s)([A-Za-z][A-Za-z0-9_/:]*)=(.*?)(?=\s[A-Za-z][A-Za-z0-9_/:]*=|$)', sys.argv[3], flags=re.S)}
def require(ok, message):
    if not ok:
        raise SystemExit(message)
for name in ('StdOut', 'StdErr'):
    path = Path(fields.get(name, ''))
    require(path.is_absolute() and path.resolve().is_relative_to(root), f'Slurm {name} must be inside PINN: {path}')
require(fields.get('NodeList') == expected_node and fields.get('NumNodes') == '1',
        f'This seed requires exactly node {expected_node}; recorded nodes: {fields.get("NodeList")}')
# JOB_GRES is Slurm's total job GRES allocation. This cluster does not track
# gres/gpu in AccountingStorageTRES, so AllocTRES alone omits allocated GPUs.
# Print evidence before validation so a failure retains its diagnostic fields.
print('ALLOCATION', json.dumps({**{k:fields.get(k) for k in
    ('JobId','JobState','NodeList','NumNodes','NumCPUs','CPUs/Task','JOB_GRES',
     'TresPerNode','AllocTRES','OverSubscribe','Shared','TimeLimit')},
    'SLURM_JOB_GPUS':os.getenv('SLURM_JOB_GPUS'),
    'SLURM_GPUS_ON_NODE':os.getenv('SLURM_GPUS_ON_NODE')}), flush=True)
require(fields.get('JobId') == os.environ['SLURM_JOB_ID'] and fields.get('JobState') == 'RUNNING',
        'Resource evidence must belong to this running Slurm job')
def gres_counts(value):
    counts = {}
    if value in ('', '(null)', None):
        return counts
    for item in value.split(','):
        parts = item.strip().removeprefix('gres/').removeprefix('gres:').split(':')
        require(len(parts) in (2,3) and parts[-1].isdigit(), 'Unrecognized GRES record: ' + item)
        counts[parts[0]] = counts.get(parts[0], 0) + int(parts[-1])
    return counts
allocated = gres_counts(fields.get('JOB_GRES'))
requested = gres_counts(fields.get('TresPerNode'))
require(allocated.get('gpu') == 1, 'Whole GPU job allocation not verified: JOB_GRES=' + str(fields.get('JOB_GRES')))
require(requested.get('gpu') == 1, 'Expected one GPU per node: ' + str(fields.get('TresPerNode')))
require(not any(c.get(k,0) for c in (allocated,requested) for k in ('mps','shard')),
        'Shared GPU resources are not permitted for these whole-GPU runs')
tres = dict(item.split('=', 1) for item in fields.get('AllocTRES', '').split(',') if '=' in item)
if 'gres/gpu' in tres:
    require(tres['gres/gpu'] == '1', 'Conflicting GPU accounting and JOB_GRES allocation')
typed_gpu_counts = [v for k,v in tres.items() if k.startswith('gres/gpu:')]
if typed_gpu_counts:
    require(all(v.isdecimal() for v in typed_gpu_counts) and sum(map(int,typed_gpu_counts)) == 1,
            'Conflicting typed GPU accounting and JOB_GRES allocation')
if os.getenv('SLURM_GPUS_ON_NODE'):
    require(os.environ['SLURM_GPUS_ON_NODE'] == '1', 'Batch-step GPU count differs from one')
require(not any(k.startswith(('gres/mps','gres/shard')) and v not in ('0','0.0') for k, v in tres.items()),
        'MPS allocation is not permitted for these whole-GPU runs')
require('mps' not in fields.get('TresPerNode','').lower(), 'MPS resource request is not permitted')
# GPU reservation and CPU core allocation are separate. A CPU-only analysis
# can run on other cores of this node under select/cons_tres. Do not require
# whole-node exclusivity or add --oversubscribe (CPU overcommit).
if 'CPUs/Task' in fields:
    require(fields['CPUs/Task'] == '4', 'Use the specified 4 CPUs per task')
# NumCPUs describes the actual allocation; do not infer GPU ownership from it.
PY
image_path="${HIPNO_EVALUATION_IMAGE:-$project_host/containers/nvidia+pytorch+26.04-py3.sqsh}"
[[ -s "$image_path" ]] || fail "Original PyTorch image missing: $image_path"
runtime="$pinn_root/pinn_abp/internal/cache/no_distillation/seed_$seed/job${SLURM_JOB_ID}"
out="$pinn_root/pinn_abp/rebuttal/runs/no_distillation/seed_$seed/job${SLURM_JOB_ID}"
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
for path in "$project_host" "$pinn_root" "$data_real" "$data_host" "$runtime"; do
    [[ "$path" != *","* && "$path" != *":"* && "$path" != *$'\n'* ]] || fail "Unsupported character in container mount path: $path"
done
# Helper restores the reviewed original B manifest settings. Clear inherited
# training overrides and MPS limits; leave scheduler CUDA_VISIBLE_DEVICES alone.
for variable in $(compgen -A variable PINN_); do unset "$variable"; done
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE CUDA_MPS_PINNED_DEVICE_MEM_LIMIT CUDA_MPS_CLIENT_PRIORITY
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONPATH=/workspace/projects/pinn_abp
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_RUNTIME_DIR="$runtime/xdg-runtime" XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config" XDG_DATA_HOME="$runtime/share"
export ENROOT_RUNTIME_PATH="$runtime/enroot-runtime" ENROOT_DATA_PATH="$runtime/enroot-data"
export ENROOT_CACHE_PATH="$runtime/enroot-cache" ENROOT_CONFIG_PATH="$runtime/enroot-config" ENROOT_TEMP_PATH="$runtime/tmp"
export ENROOT_MAX_PROCESSORS=4
export MPLCONFIGDIR="$runtime/matplotlib" TORCH_HOME="$runtime/torch"
export TORCHINDUCTOR_CACHE_DIR="$runtime/torchinductor" TRITON_CACHE_DIR="$runtime/triton"
export CUDA_CACHE_PATH="$runtime/cuda" NUMBA_CACHE_DIR="$runtime/numba" HF_HOME="$runtime/huggingface" PIP_CACHE_DIR="$runtime/pip"
umask 077
mkdir -p "$TMPDIR" "$XDG_RUNTIME_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" \
    "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_CONFIG_PATH" \
    "$MPLCONFIGDIR" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
    "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" "$HF_HOME" "$PIP_CACHE_DIR"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
mounts="$project_host:/workspace/projects/pinn_abp:ro,$project_host:$project_host:ro,$pinn_root:$pinn_root,$data_real:/data_73/vitaldb:ro,$data_real:$data_real:ro,$TMPDIR:/tmp"
if [[ "$data_host" != "$data_real" && "$data_host" != /data_73/vitaldb ]]; then mounts="$mounts,$data_real:$data_host:ro"; fi
container_env=PYTHONDONTWRITEBYTECODE,PYTHONUNBUFFERED,PYTHONPATH,MPLBACKEND,OMP_NUM_THREADS,MKL_NUM_THREADS,OPENBLAS_NUM_THREADS,TMPDIR,TMP,TEMP,XDG_RUNTIME_DIR,XDG_CACHE_HOME,XDG_CONFIG_HOME,XDG_DATA_HOME,MPLCONFIGDIR,TORCH_HOME,TORCHINDUCTOR_CACHE_DIR,TRITON_CACHE_DIR,CUDA_CACHE_PATH,NUMBA_CACHE_DIR,HF_HOME,PIP_CACHE_DIR
echo "[no-distillation] Seed: $seed; one whole GPU on $expected_node; CPU analysis may share the node"
echo "[no-distillation] Run directory: $out"
echo "[no-distillation] Runtime: $runtime"
echo "[no-distillation] Maximum walltime 96h; completion is not guaranteed. Check the final completion record, not only a best checkpoint."
exec srun --container-image="$image_path" --container-mounts="$mounts" \
    --container-workdir="$pinn_root" --container-readonly --container-remap-root \
    --no-container-mount-home --container-env="$container_env" \
    bash -c '
set -euo pipefail
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE CUDA_MPS_PINNED_DEVICE_MEM_LIMIT CUDA_MPS_CLIENT_PRIORITY
python -B -c '\''import torch; assert torch.cuda.is_available(), "Whole-GPU CUDA is required; no CPU or MPS fallback"; assert torch.cuda.device_count() == 1, "Exactly one visible GPU is required"; assert torch.cuda.is_bf16_supported(), "Original bf16 training requires a supporting GPU"; print("GPU", torch.cuda.get_device_name(0))'\''
exec python -u -B "$@"
' no-distillation "$helper" --mode run --seed "$seed" --project /workspace/projects/pinn_abp \
    --pinn-root "$pinn_root" --data-root /data_73/vitaldb --out "$out"
