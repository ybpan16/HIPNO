#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=nibp_val_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=mps:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# COMPLETE TEST THEN VALIDATION. Training-split inference is skipped.
# From the ORIGINAL pinn_abp root:
# bash rebuttal_evaluation_20261001/run_nibp_test_urgent.sbatch --check
# sbatch rebuttal_evaluation_20261001/run_nibp_test_urgent.sbatch
# Existing training exports remain untouched. No CO or truncated results.
# NIBP_FULL_REUSE=auto (default): verify/reuse earlier full-model exports per split.
# If a split has no completed full-model export, run that split in full.
# If an existing completed export fails verification, stop; do not substitute it.
# NIBP_FULL_REUSE=none: rerun both checkpoints on complete test and validation.
set -euo pipefail
fail() { echo "[val-test] ERROR: $*" >&2; exit 2; }
mode=run
case "${1:-}" in
    "") ;;
    --check) mode=check ;;
    *) fail "Only --check is supported as a script argument." ;;
esac
[[ $# -le 1 ]] || fail "Unexpected extra arguments."
project_host="${HOST_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d "$project_host" ]] || fail "Project directory missing: $project_host"
project_host="$(cd "$project_host" && pwd -P)"
data_host="${VITALDB_HOST_ROOT:-/data/shared73/datasets/vitaldb}"
[[ -d "$data_host" ]] || fail "Data directory missing: $data_host"
data_real="$(cd "$data_host" && pwd -P)"
image_path=/data/shared73/projects/yunbei/pinn_abp/containers/nvidia+pytorch+26.04-py3.sqsh
support_relative=rebuttal_evaluation_20261001
for relative in \
    runs/run_seed_42_v9_A_nibp_fold_00_rerun_seed0_best.pt \
    runs/run_seed_42_v9_A_nibp_fold_00_no_nibp_loss_job1582_best.pt \
    "$support_relative/run_nibp_test_urgent.py" "$support_relative/evaluate_exports.py" \
    evaluate_v9_tau.py training_v9_tauA.py training_v9_core.py dataset_vitaldb4.py v9a_inference.py; do
    [[ -s "$project_host/$relative" ]] || fail "Missing/empty project file: $project_host/$relative"
done
for meta_name in testing validation; do
    [[ -s "$data_real/materialized_vitaldb_kfold/meta/fold_000/${meta_name}_meta.csv" ]] || fail "Complete $meta_name metadata missing."
done
[[ -s "$image_path" ]] || fail "Container image missing: $image_path"
grep -Fq 'PROTOCOL_ID = "nibp_loss_validation_test_v2"' "$project_host/$support_relative/run_nibp_test_urgent.py" || fail "Wrong runner version. Upload the matching replacement .py."
grep -Fq -- '--require_tau_targets' "$project_host/evaluate_v9_tau.py" || fail "Original evaluator lacks --require_tau_targets; check its version."
grep -Fq '"checkpoint_sha256": checkpoint_sha256' "$project_host/evaluate_v9_tau.py" || fail "Original evaluator lacks checkpoint-hash export; check its version."
export NIBP_FULL_REUSE="${NIBP_FULL_REUSE:-auto}"
[[ "$NIBP_FULL_REUSE" == auto || "$NIBP_FULL_REUSE" == none ]] || fail "NIBP_FULL_REUSE must be auto or none."
echo "[val-test] COMPLETE original test then validation; max_steps=0. Training inference skipped."
echo "[val-test] Seed42 full vs no-NIBP-loss; tau+pressure; 5000 paired patient bootstrap."
echo "[val-test] Reuse policy=$NIBP_FULL_REUSE. Completed cache is verified inside the job."
echo "[val-test] Host files checked; waveform contents and GPU not yet checked."
[[ "$mode" != check ]] || exit 0
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || fail "Submit this file with sbatch."
[[ "${SLURM_RESTART_COUNT:-0}" == 0 ]] || fail "Requeued job rejected to avoid overwrite."
command -v srun >/dev/null || fail "srun unavailable."
for variable in $(compgen -A variable PINN_); do unset "$variable"; done
export PINN_DT_UNITS=seconds PINN_AMP_DTYPE=bfloat16
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONPATH=/workspace/projects/pinn_abp
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export CUDA_MPS_PIPE_DIRECTORY=/var/run/nvidia-mps
runtime="${SLURM_TMPDIR:-/tmp}/enroot-${USER:-user}-${SLURM_JOB_ID}-nibp-fulltest"
export XDG_RUNTIME_DIR="$runtime/xdg" ENROOT_RUNTIME_PATH="$runtime/runtime" ENROOT_DATA_PATH="$runtime/data"
mkdir -p "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
chmod 700 "$XDG_RUNTIME_DIR" "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
mounts="$project_host:/workspace/projects/pinn_abp,$data_real:/data_73/vitaldb,$data_real:$data_real"
if [[ "$data_host" != "$data_real" && "$data_host" != /data_73/vitaldb ]]; then
    mounts="$mounts,$data_real:$data_host"
fi
export NIBP_FULLTEST_JOB_ID="$SLURM_JOB_ID"
echo "[val-test] Results: $project_host/$support_relative/validation_test_nibp_job$SLURM_JOB_ID"
exec srun --container-image="$image_path" --container-mounts="$mounts" \
    --container-writable --container-remap-root bash -c '
set -euo pipefail
cd /workspace/projects/pinn_abp
export MPLCONFIGDIR="/tmp/mpl-fulltest-$NIBP_FULLTEST_JOB_ID"
cache_root=/workspace/projects/pinn_abp/rebuttal_evaluation_20261001/server_outputs/nibp_loss_full_seed42
for split in test validation; do
    meta_name="$split"
    [[ "$split" != test ]] || meta_name=testing
    cache_args=()
    if [[ "$NIBP_FULL_REUSE" == auto && -s "$cache_root/inference/$split/summary.json" && -s "$cache_root/inference/$split/window_metrics.csv" ]]; then
        cache_args=(--full-cache-dir "$cache_root/inference/$split")
        echo "[val-test] Found full-model $split export; strict provenance verification required."
    else
        echo "[val-test] No completed full-model $split export selected; running both checkpoints."
    fi
    python -u -B rebuttal_evaluation_20261001/run_nibp_test_urgent.py \
        --project /workspace/projects/pinn_abp \
        --meta "/data_73/vitaldb/materialized_vitaldb_kfold/meta/fold_000/${meta_name}_meta.csv" \
        --split "$split" \
        --full-checkpoint /workspace/projects/pinn_abp/runs/run_seed_42_v9_A_nibp_fold_00_rerun_seed0_best.pt \
        --ablation-checkpoint /workspace/projects/pinn_abp/runs/run_seed_42_v9_A_nibp_fold_00_no_nibp_loss_job1582_best.pt \
        --out "/workspace/projects/pinn_abp/rebuttal_evaluation_20261001/validation_test_nibp_job$NIBP_FULLTEST_JOB_ID/$split" \
        "${cache_args[@]}"
done
'
