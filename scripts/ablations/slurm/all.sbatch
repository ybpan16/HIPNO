#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=hipno_ablations
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=mps:1
#SBATCH --mem=40G
#SBATCH --array=0-7%4
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

# Defaults follow slurm_training_v9_tau_vitaldb.sbatch, not measured resource needs.
# Submit through scripts/ablations/slurm/submit.sh; it sets absolute paths and log locations.
set -euo pipefail
: "${HIPNO_ABLATION_HOST_DIR:?Submit with scripts/ablations/slurm/submit.sh}"
variants=(full no_pde no_wk_losses no_direct_tau no_distillation no_nibp_loss no_prior_penalties joint_from_start_no_distillation)
case "${SLURM_ARRAY_TASK_ID:-}" in
  [0-7]) variant="${variants[$SLURM_ARRAY_TASK_ID]}" ;;
  *) echo "Expected SLURM_ARRAY_TASK_ID in 0..7." >&2; exit 2 ;;
esac
exec bash "${HIPNO_ABLATION_HOST_DIR}/scripts/ablations/slurm/_run_job.sh" "$variant"
