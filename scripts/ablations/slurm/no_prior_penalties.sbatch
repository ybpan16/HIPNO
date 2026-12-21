#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=hipno_no_prior_penalties
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=mps:1
#SBATCH --mem=40G
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

# Defaults follow slurm_training_v9_tau_vitaldb.sbatch, not measured resource needs.
# Submit through scripts/ablations/slurm/submit.sh; it sets absolute paths and log locations.
set -euo pipefail
: "${HIPNO_ABLATION_HOST_DIR:?Submit with scripts/ablations/slurm/submit.sh}"
exec bash "${HIPNO_ABLATION_HOST_DIR}/scripts/ablations/slurm/_run_job.sh" no_prior_penalties
