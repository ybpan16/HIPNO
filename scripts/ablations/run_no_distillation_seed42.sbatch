#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=hipno_no_distillation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=mps:1
#SBATCH --mem=40G
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# Submit from the repository root, or set HOST_PROJECT_DIR to that directory.
# Slurm time limit uses the cluster default; override with sbatch --time if needed.
# This is one fresh seed42 training job, not an array and not checkpoint resumption.
set -euo pipefail
project_host="${HOST_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}}"
exec bash "$project_host/scripts/ablations/run_seed42_ablation.sh" no_distillation "$@"
