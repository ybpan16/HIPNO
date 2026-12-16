#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=hipno_joint_no_distill
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=mps:1
#SBATCH --mem=40G
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# C: no distillation, joint from block 1; compare against B (no_distillation).
# No teacher checkpoint or teacher environment variable is needed.
# From the original pinn_abp root: bash this_file --check; then sbatch this_file.
# Slurm time limit uses the cluster default; override with sbatch --time if needed.
# This is one fresh seed42 training job, not an array and not checkpoint resumption.
set -euo pipefail
project_host="${HOST_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
exec bash "$project_host/rebuttal_evaluation_20261001/run_seed42_ablation.sh" joint_from_start "$@"
