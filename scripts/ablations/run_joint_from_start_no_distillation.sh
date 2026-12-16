#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${HIPNO_PYTHON:-python}" -m hipno.training.run_v9_ablation \
  --variant joint_from_start_no_distillation --project-root "${PROJECT_DIR}" "$@"
