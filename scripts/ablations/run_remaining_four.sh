#!/usr/bin/env bash
# One GPU per job. Wait for all jobs and propagate failure.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" != "--gpus" || $# -lt 2 ]]; then
  echo "Usage: bash run_remaining_four.sh --gpus 0,1,2,3 --data-root /path/to/vitaldb [other per-run options]" >&2
  exit 2
fi
IFS=',' read -r -a GPU_IDS <<< "$2"
shift 2
if [[ ${#GPU_IDS[@]} -ne 4 ]]; then
  echo "Exactly four distinct GPU identifiers are required." >&2
  exit 2
fi
for ((i=0; i<4; i++)); do
  if [[ -z "${GPU_IDS[$i]}" ]]; then exit 2; fi
  for ((j=0; j<i; j++)); do
    if [[ "${GPU_IDS[$i]}" == "${GPU_IDS[$j]}" ]]; then
      echo "Each job must have a distinct GPU." >&2
      exit 2
    fi
  done
done
for arg in "$@"; do
  if [[ "$arg" == "--gpu" || "$arg" == --gpu=* ]]; then
    echo "Use --gpus for this wrapper, not --gpu." >&2
    exit 2
  fi
done
variants=(no_distillation no_nibp_loss no_prior_penalties joint_from_start_no_distillation)
pids=()
stop_jobs() {
  trap - INT TERM
  for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  exit 130
}
trap stop_jobs INT TERM
for ((i=0; i<4; i++)); do
  bash "${SCRIPT_DIR}/run_${variants[$i]}.sh" --gpu "${GPU_IDS[$i]}" "$@" &
  pids+=("$!")
done
failed=0
for ((i=0; i<4; i++)); do
  if wait "${pids[$i]}"; then
    echo "[${variants[$i]}] launcher exited successfully"
  else
    echo "[${variants[$i]}] FAILED" >&2
    failed=1
  fi
done
exit "$failed"
