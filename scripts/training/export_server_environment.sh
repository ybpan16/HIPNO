#!/usr/bin/env bash
# Export a reproducible Conda/Python environment and NVIDIA GPU configuration.

set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/export_server_environment.sh [OUTPUT_DIR] [CONDA_ENV]

Arguments:
  OUTPUT_DIR  New export directory. Defaults to server_environment_<UTC timestamp>.
  CONDA_ENV   Conda environment name. Defaults to the active environment, then base.

The script writes OUTPUT_DIR and OUTPUT_DIR.tar.gz and refuses to overwrite either.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if (( $# > 2 )); then
  usage >&2
  exit 2
fi

timestamp="$(date -u '+%Y%m%dT%H%M%SZ')"
output_dir="${1:-server_environment_${timestamp}}"
requested_conda_env="${2:-${CONDA_DEFAULT_ENV:-base}}"
archive_path="${output_dir}.tar.gz"

if command -v conda >/dev/null 2>&1; then
  target_conda_env="${requested_conda_env}"
  conda_available=true
else
  target_conda_env="not_available"
  conda_available=false
fi

if [[ -e "${output_dir}" || -e "${archive_path}" ]]; then
  echo "Output directory or archive already exists: ${output_dir}" >&2
  echo "Choose a new output path; this script will not overwrite an existing export." >&2
  exit 1
fi

mkdir -p "${output_dir}"

run_optional() {
  local output_file="$1"
  shift
  {
    printf 'Command:'
    printf ' %q' "$@"
    printf '\n\n'
    "$@"
  } >"${output_dir}/${output_file}" 2>&1 || {
    printf '\n[command unavailable or returned non-zero]\n' >>"${output_dir}/${output_file}"
    return 0
  }
}

capture_optional() {
  local output_file="$1"
  shift
  if ! "$@" >"${output_dir}/${output_file}" 2>"${output_dir}/${output_file}.stderr.txt"; then
    echo "Command failed:" >>"${output_dir}/${output_file}.stderr.txt"
    printf ' %q' "$@" >>"${output_dir}/${output_file}.stderr.txt"
    printf '\n' >>"${output_dir}/${output_file}.stderr.txt"
  fi
}

{
  echo "exported_at_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "hostname=$(hostname 2>/dev/null || true)"
  echo "conda_available=${conda_available}"
  echo "requested_conda_environment=${requested_conda_env}"
  echo "target_conda_environment=${target_conda_env}"
  echo "shell_active_conda_environment=${CONDA_DEFAULT_ENV:-none}"
  echo "nvidia_smi_executable=$(command -v nvidia-smi 2>/dev/null || true)"
  echo "nvcc_executable=$(command -v nvcc 2>/dev/null || true)"
} >"${output_dir}/metadata.txt"

run_optional "system_uname.txt" uname -a
if [[ -r /etc/os-release ]]; then
  cp /etc/os-release "${output_dir}/os-release.txt"
fi
if command -v lscpu >/dev/null 2>&1; then
  run_optional "cpu_info.txt" lscpu
fi

if [[ "${conda_available}" == "true" ]]; then
  run_optional "conda_info.txt" conda info
  run_optional "conda_list.txt" conda list --name "${target_conda_env}"

  # Full package pins, with the machine-specific prefix removed.
  if ! conda env export --name "${target_conda_env}" \
    2>"${output_dir}/conda_environment_exact.stderr.txt" \
    | sed '/^prefix: /d' >"${output_dir}/conda_environment_exact.yml"; then
    echo "conda env export failed" >>"${output_dir}/conda_environment_exact.stderr.txt"
  fi

  # Directly requested packages only; useful for a cleaner cross-platform rebuild.
  if ! conda env export --name "${target_conda_env}" --from-history \
    2>"${output_dir}/conda_environment_history.stderr.txt" \
    | sed '/^prefix: /d' >"${output_dir}/conda_environment_history.yml"; then
    echo "conda env export --from-history failed" \
      >>"${output_dir}/conda_environment_history.stderr.txt"
  fi

  # Exact platform-specific package URLs for the strongest Conda reproduction.
  capture_optional "conda_explicit.txt" conda list --name "${target_conda_env}" --explicit
  python_command=(conda run --no-capture-output --name "${target_conda_env}" python)
else
  echo "conda command not found" >"${output_dir}/conda_not_found.txt"
  if command -v python >/dev/null 2>&1; then
    python_command=(python)
  elif command -v python3 >/dev/null 2>&1; then
    python_command=(python3)
  else
    python_command=()
  fi
fi

if (( ${#python_command[@]} > 0 )); then
  run_optional "python_version.txt" "${python_command[@]}" --version
  capture_optional "pip_freeze.txt" "${python_command[@]}" -m pip freeze

  "${python_command[@]}" - <<'PY' >"${output_dir}/python_runtime.txt" 2>&1 || true
import json
import os
import platform
import sys

report = {
    "python_version": sys.version,
    "python_executable": sys.executable,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "conda_environment_seen_by_python": os.environ.get("CONDA_DEFAULT_ENV"),
    "conda_prefix_seen_by_python": os.environ.get("CONDA_PREFIX"),
}

try:
    import torch

    torch_report = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        torch_report["devices"] = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            torch_report["devices"].append(
                {
                    "index": index,
                    "name": props.name,
                    "compute_capability": f"{props.major}.{props.minor}",
                    "total_memory_bytes": props.total_memory,
                    "multi_processor_count": props.multi_processor_count,
                }
            )
    report["pytorch"] = torch_report
except Exception as exc:
    report["pytorch_import_error"] = repr(exc)

print(json.dumps(report, indent=2, sort_keys=True))
PY
else
  echo "python command not found" >"${output_dir}/python_not_found.txt"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  run_optional "nvidia_smi.txt" nvidia-smi
  run_optional "nvidia_smi_list.txt" nvidia-smi -L
  run_optional "nvidia_smi_full_query.txt" nvidia-smi -q
  run_optional "nvidia_smi_topology.txt" nvidia-smi topo -m
  capture_optional \
    "nvidia_smi_gpu_query.csv" \
    nvidia-smi \
    --query-gpu=timestamp,index,name,uuid,pci.bus_id,driver_version,pstate,temperature.gpu,memory.total,memory.used,power.limit \
    --format=csv
else
  echo "nvidia-smi command not found" >"${output_dir}/nvidia_smi_not_found.txt"
fi

if command -v nvcc >/dev/null 2>&1; then
  run_optional "nvcc_version.txt" nvcc --version
else
  echo "nvcc command not found; the CUDA toolkit may be absent even if the NVIDIA driver is installed." \
    >"${output_dir}/nvcc_not_found.txt"
fi

{
  echo "Files in this export:"
  echo "- conda_environment_exact.yml: full Conda environment with package versions/builds"
  echo "- conda_environment_history.yml: direct dependencies requested by the user"
  echo "- conda_explicit.txt: exact platform-specific Conda package URLs"
  echo "- conda_list.txt and pip_freeze.txt: human-readable package inventories"
  echo "- python_runtime.txt: Python, PyTorch, CUDA runtime, cuDNN, and visible GPU details"
  echo "- nvidia_smi*.txt/csv: NVIDIA driver, GPU configuration, query output, and topology"
  echo "- nvcc_version.txt: CUDA compiler/toolkit version when nvcc is installed"
  echo "- Conda available: ${conda_available}"
  echo "- target Conda environment: ${target_conda_env} (activation is not required)"
  echo
  echo "Security note: conda_explicit.txt may contain private-channel URLs. Review it before sharing."
} >"${output_dir}/README.txt"

if command -v sha256sum >/dev/null 2>&1; then
  (
    cd "${output_dir}"
    find . -type f ! -name SHA256SUMS.txt -exec sha256sum {} \; | sort >SHA256SUMS.txt
  )
fi

output_parent="$(dirname "${output_dir}")"
output_name="$(basename "${output_dir}")"
tar -czf "${archive_path}" -C "${output_parent}" "${output_name}"

echo "Environment export directory: ${output_dir}"
echo "Compressed archive: ${archive_path}"
