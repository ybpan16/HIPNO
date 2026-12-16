#!/usr/bin/env bash
# Sourced by submit.sh and _run_job.sh. No automatic path discovery or fallback.
hipno_fail() { echo "[hipno-slurm] $*" >&2; exit 2; }
hipno_validate_settings() {
  local key value
  for key in HIPNO_ABLATION_HOST_DIR HIPNO_ABLATION_DATA_HOST HIPNO_ABLATION_MORPH_HOST HIPNO_ABLATION_IMAGE; do
    value="${!key:-}"
    [[ "$value" == /* ]] || hipno_fail "$key must be an explicit absolute host path."
    # Pyxis uses comma/colon delimiters; reject ambiguous mount paths.
    case "$value" in *','*|*':'*|*$'\n'*) hipno_fail "$key contains a mount delimiter or newline." ;; esac
  done
  [[ -d "$HIPNO_ABLATION_HOST_DIR" ]] || hipno_fail "Missing bundle: $HIPNO_ABLATION_HOST_DIR"
  [[ -d "$HIPNO_ABLATION_DATA_HOST" ]] || hipno_fail "Missing data root: $HIPNO_ABLATION_DATA_HOST"
  [[ -s "$HIPNO_ABLATION_MORPH_HOST" ]] || hipno_fail "Missing/nonempty morphology cache required: $HIPNO_ABLATION_MORPH_HOST"
  [[ -s "$HIPNO_ABLATION_IMAGE" ]] || hipno_fail "Missing/nonempty container image required: $HIPNO_ABLATION_IMAGE"
  HIPNO_ABLATION_HOST_DIR="$(cd "$HIPNO_ABLATION_HOST_DIR" && pwd -P)"
  [[ -s "$HIPNO_ABLATION_HOST_DIR/src/hipno/training/run_v9_ablation.py" ]] || hipno_fail "HOST_DIR must be the extracted hipno_ablation_followup directory."
  local rel
  for rel in materialized_vitaldb_kfold/meta/fold_000/training_meta.csv materialized_vitaldb_kfold/meta/fold_000/validation_meta.csv materialized_vitaldb_kfold/fold_000/materialized_windows_manifest.csv split_vitaldb_kfold/fold_0/selected_windows.csv; do
    [[ -s "$HIPNO_ABLATION_DATA_HOST/$rel" ]] || hipno_fail "Missing required input: $HIPNO_ABLATION_DATA_HOST/$rel"
  done
  HIPNO_ABLATION_MODE="${HIPNO_ABLATION_MODE:-train}"
  case "$HIPNO_ABLATION_MODE" in train|preflight) ;; *) hipno_fail "MODE must be train or preflight." ;; esac
  HIPNO_ABLATION_SEED="${HIPNO_ABLATION_SEED:-42}"
  [[ "$HIPNO_ABLATION_SEED" =~ ^(0|[1-9][0-9]{0,9})$ ]] || hipno_fail "SEED must be a nonnegative decimal integer."
  (( HIPNO_ABLATION_SEED <= 4294967295 )) || hipno_fail "SEED exceeds 2**32 - 1."
  HIPNO_PYTHON="${HIPNO_PYTHON:-python}"
  export HIPNO_ABLATION_HOST_DIR HIPNO_ABLATION_DATA_HOST HIPNO_ABLATION_MORPH_HOST HIPNO_ABLATION_IMAGE HIPNO_ABLATION_MODE HIPNO_ABLATION_SEED HIPNO_PYTHON
}
