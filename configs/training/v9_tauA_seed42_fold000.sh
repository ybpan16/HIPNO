#!/usr/bin/env bash
# Reconstructed configuration for the seed-42 v9-A run recorded in
# training_v9_tau_vitaldb_fold_000_20260711_082929.log.
#
# This file contains training configuration only. Machine paths and launch
# mechanics belong in scripts/training/run_v9_tau_vitaldb.sh.
#
# Epochs, stages, loss weights, alpha knots, loader settings, seed, grid,
# morphology path, and checkpoint naming tag are directly recorded or
# recoverable from that log. The original exported shell environment was not
# preserved.
# PINN_TAU_MORPH_INTERNAL_DETACH_REF, PINN_W_ABP_STATS, PINN_W_PRESSURE_AUX,
# PINN_W_PRIOR, and PINN_EVAL_BUFFER_SIZE were not printed as independent
# fields; they are pinned here to the checked-in v9-A defaults instead of being
# represented as log-verified values.

export PINN_TRAIN_MODE="standard"
export PINN_DT_UNITS="seconds"
export PINN_SKIP_FINAL_VIS="1"

export PINN_FOLD_INDEX="0"
export PINN_FOLD_DIR="fold_000"
export PINN_EVAL_SPLIT="validation"

export PINN_EPOCHS="140"
export PINN_MAX_STEPS="9000"
export PINN_WARMUP_STEPS="3000"
export PINN_PHASE_PRETRAIN_EPOCHS="8"
export PINN_WAVEFORM_END_EPOCH="60"
export PINN_PHYSICS_WARM_END_EPOCH="90"
export PINN_PHYSICS_END_EPOCH="120"
export PINN_GROUP_RAMP_EPOCHS="15"
export PINN_WK_DELTA_INITIAL_SCALE="0.02"
export PINN_WK_DELTA_FULL_EPOCH="120"
export PINN_DIRECT_ALPHA_PHYSICS_START="0.95"
export PINN_DIRECT_ALPHA_PHYSICS_WARM_END="0.80"
export PINN_DIRECT_ALPHA_PHYSICS_END="0.60"
export PINN_DIRECT_ALPHA_JOINT="0.45"
export PINN_DIRECT_ALPHA_JOINT_RAMP_EPOCHS="20"
export PINN_MILESTONE_EPOCHS="1"

export PINN_SEEDS="42"
export PINN_CHUNK_DURATION="10"
export PINN_GRID_POINTS="250"
export PINN_ENCODER_TEMPORAL_STRIDE="1"
export PINN_BATCH_SIZE="16"
export PINN_NUM_WORKERS="0"
export PINN_PREFETCH_FACTOR="1"
export PINN_PIN_MEMORY="0"
export PINN_BUFFER_SIZE="64"
export PINN_EVAL_BUFFER_SIZE="1"
export PINN_ARROW_USE_THREADS="0"

export PINN_LAMBDA_PHYS="0.20"
export PINN_LAMBDA_PARAM="0.05"
export PINN_LAMBDA_DISTILL="2.0"
export PINN_PDE_COLLOCATION_TIME="24"
export PINN_PDE_COLLOCATION_X="6"

export PINN_LAMBDA_CO="0.0"
export PINN_LAMBDA_CO_SUPERVISED="0.0"
export PINN_LAMBDA_CVP="0.0"
export PINN_LAMBDA_NIBP="0.03"
export PINN_NIBP_FULL_EPOCH="60"
export PINN_USE_NIBP_INPUT="1"
export PINN_REQUIRE_NIBP_INPUT_VALID="0"

export PINN_LAMBDA_TAU_DIA="1.0"
export PINN_TAU_DIA_START_EPOCH="60"
export PINN_TAU_DIA_FULL_EPOCH="90"
export PINN_EMIT_TAU_TARGETS="1"
export PINN_LAMBDA_TAU_MORPH="0.50"
export PINN_LAMBDA_TAU_MORPH_INTERNAL="0.0"
export PINN_TAU_MORPH_START_EPOCH="60"
export PINN_TAU_MORPH_FULL_EPOCH="90"
export PINN_TAU_MORPH_BETA="0.20"
export PINN_TAU_MORPH_INTERNAL_DETACH_REF="1"
export PINN_TAU_MORPH_SEGMENTS="${PROJECT_DIR}/cache/tau_morph/fold_000_training_M250.parquet"

export PINN_ROUTE_SLOW_WK_ROLLOUT="1"
export PINN_LAMBDA_PV_ANCHOR="0.10"
export PINN_PV_ANCHOR_MMHG="5.0"
export PINN_PV_ANCHOR_SIGMA="3.0"
export PINN_LAMBDA_QSCALE_GAUGE="0.10"
export PINN_W_ABP_STATS="6.5"
export PINN_W_PRESSURE_AUX="0.25"
export PINN_W_PRIOR="0.75"

export PINN_EMA_DECAY="0.995"
export PINN_USE_AMP="1"
export PINN_AMP_DTYPE="bfloat16"
export PINN_COMPILE="1"
export PINN_COMPILE_MODE="reduce-overhead"

export PINN_ARTIFACT_TAG="v9_A_nibp_fold_00_rerun_seed0"
