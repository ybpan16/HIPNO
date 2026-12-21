#!/usr/bin/env python3
"""Seed42 loss/curriculum ablations using the packaged training source.

No model implementation is copied. Strictly checked AST edits affect only the
requested ablation and checkpoint eligibility. Default mode only checks files.
C trains jointly from scratch WITHOUT distillation and is compared with B.
No external teacher checkpoint is accepted or needed.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

PROTOCOL = "seed42_original_source_ablations_v2_joint_no_distillation"
VARIANTS = ("no_direct_tau", "no_distillation", "joint_from_start")
REFERENCE_NAME = "run_seed_42_v9_A_nibp_fold_00_rerun_seed0_best.pt"
REFERENCE_SHA = "208fdcae913bf2dbaf5613c06ddb6d074e563ef5aecb94bd7dc6720b605f7f1a"
# SHA-256 values identify the packaged sources and path-cleaned reference checkpoint.
SOURCE_HASHES = {
    "src/hipno/models/training_v9_tauA.py": "17f0d7886ad5ae7bc1dc07219077fabda23c83f23361ac6a98f4f38d1d464ec5",
    "src/hipno/models/training_v9_core.py": "15c9158738dd4e7cd8a2dd79913fe5bc09bd84d1e9157835015a6b0d5112c835",
    "src/hipno/data/dataset_vitaldb4.py": "d69955f63d7c2304bddd4f48c633a6ba184e65d642b948eaedbd4b52b1ea6c73",
}
BASE_ENV = {
    "PINN_TRAIN_MODE": "standard", "PINN_DT_UNITS": "seconds",
    "PINN_SKIP_FINAL_VIS": "1", "PINN_FOLD_INDEX": "0", "PINN_FOLD_DIR": "fold_000",
    "PINN_EVAL_SPLIT": "validation", "PINN_SEEDS": "42",
    "PINN_EPOCHS": "140", "PINN_MAX_STEPS": "9000", "PINN_WARMUP_STEPS": "3000",
    "PINN_PHASE_PRETRAIN_EPOCHS": "8", "PINN_WAVEFORM_END_EPOCH": "60",
    "PINN_PHYSICS_WARM_END_EPOCH": "90", "PINN_PHYSICS_END_EPOCH": "120",
    "PINN_GROUP_RAMP_EPOCHS": "15",
    "PINN_WK_DELTA_INITIAL_SCALE": "0.02", "PINN_WK_DELTA_FULL_EPOCH": "120",
    "PINN_DIRECT_ALPHA_PHYSICS_START": "0.95", "PINN_DIRECT_ALPHA_PHYSICS_WARM_END": "0.80",
    "PINN_DIRECT_ALPHA_PHYSICS_END": "0.60", "PINN_DIRECT_ALPHA_JOINT": "0.45",
    "PINN_DIRECT_ALPHA_JOINT_RAMP_EPOCHS": "20", "PINN_MILESTONE_EPOCHS": "1",
    "PINN_CHUNK_DURATION": "10", "PINN_GRID_POINTS": "250",
    "PINN_ENCODER_TEMPORAL_STRIDE": "1", "PINN_BATCH_SIZE": "16",
    "PINN_NUM_WORKERS": "0", "PINN_PREFETCH_FACTOR": "1", "PINN_PIN_MEMORY": "0",
    "PINN_BUFFER_SIZE": "64", "PINN_EVAL_BUFFER_SIZE": "1",
    "PINN_ARROW_USE_THREADS": "0", "PINN_EVAL_MAX_STEPS": "500",
    "PINN_EVAL_EVERY_N_EPOCHS": "1",
    "PINN_LAMBDA_PHYS": "0.20", "PINN_LAMBDA_PARAM": "0.05",
    "PINN_LAMBDA_DISTILL": "2.0", "PINN_LAMBDA_NIBP": "0.03",
    "PINN_PDE_COLLOCATION_TIME": "24", "PINN_PDE_COLLOCATION_X": "6",
    "PINN_LAMBDA_CO": "0.0", "PINN_LAMBDA_CO_SUPERVISED": "0.0",
    "PINN_LAMBDA_CVP": "0.0", "PINN_NIBP_FULL_EPOCH": "60",
    "PINN_USE_NIBP_INPUT": "1", "PINN_REQUIRE_NIBP_INPUT_VALID": "0",
    "PINN_LAMBDA_TAU_DIA": "1.0", "PINN_TAU_DIA_START_EPOCH": "60",
    "PINN_TAU_DIA_FULL_EPOCH": "90", "PINN_EMIT_TAU_TARGETS": "1",
    "PINN_LAMBDA_TAU_MORPH": "0.50", "PINN_LAMBDA_TAU_MORPH_INTERNAL": "0.0",
    "PINN_TAU_MORPH_START_EPOCH": "60", "PINN_TAU_MORPH_FULL_EPOCH": "90",
    "PINN_TAU_MORPH_BETA": "0.20", "PINN_TAU_MORPH_INTERNAL_DETACH_REF": "1",
    "PINN_ROUTE_SLOW_WK_ROLLOUT": "1", "PINN_LAMBDA_PV_ANCHOR": "0.10",
    "PINN_PV_ANCHOR_MMHG": "5.0", "PINN_PV_ANCHOR_SIGMA": "3.0",
    "PINN_LAMBDA_QSCALE_GAUGE": "0.10", "PINN_W_ABP_STATS": "6.5",
    "PINN_W_PRESSURE_AUX": "0.25", "PINN_W_PRIOR": "0.75",
    "PINN_EMA_DECAY": "0.995", "PINN_USE_AMP": "1", "PINN_AMP_DTYPE": "bfloat16",
    "PINN_COMPILE": "1", "PINN_COMPILE_MODE": "reduce-overhead",
}
UNLOGGED_DEFAULTS = [
    "PINN_W_ABP_STATS", "PINN_W_PRESSURE_AUX", "PINN_W_PRIOR",
    "PINN_EVAL_BUFFER_SIZE", "PINN_TAU_MORPH_INTERNAL_DETACH_REF",
]

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

def config(variant, project, data, tag):
    require(variant in VARIANTS, "Unknown variant.")
    env = dict(BASE_ENV)
    if variant == "no_direct_tau":
        env["PINN_LAMBDA_TAU_DIA"] = "0.0"
    if variant in ("no_distillation", "joint_from_start"):
        env["PINN_LAMBDA_DISTILL"] = "0.0"
    env.update(
        PINN_DATA_ROOT=str(data / "materialized_vitaldb_kfold"),
        PINN_TRAINING_META_CSV=str(data / "materialized_vitaldb_kfold/meta/fold_000/training_meta.csv"),
        PINN_VALIDATION_META_CSV=str(data / "materialized_vitaldb_kfold/meta/fold_000/validation_meta.csv"),
        PINN_TAU_MORPH_SEGMENTS=str(project / "cache/tau_morph/fold_000_training_M250.parquet"),
        PINN_ARTIFACT_TAG=tag,
    )
    return env

def dump(node):
    return ast.dump(node, include_attributes=False)

def build_tree(source, variant):
    """Guard every changed expression. Unknown source structure stops execution."""
    require(variant in VARIANTS, "Unknown variant.")
    tree = ast.parse(source)
    original_classes = [dump(n) for n in tree.body if isinstance(n, ast.ClassDef)]
    edits = []
    def unique(nodes, label):
        require(len(nodes) == 1, f"Expected exactly one {label}, found {len(nodes)}.")
        return nodes[0]
    train = unique([n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "train_pinn_deeponet_v6_tau"], "training function")
    if variant == "no_direct_tau":
        condition = unique([n for n in ast.walk(tree) if isinstance(n, ast.If)
                            and ast.unparse(n.test) == "lambda_tau_dia <= 0.0"],
                           "positive direct-tau entry guard")
        condition.test = ast.copy_location(ast.parse("lambda_tau_dia < 0.0", mode="eval").body, condition.test)
        condition.body[0] = ast.copy_location(
            ast.parse('raise RuntimeError("Direct tau loss weight must be nonnegative.")').body[0],
            condition.body[0])
        edits.append("Permit exactly zero direct tau loss; negative weights still rejected.")
    if variant in ("no_direct_tau", "joint_from_start"):
        gate = unique([n for n in ast.walk(train) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "best_metric_eligible" for t in n.targets)
                       and ast.unparse(n.value) == "lambda_tau_dia_eff > 0.0"],
                      "tau best-checkpoint eligibility")
        gate.value = ast.copy_location(ast.parse("epoch >= 61", mode="eval").body, gate.value)
        edits.append("Select best validation tau only in blocks 61..140, matching original eligibility.")
        old_message = ("non-finite validation is skipped, and tau metrics are not eligible "
                       "until the supervised tau loss is active.")
        messages = [n for n in ast.walk(tree) if isinstance(n, ast.Constant)
                    and isinstance(n.value, str) and old_message in n.value]
        message = unique(messages, "checkpoint eligibility explanation")
        message.value = message.value.replace(
            old_message,
            "non-finite validation is skipped; best tau checkpoint selection is restricted to blocks 61..140.")
    if variant == "joint_from_start":
        functions = {
            "_curriculum_stage_v6": 'return "joint"',
            "_direct_alpha_for_epoch": "return float(joint_alpha)",
        }
        for name, body in functions.items():
            node = unique([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name], name)
            node.body = [ast.copy_location(ast.parse(body).body[0], node.body[0])]
            edits.append(name + ": " + body)
        # The original trainer computes a teacher even when its loss weight is
        # zero. C must skip both teacher capture and teacher forward entirely.
        capture = unique([n for n in ast.walk(train) if isinstance(n, ast.If)
                          and ast.unparse(n.test) == "teacher_model is None"
                          and any(isinstance(c, ast.Call)
                                  and ast.unparse(c.func) == "_make_waveform_teacher"
                                  for c in ast.walk(n))], "teacher capture")
        capture.test = ast.copy_location(
            ast.parse("teacher_model is None and lambda_distill > 0.0", mode="eval").body,
            capture.test)
        physics = unique([n for n in ast.walk(train) if isinstance(n, ast.If)
                          and any(isinstance(c, ast.Assign)
                                  and any(isinstance(t, ast.Name) and t.id == "L_distill" for t in c.targets)
                                  and isinstance(c.value, ast.Call)
                                  and ast.unparse(c.value.func) == "v9c.masked_mse"
                                  for c in n.body)], "physics block containing distillation")
        require(len(physics.body) >= 4
                and isinstance(physics.body[0], ast.If)
                and ast.unparse(physics.body[0].test) == "teacher_model is None"
                and isinstance(physics.body[1], ast.With)
                and isinstance(physics.body[2], ast.Assign)
                and ast.unparse(physics.body[2]) == "L_distill = v9c.masked_mse(y_hat_bt, y_teacher_bt, mask)",
                "Unexpected teacher-forward block; inspect original source.")
        guarded = ast.If(test=ast.parse("lambda_distill_eff > 0.0", mode="eval").body,
                         body=physics.body[:3], orelse=[])
        ast.copy_location(guarded, physics.body[0])
        physics.body[:3] = [guarded]
        edits.append("C disables teacher capture/forward at zero distillation weight; L_distill remains zero.")
        changes = {
            "wk_delta_scale": ("v9c._linear_ramp_between_epochs", "1.0"),
            "physics_ramp": ("v9c._post_recon_ramp", "1.0"),
            "lambda_nibp_eff": ("v9c._linear_ramp_between_epochs", "lambda_nibp"),
            "lambda_tau_dia_eff": ("v9c._linear_ramp_between_epochs", "lambda_tau_dia"),
            "lambda_tau_morph_eff": ("v9c._linear_ramp_between_epochs", "lambda_tau_morph"),
        }
        for name, (call, value) in changes.items():
            candidates = [n for n in ast.walk(train) if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
                          and any(isinstance(c, ast.Call) and ast.unparse(c.func) == call
                                  for c in ast.walk(n.value))]
            node = unique(candidates, name + " curriculum ramp")
            node.value = ast.copy_location(ast.parse(value, mode="eval").body, node.value)
            edits.append(name + " = " + value + " from block 1 (curriculum intervention).")
        # Replace misleading original staged-schedule messages, not computations.
        replacements = {
            "[training_v9_tau] Curriculum: ": "[ablation] Original boundary constants (overridden by joint_from_start): ",
            "[training_v9_tau] Direct alpha: ": "[ablation] Original alpha schedule constants (actual alpha is fixed 0.45): ",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for old, new in replacements.items():
                    node.value = node.value.replace(old, new)
    ast.fix_missing_locations(tree)
    require(original_classes == [dump(n) for n in tree.body if isinstance(n, ast.ClassDef)],
            "Model class changed unexpectedly.")
    if variant == "no_distillation":
        require(dump(tree) == dump(ast.parse(source)), "Distillation-only variant must not edit source AST.")
    return tree, edits

def equivalent(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    return a == b

def validate_reference(c):
    require(c.get("seed") == 42 and c.get("best_epoch") == 124, "Wrong full seed42 checkpoint.")
    require(c.get("best_model_metric") == "val_tau_log_mae", "Reference selection metric changed.")
    require(len(c["history"]["stage"]) == 140, "Reference budget changed.")
    require(c["history"]["stage"][:60] == ["phase"] * 8 + ["waveform"] * 52,
            "Reference early curriculum changed.")

def verify_history(history, reference, variant):
    require(len(history["stage"]) == 140, "Training did not complete all 140 blocks.")
    shared = ["lr", "co_sup_w", "cvp_w", "tau_morph_internal_w"]
    scheduled = ["stage", "direct_alpha", "wk_delta_scale", "wave_w", "phys_w",
                 "param_w", "distill_w", "nibp_w", "tau_dia_w", "tau_morph_w",
                 "pv_anchor_w", "qscale_gauge_w"]
    joint_values = dict(stage="joint", direct_alpha=.45, wk_delta_scale=1., wave_w=1.,
                        phys_w=.2, param_w=.05, distill_w=0., nibp_w=.03,
                        tau_dia_w=1., tau_morph_w=.5, pv_anchor_w=.1, qscale_gauge_w=.1)
    for key in shared + scheduled:
        want = reference[key]
        if variant == "joint_from_start" and key in joint_values:
            want = [joint_values[key]] * 140
        if (variant, key) in [("no_direct_tau", "tau_dia_w"), ("no_distillation", "distill_w")]:
            want = [0.] * 140
        require(equivalent(history.get(key), want), "Completed history violates protocol: " + key)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--data-root", type=Path, default=os.getenv("VITALDB_HOST_ROOT") or os.getenv("VITALDB_DATA_ROOT"))
    parser.add_argument("--mode", choices=["config", "check", "run"], default="check")
    args = parser.parse_args()
    project = args.project.resolve()
    data = (args.data_root or project / "data" / "vitaldb").resolve()
    job = os.getenv("SLURM_JOB_ID", "CHECK")
    run_variant = args.variant + ("_no_distillation" if args.variant == "joint_from_start" else "")
    tag = f"v9_A_nibp_fold_00_{run_variant}_seed42_job{job}"
    env = config(args.variant, project, data, tag)
    if args.mode == "config":
        print(json.dumps(dict(protocol=PROTOCOL, variant=args.variant, environment=env,
            joint_schedule=("all joint from block 1; alpha=.45; WK adaptation=1; distillation=0; other final loss weights"
                            if args.variant == "joint_from_start" else "original seed42 schedule"),
            external_teacher_required=False,
            comparison_variant="no_distillation" if args.variant == "joint_from_start" else "full",
            original_default_values_not_independently_logged=UNLOGGED_DEFAULTS), indent=2))
        return
    reference_path = project / "runs" / "full_seed_42" / REFERENCE_NAME
    for name, expected in SOURCE_HASHES.items():
        p = project / name
        require(p.is_file() and sha(p) == expected,
                "Packaged source missing or changed: " + str(p)
                + ". Do not overwrite original source; inspect the version difference.")
    require(reference_path.is_file() and sha(reference_path) == REFERENCE_SHA,
            "Packaged full seed42 reference checkpoint missing or changed.")
    source_path = project / "src/hipno/models/training_v9_tauA.py"
    tree, edits = build_tree(source_path.read_text(), args.variant)
    for field, expected_n in [("PINN_TRAINING_META_CSV", 616385), ("PINN_VALIDATION_META_CSV", 163978)]:
        p = Path(env[field])
        require(p.is_file(), "Missing complete metadata: " + str(p))
        with p.open() as f:
            n = sum(int(row["n_selected_windows"]) for row in csv.DictReader(f))
        require(n == expected_n, "Unexpected metadata window count: " + str(p))
    morph = Path(env["PINN_TAU_MORPH_SEGMENTS"])
    require(morph.is_file() and morph.stat().st_size > 0, "Original morphology cache missing.")
    print("PROTOCOL", PROTOCOL, "VARIANT", args.variant, "AST_EDITS", json.dumps(edits), flush=True)
    if args.mode == "check":
        print("CHECK PASSED: source hashes, complete metadata, morphology cache, AST structure. "
              "GPU and checkpoint metadata will be checked inside the training job.", flush=True)
        return
    require(job.isdecimal(), "Training requires a Slurm job ID; use --mode check otherwise.")
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA with BF16 is required.")
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    validate_reference(reference)
    for k in list(os.environ):
        if k.startswith("PINN_"):
            del os.environ[k]
    os.environ.update(env)
    os.environ.update(PROJECT_DIR=str(project), VITALDB_DATA_ROOT=str(data),
                      PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    os.chdir(project)
    sys.path.insert(0, str(project / "src"))
    prefix = "run_seed_42_" + tag
    require(not list((project / "runs").glob(prefix + "*.pt")), "Output checkpoint already exists.")
    out = project / "logs" / "ablation_runs" / tag
    require(not out.exists(), "Output audit directory already exists.")
    out.mkdir(parents=True)
    inputs = [reference_path, morph, Path(env["PINN_TRAINING_META_CSV"]),
              Path(env["PINN_VALIDATION_META_CSV"])]
    tracked_sources = [project / name for name in SOURCE_HASHES] + [Path(__file__).resolve()]
    audit = dict(protocol=PROTOCOL, status="running", variant=args.variant, environment=env,
        seed=42, steps=1260000, batch_size=16, best_selection=dict(metric="val_tau_log_mae", blocks=[61,140]),
        reference_sha256=REFERENCE_SHA, external_teacher=None,
        comparison_variant="no_distillation" if args.variant == "joint_from_start" else "full",
        distillation_enabled=float(env["PINN_LAMBDA_DISTILL"]) > 0, ast_edits=edits,
        executed_ast_sha256=hashlib.sha256(dump(tree).encode()).hexdigest(),
        sources=[dict(path=str(p), sha256=sha(p)) for p in tracked_sources],
        inputs=[dict(path=str(p), sha256=sha(p)) for p in inputs],
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)),
        limitations=["Historical full training environment was not completely preserved.",
                     "Source pins identify the packaged files, not the historical training files.",
                     "Several original-code defaults were not independently logged: " + ", ".join(UNLOGGED_DEFAULTS)],
        scientific_scope=("Curriculum comparison against B (no_distillation); both omit distillation; C starts fresh in joint."
                          if args.variant == "joint_from_start" else "Single loss removed; original schedule retained."))
    write_json(out / "run_manifest.json", audit)
    print("RUN_MANIFEST", str(out / "run_manifest.json"), flush=True)
    print("EFFECTIVE_CONFIG", json.dumps(env, sort_keys=True), flush=True)
    if args.variant == "joint_from_start":
        print("EFFECTIVE_CURRICULUM: joint blocks 1..140; alpha=.45; WK adaptation=1; "
              "distillation=0 and teacher disabled; other final joint weights from block 1; "
              "comparator=B/no_distillation; optimizer LR warmup retained; "
              "best selection blocks 61..140.", flush=True)
    started = time.monotonic()
    try:
        namespace = dict(__name__="__main__", __file__=str(source_path), __package__=None)
        sys.argv = [str(source_path)]
        exec(compile(tree, str(source_path), "exec"), namespace)
        final_path = project / "runs" / (prefix + ".pt")
        best_path = project / "runs" / (prefix + "_best.pt")
        require(final_path.is_file() and best_path.is_file(), "Final or best checkpoint was not written.")
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        require(best.get("seed") == 42 and best.get("best_model_metric") == "val_tau_log_mae",
                "Best checkpoint identity/selection rule changed.")
        require(61 <= best.get("best_epoch", -1) <= 140, "Best checkpoint outside common selection window.")
        verify_history(best["history"], reference["history"], args.variant)
        for item in audit["sources"] + audit["inputs"]:
            require(sha(item["path"]) == item["sha256"], "Source/input changed during training: " + item["path"])
        audit.update(status="complete", best_epoch=best["best_epoch"], best_val_score=best["best_val_score"],
                     outputs=[dict(path=str(p), sha256=sha(p)) for p in [final_path,best_path]])
        write_json(out / "run_manifest.json", audit)
        (out / "SUCCESS").write_text("Complete 140-block training; requested intervention and common schedules checked.\n")
    except BaseException as exc:
        audit.update(status="incomplete", error=str(exc))
        raise
    finally:
        audit["elapsed_seconds"] = round(time.monotonic()-started,3)
        write_json(out / "run_manifest.json", audit)

if __name__ == "__main__":
    main()
