#!/usr/bin/env python3
"""Repeat completed no-distillation job1590 with seed 6 or 7.

Reads the actual historical manifest and original source. No source is edited,
no teacher computation is removed, and no model is initialized from a checkpoint.
Check mode uses only the standard library and writes nothing.
"""
from __future__ import annotations
import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

SUPPORT = 'rebuttal_evaluation_20261001'
PROTOCOL = 'no_distillation_job1590_repeat_seeds6_7_v1'
OLD_PROTOCOL = 'seed42_original_source_ablations_v2_joint_no_distillation'
B_TAG = 'v9_A_nibp_fold_00_no_distillation_seed42_job1590'
B_BEST = 'runs/run_seed_42_' + B_TAG + '_best.pt'
B_MANIFEST = SUPPORT + '/ablation_runs/' + B_TAG + '/run_manifest.json'
PINS = {
    'training_v9_tauA.py': '046431f2e19f8ec2738d7bee27b5b41ad5d28b075c43c59498fa614537aa4929',
    'training_v9_core.py': 'acef2982229cf7764891c6ec3c9cf2536088640a04f40c3a93b057e5b3eb65ae',
    'dataset_vitaldb4.py': 'd69955f63d7c2304bddd4f48c633a6ba184e65d642b948eaedbd4b52b1ea6c73',
}
MILESTONES = sorted({1, 8, 9, 60, 61, 75, 90, 91, 120, 121, 140, *range(10, 141, 10)})
STAGES = ['phase'] * 8 + ['waveform'] * 52 + ['physics'] * 60 + ['joint'] * 20
PROFILES = ('lr', 'stage', 'direct_alpha', 'wk_delta_scale', 'wave_w', 'phys_w', 'param_w',
            'distill_w', 'nibp_w', 'co_sup_w', 'cvp_w', 'tau_dia_w', 'tau_morph_w',
            'tau_morph_internal_w', 'pv_anchor_w', 'qscale_gauge_w')
PATH_ENV = ('PINN_DATA_ROOT', 'PINN_TRAINING_META_CSV', 'PINN_VALIDATION_META_CSV', 'PINN_TAU_MORPH_SEGMENTS')
ALLOWED_CHANGES = {'PINN_SEEDS', 'PINN_ARTIFACT_TAG', 'PINN_MILESTONE_EPOCHS', *PATH_ENV}
REFERENCE_MINUTES = dict(phase=17.77, waveform=22.61, physics=39.53, joint=39.77)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.writing')
    with temporary.open('x') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    os.replace(temporary, path)


def below(path, root):
    return root.resolve() in path.resolve().parents


def remap(value, project, data):
    p = Path(value)
    roots = ((project, project), (data, data),
             (Path('/workspace/projects/pinn_abp'), project),
             (Path('/data/shared73/projects/yunbei/pinn_abp'), project),
             (Path('/data_73/vitaldb'), data), (Path('/data/shared73/datasets/vitaldb'), data))
    for prefix, target in roots:
        if p == prefix or prefix in p.parents:
            mapped = (target / p.relative_to(prefix)).resolve()
            require(mapped == target or below(mapped, target), 'Recorded path escapes its root: ' + str(p))
            return mapped
    raise ValueError('Unknown historical path; inspect instead of substituting: ' + str(p))


def check_records(records, project, data):
    require(isinstance(records, list) and records, 'Historical source/input records are missing')
    verified = {}
    for item in records:
        path = remap(item['path'], project, data)
        require(path.is_file() and path.stat().st_size > 0, 'Missing historical file: ' + str(path))
        digest = item['sha256']
        require(isinstance(digest, str) and re.fullmatch(r'[a-f0-9]{64}', digest), 'Invalid historical digest')
        require(sha(path) == digest, 'Historical content changed: ' + str(path))
        require(str(path) not in verified, 'Duplicate historical record: ' + str(path))
        verified[str(path)] = digest
    return verified


def literal_base_environment(driver):
    tree = ast.parse(driver.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'BASE_ENV' for t in n.targets)]
    require(len(nodes) == 1, 'Historical driver BASE_ENV is missing/ambiguous')
    return ast.literal_eval(nodes[0].value)


def plan(args):
    require(args.seed in (6, 7), 'Only the authorized seeds 6 and 7 are supported')
    project, root, data = (p.expanduser().resolve() for p in (args.project, args.pinn_root, args.data_root))
    require(all(p.is_dir() for p in (project, root, data)), 'Project, PINN and data roots must already exist')
    require(project != root and not below(project, root) and not below(root, project), 'Original project and PINN must be separate')
    manifest_path = project / B_MANIFEST
    old = read_json(manifest_path)
    require(old.get('protocol') == OLD_PROTOCOL and old.get('status') == 'complete'
            and old.get('variant') == 'no_distillation' and old.get('seed') == 42
            and old.get('best_epoch') == 128, 'Expected completed B/job1590 seed42 best128 manifest')
    require(old.get('steps') == 1260000 and old.get('batch_size') == 16, 'Historical training budget differs')
    require(old.get('ast_edits') == [] and old.get('distillation_enabled') is False
            and old.get('external_teacher') is None, 'Historical B is not the unmodified-source zero-distillation variant')
    sources = check_records(old['sources'], project, data)
    for name, expected in PINS.items():
        require(sources.get(str(project / name)) == expected, 'Historical scientific source differs: ' + name)
    driver = project / SUPPORT / 'run_seed42_ablation.py'
    require(str(driver) in sources, 'Historical training-driver provenance is missing')
    inputs = check_records(old['inputs'], project, data)
    best = project / B_BEST
    outputs = {str(remap(x['path'], project, data)): x['sha256'] for x in old.get('outputs', [])}
    require(str(best) in outputs and best.is_file() and sha(best) == outputs[str(best)], 'Actual B best checkpoint missing/changed')
    environment = old.get('environment')
    require(isinstance(environment, dict) and all(isinstance(k, str) and k.startswith('PINN_') and isinstance(v, str)
                                                for k, v in environment.items()), 'Invalid historical environment')
    expected = literal_base_environment(driver)
    expected['PINN_LAMBDA_DISTILL'] = '0.0'
    require(set(environment) == set(expected) | set(PATH_ENV) | {'PINN_ARTIFACT_TAG'}, 'Historical environment has unexpected/missing settings')
    for key, value in expected.items():
        require(environment[key] == value, 'Historical driver/environment mismatch: ' + key)
    require(environment['PINN_SEEDS'] == '42' and environment['PINN_EPOCHS'] == '140'
            and environment['PINN_MAX_STEPS'] == '9000' and environment['PINN_BATCH_SIZE'] == '16', 'Unexpected seed/budget')
    paths = {k: remap(environment[k], project, data) for k in PATH_ENV}
    require(paths['PINN_DATA_ROOT'] == data / 'materialized_vitaldb_kfold', 'Wrong materialized data root')
    require(paths['PINN_TAU_MORPH_SEGMENTS'] == project / 'cache/tau_morph/fold_000_training_M250.parquet', 'Wrong morphology cache')
    for key in PATH_ENV[1:]:
        require(str(paths[key]) in inputs, 'Historical input has no matching content record: ' + key)
    for split, count in (('training', 616385), ('validation', 163978)):
        path = paths['PINN_' + split.upper() + '_META_CSV']
        require(path == data / f'materialized_vitaldb_kfold/meta/fold_000/{split}_meta.csv', 'Wrong split metadata path')
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            require('n_selected_windows' in (reader.fieldnames or []), 'Metadata count column missing')
            counts = [int(row['n_selected_windows']) for row in reader]
        require(all(n >= 0 for n in counts) and sum(counts) == count, 'Incomplete metadata for ' + split)
    job = os.getenv('SLURM_JOB_ID', 'CHECK')
    tag = f'v9_A_nibp_fold_00_no_distillation_seed{args.seed}_job{job}'
    env = dict(environment)
    env.update({k: str(v) for k, v in paths.items()})
    env.update(PINN_SEEDS=str(args.seed), PINN_ARTIFACT_TAG=tag,
               PINN_MILESTONE_EPOCHS=','.join(map(str, MILESTONES)))
    differences = {k: {'historical': environment[k], 'new': v} for k, v in env.items() if environment[k] != v}
    require(set(differences) <= ALLOWED_CHANGES, 'An unapproved training setting changed')
    helper = project / SUPPORT / 'seed_evaluation_20261012.py'
    require(helper.is_file(), 'Original checkpoint verifier is missing')
    out = args.out.expanduser().resolve() if args.out else None
    if out:
        allowed = root / 'pinn_abp/rebuttal/runs/no_distillation' / f'seed_{args.seed}'
        require(below(out, allowed) and not out.exists(), 'Output must be a fresh job directory inside ' + str(allowed))
    tracked = {**sources, **inputs, str(manifest_path): sha(manifest_path), str(best): outputs[str(best)],
               str(helper): sha(helper), str(Path(__file__).resolve()): sha(__file__)}
    return dict(protocol=PROTOCOL, seed=args.seed, project=str(project), pinn_root=str(root), data_root=str(data),
                out=str(out) if out else None, tag=tag, environment=env, configuration_changes=differences,
                reference_manifest=str(manifest_path), reference_checkpoint=str(best), tracked_sha256=tracked,
                files_written=0, check_scope='File/source/input versions only; GPU and checkpoint contents are checked in the training job.',
                milestones=MILESTONES, scientific_source_edits=[], teacher_forward_retained=True,
                initializes_from_checkpoint=False,
                limitations=['Historical full seed42 launch was not completely preserved; the replication target is completed B/job1590.',
                             'Milestones contain weights/EMA/history, not optimizer/scheduler/RNG/teacher state; exact continuation is unavailable.',
                             'Best checkpoint is written after all 140 blocks. A 96-hour limit is a cap, not a completion guarantee.'])


def close_values(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close_values(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)
    return a == b


def check_checkpoint(checkpoint, seed, reference=None, best=False):
    require(isinstance(checkpoint, dict) and checkpoint.get('seed') == seed, 'Checkpoint seed differs')
    history = checkpoint.get('history', {})
    require(history.get('stage') == STAGES and len(history.get('loss', [])) == 140, 'Incomplete/different 140-block curriculum')
    require(all(math.isfinite(float(v)) for v in history['loss']), 'Nonfinite training loss history')
    require(close_values(history.get('distill_w'), [0.] * 140), 'Distillation was not zero throughout')
    for key in PROFILES:
        require(isinstance(history.get(key), list) and len(history[key]) == 140, 'Missing schedule history: ' + key)
        if reference is not None:
            require(close_values(history[key], reference['history'][key]), 'Schedule differs from actual B: ' + key)
    require(isinstance(checkpoint.get('model_state'), dict) and isinstance(checkpoint.get('ema_state'), dict), 'Model/EMA state missing')
    if best:
        require(checkpoint.get('best_model_metric') == 'val_tau_log_mae', 'Best selection metric differs')
        block = checkpoint.get('best_epoch')
        require(type(block) is int and 61 <= block <= 140, 'Best checkpoint lies outside blocks61..140')
        scores = history.get('val_tau_log_mae', [])
        require(len(scores) == 140, 'Validation score history missing')
        value = float(checkpoint.get('best_val_score', float('nan')))
        eligible = [float(v) for v in scores[60:] if math.isfinite(float(v))]
        require(eligible and math.isfinite(value) and close_values(value, float(scores[block - 1]))
                and close_values(value, min(eligible)), 'Best score is not the eligible validation minimum')


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def finite_state(value, torch):
    if isinstance(value, dict):
        return all(finite_state(v, torch) for v in value.values())
    if torch.is_tensor(value) and torch.is_floating_point(value):
        return bool(torch.isfinite(value).all())
    return True


def progress_payload(block, stage, times, elapsed):
    remaining = STAGES[block:]
    observed = {s: statistics.median(v) for s, v in times.items() if v}
    estimates = {s: observed.get(s, REFERENCE_MINUTES[s]) for s in set(remaining)}
    reference_hours = sum(estimates[s] for s in remaining) / 60
    measured_hours = sum(observed[s] for s in remaining) / 60 if all(s in observed for s in remaining) else None
    return dict(updated_utc=stamp(), completed_training_blocks=block, total_blocks=140, last_stage=stage,
                elapsed_hours=elapsed / 3600, progress_interval_median_minutes=observed,
                remaining_hours_from_observed_stages=measured_hours,
                remaining_hours_using_historical_missing_stages=reference_hours,
                remaining_days_using_historical_missing_stages=reference_hours / 24,
                stage_time_sources={s: ('this_run_observed_intervals' if s in observed else 'job1582_no_NIBP_sampled_median_reference_only') for s in estimates},
                hours_until_96h_from_training_start=max(0., 96 - elapsed / 3600), guaranteed_within_96_hours=False,
                note='Intervals include adjacent progress/validation overhead approximately. Historical missing-stage estimates use a different loss run; queue time is excluded. Completion and final best checkpoint are not guaranteed.')


def run(args):
    info = plan(args)
    job = os.getenv('SLURM_JOB_ID', '')
    require(job.isdecimal(), 'Run through sbatch; --mode check is read-only')
    out = Path(info['out']) if info['out'] else None
    require(out is not None and out.name == 'job' + job, 'Run needs --out ending in job<SLURM_JOB_ID>')
    root, project = Path(info['pinn_root']), Path(info['project'])
    for key in ('TMPDIR', 'MPLCONFIGDIR', 'XDG_CACHE_HOME'):
        require(os.environ.get(key) and below(Path(os.environ[key]), root), key + ' must be inside PINN')
    require(not any(os.environ.get(k) for k in ('CUDA_MPS_PIPE_DIRECTORY', 'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE')),
            'Whole-GPU runs must not inherit MPS client settings')
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            'Exactly one visible BF16-capable CUDA GPU is required')
    reference = torch.load(info['reference_checkpoint'], map_location='cpu', weights_only=True)
    check_checkpoint(reference, 42, best=True)
    require(reference['best_epoch'] == 128, 'Wrong B checkpoint best block')
    require(finite_state(reference['model_state'], torch) and finite_state(reference['ema_state'], torch), 'Nonfinite B reference weights')
    child_env = {k: v for k, v in os.environ.items() if not k.startswith('PINN_')}
    child_env.update(info['environment'])
    child_env.update(PYTHONPATH=str(project), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg',
                     PROJECT_DIR=str(out), VITALDB_DATA_ROOT=info['data_root'])
    out.mkdir(parents=True, exist_ok=False)
    info.update(status='running', started_utc=stamp(), files_written=None, working_directory=str(out),
                checkpoint_directory=str(out / 'runs'), training_source=str(project / 'training_v9_tauA.py'))
    del info['files_written']
    manifest = out / 'run_manifest.json'
    write_json(manifest, info)
    start = time.monotonic()
    previous, last_block = start, 0
    times = {s: [] for s in set(STAGES)}
    command = [sys.executable, '-u', '-B', str(project / 'training_v9_tauA.py')]
    print('TRAINING_LOG', out / 'training.log', flush=True)
    print('CHECKPOINTS', out / 'runs', flush=True)
    print('REFERENCE_B', info['reference_checkpoint'], flush=True)
    print('CONFIGURATION_CHANGES', json.dumps(info['configuration_changes']), flush=True)
    try:
        write_json(out / 'progress.json', progress_payload(0, 'starting', times, 0))
        with (out / 'training.log').open('x') as log:
            process = subprocess.Popen(command, cwd=out, env=child_env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in process.stdout:
                    log.write(line); log.flush()
                    print(line, end='', flush=True)
                    match = re.match(r'^Ep\s+(\d+)\s*\|\s*stage=(\w+)', line)
                    if match:
                        block, stage = int(match[1]), match[2]
                        now = time.monotonic()
                        require(block == last_block + 1 and stage == STAGES[block - 1], 'Unexpected training progress order/stage')
                        if block > 1:
                            times[stage].append((now - previous) / 60)
                        previous, last_block = now, block
                        write_json(out / 'progress.json', progress_payload(block, stage, times, now - start))
                code = process.wait()
                require(code == 0, 'Original trainer exited with code ' + str(code))
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
                raise
            finally:
                process.stdout.close()
        prefix = f'run_seed_{args.seed:02d}_{info["tag"]}'
        paths = [out / 'runs' / (prefix + suffix + '.pt') for suffix in ('', '_best')]
        for path in paths:
            require(path.is_file(), 'Final/best checkpoint missing: ' + str(path))
            c = torch.load(path, map_location='cpu', weights_only=True)
            check_checkpoint(c, args.seed, reference=reference, best=path == paths[1])
            require(finite_state(c['model_state'], torch) and finite_state(c['ema_state'], torch), 'Nonfinite checkpoint weights')
        sys.path.insert(0, str(project))
        verifier = module(project / SUPPORT / 'seed_evaluation_20261012.py', 'new_seed_original_checkpoint_verifier')
        strict = verifier.preflight(project, paths[1], args.seed)
        for name, digest in info['tracked_sha256'].items():
            require(sha(name) == digest, 'Historical source/input or adapter changed during training: ' + name)
        actual_milestones = [out / 'runs' / (prefix + f'_ep{n:03d}.pt') for n in MILESTONES]
        require(all(p.is_file() and p.stat().st_size for p in actual_milestones), 'A requested milestone is missing')
        info.update(status='complete', finished_utc=stamp(), elapsed_hours=(time.monotonic()-start)/3600,
                    best_epoch=strict['best_epoch'], checkpoint_validation=strict,
                    outputs=[{'path': str(p), 'sha256': sha(p)} for p in paths + actual_milestones])
        write_json(manifest, info)
        write_json(out / 'SUCCESS.json', {'protocol': PROTOCOL, 'seed': args.seed, 'completed_blocks': 140,
                   'best_epoch': strict['best_epoch'], 'finished_utc': stamp(), 'same_scientific_configuration_as_job1590_except_seed': True})
    except BaseException as exc:
        info.update(status='failed_or_interrupted', error=str(exc), finished_utc=stamp(), elapsed_hours=(time.monotonic()-start)/3600)
        write_json(manifest, info)
        write_json(out / 'FAILED.json', {'error': str(exc), 'exact_checkpoint_resume_available': False})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('check', 'run'), default='check')
    p.add_argument('--seed', choices=(6, 7), type=int, required=True)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--pinn-root', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    require(a.mode != 'run' or a.out is not None, 'Run requires an explicit --out')
    if a.mode == 'check':
        print(json.dumps(plan(a), indent=2, ensure_ascii=False, allow_nan=False))
    else:
        run(a)

if __name__ == '__main__':
    main()
