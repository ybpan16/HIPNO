#!/usr/bin/env python3
"""Tau/pressure and original CO A-E evaluation.

Legacy check/run reuse explicit complete exports. The resume entry can infer
missing splits from the same EMA checkpoint; it never trains or changes weights.
Original inputs are retained and new continuation outputs are confined to PINN.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SUPPORT = 'rebuttal_evaluation_20261001'
PROTOCOL = 'downstream_reuse_exports_20261013_v1'
EVALUATION_PROTOCOL = 'seed_tau_pressure_full_training_test_20261012_v1'
EHR_SHA256 = 'c87d61ceca53e7ec41c7ad58dda7683b3c872532af28b1b20ca254ee2225437c'
COHORT = {
    'training': dict(input=616385, pressure_windows=225058, pressure_patients=1478, tau_windows=122398, tau_patients=1427),
    'validation': dict(input=163978, pressure_windows=61974, pressure_patients=495, tau_windows=37888, tau_patients=474),
    'test': dict(input=165136, pressure_windows=59239, pressure_patients=498, tau_windows=34869, tau_patients=475),
}
CO_COHORT = {'train': (59286,361), 'validation': (16321,122), 'test': (15509,120)}
PROJECT_ALIASES = ('/workspace/projects/pinn_abp', '/data/shared73/projects/yunbei/pinn_abp')


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
    return h.hexdigest()


def read_json(path):
    require(path.is_file(), f'Missing JSON: {path}')
    return json.loads(path.read_text())


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def stamp(): return datetime.now(timezone.utc).isoformat()


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    require(spec is not None and spec.loader is not None,f'Cannot import: {path}')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def recorded_project_path(value,project):
    p=Path(value);actual=p.resolve()
    if project==actual or project in actual.parents:return actual
    for alias in PROJECT_ALIASES:
        prefix=Path(alias)
        if prefix in p.parents:return project/p.relative_to(prefix)
    raise ValueError(f'Recorded path is outside the known original project mounts: {value}')


def metadata(data_root,check_shards):
    result={}
    for split,expected in COHORT.items():
        path=data_root/'materialized_vitaldb_kfold/meta/fold_000'/f"{'testing' if split=='test' else split}_meta.csv"
        require(path.is_file(),f'Missing complete metadata: {path}')
        total=0
        with path.open(newline='') as f:
            reader=csv.DictReader(f)
            require({'parquet','fs','n_selected_windows','n_rows'}.issubset(reader.fieldnames or []),f'Wrong metadata columns: {path}')
            for row in reader:
                n=int(row['n_selected_windows']);require(n>=0,'Negative metadata window count');total+=n
                if check_shards:
                    shard=Path(row['parquet'])
                    require(shard.is_file() and shard.stat().st_size>0,f'Missing raw materialized shard: {shard}')
        require(total==expected['input'],f'{split}: input count {total}, expected {expected["input"]}')
        result[split]={'path':str(path),'sha256':sha(path),'input_windows':total}
    return result


def export_header_check(directory,split,digest,meta):
    for name in ('window_metrics.csv','patient_metrics.csv','summary.json'):
        require((directory/name).is_file() and (directory/name).stat().st_size>0,f'Missing/empty {split} export: {directory/name}')
    summary=read_json(directory/'summary.json');e=COHORT[split]
    fields={'checkpoint_sha256':digest,'checkpoint_state':'ema','meta_csv_sha256':meta['sha256'],
        'split':split,'nibp_mode':'valid_subset','abp_endpoint':'blend','dt_units':'seconds','max_steps':0,
        'batch_size':16,'require_tau_targets':True,'n_input_windows':e['input'],
        'n_windows':e['pressure_windows'],'n_patients':e['pressure_patients'],
        'n_excluded_invalid_nibp':e['input']-e['pressure_windows']}
    for k,v in fields.items():
        require(summary.get(k)==v,f'{split}: summary {k} is absent or differs. Existing exports need genuine checkpoint/meta hashes and runtime; do not manufacture them. File: {directory/"summary.json"}')
    require(summary.get('tau',{}).get('n')==e['tau_windows'],f'{split}: tau count differs')
    runtime={'device':'cuda','amp_enabled':True,'amp_dtype':'torch.bfloat16','grid_points':250,
        'chunk_duration':10.0,'nx':16,'hidden_dim':256,'latent_dim':64,'encoder_temporal_stride':1}
    for k,v in runtime.items():require(summary.get('runtime',{}).get(k)==v,f'{split}: runtime differs/missing: {k}')
    return summary


def check(args,check_shards=False):
    project=args.project.expanduser().resolve();base=args.evaluation_dir.expanduser().resolve()
    validation=args.validation_dir.expanduser().resolve();data=args.data_root.expanduser().resolve()
    require(project.is_dir(),f'Missing original project: {project}')
    require(project in base.parents and project in validation.parents,'Input exports must be inside the original project mount')
    required=['make_tau_bootstrap_report_tables.py',f'{SUPPORT}/evaluate_exports.py',
              f'{SUPPORT}/seed_evaluation_20261012.py',f'{SUPPORT}/downstream_tables_20261013.py',f'{SUPPORT}/prepare_downstream_20261013.py']
    if args.analysis in ('co','both'):required+=['attach_vitaldb_co_labels.py','co_calibration.py','make_co_calibration_abcde_table.py','dataset_vitaldb4.py']
    for name in required:require((project/name).is_file(),f'Missing program: {project/name}')
    manifest=read_json(base/'execution_manifest.json');audit=read_json(base/'checkpoint_audit.json')
    success=read_json(base/'SUCCESS.json')
    require(manifest.get('protocol')==EVALUATION_PROTOCOL and success.get('protocol')==EVALUATION_PROTOCOL,'Wrong/incomplete seed evaluation protocol')
    require(set(success.get('splits',[]))=={'test','training'},'Complete training/test are required')
    run_id=manifest.get('run_id');seed=manifest.get('seed')
    require(isinstance(run_id,str) and re.fullmatch(r'[A-Za-z0-9_-]+',run_id),'Invalid run id')
    require(type(seed) is int and seed>=0 and audit.get('seed')==seed,'Checkpoint and manifest seeds differ')
    digest=manifest.get('checkpoint_sha256')
    require(isinstance(digest,str) and re.fullmatch(r'[a-f0-9]{64}',digest),'Missing checkpoint SHA256')
    require(audit.get('checkpoint_sha256')==digest and audit.get('completed_blocks_in_history')==140 and audit.get('state')=='ema','Wrong/incomplete checkpoint audit')
    checkpoint=recorded_project_path(manifest['checkpoint'],project).resolve()
    require(project in checkpoint.parents,'Checkpoint resolves outside the original project mount')
    require(checkpoint.is_file() and sha(checkpoint)==digest,'Actual checkpoint bytes are absent or changed')
    sources=manifest.get('source_sha256',{})
    require('evaluate_v9_tau.py' in sources and 'v9a_inference.py' in sources and 'dataset_vitaldb4.py' in sources,'Missing original inference source hashes')
    for name,d in sources.items():
        p=project/name;require(project in p.resolve().parents,'Source path escapes original project')
        require(p.is_file() and sha(p)==d,f'Inference source changed since evaluation: {name}')
    meta=metadata(data,check_shards)
    dirs={'training':base/'inference/training','validation':validation,'test':base/'inference/test'}
    summaries={}
    for split,directory in dirs.items():
        summaries[split]=export_header_check(directory,split,digest,meta[split])
        recorded_checkpoint=recorded_project_path(summaries[split]['checkpoint'],project).resolve()
        require(recorded_checkpoint==checkpoint,f'{split}: checkpoint path differs')
        if split!='validation':
            require(manifest['metadata'][split]['sha256']==meta[split]['sha256'],'Metadata changed since inference')
            saved=read_json(base/f'export_audit_{split}.json')
            for file,key in [('window_metrics.csv','window_sha256'),('patient_metrics.csv','patient_sha256'),('summary.json','summary_sha256')]:
                require(saved.get(key)==sha(directory/file),f'{split}: completed export changed: {file}')
            require(read_json(base/f'SUCCESS_{split}.json').get('full_cohort') is True,f'{split}: no successful full export')
    ehr=None
    if args.analysis in ('co','both'):
        ehr=args.ehr_csv.expanduser().resolve() if args.ehr_csv else data/'vitaldb_patient_ehr.csv'
        require(data in ehr.parents or project in ehr.parents,'EHR path is outside mounted data/project')
        require(ehr.is_file(),f'Missing original EHR CSV: {ehr}; CO is not run without it')
        require(sha(ehr)==EHR_SHA256,'EHR differs from the verified original matched-HR A-E artifact. Resolve input version before claiming the same protocol')
    subset=args.patient_subset_csv.expanduser().resolve() if args.patient_subset_csv else None
    require(bool(subset)==bool(args.subset_rule),'Supply both exact original subset CSV and selection rule, or neither')
    require(subset is not None or args.subset_window_rule is None,'Window rule supplied without membership list')
    if subset:
        require(project in subset.parents and subset.is_file(),'Subset CSV must exist inside original project')
        with subset.open(newline='') as f:
            r=csv.DictReader(f);require(r.fieldnames==['subject_id'],'Exact membership CSV requires only subject_id')
            ids=[x['subject_id'].strip() for x in r]
        require(len(ids)==100 and len(set(ids))==100 and all(ids),'Exactly 100 distinct original patient IDs required')
        require(args.subset_window_rule=='all_eligible_test_windows','Unknown original window selection; no automatic interpretation')
    return {'protocol':PROTOCOL,'project':str(project),'base':str(base),'validation_dir':str(validation),
        'run_id':run_id,'seed':seed,'checkpoint':str(checkpoint),'checkpoint_sha256':digest,'metadata':meta,
        'window_csvs':{s:str(p/'window_metrics.csv') for s,p in dirs.items()},'export_directories':{s:str(p) for s,p in dirs.items()},
        'analysis':args.analysis,'ehr_csv':str(ehr) if ehr else None,'ehr_sha256':EHR_SHA256 if ehr else None,
        'bootstrap_seed':args.bootstrap_seed,'patient_subset_csv':str(subset) if subset else None,
        'subset_rule':args.subset_rule,'subset_window_rule':args.subset_window_rule,
        'training_protocol_verified':False,
        'limitations':['Checkpoint seed/history are verified; full training-protocol equivalence requires logs/configurations.',
            'Validation checkpoint, runtime, metadata and CSVs are checked; unrecorded historical source provenance is not reconstructed.',
            'No original 100-patient analysis is claimed without its exact list and original window rule.']}


def command_run(command,log):
    print('RUNNING',' '.join(map(str,command)),flush=True)
    with log.open('x') as stream:
        p=subprocess.Popen(list(map(str,command)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in p.stdout:print(line,end='',flush=True);stream.write(line);stream.flush()
            require(p.wait()==0,f'Stage failed; inspect {log}')
        finally:
            if p.poll() is None:p.terminate();p.wait()


def run(args):
    info=check(args,check_shards=args.analysis in ('co','both'));project=Path(info['project'])
    require(not args.out.exists(),f'Output exists; use a fresh job directory: {args.out}')
    require(project/SUPPORT in args.out.resolve().parents,'Output must be under the approved support directory')
    sys.path.insert(0,str(project))
    helper=load_module(project/SUPPORT/'seed_evaluation_20261012.py','downstream_original_export_checks')
    helper.COHORT=dict(COHORT)  # In-memory extension only; the original file remains unchanged.
    audits={};patients={}
    checkpoint_audit=read_json(Path(info['base'])/'checkpoint_audit.json')
    for split,d in info['export_directories'].items():
        audits[split],patients[split]=helper.verified_export(project,Path(d),split,checkpoint_audit,info['metadata'][split])
    for a in patients:
        for b in patients:
            if a<b:require(patients[a].isdisjoint(patients[b]),f'Patient leakage across {a}/{b}')
    if args.patient_subset_csv:
        import pandas as pd
        tables=load_module(project/SUPPORT/'downstream_tables_20261013.py','downstream_table_preflight')
        stats,_=tables.modules(project)
        test=stats.load_run({'id':'subset_check','split':'test','window_csv':info['window_csvs']['test']},project)['df']
        valid=stats.boolean(test.tau_valid_eval,'tau_valid_eval');ids=pd.read_csv(info['patient_subset_csv'],dtype='string').subject_id
        require(set(ids).issubset(set(test.loc[valid].subject_id)),'100-patient list contains noneligible test patients')
    tracked=[Path(info['checkpoint'])]
    for d in info['export_directories'].values():tracked.extend(Path(d)/n for n in ('window_metrics.csv','patient_metrics.csv','summary.json'))
    tracked.extend(Path(m['path']) for m in info['metadata'].values())
    tracked.extend(project/n for n in ['attach_vitaldb_co_labels.py','co_calibration.py','make_co_calibration_abcde_table.py','dataset_vitaldb4.py',
        'make_tau_bootstrap_report_tables.py',f'{SUPPORT}/evaluate_exports.py',f'{SUPPORT}/seed_evaluation_20261012.py',
        f'{SUPPORT}/downstream_tables_20261013.py',f'{SUPPORT}/prepare_downstream_20261013.py'] if (project/n).is_file())
    if info['ehr_csv']:tracked.append(Path(info['ehr_csv']))
    if info['patient_subset_csv']:tracked.append(Path(info['patient_subset_csv']))
    tracked.extend(project/name for name in read_json(Path(info['base'])/'execution_manifest.json')['source_sha256'])
    if (project/SUPPORT/'run_downstream_20261013.sbatch').is_file():tracked.append(project/SUPPORT/'run_downstream_20261013.sbatch')
    original_hashes={str(p):sha(p) for p in tracked}
    args.out.mkdir(parents=True,exist_ok=False)
    import importlib.metadata
    software={'python':sys.version,**{name:importlib.metadata.version(name) for name in ('numpy','pandas','scipy','scikit-learn')}}
    info.update(started_utc=stamp(),software=software,exports_verified=audits,input_and_source_sha256=original_hashes,
                no_neural_inference=True,no_training=True,no_validation_generation=True)
    write_json(args.out/'execution_manifest.json',info)
    table_input=dict(info);table_input['co_dir']=str(args.out/'co_calibration')
    input_manifest=args.out/'table_inputs.json';write_json(input_manifest,table_input)
    finished=[]
    try:
        if args.analysis in ('tau','both'):
            command_run([sys.executable,'-u','-B',project/SUPPORT/'downstream_tables_20261013.py',
                '--project',project,'--input-manifest',input_manifest,'--out',args.out/'tau_tables','--kind','tau'],args.out/'tau_tables.log')
            finished.append('tau_tables');write_json(args.out/'SUCCESS_tau.json',{'finished_utc':stamp(),'full_replicates':5000,'original_100_replicates':2000,'original_100_computed':bool(info['patient_subset_csv'])})
        if args.analysis in ('co','both'):
            labels=args.out/'co_labels';labels.mkdir()
            for split in COHORT:
                command_run([sys.executable,'-u','-B',project/'attach_vitaldb_co_labels.py',
                    '--window_csv',info['window_csvs'][split],'--meta_csv',info['metadata'][split]['path'],
                    '--checkpoint_path',info['checkpoint'],'--out_csv',labels/f'{split}.csv',
                    '--min_co_l_min','1','--max_co_l_min','15','--arrow_use_threads','0'],args.out/f'co_attach_{split}.log')
            command_run([sys.executable,'-u','-B',project/'co_calibration.py','--train_csv',labels/'training.csv',
                '--eval_csv',f'validation={labels/"validation.csv"}','--eval_csv',f'test={labels/"test.csv"}',
                '--ehr_csv',info['ehr_csv'],'--device_column','co_label_source','--alphas','0,0.001,0.01,0.1,1,10,100',
                '--huber_alphas','0.001,0.01,0.1,1,10,100','--huber_epsilons','1.35,1.5,2.0','--cv_folds','5',
                '--min_train_rows','50','--min_eval_rows','20','--min_co_l_min','1','--max_co_l_min','15',
                '--co_subgroup_edges','4,8','--out_dir',args.out/'co_calibration'],args.out/'co_calibration.log')
            summary=read_json(args.out/'co_calibration/summary.json')
            for split,(n,p) in CO_COHORT.items():
                count=summary['shared_cohort']['split_counts'][split]
                require((count['n_rows'],count['n_subjects'])==(n,p),f'CO cohort changed: {split}: {count}')
            command_run([sys.executable,'-u','-B',project/'make_co_calibration_abcde_table.py',
                '--metrics_csv',args.out/'co_calibration/metrics_long.csv','--out_dir',args.out/'co_original_tables'],args.out/'co_original_tables.log')
            command_run([sys.executable,'-u','-B',project/SUPPORT/'downstream_tables_20261013.py','--project',project,
                '--input-manifest',input_manifest,'--out',args.out/'co_tables','--kind','co'],args.out/'co_tables.log')
            finished.append('co_calibration_and_tables');write_json(args.out/'SUCCESS_co.json',{'finished_utc':stamp(),'bootstrap_replicates':2000,'recipe':'paper_co_abcde_v1'})
        for p,d in original_hashes.items():require(sha(p)==d,f'Input/source changed during postprocessing: {p}')
        write_json(args.out/'SUCCESS.json',{'protocol':PROTOCOL,'finished_utc':stamp(),'stages':finished})
        print('COMPLETE',args.out,flush=True)
    except Exception as exc:
        write_json(args.out/'FAILED.json',{'time_utc':stamp(),'error':str(exc),'completed_stages':finished,'partial_outputs_are_not_final':True})
        raise


def inventory(args):
    roots=[p.expanduser().resolve() for p in args.root];results=[];visited=0
    skip={'.git','__pycache__','cache','containers','node_modules','.venv','venv','.codex','.agents'}
    for root in roots:
        require(root.is_dir(),f'Missing inventory root: {root}')
        for directory,children,files in os.walk(root,followlinks=False):
            parent=Path(directory);depth=len(parent.relative_to(root).parts)
            children[:]=sorted(x for x in children if x not in skip and depth<args.max_depth)
            for name in sorted(files):
                visited+=1;require(visited<=args.max_files,'Inventory limit reached; narrow the root. Inventory is incomplete')
                path=parent/name
                if name=='summary.json' and 'validation' in path.parts:
                    try:
                        s=read_json(path)
                        if 'checkpoint' in s:
                            results.append({'kind':'validation_export','directory':str(parent),'checkpoint':s.get('checkpoint'),
                                'checkpoint_sha256':s.get('checkpoint_sha256'),'n_windows':s.get('n_windows'),
                                'n_patients':s.get('n_patients'),'max_steps':s.get('max_steps'),'runtime_recorded':'runtime' in s})
                    except (OSError,ValueError) as e:results.append({'path':str(path),'read_error':str(e)})
                candidate=re.search(r'100|subset|membership|patient[_-]?ids|cohort',name,re.I)
                if path.suffix.lower()=='.json' and (candidate or name.endswith('manifest.json')) and path.stat().st_size<=1048576:
                    try:
                        def membership_lists(value,location=''):
                            if isinstance(value,dict):
                                for key,item in value.items():
                                    if key.lower() in {'subject_ids','patient_ids','patients','subjects','membership'} and isinstance(item,list):
                                        if len(item)==100 and all(isinstance(v,(str,int)) for v in item) and len(set(map(str,item)))==100:
                                            yield location+'.'+key
                                    yield from membership_lists(item,location+'.'+key)
                            elif isinstance(value,list):
                                for i,item in enumerate(value):
                                    if isinstance(item,(dict,list)):yield from membership_lists(item,location+'['+str(i)+']')
                        for field in membership_lists(read_json(path)):
                            results.append({'kind':'candidate_100_membership_json','path':str(path),'field':field,'sha256':sha(path),'historical_identity_verified':False})
                    except (OSError,ValueError) as e:results.append({'path':str(path),'read_error':str(e)})
                if candidate and path.suffix.lower()=='.csv':
                    try:
                        with path.open(newline='') as f:
                            reader=csv.DictReader(f)
                            if 'subject_id' not in (reader.fieldnames or []):continue
                            rows=[]
                            for i,row in enumerate(reader):
                                if i==101:break
                                rows.append(row['subject_id'])
                        if len(rows)==100 and len(set(rows))==100:
                            results.append({'kind':'candidate_100_membership','path':str(path),'columns':reader.fieldnames,
                                            'sha256':sha(path),'historical_identity_verified':False})
                    except (OSError,ValueError) as e:results.append({'path':str(path),'read_error':str(e)})
    print(json.dumps({'roots':list(map(str,roots)),'files_examined':visited,'findings':results,'files_written':0,
        'warning':'Candidates are not proof of the original 100-patient cohort. No new list is selected. Symlinked/excluded/deeper directories are not traversed.'},indent=2))


# Continuation entry: original scientific sources remain in --project; all new
# artifacts belong to --pinn-root. Legacy entry points above are retained.
RESUME_PROTOCOL = 'hipno_missing_splits_downstream_v1'
TABLE_PROGRAM_SHA256 = '496b17c23e2027fd6acc17ea06cc42a5ca64dbfa816593c70d9e2413439eb837'
INFERENCE_FILES = ('evaluate_v9_tau.py', 'v9a_inference.py', 'training_v9_tauA.py',
                   'training_v9_core.py', 'dataset_vitaldb4.py')
RESUME_SPECS = {
    'full_seed42': (42, 'runs/run_seed_42_v9_A_nibp_fold_00_rerun_seed0_best.pt', 'full_seed42_job1594', 'full'),
    'no_direct_tau_seed42': (42, 'runs/run_seed_42_v9_A_nibp_fold_00_no_direct_tau_seed42_job1591_best.pt', 'no_direct_tau_seed42_job1598', None),
    'no_distillation_seed42': (42, 'runs/run_seed_42_v9_A_nibp_fold_00_no_distillation_seed42_job1590_best.pt', 'no_distillation_seed42_job1599', None),
    'no_nibp_loss_seed42': (42, 'runs/run_seed_42_v9_A_nibp_fold_00_no_nibp_loss_job1582_best.pt', 'no_nibp_loss_seed42_job1600', 'no_nibp'),
}
for _seed, _job in enumerate((1578, 1579, 1580, 1581, 1593, 1577)):
    RESUME_SPECS[f'full_seed{_seed}'] = (_seed,
        f'hipno_ablation/ablation_outputs/full/seed_{_seed}/slurm_{_job}_{_seed}/runs/run_seed_{_seed:02d}_v9_A_fold000_full_best.pt',
        f'full_seed{_seed}_job{1595+_seed}' if _seed < 3 else None, None)


def inside(path, root):
    return root.resolve() in path.resolve().parents


def source_check(project, mapping, required=INFERENCE_FILES):
    require(all(name in mapping for name in required), 'Missing recorded inference source versions')
    for name, digest in mapping.items():
        p = project / name
        require(inside(p, project) and p.is_file(), f'Missing/outside original source: {name}')
        require(sha(p) == digest, f'Original source changed since inference: {name}. No source replacement or fallback is performed.')


def saved_export(directory, split, digest, meta, saved):
    summary = export_header_check(directory, split, digest, meta)
    for filename, key in (('window_metrics.csv', 'window_sha256'),
                          ('patient_metrics.csv', 'patient_sha256'), ('summary.json', 'summary_sha256')):
        if key == 'patient_sha256' and saved.get('patient_hash_not_recorded'):
            continue  # Job1588 did not record this hash; row means are checked in the job.
        require(saved.get(key) == sha(directory / filename), f'{split}: saved export changed: {directory/filename}')
    return summary


def resume_plan(args):
    project = args.project.expanduser().resolve()
    root = args.pinn_root.expanduser().resolve()
    require(project.is_dir() and root.is_dir(), 'Original project and PINN root must already exist')
    require(project != root and not inside(root, project) and not inside(project, root),
            'Original project and PINN must be separate roots')
    seed, relative, old_name, validation_slot = RESUME_SPECS[args.run_key]
    checkpoint = project / relative
    require(inside(checkpoint, project) and checkpoint.is_file(), f'Missing original checkpoint: {checkpoint}')
    digest = sha(checkpoint)
    required = [*INFERENCE_FILES, f'{SUPPORT}/seed_evaluation_20261012.py',
                f'{SUPPORT}/evaluate_exports.py', 'make_tau_bootstrap_report_tables.py']
    if args.stage != 'inference' and args.analysis in ('tau', 'both'):
        required += ['make_tau_consistency_validation.py']
    if args.stage != 'inference' and args.analysis in ('co', 'both'):
        required += ['attach_vitaldb_co_labels.py', 'co_calibration.py', 'make_co_calibration_abcde_table.py']
    for name in required:
        require((project/name).is_file() and inside(project/name, project), f'Missing/outside original program: {name}')
    companion = Path(__file__).resolve().with_name('downstream_tables_20261013.py')
    require(companion.is_file(), f'Missing unchanged table program beside this helper: {companion}')
    require(sha(companion) == TABLE_PROGRAM_SHA256, 'The uploaded table program differs from the reviewed version')
    meta = metadata(args.data_root.expanduser().resolve(), False)
    exports, verified = {}, {}
    evidence, notes = [], []
    if old_name:
        base = project / SUPPORT / 'seed_tau_pressure_20261012' / old_name
        require(inside(base, project), 'Historical evaluation resolves outside original project')
        if (base/'SUCCESS.json').is_file():
            m = read_json(base/'execution_manifest.json'); a = read_json(base/'checkpoint_audit.json')
            s = read_json(base/'SUCCESS.json')
            require(m.get('protocol') == EVALUATION_PROTOCOL and s.get('protocol') == EVALUATION_PROTOCOL,
                    f'Unexpected historical evaluation protocol: {base}')
            require(set(s.get('splits', [])) == {'training', 'test'}, 'Historical complete flag lacks splits')
            require(m.get('seed') == a.get('seed') == seed and m.get('checkpoint_sha256') == a.get('checkpoint_sha256') == digest,
                    'Historical evaluation checkpoint/seed differs')
            require(a.get('state') == 'ema' and a.get('completed_blocks_in_history') == 140, 'Historical checkpoint audit differs')
            require(recorded_project_path(m['checkpoint'], project).resolve() == checkpoint.resolve(), 'Historical checkpoint path differs')
            source_check(project, m.get('source_sha256', {}))
            for split in ('test', 'training'):
                d = base/'inference'/split
                require(m['metadata'][split]['sha256'] == meta[split]['sha256'], 'Historical metadata changed')
                require(read_json(base/f'SUCCESS_{split}.json').get('full_cohort') is True, 'Historical split not complete')
                saved = read_json(base/f'export_audit_{split}.json')
                saved_export(d, split, digest, meta[split], saved)
                exports[split] = str(d); verified[split] = saved
            evidence.extend([base/'execution_manifest.json', base/'checkpoint_audit.json', base/'SUCCESS.json'])
        elif base.exists():
            # Incomplete runs are never promoted to complete from file names.
            for split in COHORT:
                d = base/'inference'/split
                require(not any((d/f).exists() for f in ('window_metrics.csv','patient_metrics.csv','summary.json')),
                        f'Incomplete historical run contains exports requiring review: {d}')
            notes.append(f'No completed inference exports in {base}; planned fresh missing splits.')
    if validation_slot:
        base = project/SUPPORT/'validation_test_nibp_job1588'/'validation'
        require(inside(base, project), 'Validation candidate resolves outside original project')
        d = base/'inference'/validation_slot
        if d.exists():
            audit = read_json(base/'audit.json')
            require(audit.get('protocol') == 'nibp_loss_validation_test_v2' and audit.get('status') == 'complete',
                    'Job1588 validation audit not complete/expected')
            item = audit['checkpoint_info'][validation_slot]
            require(item['sha256'] == digest and item['seed'] == seed, 'Job1588 validation checkpoint differs')
            require(recorded_project_path(item['path'], project).resolve() == checkpoint.resolve(), 'Job1588 weight path differs')
            require(audit['meta']['sha256'] == meta['validation']['sha256'], 'Job1588 validation metadata changed')
            sources = {str(recorded_project_path(x['path'],project).relative_to(project)): x['sha256'] for x in audit['source']}
            source_check(project, {k:sources[k] for k in INFERENCE_FILES if k in sources})
            item = audit['exports'][validation_slot]
            require(recorded_project_path(item['csv'], project).resolve() == (d/'window_metrics.csv').resolve(), 'Validation CSV path differs')
            require(recorded_project_path(item['summary'], project).resolve() == (d/'summary.json').resolve(), 'Validation summary path differs')
            saved = {'window_sha256':item['csv_sha256'], 'summary_sha256':item['summary_sha256'], 'patient_hash_not_recorded':True}
            saved_export(d, 'validation', digest, meta['validation'], saved)
            exports['validation'] = str(d); verified['validation'] = saved
            evidence.append(base/'audit.json')
    if args.reuse_dir:
        previous = args.reuse_dir.expanduser().resolve()
        require(inside(previous, root/'pinn_abp/rebuttal/results/seed_evaluation'), 'Reuse directory must be under PINN seed_evaluation results')
        m = read_json(previous/'execution_manifest.json')
        require(m.get('protocol') == RESUME_PROTOCOL and m.get('run_id') == args.run_key and m.get('seed') == seed and m.get('checkpoint_sha256') == digest,
                'Continuation manifest belongs to another run/checkpoint/protocol')
        previous_audit = read_json(previous/'checkpoint_audit.json')
        require(previous_audit.get('seed') == seed and previous_audit.get('checkpoint_sha256') == digest
                and previous_audit.get('state') == 'ema' and previous_audit.get('completed_blocks_in_history') == 140,
                'Continuation checkpoint audit differs or is incomplete')
        source_check(project, m.get('source_sha256', {}))
        for split, directory in m.get('export_directories', {}).items():
            require(split in COHORT, 'Unknown split in continuation')
            raw = Path(directory)
            d = raw.resolve() if inside(raw, root/'pinn_abp/rebuttal/results/seed_evaluation') else recorded_project_path(directory, project).resolve()
            require(inside(d, project) or inside(d, root/'pinn_abp/rebuttal/results/seed_evaluation'), 'Continuation export escapes known roots')
            saved = read_json(previous/f'export_audit_{split}.json')
            saved_export(d, split, digest, meta[split], saved)
            if split in exports:
                require(sha(Path(exports[split])/'window_metrics.csv') == sha(d/'window_metrics.csv'),
                        f'Two different existing exports for {split}; explicit review required')
            exports[split] = str(d); verified[split] = saved
        evidence.append(previous/'execution_manifest.json')
    for split, directory in exports.items():
        summary = read_json(Path(directory)/'summary.json')
        require(recorded_project_path(summary['checkpoint'], project).resolve() == checkpoint.resolve(), f'{split}: wrong recorded checkpoint')
    missing = [s for s in ('test', 'validation', 'training') if s not in exports]
    if args.stage == 'test':
        require(args.analysis == 'tau', 'Test-only audit requires --mode tau; CO calibration needs all three splits')
        require('test' in exports, 'Test-only audit requires an existing verified test export')
    if args.stage == 'analysis':
        require(not missing, f'Analysis needs missing splits {missing}. Run inference first, then pass its job directory with --reuse-dir.')
    ehr = None
    if args.stage != 'inference' and args.analysis in ('co','both'):
        ehr = args.data_root.expanduser().resolve()/'vitaldb_patient_ehr.csv'
        require(ehr.is_file() and sha(ehr) == EHR_SHA256, 'Original EHR missing or different; CO cannot proceed')
        require('paper_co_abcde_v1' in (project/'co_calibration.py').read_text(), 'Original CO A-E protocol not found')
    return dict(protocol=RESUME_PROTOCOL, run_id=args.run_key, seed=seed, project=str(project), pinn_root=str(root),
        checkpoint=str(checkpoint), checkpoint_sha256=digest, data_root=str(args.data_root.expanduser().resolve()), metadata=meta, export_directories=exports,
        saved_export_audits=verified, missing_splits=missing, planned_inference_splits=[] if args.stage=='test' else missing, stage=args.stage, analysis=args.analysis,
        ehr_csv=str(ehr) if ehr else None, bootstrap_seed=args.bootstrap_seed,
        source_sha256={n:sha(project/n) for n in required},
        entry_sha256={str(p):sha(p) for p in (Path(__file__).resolve(), companion)}, evidence_sha256={str(p):sha(p) for p in evidence},
        notes=notes, files_written=0, training_protocol_verified=False,
        limitation='File/provenance check only; weights and per-row exports are verified inside Slurm. Same training configuration across seeds is not established.')


def inference_command(project, checkpoint, meta, split, out):
    return [sys.executable,'-u','-B',project/'evaluate_v9_tau.py','--ckpt',checkpoint,
        '--meta_csv',meta['path'],'--split',split,'--state','ema','--out_dir',out,
        '--device','cuda','--batch_size','16','--num_workers','0','--max_steps','0',
        '--dt_units','seconds','--grid_points','250','--chunk_duration','10','--nx','16',
        '--hidden_dim','256','--latent_dim','64','--encoder_temporal_stride','1',
        '--abp_endpoint','blend','--nibp_mode','valid_subset','--require_tau_targets','1',
        '--amp','1','--arrow_use_threads','0']


def verified_full42_test(info, project, helper, out):
    """Verify the same full42 test before any B-minus-full paired statistics."""
    from types import SimpleNamespace
    options=SimpleNamespace(project=project,pinn_root=Path(info['pinn_root']),
        data_root=Path(info['data_root']),run_key='full_seed42',stage='inference',
        analysis='tau',reuse_dir=None,bootstrap_seed=info['bootstrap_seed'])
    reference=resume_plan(options)
    require('test' in reference['export_directories'], 'Full seed42 has no verified test export for the paired B comparison')
    checkpoint=Path(reference['checkpoint'])
    audit=helper.preflight(project,checkpoint,42)
    require(audit['checkpoint_sha256']==reference['checkpoint_sha256'], 'Full42 checkpoint changed during paired preflight')
    ablation_audit=read_json(out/'checkpoint_audit.json')
    expected_stages={'phase':8,'waveform':52,'physics':60,'joint':20}
    require(ablation_audit.get('stage_counts')==audit.get('stage_counts')==expected_stages,
            'B/full42 checkpoint curriculum counts differ')
    b_weights=ablation_audit.get('loss_weights_in_history',{})
    f_weights=audit.get('loss_weights_in_history',{})
    b_distill=b_weights.get('distill_w',{})
    require(b_distill.get('minimum')==b_distill.get('maximum')==0 and b_distill.get('nonzero_blocks')==0,
            'No-distillation checkpoint contains nonzero or missing distillation weights')
    require(f_weights.get('distill_w',{}).get('maximum',0)>0,
            'Full42 reference has no positive distillation weight')
    for name in ('nibp_w','tau_dia_w','tau_morph_w'):
        digest=b_weights.get(name,{}).get('profile_sha256')
        require(digest and digest==f_weights.get(name,{}).get('profile_sha256'),
                'B/full42 recorded loss schedule differs: '+name)
    directory=Path(reference['export_directories']['test'])
    exports,_=helper.verified_export(project,directory,'test',audit,reference['metadata']['test'])
    evidence=dict(checkpoint=str(checkpoint),checkpoint_sha256=reference['checkpoint_sha256'],
        export_directory=str(directory),exports=exports,source_sha256=reference['source_sha256'],
        direction='no_distillation_seed42 minus full_seed42',
        recorded_loss_profiles_checked=['distill_w','nibp_w','tau_dia_w','tau_morph_w'],
        scope='Fixed saved test predictions; EMA and full cohorts verified. No test-based model selection.')
    write_json(out/'reference_full_seed42_test.json',evidence)
    info['paired_test_reference']=evidence
    return dict(id='full_seed42_test',seed=42,split='test',window_csv=str(directory/'window_metrics.csv'),
        training_protocol_verified=False,cohort_label='Full seed42 reference for paired test comparison')


def continuation_analysis(info, project, out, helper):
    windows = {s:str(Path(d)/'window_metrics.csv') for s,d in info['export_directories'].items() if info['stage']!='test' or s=='test'}
    table_script = Path(__file__).resolve().with_name('downstream_tables_20261013.py')
    inputs = {**info, 'window_csvs':windows, 'co_dir':str(out/'co_calibration'), 'patient_subset_csv':None, 'subset_rule':None}
    manifest = out/'table_inputs.json'; write_json(manifest, inputs)
    if info['analysis'] in ('tau','both'):
        # The original statistics engine reports pressure and tau with explicitly named estimands.
        runs = {'runs':[dict(id=info['run_id']+'_'+s, seed=info['seed'], split=s, window_csv=p,
            training_protocol_verified=False, cohort_label='Full NIBP-valid pressure / reference-valid tau cohort') for s,p in windows.items()],
            'comparisons':[], 'seed_groups':[]}
        if info['run_id']=='no_distillation_seed42':
            runs['runs'].append(verified_full42_test(info,project,helper,out))
            runs['comparisons']=[dict(id='no_distillation_minus_full42_test',left='full_seed42_test',
                right='no_distillation_seed42_test',design_note='Seed42 no-distillation versus full42; same full test windows/reference values and paired patient draws. Delta is no-distillation minus full. Saved predictions rechecked; no new test-based checkpoint selection.')]
        write_json(out/'runs.json', runs)
        command_run([sys.executable,'-u','-B',project/SUPPORT/'evaluate_exports.py','--runs',out/'runs.json',
            '--out',out/'pressure_tau_statistics','--bootstrap','5000','--bootstrap-seed',info['bootstrap_seed']],out/'pressure_tau_statistics.log')
        if info['stage']!='test':
            command_run([sys.executable,'-u','-B',table_script,'--project',project,'--input-manifest',manifest,
                '--out',out/'tau_tables','--kind','tau'],out/'tau_tables.log')
        plotter=load_module(project/'make_tau_consistency_validation.py','resume_original_tau_plots')
        class ExportPaths:
            # Route original read-only plot loaders to verified split directories.
            def __truediv__(self, split):
                require(split in info['export_directories'], 'Unknown plot split')
                return Path(info['export_directories'][split])
        for split in windows:
            directory=info['export_directories'][split]
            tau_out=out/'figures/tau'/split
            tau_out.mkdir(parents=True,exist_ok=False)
            plotter._plot_split(ExportPaths(),split,tau_out)
            plotter._plot_calibration_split(ExportPaths(),split,tau_out)
            helper.pressure_figures(project,Path(directory),split,out/'figures/pressure'/split)
        write_json(out/('SUCCESS_test.json' if info['stage']=='test' else 'SUCCESS_tau.json'), {'scope':'test only' if info['stage']=='test' else 'training/validation/test', 'full_replicates':5000, 'original_100_computed':False, 'finished_utc':stamp()})
    if info['analysis'] in ('co','both'):
        labels=out/'co_labels';labels.mkdir()
        for split in COHORT:
            command_run([sys.executable,'-u','-B',project/'attach_vitaldb_co_labels.py',
                '--window_csv',windows[split],'--meta_csv',info['metadata'][split]['path'],
                '--checkpoint_path',info['checkpoint'],'--out_csv',labels/f'{split}.csv',
                '--min_co_l_min','1','--max_co_l_min','15','--arrow_use_threads','0'],out/f'co_attach_{split}.log')
        command_run([sys.executable,'-u','-B',project/'co_calibration.py','--train_csv',labels/'training.csv',
            '--eval_csv',f'validation={labels/"validation.csv"}','--eval_csv',f'test={labels/"test.csv"}',
            '--ehr_csv',info['ehr_csv'],'--device_column','co_label_source','--alphas','0,0.001,0.01,0.1,1,10,100',
            '--huber_alphas','0.001,0.01,0.1,1,10,100','--huber_epsilons','1.35,1.5,2.0','--cv_folds','5',
            '--min_train_rows','50','--min_eval_rows','20','--min_co_l_min','1','--max_co_l_min','15',
            '--co_subgroup_edges','4,8','--out_dir',out/'co_calibration'],out/'co_calibration.log')
        summary=read_json(out/'co_calibration/summary.json')
        for split,(n,p) in CO_COHORT.items():
            c=summary['shared_cohort']['split_counts'][split]
            require((c['n_rows'],c['n_subjects'])==(n,p),f'CO cohort differs: {split}: {c}')
        command_run([sys.executable,'-u','-B',project/'make_co_calibration_abcde_table.py',
            '--metrics_csv',out/'co_calibration/metrics_long.csv','--out_dir',out/'co_original_tables'],out/'co_original_tables.log')
        command_run([sys.executable,'-u','-B',table_script,'--project',project,'--input-manifest',manifest,
            '--out',out/'co_tables','--kind','co'],out/'co_tables.log')
        write_json(out/'SUCCESS_co.json', {'bootstrap_replicates':2000, 'recipe':'paper_co_abcde_v1', 'finished_utc':stamp()})


def resume_run(args):
    info=resume_plan(args);project=Path(info['project']);root=Path(info['pinn_root'])
    require(os.environ.get('SLURM_JOB_ID','').isdigit(), 'Use sbatch for execution; resume-check is read-only')
    out=args.out.expanduser().resolve()
    require(inside(out, root/'pinn_abp/rebuttal/results/seed_evaluation'/args.run_key), 'Output must be inside the selected PINN results directory')
    require(not out.exists(), 'Output already exists; use a new Slurm job and explicit --reuse-dir')
    for variable in ('TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME'):
        require(os.environ.get(variable) and inside(Path(os.environ[variable]), root), f'{variable} must be inside PINN')
    sys.path.insert(0,str(project))
    helper=load_module(project/SUPPORT/'seed_evaluation_20261012.py','resume_original_checks')
    helper.COHORT=dict(COHORT)
    audit=helper.preflight(project,Path(info['checkpoint']),info['seed'])
    require(audit['checkpoint_sha256']==info['checkpoint_sha256'], 'Checkpoint changed during preflight')
    if info['planned_inference_splits']:
        import torch
        require(torch.cuda.is_available(), 'Missing splits require a GPU allocation; no CPU fallback')
    # Verify reused predictions before creating an experiment output directory.
    audits,patients={},{}
    for split,d in info['export_directories'].items():
        audits[split],patients[split]=helper.verified_export(project,Path(d),split,audit,info['metadata'][split])
    for a in patients:
        for b in patients:
            if a<b:require(patients[a].isdisjoint(patients[b]), f'Patient leakage: {a}/{b}')
    if args.stage!='inference' and args.analysis in ('co','both'):
        metadata(args.data_root.expanduser().resolve(),True)
    out.mkdir(parents=True,exist_ok=False)
    info.update(started_utc=stamp(),status='running',no_training=True,files_written=None,
                checkpoint_metadata_verified=True, new_inference_splits=[])
    del info['files_written']
    write_json(out/'checkpoint_audit.json',audit)
    for split,a in audits.items():write_json(out/f'export_audit_{split}.json',a)
    write_json(out/'execution_manifest.json',info)
    try:
        for split in info['planned_inference_splits']:
            directory=out/'inference'/split
            command_run(inference_command(project,Path(info['checkpoint']),info['metadata'][split],split,directory),out/f'inference_{split}.log')
            a,ids=helper.verified_export(project,directory,split,audit,info['metadata'][split])
            for other,previous in patients.items():require(ids.isdisjoint(previous),f'Patient leakage: {split}/{other}')
            patients[split]=ids;audits[split]=a;info['export_directories'][split]=str(directory)
            info['new_inference_splits'].append(split)
            write_json(out/f'export_audit_{split}.json',a)
            write_json(out/'execution_manifest.json',info)
        if args.stage!='test':
            write_json(out/'SUCCESS_inference.json',{'finished_utc':stamp(),'new_splits':info['new_inference_splits'],
                      'reused_splits':[s for s in info['export_directories'] if s not in info['new_inference_splits']]})
        if args.stage!='inference':continuation_analysis(info,project,out,helper)
        source_check(project,info['source_sha256'])
        for name,digest in info['entry_sha256'].items():require(sha(Path(name))==digest, f'Entry changed during job: {name}')
        for split,meta in info['metadata'].items():require(sha(Path(meta['path']))==meta['sha256'], f'Metadata changed during job: {split}')
        if info['ehr_csv']:require(sha(Path(info['ehr_csv']))==EHR_SHA256, 'EHR changed during job')
        if info.get('paired_test_reference'):
            reference=info['paired_test_reference']
            require(sha(Path(reference['checkpoint']))==reference['checkpoint_sha256'], 'Full42 reference checkpoint changed during analysis')
            saved_export(Path(reference['export_directory']),'test',reference['checkpoint_sha256'],info['metadata']['test'],reference['exports'])
            source_check(project,reference['source_sha256'])
        require(sha(Path(info['checkpoint']))==info['checkpoint_sha256'],'Checkpoint changed during job')
        for split,directory in info['export_directories'].items():saved_export(Path(directory),split,info['checkpoint_sha256'],info['metadata'][split],audits[split])
        info.update(status='complete',finished_utc=stamp())
        write_json(out/'execution_manifest.json',info)
        write_json(out/'SUCCESS.json',{'protocol':RESUME_PROTOCOL,'finished_utc':stamp(),'stage':args.stage,'analysis':args.analysis,
            'inference_ready':set(info['export_directories'])==set(COHORT),'analysis_completed':args.stage!='inference'})
        print('COMPLETE',out,flush=True)
    except BaseException as error:
        info.update(status='failed',error=str(error),finished_utc=stamp())
        write_json(out/'execution_manifest.json',info)
        write_json(out/'FAILED.json',{'error':str(error),'partial_outputs_are_not_final':True})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    inv=sub.add_parser('inventory');inv.add_argument('--root',type=Path,action='append',required=True)
    inv.add_argument('--max-depth',type=int,default=14);inv.add_argument('--max-files',type=int,default=200000)
    for mode in ('check','run'):
        q=sub.add_parser(mode);q.add_argument('--project',type=Path,required=True)
        q.add_argument('--evaluation-dir',type=Path,required=True);q.add_argument('--validation-dir',type=Path,required=True)
        q.add_argument('--data-root',type=Path,required=True);q.add_argument('--analysis',choices=['tau','co','both'],default='both')
        q.add_argument('--ehr-csv',type=Path);q.add_argument('--patient-subset-csv',type=Path)
        q.add_argument('--subset-rule');q.add_argument('--subset-window-rule',choices=['all_eligible_test_windows'])
        q.add_argument('--bootstrap-seed',type=int,default=20261001)
        if mode=='run':q.add_argument('--out',type=Path,required=True)
    for mode in ('resume-check','resume-run'):
        q=sub.add_parser(mode)
        q.add_argument('--project',type=Path,required=True)
        q.add_argument('--pinn-root',type=Path,required=True)
        q.add_argument('--data-root',type=Path,required=True)
        q.add_argument('--run-key',choices=sorted(RESUME_SPECS),required=True)
        q.add_argument('--stage',choices=['inference','analysis','both','test'],default='both')
        q.add_argument('--analysis',choices=['tau','co','both'],default='both')
        q.add_argument('--reuse-dir',type=Path)
        q.add_argument('--bootstrap-seed',type=int,default=20261001)
        if mode=='resume-run':q.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.action in ('resume-check','resume-run'):
        require(a.bootstrap_seed>=0,'Invalid bootstrap seed')
        if a.action=='resume-check':print(json.dumps(resume_plan(a),indent=2))
        else:resume_run(a)
        return
    if a.action=='inventory':inventory(a)
    elif a.action=='check':
        require(a.bootstrap_seed>=0,'Invalid bootstrap seed');info=check(a)
        print(json.dumps({'check':'PASSED','run_id':info['run_id'],'seed':info['seed'],'analysis':a.analysis,
            'validation_dir':info['validation_dir'],'files_written':0,'note':'Host check verifies files/hashes/summary. Per-row/patient-mean checks occur before calculations in Slurm.'},indent=2))
    else:
        require(a.bootstrap_seed>=0,'Invalid bootstrap seed');run(a)

if __name__=='__main__':main()
