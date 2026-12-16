#!/usr/bin/env python3
"""Read uploaded logs; report stated training/validation evidence, never test results."""
import argparse,hashlib,json,re
from pathlib import Path

def audit(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    out={'file':str(path.resolve()),'sha256':digest.hexdigest(),'evidence':{}}
    validations={};epochs=[];current=None;last=None;active={}
    keys={'budget':'budget:','loss_groups':'loss groups:','sparse_aux':'sparse aux:',
          'morphology':'morphology loss:','slow_state':'slow-state controls:',
          'curriculum':'curriculum:','train_meta':'Training metadata actually used:',
          'train_rows':'Training rows:','validation_meta':'Eval metadata actually used:',
          'loader_length':'len(dl) =','total_steps':'total_steps =',
          'best':'Best val_tau_log_mae=','saved_best':'Saved best checkpoint:',
          'saved_final':'Saved final checkpoint:'}
    with path.open(errors='strict') as f:
        for number,line in enumerate(f,1):
            if len(line)>3000:continue
            line=line.strip()
            if not line or 'it/s' in line or 's/it' in line or '%|' in line:continue
            for key,token in keys.items():
                if token in line:out['evidence'][key]={'logical_line':number,'text':line}
            m=re.match(r'Ep\s+(\d+)\s*\|',line)
            if m:
                current=int(m[1]);epochs.append(current)
                for name in ['distill','phys','param','NIBP','Tau','MorphA','PvA','Qg']:
                    w=re.search(r'(?<!\w)'+name+r'=[^ /]+/([0-9.eE+-]+)',line)
                    if w:active.setdefault(name,[]).append(float(w[1]))
            if line.startswith('| val '):
                validations[current]={'logical_line':number,'text':line};last=current
    text=lambda k:out['evidence'].get(k,{}).get('text','')
    b=re.search(r'epochs=(\d+).*seeds=\[(\d+)\]',text('budget'))
    if not b:raise ValueError(f'Missing budget/seed in {path}')
    out.update(seed=int(b[2]),planned_blocks=int(b[1]),last_block=max(epochs) if epochs else None,
               observed_blocks=len(set(epochs)),validation_records=len(validations),
               scope='Training and capped validation logs only; no full validation/test results.')
    m=re.search(r'Best val_tau_log_mae=([0-9.]+) at epoch (\d+)/(\d+)',text('best'))
    if m:
        out['best_validation_log_mae_printed']=float(m[1]);out['best_block']=int(m[2])
        out['validation_at_best_block']=validations.get(int(m[2]))
    out['checkpoint_save_reported']=bool(text('saved_best') and text('saved_final'))
    out['all_planned_blocks_logged']=set(epochs)==set(range(1,out['planned_blocks']+1))
    out['positive_effective_weights_logged']={k:any(x>0 for x in v) for k,v in active.items()}
    out['classification']=('data_fraction_experiment_label_requires_manifest_verification' if 'data_eff' in text('train_meta')
        else 'reference_seed42' if out['seed']==42 else 'changed_seed_and_training_schedule')
    out['not_established']=['test performance','checkpoint file currently exists','full hyperparameter identity',
                            'exact subset percentages or patient nesting']
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--logs',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    args=p.parse_args();files=sorted(args.logs.glob('*.log'))
    if not files:raise ValueError('No log files found')
    if args.out.exists():raise ValueError('Refuse to overwrite audit')
    rows=[]
    for path in files:
        row=audit(path);rows.append(row);print(path.name,row['seed'],row.get('best_block'),flush=True)
    args.out.write_text(json.dumps({'logs':rows,'line_number_definition':'Universal newline logical lines (CR progress updates count as lines).'},ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
