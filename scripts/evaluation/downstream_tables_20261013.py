#!/usr/bin/env python3
"""Tau Tables 11/12 and CO A-E summaries using verified exported predictions.

Core moments, patient resampling and strict intervals reuse evaluate_exports.py;
patient aggregation/prior and correlations reuse make_tau_bootstrap_report_tables.py.
No inference, model fitting, new patient selection or input-error filtering here.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SUPPORT = 'rebuttal_evaluation_20261001'
RANGES = [('All',None,None),('tau >= 0.32 s',.32,None),
          ('0.32 <= tau <= 2.20 s',.32,2.20),('0.35 <= tau <= 2.20 s',.35,2.20),
          ('0.40 <= tau <= 1.50 s',.40,1.50)]


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def modules(project):
    return (load_module(project/SUPPORT/'evaluate_exports.py','downstream_export_statistics'),
            load_module(project/'make_tau_bootstrap_report_tables.py','downstream_original_tau'))


def rank_correlation(ix,iy,weights):
    # Weighted midranks equal scipy ranks on literal duplicated observations.
    # This is the method independently checked in TABLES_11_12_ALL_VALUES.
    fx=np.bincount(ix,weights=weights);fy=np.bincount(iy,weights=weights)
    rx=(np.cumsum(fx)-(fx-1)/2)[ix];ry=(np.cumsum(fy)-(fy-1)/2)[iy]
    center=(weights.sum()+1)/2;rx=rx-center;ry=ry-center
    denominator=np.sqrt(np.sum(weights*rx*rx)*np.sum(weights*ry*ry))
    return float(np.sum(weights*rx*ry)/denominator) if denominator>0 else float('nan')


def extended(totals, stats, positive_scale):
    names,values=stats.metrics(totals,agreement=True)
    z=np.atleast_2d(totals);n=z[:,0];mp=z[:,1]/n;mr=z[:,2]/n
    sd=np.full(len(n),np.nan);ok=n>1
    sd[ok]=np.sqrt(np.maximum((z[ok,7]-z[ok,8]**2/n[ok])/(n[ok]-1),0))
    extra=np.column_stack([sd,mp,mr])
    output={name:values[:,i] for i,name in enumerate(names) if name!='percentage_error'}
    output.update(sd_difference=extra[:,0],mean_prediction=extra[:,1],mean_reference=extra[:,2])
    if positive_scale:
        output['percentage_error_reference_mean']=100*1.96*sd/mr
        output['percentage_error_pair_mean']=100*1.96*sd/((mp+mr)/2)
    return output


def metric_bundle(keys,pred,ref,level,reps,seed,stats,old_tau,*,positive_scale,prior=None):
    ids,totals=stats.prepare(keys,pred,ref,level)
    require(len(ids)>=3,'At least three eligible patients are required')
    point={k:v[0] for k,v in extended(totals.sum(axis=0),stats,positive_scale).items()}
    if level in ('patient_means','patient_medians'):
        x=totals[:,1]/totals[:,0];y=totals[:,2]/totals[:,0]
        codes=np.arange(len(ids))
    else:
        x=pred;y=ref
        codes=pd.Index(ids).get_indexer(keys.subject_id.astype(str))
        require((codes>=0).all(),'Patient coding failure')
    ix=np.unique(x,return_inverse=True)[1];iy=np.unique(y,return_inverse=True)[1]
    point['spearman_rho']=old_tau._spearman(x,y)
    arrays={k:[] for k in point}
    if prior is not None:
        baseline_ids,baseline=stats.prepare(keys,np.full(len(pred),prior),ref,level)
        require(np.array_equal(ids,baseline_ids),'Prior cohort mismatch')
        _,p=stats.metrics(baseline.sum(axis=0))
        baseline_mae=p[0,0]
        point.update(prior_mae=baseline_mae,prior_rmse=p[0,1],prior_bias=p[0,3],model_minus_prior_mae=point['mae']-baseline_mae,
                     relative_mae_reduction_pct=100*(1-point['mae']/baseline_mae) if baseline_mae>0 else np.nan)
        for k in ('prior_mae','prior_rmse','prior_bias','model_minus_prior_mae','relative_mae_reduction_pct'):arrays[k]=[]
    for weights in stats.draws(ids,reps,seed):
        pooled=np.einsum('bp,pk->bk',weights,totals,optimize=False)
        batch=extended(pooled,stats,positive_scale)
        batch['spearman_rho']=np.array([rank_correlation(ix,iy,w[codes]) for w in weights])
        if prior is not None:
            _,base=stats.metrics(np.einsum('bp,pk->bk',weights,baseline,optimize=False))
            b=base[:,0]
            batch.update(prior_mae=b,prior_rmse=base[:,1],prior_bias=base[:,3],model_minus_prior_mae=batch['mae']-b,
                         relative_mae_reduction_pct=np.divide(100*(b-batch['mae']),b,
                           out=np.full(len(b),np.nan),where=b>0))
        for k,v in batch.items():arrays[k].append(v)
    arrays={k:np.concatenate(v) for k,v in arrays.items()}
    row={}
    for k,value in point.items():
        lo,hi,defined=stats.interval(arrays[k])
        row.update({k:value,k+'_ci_lower':lo,k+'_ci_upper':hi,k+'_defined_replicates':defined})
    row.update(level=level,n_windows=len(keys),n_patients=len(ids),bootstrap_replicates=reps,
               bootstrap_seed=seed)
    return row,arrays


def write_table(frame,path,caption):
    frame.to_csv(path.with_suffix('.csv'),index=False)
    columns=[c for c in ['run_id','seed','split','subset','scope','scale','co_model','level','n_windows','n_patients',
                        'bootstrap_replicates','mean_prediction','mean_reference','prior_mae','mae','rmse','pearson_r','spearman_rho','bias','loa_lower','loa_upper',
                        'percentage_error_reference_mean','percentage_error_pair_mean'] if c in frame]
    pretty=frame[columns].copy()
    for c in ('mean_prediction','mean_reference','prior_mae','mae','rmse','pearson_r','spearman_rho','bias','loa_lower','loa_upper',
              'percentage_error_reference_mean','percentage_error_pair_mean'):
        if c in pretty:
            pretty[c]=frame.apply(lambda r:f"{r[c]:.3f} [{r[c+'_ci_lower']:.3f}, {r[c+'_ci_upper']:.3f}]"
                                 if np.isfinite(r[c]) else 'undefined',axis=1)
            missing_ci=frame[c].notna() & (frame[c+'_ci_lower'].isna() | frame[c+'_ci_upper'].isna())
            pretty.loc[missing_ci,c]=frame.loc[missing_ci,c].map(lambda v:f'{v:.3f} [CI undefined]')
    path.with_suffix('.md').write_text(caption+'\n\n'+pretty.to_markdown(index=False)+'\n')
    # Full precision is retained in CSV; LaTeX displays the same formatted values.
    path.with_suffix('.tex').write_text('% '+caption+'\n'+pretty.to_latex(index=False,escape=True)+'\n')


def tau_tables(project,inputs,out,run_id,seed,bootstrap_seed,subset_csv=None,subset_rule=None):
    stats,old_tau=modules(project)
    require(not out.exists(),f'Output exists: {out}')
    frames={split:stats.load_run({'id':'tau_input','split':split,'window_csv':str(p)},p.parent)['df']
            for split,p in inputs.items()}
    eligible={s:f.loc[stats.boolean(f.tau_valid_eval,'tau_valid_eval')].copy() for s,f in frames.items()}
    for a in eligible:
        for b in eligible:
            if a<b:require(set(eligible[a].subject_id).isdisjoint(set(eligible[b].subject_id)),f'Patient overlap: {a}/{b}')
    train=eligible['training']
    # Original training-median prior: median over patient mean reference LOG tau.
    prior=float(old_tau._aggregate_valid_windows(train,'mean').tau_obs_log.median())
    out.mkdir(parents=True,exist_ok=False)
    saved={};a_rows=[];b_rows=[];range_rows=[]
    def analyze(frame,split,subset,scale,reps,scope):
        pc,rc=('tau_pred','tau_obs') if scale=='seconds' else ('log_tau_pred','tau_obs_log')
        for level in ('window','patient_means'):
            row,arrays=metric_bundle(frame[stats.KEYS],stats.numeric(frame,pc),stats.numeric(frame,rc),level,
                                    reps,bootstrap_seed,stats,old_tau,positive_scale=scale=='seconds',
                                    prior=prior if scale=='ln_seconds' else float(np.exp(prior)))
            row.update(run_id=run_id,seed=seed,split=split,subset=subset,scale=scale,scope=scope)
            key=f'{split}__{scope}__{subset}__{scale}__{level}'
            for m,v in arrays.items():saved[key+'__'+m]=v
            print('FINISHED',split,subset,scale,level,'windows=',len(frame),flush=True)
            yield row
    for split,frame in eligible.items():
        for scale in ('seconds','ln_seconds'):
            rows=list(analyze(frame,split,'All',scale,5000,'full'))
            a_rows.extend(rows)
            if split=='test':b_rows.extend(rows)
    for label,lo,hi in RANGES:
        frame=eligible['test'];mask=np.ones(len(frame),dtype=bool)
        if lo is not None:mask &=frame.tau_obs.ge(lo).to_numpy()
        if hi is not None:mask &=frame.tau_obs.le(hi).to_numpy()
        range_rows.extend(analyze(frame.loc[mask],'test',label,'ln_seconds',5000,'support'))
    subset_status={'status':'not_computed','reason':'Exact historical 100-patient membership and selection rule have not been verified.'}
    if subset_csv is not None:
        require(bool(subset_rule),'Provide the original selection rule; no automatic/random selection')
        selected=pd.read_csv(subset_csv,dtype={'subject_id':'string'})
        require(list(selected)==['subject_id'],'Subset must contain only subject_id; window selections require a separately verified protocol')
        require(selected.subject_id.notna().all() and selected.subject_id.str.strip().ne('').all(),'Invalid subset ID')
        require(len(selected)==100 and selected.subject_id.nunique()==100,'Exactly 100 distinct original patient IDs are required')
        require(set(selected.subject_id).issubset(set(eligible['test'].subject_id)),'Subset contains patients without valid test tau')
        f=eligible['test'].loc[eligible['test'].subject_id.isin(selected.subject_id)]
        for scale in ('seconds','ln_seconds'):b_rows.extend(analyze(f,'test','Original 100 patients',scale,2000,'original_100'))
        subset_status={'status':'computed_from_supplied_list','path':str(subset_csv),'sha256':sha(subset_csv),
                       'selection_rule':subset_rule,'window_rule':'All eligible test windows of these exact patients',
                       'historical_identity':'Requires the supplied provenance; not inferred from having 100 IDs.'}
    a=pd.DataFrame(a_rows);b=pd.DataFrame(b_rows);ranges=pd.DataFrame(range_rows)
    definitions='Patient means: average prediction/reference within each patient before each metric. Log rows average natural logs; seconds rows average seconds. Window rows weight every eligible window equally. CIs: percentile patient-cluster bootstrap. Log-scale percentage errors are not defined.'
    for label,table in [('table11',ranges),('table12_panel_a',a),('table12_panel_b',b)]:
        for level in ('patient_means','window'):
            write_table(table.loc[table.level.eq(level)],out/(label+'_'+level),definitions)
    status=pd.DataFrame([{'scope':'original_100','scale':scale,'status':subset_status['status'],
        'reason':subset_status.get('reason','Computed from supplied list and rule')} for scale in ('seconds','ln_seconds')])
    status.to_csv(out/'table12_original_100_status.csv',index=False)
    (out/'table12_original_100_status.md').write_text(status.to_markdown(index=False)+'\n')
    np.savez_compressed(out/'tau_bootstrap_replicates.npz',**saved)
    (out/'manifest.json').write_text(json.dumps({'run_id':run_id,'seed':seed,'sources':{
        s:{'path':str(p),'sha256':sha(p)} for s,p in inputs.items()},'prior_log_tau':prior,
        'full_replicates':5000,'original_100_replicates':2000,'bootstrap_seed':bootstrap_seed,
        'subset_100':subset_status,'definitions':definitions,
        'pe_definitions':{'reference_mean':'100*1.96*SD(diff)/mean(reference)',
                          'pair_mean':'100*1.96*SD(diff)/mean((prediction+reference)/2)'},
        'undefined_resamples':'CI undefined if any replicate is undefined; defined counts reported. No resamples discarded.',
        'code_sha256':{str(p):sha(p) for p in [Path(__file__),project/SUPPORT/'evaluate_exports.py',project/'make_tau_bootstrap_report_tables.py']}},indent=2)+'\n')


def co_tables(project,inputs,co_dir,out,run_id,seed,bootstrap_seed):
    stats,old_tau=modules(project)
    require(not out.exists(),f'Output exists: {out}')
    summary=co_dir/'summary.json';require(summary.is_file(),'CO calibration summary missing')
    rows=[];saved={};audits=[];cache={}
    original_metrics=pd.read_csv(co_dir/'metrics_long.csv')
    for split,p in inputs.items():
        name='train' if split=='training' else split
        spec={'id':'co_input','split':split,'window_csv':str(p),'co_csv':str(co_dir/(name+'_calibrated_window_predictions.csv')),
              'co_summary':str(summary)}
        loaded=stats.load_run(spec,p.parent);audits.append(loaded['audit'])
        for model in ('A','B','C','D','E'):
            keys,pred,ref=loaded['endpoints']['co_'+model]
            for level in ('window','patient_means','patient_medians'):
                row,arrays=metric_bundle(keys,pred,ref,level,2000,bootstrap_seed,stats,old_tau,positive_scale=True)
                if level in ('window','patient_medians'):
                    expected=original_metrics.loc[original_metrics.split.eq(name) & original_metrics.model.eq(model)
                        & original_metrics.level.eq('window' if level=='window' else 'patient')
                        & original_metrics.subgroup.eq('all')]
                    require(len(expected)==1,'Original CO metric row is missing/ambiguous')
                    for current,original in [('mae','mae'),('rmse','rmse'),('bias','bias'),
                        ('pearson_r','pearson'),('spearman_rho','spearman'),
                        ('percentage_error_reference_mean','percentage_error'),('loa_lower','loa_lower'),('loa_upper','loa_upper')]:
                        require(np.isclose(row[current],expected.iloc[0][original],rtol=1e-8,atol=1e-9,equal_nan=True),
                            f'CO recomputation differs from native point metric: {split}/{model}/{level}/{current}')
                row.update(run_id=run_id,seed=seed,split=split,co_model=model,scale='L/min')
                rows.append(row);cache[(split,model,level)]=(row,arrays)
                for m,v in arrays.items():saved[f'{split}__{model}__{level}__{m}']=v
    out.mkdir(parents=True,exist_ok=False)
    table=pd.DataFrame(rows)
    caption='Original A-E calibrators. Patient medians preserve the original CO reporting aggregation; patient means and windows are separate estimands. CO CIs use 2000 patient-cluster replicates, conditional on fitted coefficients. Training rows are in-sample.'
    for level in ('patient_medians','patient_means','window'):
        write_table(table.loc[table.level.eq(level)],out/('co_abcde_'+level),caption)
    paired=[]
    for split in inputs:
        for level in ('window','patient_means','patient_medians'):
            for left,right in [('C','D'),('D','E')]:
                a,ba=cache[(split,left,level)];b,bb=cache[(split,right,level)]
                samples=bb['mae']-ba['mae'];lo,hi,defined=stats.interval(samples)
                paired.append(dict(run_id=run_id,seed=seed,split=split,level=level,left_model=left,right_model=right,
                    mae_difference_right_minus_left=b['mae']-a['mae'],ci_lower=lo,ci_upper=hi,
                    defined_replicates=defined,bootstrap_replicates=2000))
                saved[f'{split}__{right}_minus_{left}__{level}__mae']=samples
    pd.DataFrame(paired).to_csv(out/'co_paired_mae_differences.csv',index=False)
    np.savez_compressed(out/'co_bootstrap_replicates.npz',**saved)
    (out/'manifest.json').write_text(json.dumps({'run_id':run_id,'seed':seed,'bootstrap_replicates':2000,
        'bootstrap_seed':bootstrap_seed,'primary_aggregation':'patient_medians','co_summary_sha256':sha(summary),
        'inputs':audits,'caption':caption,'code_sha256':sha(__file__),
        'percentage_error':'Original CO denominator is mean(reference), not pair mean. Both are labeled explicitly.',
        'window_loa':'Pooled differences; not repeated-measures-adjusted LoA.','refit_during_bootstrap':False},indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True);p.add_argument('--input-manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--kind',choices=['tau','co'],required=True)
    a=p.parse_args();spec=json.loads(a.input_manifest.read_text())
    inputs={k:Path(v) for k,v in spec['window_csvs'].items()}
    if a.kind=='tau':tau_tables(a.project,inputs,a.out,spec['run_id'],spec['seed'],spec['bootstrap_seed'],
        Path(spec['patient_subset_csv']) if spec.get('patient_subset_csv') else None,spec.get('subset_rule'))
    else:co_tables(a.project,inputs,Path(spec['co_dir']),a.out,spec['run_id'],spec['seed'],spec['bootstrap_seed'])

if __name__=='__main__':main()
