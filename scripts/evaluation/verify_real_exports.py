#!/usr/bin/env python3
"""Independent point-metric checks and explicit expansion of bootstrap samples.

Does not import the production metric or aggregation functions. The bootstrap
generator is reused only to identify the same sampled patients for comparison.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate_exports import draws

KEYS = ['subject_id','record_id','clean_window_order']


def direct(p, r, weights=None, agreement=False):
    if weights is None:
        weights = np.ones(len(p))
    mean = lambda x: float(np.average(x, weights=weights))
    d = p-r
    cp, cr = p-mean(p), r-mean(r)
    den = np.sqrt(mean(cp**2)*mean(cr**2))
    result = dict(mae=mean(np.abs(d)),rmse=np.sqrt(mean(d*d)),bias=mean(d),
                  pearson_r=mean(cp*cr)/den if den>1e-14 else np.nan)
    if agreement:
        sd=np.std(d,ddof=1)
        result.update(loa_lower=np.mean(d)-1.96*sd,loa_upper=np.mean(d)+1.96*sd,
                      percentage_error=100*1.96*sd/np.mean(r))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True)
    args=p.parse_args()
    config=json.loads(args.runs.read_text())
    audit=json.loads((args.results/'audit.json').read_text())
    table=pd.read_csv(args.results/'metrics.csv')
    samples=np.load(args.results/'bootstrap_replicates.npz')
    count=0; bootstrap_checks=0; max_error=0.
    for spec in config['runs']:
        def read(value):
            path=Path(value)
            if not path.is_absolute(): path=args.runs.resolve().parent/path
            return pd.read_csv(path,dtype={k:'string' for k in KEYS}).sort_values(KEYS).reset_index(drop=True)
        f=read(spec['window_csv']); co=read(spec['co_csv']) if spec.get('co_csv') else None
        selected=table[table.run.eq(spec['id'])]
        for (endpoint,level),rows in selected.groupby(['endpoint','level']):
            if endpoint=='waveform':
                for _,row in rows.iterrows():
                    col='abp_mae' if row.metric=='mean_window_mae' else 'abp_rmse'
                    expected=f[col].mean() if level=='window' else f.groupby('subject_id')[col].mean().mean()
                    np.testing.assert_allclose(row.estimate,expected,rtol=1e-10,atol=1e-10)
                    count+=1; max_error=max(max_error,abs(row.estimate-expected))
                continue
            if endpoint.startswith('co_'):
                sub=co.copy(); pc='pred_model_'+endpoint[-1]; rc='co_ref_l_min'
            elif endpoint.startswith('tau_'):
                sub=f[f.tau_valid_eval].copy(); pc='tau_pred'; rc='tau_obs'
            else:
                sub=f.copy(); pc='pred_'+endpoint; rc='true_'+endpoint
            a=pd.DataFrame({'patient':sub.subject_id.to_numpy(str),'p':sub[pc].to_numpy(float),
                            'r':sub[rc].to_numpy(float)})
            if endpoint=='tau_log': a[['p','r']]=np.log(a[['p','r']])
            patient_ids=np.array(sorted(a.patient.unique()))
            if level in ['patient_means','patient_medians']:
                g=a.groupby('patient')[['p','r']]
                a=(g.mean() if level=='patient_means' else g.median()).reset_index()
            if endpoint=='tau_log_of_patient_mean_seconds': a[['p','r']]=np.log(a[['p','r']])
            weights=None
            if level=='patient_balanced_windows':
                weights=1/a.groupby('patient').patient.transform('size').to_numpy()
            agreement=('loa_lower' in set(rows.metric))
            expected=direct(a.p.to_numpy(),a.r.to_numpy(),weights,agreement)
            for _,row in rows.iterrows():
                np.testing.assert_allclose(row.estimate,expected[row.metric],rtol=1e-9,atol=1e-9)
                count+=1; max_error=max(max_error,abs(row.estimate-expected[row.metric]))
            # Check 8 actual saved replicates, explicitly repeating complete patient
            # clusters. These are not the same sufficient-statistic calculation.
            multiplicities=np.concatenate(list(draws(patient_ids,8,audit['bootstrap']['seed'])))
            groups=[np.flatnonzero(a.patient.to_numpy()==sid) for sid in patient_ids]
            for b,m in enumerate(multiplicities):
                ix=np.concatenate([np.tile(g,int(n)) for g,n in zip(groups,m)])
                w=None if weights is None else weights[ix]
                expected=direct(a.p.to_numpy()[ix],a.r.to_numpy()[ix],w,agreement)
                for _,row in rows.iterrows():
                    got=samples[row.bootstrap_key][b]
                    np.testing.assert_allclose(got,expected[row.metric],rtol=1e-9,atol=1e-9,equal_nan=True)
                    bootstrap_checks+=1
    print(json.dumps(dict(point_metric_checks=count,explicit_bootstrap_metric_checks=bootstrap_checks,
        maximum_point_difference=max_error,status='passed',
        limits='Checks exported predictions and 8 resamples per scalar endpoint/level; not a GPU inference test'),indent=2))


if __name__=='__main__': main()
