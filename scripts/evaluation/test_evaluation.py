"""Numerical checks use independent explicit expansion, not saved paper numbers."""
from pathlib import Path
import tempfile
import unittest
from argparse import Namespace

import numpy as np
import pandas as pd

import evaluate_exports as e
from run_checkpoint_evaluation import plan


def fixture():
    pred = np.array([3., 1., 4., 8.])
    ref = np.array([1., 3., 2., 4.])
    f = pd.DataFrame({"subject_id": ["a", "a", "a", "b"], "record_id": ["c"] * 4,
        "clean_window_order": list(map(str, range(4))), "split": "test", "checkpoint": "example.pt",
        "checkpoint_state": "ema", "architecture": "example", "abp_endpoint": "blend",
        "tau_pred": pred, "tau_obs": ref, "log_tau_pred": np.log(pred), "tau_obs_log": np.log(ref),
        "tau_valid_eval": True, "abp_mae": np.abs(pred-ref), "abp_rmse": np.abs(pred-ref)})
    for var in ["sbp", "dbp", "map", "pp"]:
        f["pred_"+var], f["true_"+var] = pred * 10, ref * 10
    return f


class EvaluationTests(unittest.TestCase):
    def test_three_estimands_are_different(self):
        f = fixture()
        values = []
        for level in e.LEVELS:
            _, t = e.prepare(f[e.KEYS], f.tau_pred.to_numpy(), f.tau_obs.to_numpy(), level)
            values.append(e.metrics(t.sum(0))[1][0, 0])
        np.testing.assert_allclose(values, [2.5, 3., (2/3+4)/2])

    def test_log_before_and_after_patient_average(self):
        f = fixture()
        a = e.prepare(f[e.KEYS], np.log(f.tau_pred), np.log(f.tau_obs), "patient_means")[1]
        b = e.prepare(f[e.KEYS], f.tau_pred.to_numpy(), f.tau_obs.to_numpy(), "patient_means", True)[1]
        self.assertFalse(np.allclose(a, b))
        self.assertAlmostEqual(b[0, 1], np.log(8/3))

    def test_window_metrics_against_direct_numpy(self):
        f = fixture(); p = f.tau_pred.to_numpy(); r = f.tau_obs.to_numpy()
        _, t = e.prepare(f[e.KEYS], p, r, "window")
        got = e.metrics(t.sum(0))[1][0]
        np.testing.assert_allclose(got, [np.mean(abs(p-r)), np.sqrt(np.mean((p-r)**2)),
                                         np.corrcoef(p,r)[0,1], np.mean(p-r)])

    def test_cluster_multiplicity_explicit_expansion(self):
        f = fixture(); p = f.tau_pred.to_numpy(); r = f.tau_obs.to_numpy()
        ids, t = e.prepare(f[e.KEYS], p, r, "window")
        for weight in [[2,0], [0,2], [1,1]]:
            ix = np.concatenate([np.tile(np.flatnonzero(f.subject_id == sid), w)
                                 for sid,w in zip(ids,weight)])
            got = e.metrics(np.asarray(weight) @ t)[1][0]
            direct = [np.mean(abs(p[ix]-r[ix])), np.sqrt(np.mean((p[ix]-r[ix])**2)),
                      np.corrcoef(p[ix],r[ix])[0,1] if np.std(p[ix]) and np.std(r[ix]) else np.nan,
                      np.mean(p[ix]-r[ix])]
            np.testing.assert_allclose(got, direct, equal_nan=True)

    def test_patient_bootstrap_draws(self):
        a = np.concatenate(list(e.draws(np.array(["a","b","c"]), 200, 7)))
        b = np.concatenate(list(e.draws(np.array(["a","b","c"]), 200, 7, batch=17)))
        np.testing.assert_array_equal(a,b)
        self.assertTrue((a.sum(1)==3).all())
        self.assertTrue((a==0).any() and (a>1).any())

    def test_bland_altman_and_percentage_error(self):
        f=fixture(); p=np.array([4.,8.]); r=np.array([2.,4.]); d=p-r
        names, values = e.metrics(e.moments(p,r).sum(0), True)
        got=dict(zip(names,values[0])); sd=np.std(d,ddof=1)
        self.assertAlmostEqual(got['bias'],np.mean(d))
        self.assertAlmostEqual(got['loa_lower'],np.mean(d)-1.96*sd)
        self.assertAlmostEqual(got['loa_upper'],np.mean(d)+1.96*sd)
        self.assertAlmostEqual(got['percentage_error'],100*1.96*sd/np.mean(r))

    def test_constant_correlation_not_zero(self):
        r = e.metrics(e.moments(np.ones(4), np.arange(4.)).sum(0))[1]
        self.assertTrue(np.isnan(r[0,2]))
        low,high,n=e.interval(np.array([.1,np.nan,.2]))
        self.assertTrue(np.isnan(low) and np.isnan(high)); self.assertEqual(n,2)

    def test_median_is_separate_from_mean(self):
        f=fixture()
        a=e.prepare(f[e.KEYS], f.tau_pred.to_numpy(), f.tau_obs.to_numpy(), 'patient_medians')[1]
        b=e.prepare(f[e.KEYS], f.tau_pred.to_numpy(), f.tau_obs.to_numpy(), 'patient_means')[1]
        self.assertEqual(a[0,1],3.)
        self.assertAlmostEqual(b[0,1],8/3)

    def check_invalid(self, mutate, message):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); f=mutate(fixture()); f.to_csv(d/'x.csv',index=False)
            with self.assertRaisesRegex(ValueError,message):
                e.load_run(dict(id='test',window_csv='x.csv'),d)

    def test_duplicate_window_rejected(self):
        self.check_invalid(lambda f: pd.concat([f,f.iloc[:1]]), 'Duplicate')

    def test_bad_prediction_rejected(self):
        def mutate(f):
            f.loc[0,'pred_map']=np.nan; return f
        self.check_invalid(mutate,'nonfinite')

    def test_bad_bool_rejected(self):
        with self.assertRaisesRegex(ValueError,'Boolean'):
            e.boolean(pd.Series(['True','unknown']),'flag')

    def test_bad_log_rejected(self):
        def mutate(f):
            f['log_tau_pred']=np.log10(f['tau_pred']); return f
        self.check_invalid(mutate,'natural logarithm')

    def test_cohort_and_reference_mismatch_rejected(self):
        f=fixture()
        with self.assertRaisesRegex(ValueError,'cohort'):
            e.aligned(f[e.KEYS],f.iloc[:-1][e.KEYS],'test')
        with self.assertRaisesRegex(ValueError,'reference'):
            e.same_reference(np.array([1.]),np.array([2.]),'test')

    def test_identical_run_paired_difference_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); fixture().to_csv(d/'x.csv',index=False)
            a=e.load_run(dict(id='a',window_csv='x.csv'),d)
            b=e.load_run(dict(id='b',window_csv='x.csv'),d)
            ar,_,ac=e.evaluate_run(a,100,8); br,_,bc=e.evaluate_run(b,100,8)
            rows,_=e.compare(dict(id='same',left='a',right='b',design_note='test'),
                             {'a':a,'b':b},{'a':ac,'b':bc})
            for row in rows:
                if np.isfinite(row['difference_right_minus_left']):
                    self.assertEqual(row['difference_right_minus_left'],0.)
                if np.isfinite(row['ci_lower']):
                    self.assertEqual(row['ci_lower'],0.); self.assertEqual(row['ci_upper'],0.)

    def test_unverified_seed_group_rejected(self):
        runs={n:{'spec':{'seed':i,'protocol_id':'x'}} for i,n in enumerate(['a','b'])}
        with self.assertRaisesRegex(ValueError,'not been verified'):
            e.seed_summary([{'id':'g','runs':['a','b']}],runs,{},[])

    def test_duplicate_training_seed_rejected(self):
        runs={n:{'spec':dict(seed=42,training_protocol_verified=True,
                            protocol_id='x',protocol_evidence='fixture')} for n in ['a','b']}
        with self.assertRaisesRegex(ValueError,'Duplicate training seeds'):
            e.seed_summary([{'id':'g','runs':['a','b']}],runs,{},[])

    def test_different_training_protocols_rejected(self):
        runs={n:{'spec':dict(seed=i,training_protocol_verified=True,
                            protocol_id=n,protocol_evidence='fixture')} for i,n in enumerate(['a','b'])}
        with self.assertRaisesRegex(ValueError,'Seed protocols differ'):
            e.seed_summary([{'id':'g','runs':['a','b']}],runs,{},[])

    def test_old_co_protocol_rejected(self):
        with self.assertRaisesRegex(ValueError,'rebuild old'):
            e.co_protocol({},pd.DataFrame())

    def test_runner_plan_never_creates_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); meta=root/'meta'; meta.mkdir()
            package = root / 'src' / 'hipno'
            for name in ['evaluation/evaluate_v9_tau.py', 'data/attach_vitaldb_co_labels.py',
                         'calibration/co_calibration.py', 'models/training_v9_core.py',
                         'models/training_v9_tauA.py', 'data/dataset_vitaldb4.py', 'evaluation/v9a_inference.py']:
                path = package / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('# paper_co_abcde_v1\n')
            for s in ['training','validation','testing']:
                (meta/(s+'_meta.csv')).write_text('header\n')
            (root/'ckpt.pt').write_text('not_loaded_in_plan_mode')
            (root/'ehr.csv').write_text('header\n')
            a=Namespace(project=root,out=root/'out',checkpoint=root/'ckpt.pt',meta_dir=meta,
                ehr_csv=root/'ehr.csv',batch_size=16,num_workers=0,bootstrap=100,state='ema',
                device='cuda',dt_units='seconds',amp=1,bootstrap_seed=5)
            commands,_,_=plan(a)
            self.assertEqual(len(commands),8)
            self.assertFalse(a.out.exists())
            self.assertTrue(all('--max_steps' in c and c[c.index('--max_steps')+1]=='0' for c in commands[:3]))
            self.assertIn('validation='+str((root/'out/co_labels/validation_window_metrics.csv').resolve()),commands[6])


if __name__ == '__main__':
    unittest.main(verbosity=2)
