import unittest
import contextlib
import io
import numpy as np
import pandas as pd
from csai import PrecomputedCSAIMEvaluator, CSAIEvaluator, corrected_resampled_ttest, reference_null_test
from sklearn.cluster import KMeans

class OneCluster:
    def predict(self, x): return np.zeros(len(x), dtype=int)
def fit_one(x): return np.zeros(len(x), dtype=int), OneCluster()

class RotatingTests(unittest.TestCase):
    def run_score(self, evaluator, x, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return evaluator.run_csai_evaluation(pd.DataFrame({'x':x.tolist()}), key_col='x', label_func=fit_one, **kwargs)
    def test_folds_ranges_and_formula(self):
        x=np.arange(40.,dtype=float).reshape(20,2)
        e=PrecomputedCSAIMEvaluator(random_state=42, scale='range')
        value=self.run_score(e,x,n_repeats=1)
        folds=e.last_results['samples']
        self.assertEqual(sorted(j for f in folds for j in f['validation_indices']),list(range(20)))
        manual=[]
        for f in folds:
            ti,vi=f['training_indices'],f['validation_indices']
            self.assertFalse(set(ti)&set(vi));self.assertEqual(len(ti),16)
            scale=np.ptp(x[ti],axis=0)
            np.testing.assert_allclose(f['feature_scales'],scale)
            delta=np.quantile(x[ti],[.25,.5,.75],axis=0)-np.quantile(x[vi],[.25,.5,.75],axis=0)
            manual.append(np.sqrt(np.mean((delta/scale)**2)))
        self.assertAlmostEqual(value,np.mean(manual))
        self.assertEqual(e.last_results['supported_comparisons'],5)
    def test_training_only_transform(self):
        class FakeReducer:
            def fit_transform(self,x): self.center=x.mean(axis=0);return x-self.center
            def transform(self,x):return x-self.center
        class Checked(CSAIEvaluator):
            def _init_umap_model(self):self.umap_model=FakeReducer()
        x=np.arange(40.).reshape(20,2)
        a=Checked();b=PrecomputedCSAIMEvaluator()
        self.assertAlmostEqual(self.run_score(a,x,n_repeats=2),self.run_score(b,x,n_repeats=2))
        train,val=a.preprocess_pair(x[:15],x[15:])
        np.testing.assert_allclose(train,x[:15]-x[:15].mean(axis=0))
        np.testing.assert_allclose(val,x[15:]-x[:15].mean(axis=0))
    def test_identical_shift_and_zero_range(self):
        e=PrecomputedCSAIMEvaluator()
        self.assertEqual(e._normalized_quantile_rmse([1,2,3],[1,2,3],[2]),0)
        self.assertEqual(e._normalized_quantile_rmse([1,2,3],[2,3,4],[2]),.5)
        self.assertEqual(e._normalized_quantile_rmse([1,1,1],[1,1,1],[0]),0)
        self.assertTrue(np.isnan(e._normalized_quantile_rmse([1,1,1],[2,2,2],[0])))
    def test_no_reclustering(self):
        def unsupported(x):return np.zeros(len(x)),object()
        e=PrecomputedCSAIMEvaluator();df=pd.DataFrame({'x':[[i,i+1] for i in range(20)]})
        with self.assertRaisesRegex(ValueError,'assignment_func'):
            e.run_csai_evaluation(df,'x',unsupported)
        with contextlib.redirect_stdout(io.StringIO()):
            value=e.run_csai_evaluation(df,'x',unsupported,assignment_func=lambda m,x:np.zeros(len(x)))
        self.assertTrue(np.isfinite(value))
    def test_missing_group_is_partial(self):
        calls=[]
        class Model:
            def predict(self,x):return np.zeros(len(x),dtype=int)
        def fitted(x):
            labels=np.zeros(len(x),dtype=int)
            if not calls:labels[0]=1
            calls.append(1);return labels,Model()
        e=PrecomputedCSAIMEvaluator();df=pd.DataFrame({'x':[[i,i+1] for i in range(20)]})
        with contextlib.redirect_stdout(io.StringIO()):value=e.run_csai_evaluation(df,'x',fitted,n_repeats=1)
        self.assertTrue(np.isfinite(value));self.assertEqual(e.last_results['status'],'partial')
        self.assertEqual(e.last_results['supported_comparisons'],4)
        self.assertIsNone(e.last_results['complete_mean'])

    def test_repeated_folds(self):
        x=np.random.default_rng(0).normal(size=(30,2))
        e=PrecomputedCSAIMEvaluator(random_state=7)
        value=self.run_score(e,x,n_splits=5,n_repeats=3)
        r=e.last_results;folds=r['samples']
        self.assertEqual(len(folds),15);self.assertEqual(r['n_repeats'],3);self.assertEqual(r['protocol'],'repeated_kfold')
        for rep in (1,2,3):
            idx=sorted(j for f in folds if f['repeat']==rep for j in f['validation_indices'])
            self.assertEqual(idx,list(range(30)))
        self.assertNotEqual(folds[0]['validation_indices'],folds[5]['validation_indices'])
        scores=np.array(r['split_scores'],dtype=float)
        self.assertAlmostEqual(value,scores.mean())
        self.assertAlmostEqual(r['split_sd'],scores.std(ddof=1))
        expected=np.sqrt((1/15+6/24)*scores.var(ddof=1))
        self.assertAlmostEqual(r['corrected_se'],expected)
        self.assertGreater(r['cross_repeat_ari_pairs'],0)
    def test_cross_repeat_ari(self):
        class Side:
            def predict(self,x):return (x[:,0]>0).astype(int)
        def fit(x):return (x[:,0]>0).astype(int),Side()
        x=np.vstack([np.random.default_rng(1).normal(-5,.1,(20,2)),np.random.default_rng(2).normal(5,.1,(20,2))])
        e=PrecomputedCSAIMEvaluator()
        with contextlib.redirect_stdout(io.StringIO()):
            e.run_csai_evaluation(pd.DataFrame({'x':x.tolist()}),'x',fit,n_repeats=2)
        self.assertAlmostEqual(e.last_results['cross_repeat_ari'],1.0)
    def test_cross_repeat_ari_ignores_label_names(self):
        # every fitted model names its clusters differently; agreement must still be 1
        count=[0]
        class Side:
            def __init__(self,o):self.o=o
            def predict(self,x):return (x[:,0]>0).astype(int)+self.o
        def fit(x):
            count[0]+=1;o=10*count[0]
            return (x[:,0]>0).astype(int)+o,Side(o)
        x=np.vstack([np.random.default_rng(4).normal(-5,.1,(25,2)),np.random.default_rng(5).normal(5,.1,(25,2))])
        e=PrecomputedCSAIMEvaluator()
        with contextlib.redirect_stdout(io.StringIO()):
            e.run_csai_evaluation(pd.DataFrame({'x':x.tolist()}),'x',fit,n_repeats=3)
        self.assertAlmostEqual(e.last_results['cross_repeat_ari'],1.0)
    def test_validation_only_noise_is_excluded_and_counted(self):
        class M:
            def predict(self,x):
                l=np.zeros(len(x),dtype=int);l[0]=-1;return l
        def fit(x):return np.zeros(len(x),dtype=int),M()
        e=PrecomputedCSAIMEvaluator();df=pd.DataFrame({'x':np.random.default_rng(3).random((25,2)).tolist()})
        with contextlib.redirect_stdout(io.StringIO()):
            v=e.run_csai_evaluation(df,'x',fit,n_repeats=1)
        self.assertTrue(np.isfinite(v))
        self.assertTrue(all(f['excluded_validation_noise']==1 for f in e.last_results['samples']))
        self.assertTrue(all(f['n_scored_groups']==1 for f in e.last_results['samples']))
    def test_corrected_ttest(self):
        a=np.array([.10,.12,.11,.13,.12]);b=a+.02
        m,se,t,p=corrected_resampled_ttest(a,b,training_size=80,validation_size=20)
        self.assertAlmostEqual(m,-.02);self.assertAlmostEqual(se,0.0)
        b2=b+np.array([0,.001,-.001,.002,0])
        d=a-b2;m,se,t,p=corrected_resampled_ttest(a,b2,80,20)
        self.assertAlmostEqual(se,np.sqrt((1/5+20/80)*d.var(ddof=1)))
        self.assertTrue(0<=p<=1)

    def test_csai_star(self):
        rng=np.random.default_rng(6)
        x=np.vstack([rng.normal(-5,.5,(40,2)),rng.normal(5,.5,(40,2))])
        class Side:
            def predict(self,v):return (v[:,0]>0).astype(int)
        def two(v):return (v[:,0]>0).astype(int),Side()
        e=PrecomputedCSAIMEvaluator()
        with contextlib.redirect_stdout(io.StringIO()):
            e.run_csai_evaluation(pd.DataFrame({'x':x.tolist()}),'x',two,n_repeats=2,n_permutations=10)
        r=e.last_results
        self.assertGreater(r['overall_csai_m_star'],0.8)
        f=r['samples'][0];self.assertAlmostEqual(f['score_star'],1-f['score']/f['random_baseline'])
        e1=PrecomputedCSAIMEvaluator()
        with contextlib.redirect_stdout(io.StringIO()):
            e1.run_csai_evaluation(pd.DataFrame({'x':x.tolist()}),'x',fit_one,n_repeats=1,n_permutations=5)
        self.assertAlmostEqual(e1.last_results['overall_csai_m_star'],0.0)   # one cluster = chance level
        with contextlib.redirect_stdout(io.StringIO()):
            e1.run_csai_evaluation(pd.DataFrame({'x':x.tolist()}),'x',fit_one,n_repeats=1,n_permutations=0)
        self.assertIsNone(e1.last_results['overall_csai_m_star'])

    def test_reference_null(self):
        def km(k):
            def f(v):
                m=KMeans(k,n_init=3,random_state=0).fit(v);return m.labels_,m
            return f
        cands={k:km(k) for k in (2,3,4)}
        rng=np.random.default_rng(7)
        c=np.array([[-8,-8],[8,-8],[0,8]])
        blobs=np.vstack([ci+rng.normal(0,1,(60,2)) for ci in c])
        e=PrecomputedCSAIMEvaluator()
        r=reference_null_test(e,pd.DataFrame({'x':blobs.tolist()}),'x',cands,n_reference=3,n_repeats=1,n_permutations=5)
        self.assertTrue(r['structure_detected']);self.assertEqual(r['selected'],3)
        gauss=rng.multivariate_normal([0,0],[[9,4],[4,4]],180)
        r=reference_null_test(e,pd.DataFrame({'x':gauss.tolist()}),'x',cands,n_reference=3,n_repeats=1,n_permutations=5)
        self.assertFalse(r['structure_detected']);self.assertIsNone(r['selected'])

if __name__=='__main__':unittest.main()
