import unittest,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sklearn.base import clone
from polystat.advanced import *
from polystat.advanced.common import bh
from polystat.advanced.features import safe_ratio
from polystat.advanced.survival import weighted_cox_fit,pairwise_fit
from polystat.advanced.competition import empirical_percentile,survival_folds
from polystat.advanced.domain import effective_sample_size,quantile_align
from polystat.advanced.demo_data import credit_demo,survival_demo,longitudinal_demo

class TestFeatures(unittest.TestCase):
    def test_seed(self):
        self.assertEqual(DEFAULT_RANDOM_STATE,102)
        pd.testing.assert_frame_equal(credit_demo()[0],credit_demo()[0])
    def test_recipe(self):
        x=pd.DataFrame({"a":[1.,0.,np.nan],"b":[0.,2.,3.]})
        z=FeatureRecipe(({"kind":"ratio","name":"r","a":"a","b":"b"},{"kind":"nonzero","name":"flag","a":"a"})).fit_transform(x)
        self.assertTrue(np.isnan(z.r.iloc[0])); self.assertTrue(np.isnan(z.flag.iloc[2])); self.assertFalse("r" in x)
    def test_future_excluded(self):
        base,vis=longitudinal_demo(20)
        a=longitudinal_features(vis,base,"id","day",["value"],anchor="landmark",baseline_window=(-100,-80),late_window=(-40,0),baseline_reference=-99)
        z=vis.copy(); z.loc[z.day>99,"value"]=100000
        b=longitudinal_features(z,base,"id","day",["value"],anchor="landmark",baseline_window=(-100,-80),late_window=(-40,0),baseline_reference=-99)
        pd.testing.assert_frame_equal(a,b); self.assertEqual(len(a),20)
    def test_duplicate_days(self):
        d=pd.DataFrame({"id":[1,1,1],"t":[0,0,1],"v":[0,2,3]})
        z=longitudinal_features(d,[1,2],"id","t",["v"],anchor=1,baseline_window=(-1,-1),late_window=(0,0),scale=1)
        self.assertEqual(z.loc[1,"visit__v__baseline"],1)
        self.assertEqual(z.loc[1,"visit__v__slope"],2)
        self.assertEqual(z.loc[2,"visit__v__n"],0)
    def test_history(self):
        d=pd.DataFrame({"id":[1,1,1,2],"s":[-2,-1,2,-1],"end":[-1,5,6,0],"category":["A","B","FUTURE","C"]})
        h=HistoryFeatures("id","s","end","category").fit(d,[1],0)
        z=h.transform(d,[1,2],0)
        self.assertEqual(z.loc[1,"history__n"],2); self.assertEqual(z.loc[1,"history__completed"],1)
        self.assertNotIn("FUTURE",h.levels_); self.assertEqual(z.loc[2,"history__unknown_category_n"],1)
    def test_preprocess(self):
        x=pd.DataFrame({"v":np.arange(100.),"c":["a","b"]*50,"constant":1}); p=RobustPreprocessor().fit(x)
        names=list(p.get_feature_names_out()); self.assertNotIn("constant",names)
        a=p.transform(pd.DataFrame({"v":[50.],"c":["unknown"]})); b=p.transform(pd.DataFrame({"v":[50.,999.],"c":["unknown","z"]})); assert_allclose(a[0],b[0]); self.assertTrue(np.isfinite(a).all())
class TestStats(unittest.TestCase):
    def test_bh(self): assert_allclose(bh([.01,.04,.03,.002]),[.02,.04,.04,.008])
    def test_inference(self):
        g=np.random.default_rng(102); x=pd.DataFrame(g.normal(size=(500,2)),columns=["a","b"]); y=1+2*x.a-3*x.b+g.normal(0,.1,500)
        m=InferenceRegression(covariance="hc3").fit(x,y); assert_allclose(m.params_,[1,2,-3],atol=.03)
        self.assertGreater(m.statistics_["R-squared"],.99); self.assertIn("CI_lower",m.coefficients_)
        from scipy.special import expit
        yy=g.binomial(1,expit(-.5+1.5*x.a)); lr=InferenceRegression(family="binomial").fit(x,yy)
        self.assertGreater(lr.coefficients_.loc["a","odds_ratio"],2)
    def test_associations(self):
        x=pd.DataFrame({"a":[1,2,3,7,8,9],"b":[2,4,6,14,16,18],"c":["x"]*3+["y"]*3}); y=[0,0,0,1,1,1]
        a=kruskal_screen(x,y); self.assertTrue((a.H>0).all()); self.assertAlmostEqual(correlations(x).iloc[0].correlation,1)
        cat=categorical_associations(x.assign(y=y),["c","y"]); self.assertGreater(cat.iloc[0].cramers_v_corrected,.9)
        self.assertTrue(np.isinf(vif(x[["a","b"]])).all())
    def test_chimerge(self):
        x=np.r_[np.arange(50.),np.nan,np.inf,-np.inf]; y=np.r_[np.zeros(25),np.ones(25),0,1,0]
        m=ChiMerge(max_intervals=3).fit(x,y); self.assertLessEqual(len(m.bins_)-1,3)
        self.assertEqual(m.counts_.sum(),50); z=m.transform([-1000,1000,np.nan,np.inf,-np.inf])
        self.assertEqual(list(z[2:]),["MISSING","+INF","-INF"]); self.assertNotEqual(z[0],z[1])
    def test_scorecard(self):
        X,y,_=credit_demo(600); m=Scorecard().fit(X.iloc[:420],y.iloc[:420])
        z=X.iloc[420:].copy(); z.loc[z.index[0],"sector"]="NEVER_SEEN"; p=m.predict(z); self.assertTrue((p>=0).all() and (p<=1).all())
        assert_allclose(m.explain(z).TOTAL,m.score_points(z)); self.assertTrue((m.score_1000(z)<=1000).all())
        self.assertIn("Gini",m.evaluate(z,y.iloc[420:]))
        self.assertAlmostEqual(m.stability(X.iloc[:420]).max(),0.)
        self.assertAlmostEqual(m.grade_report(z,y.iloc[420:]).frequency.sum(),1)
    def test_permutation(self):
        X,y,_=credit_demo(500); m=Scorecard().fit(X.iloc[:350],y.iloc[:350])
        from sklearn.metrics import roc_auc_score
        t=grouped_permutation(m.predict,X.iloc[350:],y.iloc[350:],roc_auc_score,groups={"risk":["debt_ratio"],"tenure":["tenure_years"]},repeats=3)
        self.assertEqual(set(t.feature),{"risk","tenure"}); self.assertTrue(np.isfinite(t.mean_drop).all())
        a=ale(m.predict,X.iloc[350:],"debt_ratio"); self.assertAlmostEqual(np.average(a.ALE,weights=a.n),0)
class TestSurvival(unittest.TestCase):
    def test_ties(self):
        y=np.array([[5,1],[5,0],[7,1],[9,0]]); r=[3,2,1,0]
        p=ComparablePairs(y); self.assertEqual(p.score(r),1); self.assertEqual(p.score([0]*4),.5)
        i,j=p.pairs(); self.assertIn((0,1),list(zip(i,j)))
        self.assertEqual(len(i),4)
    def test_weighted_cindex_reference(self):
        gen=np.random.default_rng(102); t=gen.integers(1,9,80); e=gen.integers(0,2,80); r=gen.integers(-3,4,80); w=gen.integers(0,4,80)
        p=ComparablePairs(np.c_[t,e]); i,j=p.pairs()
        num=np.sum(w[i]*w[j]*((r[i]>r[j])+.5*(r[i]==r[j]))); den=np.sum(w[i]*w[j])
        self.assertAlmostEqual(p.score(r,w),num/den)
    def test_sample_pairs(self):
        X,y=survival_demo(100); p=ComparablePairs(y)
        a,b=p.pairs(max_pairs=50); c,d=p.pairs(max_pairs=50); assert_allclose(a,c); assert_allclose(b,d); self.assertEqual(len(a),50)
    def test_cox_unit_weights(self):
        X,y=survival_demo(120); z=RobustPreprocessor().fit_transform(X)
        a=weighted_cox_fit(z,y,alpha=.4)[0]; b=weighted_cox_fit(z,y,np.ones(len(y)),alpha=.4)[0]; assert_allclose(a,b)
        c=WeightedCox().fit(X,y); s=c.predict_survival(X.iloc[:8],[0,2,10]); assert_allclose(s[:,0],1); self.assertTrue((np.diff(s,axis=1)<=0).all())
    def test_models(self):
        X,y=survival_demo(140)
        for m in [PairwiseRanker(),KernelRanker(max_samples=150),StableCox(repeats=3),DiscreteHazard(),MartingaleForest(n_estimators=30)]:
            m=clone(m).fit(X,y); p=m.predict(X); self.assertTrue(np.isfinite(p).all()); self.assertGreater(concordance(y,p),.55)
    def test_cox_inference(self):
        X,y=survival_demo(300); X=X[["patient__age","history__episodes","measure__baseline"]]
        m=CoxInference().fit(X,y); self.assertGreater(m.coefficients_.loc["measure__baseline","hazard_ratio"],1)
        self.assertEqual(len(m.schoenfeld_),int(y.event.sum()))
    def test_domain(self):
        g=np.random.default_rng(102); a=pd.DataFrame(g.normal(size=(120,5)),columns=list("abcde")); b=a.iloc[:100].copy()
        model=GuardedDomainWeights(min_group=30).fit(a,b); self.assertAlmostEqual(model.weights_.mean(),1)
        self.assertGreaterEqual(effective_sample_size(model.weights_),.8*len(a)); self.assertFalse(model.report_["used"])
        out,applied=quantile_align(a,b+1,["a"],min_count=30); self.assertEqual(list(out.columns),list(b.columns))
    def test_nested(self):
        X,y=survival_demo(200); config=SurvivalConfig(outer_folds=3,inner_folds=2,stress_repeats=1)
        scenarios=[StressScenario("mask","missing",("measure__marker",)),StressScenario("mix","case_mix",case_mix_column="patient__age")]
        e=RobustSurvivalExperiment(config,models={"cox":WeightedCox(),"pair":PairwiseRanker()},scenarios=scenarios).fit(X.iloc[:160],y.iloc[:160])
        self.assertEqual(e.oof_.notna().all(axis=1).sum(),160)
        self.assertEqual(len(e.predict(X.iloc[160:])),40)
        a=e.predict(X.iloc[160:161]); b=e.predict(X.iloc[160:]); assert_allclose(a[0],b[0])
        self.assertIn("C-index",e.evaluate(X.iloc[160:],y.iloc[160:])); self.assertEqual(len(e.bootstrap(12)),4)
        for selected in e.recipes_.values(): self.assertAlmostEqual(sum(selected["weights"].values()),1.)
        with tempfile.TemporaryDirectory() as td:
            out=e.submit(Path(td)/"submission.csv",X.iloc[160:],ids=np.arange(40)); self.assertEqual(len(out),40)
class TestVisual(unittest.TestCase):
    def test_dashboard(self):
        from polystat.advanced import visuals
        import matplotlib.pyplot as plt
        data=pd.DataFrame({"feature":["<script>unsafe</script>","b"],"mean_drop":[.1,.2],"std":[.02,.03]})
        fig=visuals.importance_plot(data)
        with tempfile.TemporaryDirectory() as td:
            p=Dashboard().add("Demo",facts={"AUC":.8},charts={"Importance":fig},tables={"Importance":data},interactive=data.set_index("feature")[["mean_drop"]]).export(Path(td)/"demo.html")
            text=p.read_text(); self.assertIn("data:image/png;base64",text); self.assertIn("Export CSV",text); self.assertNotIn("<script>unsafe</script>",text)
        plt.close(fig)
class TestIntegration(unittest.TestCase):
    def test_partitions_and_persistence(self):
        X,y,t=credit_demo(600); d=X.assign(target=y,time=t,id=np.arange(len(X)))
        part=DataPartitions(d.iloc[:400],d.iloc[400:500],d.iloc[500:],target="target",id_cols=("id",),time_col="time")
        m=Scorecard().fit_split(part)
        self.assertIn("AUC",m.evaluate_split("oot"))
        self.assertNotIn("id",part.features)
        with tempfile.TemporaryDirectory() as td:
            p=save_model(m,Path(td)/"scorecard.joblib"); assert_allclose(m.predict_split("test"),load_model(p,Scorecard).predict_split("test"))
        with self.assertRaises(ValueError): DataPartitions(d.iloc[:400],d.iloc[400:500],d.iloc[:100],target="target",time_col="time")
    def test_novartis_schema(self):
        from polystat.advanced.presets import NovartisFeatureBuilder,synthetic_novartis
        b,r=synthetic_novartis(20); a=NovartisFeatureBuilder().fit(b,r); X=a.transform(b,r)
        t,tr=synthetic_novartis(8,test=True,random_state=103); tr["QS2"]=tr["QS2"].iloc[:0]; Z=a.transform(t,tr)
        self.assertEqual(list(X.columns),list(Z.columns));self.assertEqual(len(Z),8)
        self.assertNotIn("PROGRESSDAY",X);self.assertEqual(len(a.target(b)),20)
    def test_asof_count(self):
        events=pd.DataFrame({"id":[1,1,1],"t":[1,2,3]}); obs=pd.DataFrame({"id":[1,1,2],"t":[2,4,4]})
        assert_allclose(historical_count(events,obs,"id","t","t"),[1,3,0])
if __name__=="__main__": unittest.main()
