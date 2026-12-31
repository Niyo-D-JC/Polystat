"""End-to-end tests for development-only diagnostics, frozen reviews and parameter uncertainty."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyRegressor
from sklearn.metrics import roc_auc_score

import polystat as ps


class ScientificTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = pd.DataFrame(dict(signal=rng.normal(size=480),noise=rng.normal(size=480),
                                   date=np.repeat(np.arange(12),40),zone=np.tile(["A","B"],240)))
        self.y = pd.Series((self.x.signal+rng.normal(0,.45,480)>0).astype(int),name="y")

    def test_select_with_metadata(self):
        x = self.x.assign(alias=3+2*self.y,mask=self.x.noise.where(self.y==1),
                          delayed=self.x.noise,received=self.x.date+1,expensive=self.x.noise)
        selector = ps.StableFeatureSelector(time_col="date",domain_col="zone",
            availability={"delayed":"received","signal":.99},costs={"expensive":20},max_cost=5,
            expected_signs={"signal":1},feature_groups={"signal":"measure","noise":"measure"},
            bootstrap=20,boruta_rounds=4,scenarios=[ps.StressScenario("unit","marginal")],
            max_psi=10)
        m = clone(selector).fit(x,self.y)
        self.assertIn("signal",m.selected_features_)
        self.assertEqual(m.summary().loc["signal","Décision"],"Conserver")
        self.assertEqual(list(m.transform(x)),list(m.get_feature_names_out()))
        self.assertTrue(m.audit_.loc[["delayed","expensive","mask","alias"],"blocked"].all())
        self.assertEqual(m.audit_.loc["signal","selection_frequency"],1.)
        self.assertGreater(m.audit_.loc["signal","conditional_gain"],0.)
        self.assertGreater(m.audit_.loc["signal","effect_low"],0.)
        self.assertIn("stress_unit",m.fold_details_)
        self.assertEqual(m.get_support().sum(),len(m.selected_features_))
        self.assertTrue(m.plot().data)
        self.assertEqual(len(m.pairs_),1)

    def test_continuous_collinear_and_cluster(self):
        d = self.x.assign(twin=self.x.signal,group=np.repeat(np.arange(120),4)).drop(columns="date")
        m = ps.StableFeatureSelector("lgd",group_col="group",bootstrap=5,boruta_rounds=0,
                                     missing_robustness=False).fit(d,self.x.signal+.1*self.x.noise)
        self.assertTrue(np.isinf(m.audit_.loc["signal","vif"]))
        self.assertLessEqual(len({"signal","twin"}&set(m.selected_features_)),1)
        self.assertNotIn("iv",m.audit_)
        self.assertNotIn("outage",m.audit_)
        with self.assertRaises(ValueError):
            ps.StableFeatureSelector().fit(d,self.y.iloc[::-1])

    def test_binary_and_leakage(self):
        x = pd.DataFrame({"flag":np.repeat([0,1],[900,100])})
        y = pd.Series(np.repeat([0,1,0,1],[855,45,60,40]))
        m = ps.PDModel().fit(x,y)
        self.assertEqual(m.discretizer_.cutpoints_["flag"],[1.])
        self.assertGreater(m.predict(x)[-1]-m.predict(x)[0],.25)
        leaked = x.assign(q=y.mask(y==0))
        with self.assertRaises(ValueError):
            ps.PDModel().fit(leaked,y)
        self.assertTrue(ps.leakage_audit(leaked,y).loc["q","blocked"])
        d = ps.credit_risk_demo(1200).rename(columns={"lgd":"a1","ead":"a2"})
        study = ps.AutoCompetition("default",models={"lr":LogisticRegression()},scenarios=[],
                                   time_col="year",discretization=True).fit(d)
        self.assertFalse({"a1","a2"}&set(study.features_))
        self.assertLess(study.evaluate(d).auc,.95)

    def test_pareto_nested_and_compromise(self):
        frame = pd.DataFrame({"gain":[3,2,2,1],"price":[15,10,10,10]})
        self.assertEqual(list(ps.pareto_frontier(frame,maximize=["gain"],minimize=["price"]).index),[0,1,2])
        d = self.x.assign(y=self.x.signal+.4*self.x.noise)
        m = ps.AutoCompetition("y",time_col="date",selection="pareto",
            models={"base":DummyRegressor(),"ridge":Ridge()},scenarios=[],folds=2,
            pareto_weights={"clean":1,"complexity":.1})
        m.fit(d,deployment=d[["signal","noise","zone"]])
        self.assertEqual(m.champion_,"ridge")
        self.assertEqual(len(m.deployment_shift_),3)
        self.assertIn("regret",m.decision())
        self.assertTrue(m.plot_frontier().data)
        self.assertEqual(m.diagnostics_["periods"],4)
        scores = m.nested_evaluate(d,outer_folds=2)
        self.assertEqual(len(scores),2)
        self.assertTrue((scores.score>-.3).all())

    def test_fold_selection_and_frozen_scores(self):
        d = self.x.assign(y=self.y).drop(columns="zone")
        def experiment(data):
            return ps.AutoCompetition("y",time_col="date",models={"lr":LogisticRegression()},
                selector=ps.StableFeatureSelector(folds=2,bootstrap=0,boruta_rounds=0,max_psi=20),
                imputation="median",discretization=True,scenarios=[]).fit(data)
        m = experiment(d)
        altered = d.copy()
        altered.loc[d.date>=9,"noise"] += 2000.
        n = experiment(altered)
        self.assertIn("signal",m.features_)
        self.assertEqual(len(m.fold_selection_),6)
        pd.testing.assert_frame_equal(m.fold_selection_,n.fold_selection_)
        np.testing.assert_allclose(m.predict(d[m.features_]),m.predict(d))
        self.assertTrue(ps.RiskReport().add_competition(m).pages)

    def test_intact_dates_and_groups(self):
        z = np.arange(60)
        for key in (dict(periods=z%12,block_size=3),dict(clusters=z%12)):
            r = ps.bootstrap_interval(lambda a:float(np.all(np.bincount(a.astype(int)%12)%5==0)),
                                      z,n_resamples=20,**key)
            self.assertTrue(r.samples.value.eq(1).all())
        with self.assertRaises(ValueError):
            ps.bootstrap_interval(np.mean,z,periods=z,clusters=z,block_size=4)
        with self.assertRaises(ValueError):
            ps.bootstrap_interval(np.mean,z,periods=z%3,block_size=3)

    def test_prediction_validation(self):
        d = self.x.assign(y=self.y,key=np.arange(len(self.y)))
        ref,test = d.iloc[:320],d.iloc[320:]
        features = ["signal","noise"]
        model = LogisticRegression().fit(ref[features],ref.y)
        pred = model.predict_proba(test[features])[:,1]
        scores = pd.DataFrame({"key":test.key,"score":pred}).iloc[::-1]
        review = ps.IndependentValidation(parameter="pd",observed="y",predicted="score",
            period="date",features=features)
        with tempfile.TemporaryDirectory() as folder:
            path = ps.save_model(model,Path(folder)/"model.joblib")
            with self.assertRaises(ValueError):
                review.run(test,model=path)
            r = review.run(test,model=path,trusted=True,reference=ref,n_resamples=20,
                protected=["zone"],id_col="key",implementations={"sql":scores},
                benchmarks={"alternative":pd.Series(.5,index=test.index)},variants={"c":model},
                scenarios=[ps.StressScenario("shock","marginal")],max_break=.05,
                actions={"Justifications absentes":{"owner":"Audit"}})
            r.export(Path(folder)/"report.html")
        self.assertAlmostEqual(r.metrics.auc,roc_auc_score(test.y,pred))
        self.assertAlmostEqual(r.metrics.gini,2*r.metrics.auc-1)
        self.assertTrue(0<r.metrics.ks<=1)
        self.assertTrue(np.isfinite(r.metrics.calibration_slope))
        self.assertIn("calibration_slope",r.tables["Incertitude"].index)
        self.assertEqual(r.tables["Réconciliation"].mismatches.sum(),0)
        self.assertIn("Audit",set(r.tables["Plan de remédiation"].owner))
        self.assertEqual(len(r.tables["Écarts entre populations"]),2)
        self.assertEqual(len(r.tables["Ruptures de biais"]),3)
        self.assertEqual(len(r.tables["Sensibilité et références"]),7)
        with self.assertRaises(ValueError):
            review.run(test.assign(score=pred),n_resamples=0,id_col="key",implementations={"bad":scores.iloc[1:]})

    def test_calibration_identification(self):
        d = pd.DataFrame({"p":np.repeat([.2,.8],100),"y":np.repeat([0,1,0,1],[80,20,20,80])})
        review = ps.IndependentValidation(parameter="pd",observed="y",predicted="p")
        r = review.run(d,n_resamples=0)
        self.assertAlmostEqual(r.metrics.calibration_intercept,0.,places=6)
        self.assertAlmostEqual(r.metrics.calibration_slope,1.,places=6)
        self.assertTrue(np.isnan(review.run(d.assign(p=.5),n_resamples=0).metrics.calibration_slope))

    def test_partition_intervals(self):
        d = self.x[["signal","zone"]].copy()
        d.loc[:30,"signal"] = np.nan
        r = ps.binning_uncertainty(ps.Discretizer(max_bins=3),d,self.y,n_resamples=20,
                                   periods=self.x.date,block_size=2)
        self.assertIn(("signal","cut","1"),r.summary.index)
        self.assertIn(("signal","iv","all"),r.summary.index)
        self.assertIn(("zone","woe","B01"),r.summary.index)
        self.assertTrue((r.summary.valid>1).all())
        self.assertEqual(len(r.failures),0)

    def test_complete_reselection(self):
        x = self.x[["signal","noise"]]
        rule = ps.StableFeatureSelector(bootstrap=0,boruta_rounds=0,folds=2)
        r = ps.selection_uncertainty(rule,x,self.y,n_resamples=20)
        self.assertEqual(len(r.samples),40)
        self.assertGreater(r.summary.loc["signal","selection_frequency"],.9)
        self.assertFalse(hasattr(rule,"audit_"))

    def test_review_policy_and_class_support(self):
        x = self.x[["signal","noise","date"]]
        selector = ps.StableFeatureSelector(time_col="date",min_relative_gain=1e6,
                                            bootstrap=0,boruta_rounds=0)
        selector.fit(x,self.y)
        self.assertIn("gain inférieur",selector.audit_.loc["signal","reason"])
        with self.assertRaisesRegex(ValueError,"Both classes"):
            selector.fit(x,(x.date>=8).astype(int))

    def test_score_uncertainty(self):
        d = self.x.assign(y=self.y)
        m = ps.AutoCompetition("y",features=["signal"],models={"lr":LogisticRegression()},
            scenarios=[],folds=3).fit(d)
        frame = m.oof_.copy()
        loss = (d.y.to_numpy()[frame.row]-frame.prediction)**2
        centered = loss-loss.groupby(frame.fold).transform("mean")
        self.assertAlmostEqual(m.strategies_.loc["lr","uncertainty"],centered.std()/np.sqrt(len(d)))
        self.assertFalse(m.frontier_.empty)

    def test_portfolio_and_scenarios(self):
        data = ps.credit_risk_demo(1500)
        m = ps.CreditRiskModel(["usage","overdue"],default_col="default",lgd_col="lgd",ead_col="ead",
                               lgd_model=ps.LGDModel("ridge"),ead_model=ps.EADModel("ridge"))
        results = ps.credit_uncertainty(m,data.iloc[:1200],data.iloc[1200:],n_resamples=20,
            scenario_draws=pd.DataFrame({"s":np.linspace(0,1,20)}),
            scenario=lambda d,z:d.assign(lgd=d.lgd*z.s))
        self.assertEqual(results.samples.el_total.iloc[0],0.)
        self.assertGreater(results.summary.loc["el_total","se"],0)
        self.assertFalse(hasattr(m,"models_"))
        params = pd.DataFrame({"pd":[.1,.2],"lgd":[.5,.4],"ead":[100.,100.]})
        r = ps.scenario_uncertainty(params,lambda s:ps.expected_loss(s.pd,s.lgd,s.ead))
        self.assertAlmostEqual(r.summary.estimate.iloc[0],6.5)

    def test_imputation_and_distributions(self):
        d = self.x[["signal","noise"]].copy()
        d.loc[::4,"signal"] = np.nan
        imp = ps.MultipleImputer(3,iterations=3).fit(d)
        completed = imp.transform(d)
        self.assertFalse(completed[0].isna().any().any())
        self.assertFalse(completed[0].equals(completed[1]))
        self.assertTrue(completed[0].equals(imp.transform(d)[0]))
        r = ps.pool_imputations([1.,2.,3.],[1.,1.,1.])
        self.assertAlmostEqual(r.variance.iloc[0],1+4/3)
        q = ps.QuantileRegression().fit(completed[0],self.y).predict_quantiles(completed[0])
        self.assertTrue((np.diff(q,axis=1)>=0).all())
        model = ps.BayesianRegression().fit(completed[0],self.y)
        self.assertTrue((model.interval(completed[0]).sd>model.interval(completed[0],predictive=False).sd).all())

    def test_conformal(self):
        y = np.arange(60)/100
        s = ps.ConditionalConformal().fit(y,np.zeros(60),np.repeat(["a","b"],30))
        p = s.predict([0,0],["a","b"])
        self.assertGreater(p.radius.iloc[1],p.radius.iloc[0])
        self.assertEqual(s.evaluate([0,2],[0,0],["a","b"]).empirical.tolist(),[1,0])
        with self.assertRaises(ValueError):
            s.predict([0],["unseen"])
        m = ps.AdaptiveConformal().fit(y,np.zeros(60))
        r = m.predict([0]).radius.iloc[0]
        self.assertEqual(len(m.history_),0)
        m.update(1.,0.,radius=r)
        self.assertLess(m.alpha_,.1)
        self.assertEqual(len(m.history_),1)
