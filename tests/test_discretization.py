"""Frozen predictor bins, anti-leakage checks and interpretable reference contrasts."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import make_pipeline

import polystat as ps


class DiscretizerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.d = pd.DataFrame(dict(x=rng.normal(size=480), c=rng.choice(["A","B","C"],480)))
        self.z = self.d.x+1.5*(self.d.c=="B")+rng.normal(size=len(self.d))
        self.y = (self.z > 0).astype(int)

    def test_numeric_generators(self):
        d = pd.DataFrame({"x":np.arange(100.)})
        for method in ("uniform","quantile","kmeans"):
            disc = ps.Discretizer(method=method,max_bins=4).fit(d)
            self.assertEqual(len(disc.cutpoints_["x"]),3)
            self.assertEqual(disc.tables_["x"].n.sum(),100)
            self.assertTrue(disc.tables_["x"].target_mean.isna().all())
            self.assertFalse(hasattr(clone(disc),"specs_"))
        np.testing.assert_allclose(ps.Discretizer(method="uniform",max_bins=4).fit(d).cutpoints_["x"],
                                   [24.75,49.5,74.25])
        model = ps.Discretizer(method="quantile",max_bins=4).fit(d)
        self.assertListEqual(model.tables_["x"].n.tolist(),[25]*4+[0])
        self.assertEqual(model.cutpoints_,ps.Discretizer(max_bins=4).fit(d,np.arange(100)%2).cutpoints_)

    def test_all_supervised_methods(self):
        for method in ("tree","ctree","chimerge","mdlp","merge"):
            targets = ["pd"] if method in ("chimerge","mdlp") else ["pd","continuous"]
            for target in targets:
                with self.subTest(method=method,target=target):
                    settings = dict(method=method, permutations=49, max_bins=4, fixed_splits={"x":[0.]},
                                    min_size=.08, monotonic="auto", min_gap=.01)
                    if target == "pd":
                        settings.update(min_events=2,min_non_events=3)
                    outcome = self.y if target=="pd" else self.z
                    disc = ps.Discretizer(target, **settings).fit(self.d,outcome)
                    self.assertIn(0.,disc.cutpoints_["x"])
                    for frame in disc.tables_.values():
                        t = frame[frame.kind=="regular"]
                        self.assertLessEqual(len(t),4)
                        self.assertTrue((t.n >= 39).all())
                        diff = t.target_mean.diff().dropna()
                        self.assertTrue((diff >= .01).all() or (diff <= -.01).all())
                        if target == "pd":
                            self.assertTrue((t.event >= 2).all() and (t.non_event >= 3).all())
                    self.assertEqual(disc.cutpoints_,clone(disc).fit(self.d,outcome).cutpoints_)

    def test_mdlp_and_permutation_signal(self):
        x = pd.DataFrame(dict(a=np.arange(200)))
        for method in ("mdlp","ctree","chimerge","merge"):
            model = ps.Discretizer(method=method,prebins=10,permutations=99)
            self.assertEqual(len(model.fit(x,(x.a>=100).astype(int)).cutpoints_["a"]),1)
            self.assertEqual(model.fit(x,x.a%2).cutpoints_["a"],[])

    def test_binary_woe_and_special_support(self):
        x = pd.DataFrame(dict(a=[0,0,1,1,2,2,3,3,-999,None]))
        y = [0,0,1,0,1,0,1,1,0,1]
        m = ps.Discretizer(method="expert",cuts=[2],special_values=[-999,-100],encoding="woe").fit(x,y)
        t = m.tables_["a"]
        self.assertAlmostEqual(t.loc["B01","woe"],np.log(3.5/1.5))
        self.assertGreater(t.iv.sum(),0)
        self.assertTrue(np.isfinite(t.woe).all())
        self.assertEqual(t.loc["SPECIAL_02","iv"],0)
        self.assertEqual(t.loc["MISSING","n"],1)
        self.assertEqual(t.loc["B01","lower"],-np.inf)
        self.assertEqual(t.loc["B02","upper"],np.inf)
        p = pd.DataFrame(dict(a=[-1e9,2,1e9,-999,-100,None]))
        self.assertEqual(m.transform_bins(p).a.tolist(),["B01","B02","B02","SPECIAL_01","SPECIAL_02","MISSING"])

    def test_explicit_categorical_groups(self):
        d = pd.DataFrame(dict(region=["A","A","B","B","C","C"],other=range(6)))
        m = ps.Discretizer(columns=["region"],method="expert",groups=[["A","C"],["B"]],
                           reference="manual",references={"region":{"value":"B"}},encoding="onehot").fit(d,[0,0,1,1,1,0])
        x = pd.DataFrame(dict(region=["C","B",None,"D"],other=[1,2,3,4]))
        z = m.transform(x)
        self.assertListEqual(list(z),list(m.get_feature_names_out()))
        self.assertEqual(m.references_["region"],"B02")
        self.assertNotIn("region__B02",z)
        self.assertEqual(z.region__UNKNOWN.tolist(),[0,0,0,1])
        self.assertEqual(z.region__MISSING.tolist(),[0,0,1,0])
        self.assertEqual(z.drop(columns="other").sum(axis=1).tolist(),[1.,0.,1.,1.])
        pd.testing.assert_series_equal(z.other,x.other)
        with self.assertRaises(ValueError):
            m.set_reference("region","lowest")

    def test_rare_and_unseen(self):
        d = pd.DataFrame(dict(code=["X"]*60+["Y"]*34+["R1"]*3+["R2"]*3))
        m = ps.Discretizer(rare_fraction=.04).fit(d)
        self.assertIn(["R1","R2"],m.groups_["code"])
        self.assertEqual(m.transform(pd.DataFrame({"code":["outside"]})).iloc[0,0],"UNKNOWN")
        all_missing = ps.Discretizer().fit(pd.DataFrame({"a":[np.nan]*6}),[0,1,1,0,1,0])
        self.assertEqual(all_missing.references_["a"],"MISSING")

    def test_reference_extrema_and_ties(self):
        x = pd.DataFrame(dict(x=range(12),z=range(12)))
        y = [1.,1.,1.,0.,0.,0.,0.,0.,.5,.5,.5,.5]
        for target in ("ccf","lgd","ead","continuous"):
            d = ps.Discretizer(target,method="expert",cuts=[4,8],reference="lowest",
                               per_column={"z":{"reference":"highest"}}).fit(x,y)
            self.assertEqual(d.references_,{"x":"B02","z":"B01"})
            self.assertTrue("woe" not in d.tables_["x"])
        with self.assertRaises(ValueError):
            ps.Discretizer("lgd",reference="manual",references={"x":"B01"}).fit(x,y)
        with self.assertRaises(ValueError):
            d.set_reference("z","MISSING")

    def test_manual_revision_safeguards(self):
        m = ps.Discretizer(columns=["x"],method="tree",fixed_splits=[0.]).fit(self.d,self.y)
        before = m.to_json()
        with self.assertRaises(ValueError):
            m.set_cutpoints("x",[-.2,.3],self.d,self.y)
        with self.assertRaises(ValueError):
            m.set_cutpoints("x",[0.],self.d,1-self.y)
        self.assertEqual(m.to_json(),before)
        m.set_cutpoints("x",[-.5,0.,.5],self.d,self.y,reference={"value":.1})
        self.assertEqual(m.references_["x"],"B03")
        self.assertEqual(m.cutpoints_,clone(m).fit(self.d,self.y).cutpoints_)
        self.assertAlmostEqual(m.tables_["x"].event.sum(),self.y.sum())

    def test_json_without_training_rows(self):
        for encoding in ("bins","onehot","woe","mean"):
            disc = ps.Discretizer(method="tree",encoding=encoding,reference="highest",
                                  special_values={"x":[-100]}).fit(self.d,self.y)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/"bins.json"
                payload = disc.to_json(path)
                self.assertNotIn("NaN",payload)
                self.assertNotIn("Infinity",payload)
                other = ps.Discretizer.from_json(path)
                pd.testing.assert_frame_equal(disc.transform(self.d),other.transform(self.d))
                pd.testing.assert_frame_equal(disc.reference_table_,other.reference_table_)
                self.assertEqual(other.to_json(),payload)
                invalid = json.loads(payload)
                invalid["rules"]["x"]["reference"] = "bad"
                with self.assertRaises(ValueError):
                    ps.Discretizer.from_json(json.dumps(invalid))

    def test_validation_and_stability(self):
        m = ps.Discretizer("lgd",method="merge",test="ks").fit(self.d.iloc[:350],self.z.iloc[:350])
        x,y = self.d.iloc[350:],self.z.iloc[350:]
        result = m.validate(x,y,subgroup=x.c)
        self.assertIn("kruskal",result.between.test.tolist())
        self.assertTrue(set(result.adjacent.test.dropna()) <= {"ks"})
        self.assertIn("q_value",result.within)
        ref = m.stability(self.d.iloc[:350])
        np.testing.assert_allclose(ref.summary.psi,0)
        drift = m.stability(x.assign(x=x.x+4),y,period=np.arange(len(y))%3)
        self.assertEqual(len(drift.summary),6)
        np.testing.assert_allclose(drift.detail.groupby(["period","variable"]).psi.sum().values,
            drift.summary.sort_values(["period","variable"]).psi.values)
        self.assertGreater(drift.summary.psi.max(),0.)
        self.assertIsInstance(m.plot("x",drift).to_json(),str)
        self.assertIsInstance(m.plot("x").to_json(),str)
        months = pd.date_range("2020-01-01",periods=len(x)).to_period("M")
        self.assertIsInstance(m.plot("x",m.stability(x,y,period=months)).to_json(),str)

    def test_target_column_is_not_a_predictor(self):
        d = self.d.assign(default=self.y)
        for model in (ps.Discretizer(), ps.PDModel(), ps.Scorecard()):
            with self.assertRaises(ValueError):
                model.fit(d,d.default)

    def test_fail_incompatible(self):
        for cfg in [dict(max_bins=1,fixed_splits=[0.]),dict(fixed_splits=[-30.]),dict(min_events=480),
                    dict(min_size=.49,fixed_splits=[1.]),dict(method="expert",cuts=[2.,0.]),
                    dict(method="tree",criterion="variance"),dict(method="bad"),dict(columns=["absent"])]:
            with self.subTest(cfg=cfg),self.assertRaises(ValueError):
                ps.Discretizer(**cfg).fit(self.d,self.y)
        with self.assertRaises(ValueError):
            ps.Discretizer(method="tree").fit(self.d)
        with self.assertRaises(ValueError):
            ps.Discretizer("ead").fit(self.d,self.z)
        with self.assertRaises(ValueError):
            ps.Discretizer().fit(self.d,self.y.iloc[::-1])
        for method in ("chimerge","mdlp"):
            with self.assertRaises(ValueError):
                ps.Discretizer("lgd",method=method).fit(self.d,self.z)

    def test_sklearn_cv_training_only(self):
        pipeline = make_pipeline(ps.Discretizer(method="tree",encoding="onehot"),LogisticRegression())
        splits = list(TimeSeriesSplit(n_splits=3).split(self.d))
        result = cross_validate(pipeline,self.d,self.y,cv=splits,return_estimator=True,error_score="raise")
        for (train,_),estimator in zip(splits,result["estimator"]):
            d = estimator[0]
            direct = clone(d).fit(self.d.iloc[train],self.y.iloc[train])
            self.assertEqual(d.to_json(),direct.to_json())
            self.assertEqual(d.tables_["x"].n.sum(),len(train))

    def test_competition_and_starter(self):
        d = self.d.assign(t=np.arange(len(self.y)),loss=self.z)
        config = dict(columns=["x"],method="tree",reference="highest")
        def run(frame):
            return ps.AutoCompetition("loss",models={"ridge":Ridge()},features=["x","c"],time_col="t",
                  imputation="median",scenarios=[],discretization=config).fit(frame)
        m = run(d)
        self.assertEqual(m.fold_bins_.train_n.tolist(),[120,240,360])
        self.assertAlmostEqual(m.contrasts().query("reference").effect.sum(),0.)
        d.loc[360:,"loss"] += 300.
        after = run(d)
        pd.testing.assert_frame_equal(m.fold_bins_,after.fold_bins_)
        np.testing.assert_allclose(m.oof_.prediction,after.oof_.prediction)
        plan = ps.inspect_dataset(d,parameter="lgd",target="loss",features=["x","c"])
        self.assertIs(plan.discretization,True)
        with tempfile.TemporaryDirectory() as folder:
            p = ps.starter_notebook(d,Path(folder)/"bins.ipynb",time_col="t",target="loss",features=["x","c"],
                                    parameter="lgd",discretization=config)
            code = p.read_text(encoding="utf-8")
            self.assertIn("references.csv",code)
            self.assertIn("fold_bins.csv",code)

    def test_model_contrasts(self):
        for model,y in [(ps.PDModel(),self.y),(ps.PDModel("scorecard"),self.y),
                        (ps.CCFModel("ridge"),self.z),(ps.LGDModel("fractional"),self.y),
                        (ps.EADModel("ridge"),self.z+10)]:
            estimator = clone(model).fit(self.d,y)
            self.assertEqual(set(estimator.discretizer_.columns_),set(self.d))
            c = estimator.contrasts()
            self.assertTrue((c[c.reference].effect == 0.).all())
            if "odds_ratio" in c:
                self.assertTrue((c[c.reference].odds_ratio == 1.).all())
            self.assertTrue(np.isfinite(estimator.predict(self.d)).all())
        model = ps.PDModel(discretization={"columns":["x"],"method":"tree"}).fit(self.d,self.y)
        self.assertEqual(model.discretizer_.columns_,["x"])
        model.discretizer_.set_reference("x","highest")
        with self.assertRaises(ValueError):
            model.predict(self.d)
        self.assertIsNone(ps.PDModel(discretization=False).fit(self.d,self.y).discretizer_)

    def test_scorecard_reference_points(self):
        card = ps.Scorecard(discretization=dict(columns=["x"],method="tree",reference="highest")).fit(self.d,self.y)
        np.testing.assert_allclose(card.explain(self.d).TOTAL,card.score_points(self.d))
        self.assertEqual(card.contrasts().query("reference").points.iloc[0],0.)
        self.assertTrue(np.isfinite(card.predict(self.d)).all())
        self.assertIsNotNone(card.summary())

    @unittest.skipUnless(find_spec("optbinning"),"Optional OptBinning")
    def test_optimal(self):
        for target, y in (("pd",self.y),("continuous",self.z)):
            disc = ps.Discretizer(target,method="optimal",max_bins=4,monotonic="auto",
                                 fixed_splits={"x":[0.]}).fit(self.d,y)
            self.assertIn(0.,disc.cutpoints_["x"])
            self.assertTrue(disc.reference_table_.status.isin(["OPTIMAL","FEASIBLE"]).all())
            self.assertTrue((disc.tables_["x"].query("kind == 'regular'").n>=24).all())
