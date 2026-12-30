"""Tests for fold-local and sequential imputation across tasks."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

import polystat as ps


class ImputationTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(80, dtype=float)
        self.d = pd.DataFrame(dict(time=x, x=x, z=2*x+1, c=np.where(x < 40, "low", "high"),
                                   y=x+np.sin(x)))
        self.d.loc[[3,12,25,48,69], ["z", "c"]] = np.nan

    def test_strict_clock_ties_and_groups(self):
        train = pd.DataFrame(dict(t=[2,2,1,1,3], unit=["A","A","A","B","B"],
                                  z=[np.nan,20.,10.,5.,np.nan]))
        imp = ps.DataImputer("ffill", group_col="unit", time_col="t", fill_value=-1)
        self.assertEqual(imp.fit_transform(train).z.tolist(), [10.,20.,10.,5.,5.])
        test = pd.DataFrame(dict(t=[5,4,4,5,4], unit=list("AAABC"), z=[np.nan,40.,np.nan,np.nan,np.nan]),
                            index=[7,4,22,5,1])
        actual = imp.transform(test)
        self.assertEqual(actual.z.tolist(), [40.,40.,20.,5.,-1.])
        self.assertTrue(actual.index.equals(test.index))
        self.assertEqual(imp.transform(test.iloc[:1]).z.iloc[0], 20.)

    def test_temporal_prefix_invariance(self):
        d = pd.DataFrame(dict(t=range(5), z=[1.,3.,5.,np.nan,1000.]))
        expected = dict(ffill=5, rolling_mean=3, rolling_median=3, ewm=3.5, seasonal=3)
        for method, value in expected.items():
            imp = ps.DataImputer(method, time_col="t", alpha=.5, period=2)
            result = imp.fit_transform(d)
            self.assertAlmostEqual(result.z.iloc[3], value)
            pd.testing.assert_frame_equal(result.iloc[:4], imp.fit_transform(d.iloc[:4]))

    def test_statistical_defaults_group_fallback_and_flags(self):
        f = pd.DataFrame(dict(g=["a","b","a","a"], z=[1.,41.,9.,np.nan],
                              c=["L","H","L",None], absent=[np.nan]*4))
        for method in ["constant","mean","median","mode","group_mode","group_median"]:
            imputer = ps.DataImputer(method, group_col="g", add_indicator=True, fill_value=-4)
            x = imputer.fit_transform(f)
            self.assertFalse(x.isna().any().any())
            self.assertListEqual(list(x), list(imputer.get_feature_names_out()))
            self.assertEqual(x.z__missing.sum(), 1)
            self.assertTrue((x.absent == -4).all())
            self.assertTrue(imputer.audit_.loc["absent","all_missing"])
        self.assertEqual(x.z.iloc[-1], 5.)
        self.assertEqual(imputer.transform(f.tail(1).assign(g="new")).z.iloc[0], 9.)

    def test_predict_mixed_fields_and_replay(self):
        for method in ["predictive", "iterative", "knn", "forest"]:
            imputer = ps.DataImputer("median", columns=["z","x","c"], per_column={"z":method,"c":method},
                order=["z","c"], covariates={"z":["x"],"c":["x"]}, max_iter=2)
            z = imputer.fit_transform(self.d)
            pd.testing.assert_frame_equal(z, imputer.transform(self.d.assign(y=-10)))
            self.assertFalse(z.isna().any().any())
            self.assertEqual(z.loc[69,"c"], "high")
            self.assertLess(abs(z.loc[69,"z"]-139), 8)
            self.assertEqual(len(imputer.chain_), 4 if method == "iterative" else 2)
            np.testing.assert_array_equal(z.z[self.d.z.notna()], self.d.z.dropna())
            self.assertFalse(hasattr(clone(imputer), "chain_"))

    def test_masks_and_panel(self):
        d = self.d.assign(entity=np.arange(len(self.d))%2)
        original = d.copy()
        for mask in ("random", "block"):
            r = ps.compare_imputations(d, ["mean","ffill",{"strategy":"knn","n_neighbors":3}],
                time_col="time", history_col="entity", exclude=["y"], mask=mask, gap=1)
            self.assertEqual(set(r.imputer.columns_), {"x","c","z"})
            self.assertTrue((r.details.groupby(["feature","fold","repeat"]).n.nunique() == 1).all())
            self.assertEqual(r.best,r.leaderboard.index[0])
            self.assertTrue(np.isfinite(r.details.loss).all())
        pd.testing.assert_frame_equal(d, original)

    def test_parameter_grid(self):
        pipeline = make_pipeline(ps.RobustPreprocessor(columns=["x","z","c"]), Ridge())
        grid = GridSearchCV(pipeline, {"robustpreprocessor__imputation":["median","predictive"]},
                            cv=3, error_score="raise").fit(self.d, self.d.y)
        self.assertTrue(np.isfinite(grid.best_score_))

    def test_supervised_cartesian_product_and_out_of_sample(self):
        def fit(d):
            return ps.AutoCompetition("y", features=["x","z","c"], time_col="time", history_col="entity",
                models={"a":Ridge(), "b":Ridge(alpha=2)}, scenarios=[], imputation=[None,"median","ffill"]).fit(d)
        d = self.d.assign(entity=np.arange(len(self.d))%2)
        study = fit(d)
        self.assertEqual(len(study.leaderboard_), 6)
        self.assertEqual(set(study.imputation_results_.imputation), {"native","median","ffill"})
        self.assertEqual(study.best_imputation_, study.imputation_results_.iloc[0].imputation)
        d.loc[70:,"z"] = 1.e8
        after = fit(d)
        pd.testing.assert_frame_equal(study.oof_.query("row < 60"), after.oof_.query("row < 60"))
        self.assertTrue(np.isfinite(study.predict(d)).all())

    def test_survival_and_specialized(self):
        d = self.d.assign(duration=lambda d:100-d.x,event=lambda d:d.x%2)
        study = ps.AutoCompetition(("duration","event"),features=["x","z","c"],
            models={"cox":ps.WeightedCox()},imputation="median",scenarios=[]).fit(d)
        self.assertTrue(np.isfinite(study.predict(d)).all())
        r = ps.run_task(self.d, "clustering", features=["x","z"], imputation=["median","predictive"])
        self.assertIn("imputation_selection",r.tables)
        self.assertEqual(len(r.output),len(d))

    def test_imputation_preserves_image_preview(self):
        frame = pd.DataFrame(dict(img=[1]*6, x=[0,1,2]*2, y=[1]*3+[2]*3, z=[1.,2.,np.nan,8.,9.,10.]))
        result = ps.run_task(frame, "segmentation", group_col="img", x_col="x", y_col="y",
                             features=["z"], k=2, imputation=["median","mean"])
        self.assertIn("imputation",result.tables)
        self.assertIn("imputation_selection",result.tables)
        self.assertEqual(result.tables["image"].shape,(2,3))

    def test_repeated_sequence_clock(self):
        frame = self.d.assign(seq=np.arange(len(self.d))//5, pos=np.arange(len(self.d))%5,
                              label=np.arange(len(self.d))%2)
        result = ps.run_task(frame, "sequence", target="label", group_col="seq", time_col="pos",
                             features=["x","z"], imputation=["ffill","median"])
        self.assertEqual(result.tables["imputation_details"].fold.nunique(),3)
        self.assertEqual(len(result.output),20)

    def test_generation_keeps_original_schema_and_audit(self):
        imp = {"strategy":"median","add_indicator":True}
        for method, opts in (("tabular",{}),("image",{"image_shape":[1,2]})):
            result = ps.run_task(self.d, "generation", features=["x","z"], method=method,
                                 samples=5, imputation=imp, **opts)
            self.assertListEqual(list(result.output),["x","z"])
            self.assertIn("imputation",result.tables)
            self.assertIn("imputer",result.fitted)
            self.assertFalse(result.output.isna().any().any())

    def test_starter_and_rejections(self):
        with tempfile.TemporaryDirectory() as folder:
            p = ps.starter_notebook(self.d, Path(folder)/"start.ipynb", target="y", features=["x","z","c"],
                                    time_col="time", imputation=["mean","predictive"])
            content = json.loads(p.read_text(encoding="utf-8"))
            code = "".join("".join(c["source"]) for c in content["cells"])
            self.assertIn("study.imputation_results_", code)
        for kwargs in (dict(strategy="ffill"), dict(strategy="group_mode"),
                       dict(strategy="forest",columns=["x","z"],covariates={"x":["y"]}),
                       dict(strategy="iterative",columns=["x","z"],order=["x"])):
            with self.assertRaises(ValueError):
                ps.impute(self.d, **kwargs)
