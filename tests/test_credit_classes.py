import unittest

import numpy as np
import pandas as pd
from scipy.stats import somersd
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score

import polystat as ps


class SomersTests(unittest.TestCase):
    def test_scipy_both_directions_and_gini(self):
        y = [0, 0, 0, 1, 1, 1]
        x = [.2, .5, .2, .8, .5, .4]
        self.assertAlmostEqual(ps.somers_d(y, x), somersd(y, x).statistic)
        self.assertAlmostEqual(ps.somers_d(y, x, condition_on="predicted"), somersd(x, y).statistic)
        self.assertAlmostEqual(ps.somers_d(y, x), 2*roc_auc_score(y, x)-1)

    def test_weighted_continuous_vs_explicit_pairs(self):
        rng = np.random.default_rng(42)
        y, x = rng.integers(0, 25, size=(2, 60)) / 25
        w = rng.uniform(0, 5, size=60)
        w[1:5] = 0.
        i, j = np.triu_indices(len(y), k=1)
        weight = w[i]*w[j]
        expected = (weight @ np.sign((y[i]-y[j])*(x[i]-x[j]))) / weight[y[i] != y[j]].sum()
        self.assertAlmostEqual(ps.somers_d(y, x, weights=w), expected)
        m = ps.credit_metrics(y, x, weights=w)
        self.assertAlmostEqual(m["concordance"], (1+expected)/2)
        self.assertAlmostEqual(m["somers_d"], expected)

    def test_degenerate_and_invalid_inputs(self):
        self.assertTrue(np.isnan(ps.somers_d([1, 1], [1, 2])))
        self.assertTrue(np.isnan(ps.somers_d([1, 2], [1, 2], weights=[0, 1])))
        self.assertEqual(ps.somers_d([1, 2], [0, 0]), 0.)
        self.assertAlmostEqual(ps.somers_d([1, 2, 3], [3, 2, 1]), -1.)
        self.assertTrue(np.isnan(ps.credit_metrics([.1]*3, [.2]*3)["r2"]))
        for w in [[1, -1], [np.nan, 0], [1, 2, 3], [0, 0]]:
            with self.assertRaises(ValueError):
                ps.somers_d([1, 2], [1, 2], weights=w)
        with self.assertRaises(ValueError):
            ps.somers_d(pd.Series([1, 2]), pd.Series([1, 2], index=[1, 0]))

    def test_borrower_resampling(self):
        y = np.arange(10.)
        x = y.copy()
        x[0], x[1] = 1, 0
        args = dict(n_resamples=100, clusters=np.repeat(range(5), 2), weights=y+1)
        result = ps.somers_interval(y, x, **args)
        self.assertEqual(result.units, 5)
        self.assertTrue(result.lower < result.upper)
        pd.testing.assert_series_equal(result, ps.somers_interval(y, x, **args))
        with self.assertRaises(ValueError):
            ps.somers_interval(y, x, clusters=np.ones(10))


class GradeTests(unittest.TestCase):
    def test_frozen_boundaries_drift_and_empty_grade(self):
        x = np.repeat([.1, .2, .3], 40)
        y = np.repeat([.2, .3, .7], 40)
        scale = ps.HomogeneousClasses("lgd", min_size=20).fit(x, y)
        ref = scale.reference_.copy()
        self.assertEqual(scale.transform([.18, .2, .9]).tolist(), ["LGD01", "LGD02", "LGD03"])
        np.testing.assert_allclose(scale.predict([.1, .9]), [.2, .7])
        report = scale.validate(x[:80], y[:80][::-1])
        pd.testing.assert_frame_equal(ref, scale.reference_)
        self.assertEqual(report.summary.empty_classes, 1)
        self.assertEqual(report.summary.inversions, 1)
        self.assertGreater(report.summary.psi, 0.)
        self.assertTrue(report.classes.loc["LGD03", "low_support"])
        self.assertTrue(np.isnan(report.classes.loc["LGD03", "observed"]))
        self.assertEqual(len(ps.class_validation_plot(report).data), 2)
        self.assertTrue(report.within.empty)

    def test_small_pools_ties_and_events(self):
        x = np.repeat([.02, .12, .5, .8], [5, 25, 30, 30])
        y = np.r_[np.zeros(24), np.ones(6), np.zeros(28), np.ones(2), np.zeros(7), np.ones(23)]
        scale = ps.HomogeneousClasses("pd", min_events=5, min_size=15, min_gap=.05).fit(x, y)
        self.assertTrue((scale.reference_.train_n >= 15).all())
        self.assertTrue((scale.reference_.estimate.diff().dropna() >= .05).all())
        self.assertEqual(len(scale.labels_), 2)
        result = scale.validate(x, y)
        self.assertTrue((result.classes.events >= 5).all())
        self.assertAlmostEqual(result.summary.psi, 0.)
        self.assertLess(result.adjacent.q_value.iloc[0], .01)
        self.assertTrue(len(scale.merges_) >= 2)

    def test_internal_contrast_one_pool(self):
        x = np.full(40, .3)
        y = np.repeat([.1, .5], 20)
        scale = ps.HomogeneousClasses("ccf").fit(x, y)
        result = scale.validate(x, y, subgroups=pd.Series(["a"]*20+["b"]*20, name="sector"))
        self.assertLess(result.within.q_value.iloc[0], .001)
        self.assertAlmostEqual(result.within.mean_range.iloc[0], .4)
        self.assertEqual(len(result.subgroups), 2)
        self.assertEqual(result.summary.class_somers_d, 0.)
        self.assertTrue(result.adjacent.empty)
        small = scale.validate(x, y, subgroups=pd.Series([None]+["b"]*39, name="sector"))
        self.assertFalse(small.within.testable.iloc[0])
        self.assertTrue(np.isnan(small.within.q_value.iloc[0]))

    def test_validation_controls(self):
        with self.assertRaises(ValueError):
            ps.HomogeneousClasses("ead", min_size=1).fit([1], [-1])
        with self.assertRaises(ValueError):
            ps.HomogeneousClasses("pd", min_events=2, min_size=2).fit([.1, .5], [0, 1])
        with self.assertRaises(ValueError):
            ps.HomogeneousClasses("pd", min_size=1).fit([.1, .5], [0, .5])
        with self.assertRaises(ValueError):
            ps.HomogeneousClasses("lgd", min_size=1).fit([.1, .2], [0, np.nan])

    def test_materiality_distinct_from_significance(self):
        x = np.full(100, .3)
        y = np.tile([.29, .31], 50)
        groups = pd.Series(np.repeat(["a", "b"], 50))
        scale = ps.HomogeneousClasses("lgd").fit(x, y)
        def result(tol, sample=y):
            return scale.validate(x, sample, subgroups=groups, tolerance=tol).within.iloc[0]
        self.assertEqual(result(.02).status, "within_tolerance")
        self.assertEqual(result(.0001).status, "inconclusive")
        self.assertEqual(result(.02, y + np.repeat([0., .1], 50)).status, "observed_excess")

    def test_facilities_workout_masks_and_recalibration(self):
        data = ps.credit_risk_demo(6000).rename(columns={"default": "flag", "lgd": "severity"})
        data["closed"] = data.index % 3 != 0
        data.loc[~data.closed, "severity"] = np.nan
        model = ps.CreditRiskModel(["overdue", "usage", "coverage", "segment"], default_col="flag",
            lgd_col="severity", ead_col="ead", drawn_col="drawn", limit_col="limit", closed_col="closed",
            lgd_model=ps.LGDModel("fractional"), ccf_model=ps.CCFModel("fractional"))
        model.fit(data[data.year < 2021]).fit_classes(data[data.year == 2022])
        test = data[data.year == 2023].copy()
        test.iloc[0, test.columns.get_loc("drawn")] = test.limit.iloc[0]
        grades = model.predict_classes(test.drop(columns=["flag", "severity", "ead", "closed"]))
        self.assertTrue(pd.isna(grades.ccf_class.iloc[0]))
        self.assertFalse(grades.ead_class.isna().any())
        checks = model.validate_classes(test, subgroup_cols=["segment"])
        self.assertEqual(set(checks), {"lgd", "ccf", "pd", "ead"})
        self.assertEqual(checks["lgd"].summary.n, test.severity.count())
        self.assertEqual(checks["ead"].summary.n, test.flag.sum())
        self.assertAlmostEqual(model.evaluate(test).loc["lgd", "somers_d"], checks["lgd"].summary.somers_d)
        model.calibrate_pd(data[data.year == 2021])
        with self.assertRaises(NotFittedError):
            model.predict_classes(test)
