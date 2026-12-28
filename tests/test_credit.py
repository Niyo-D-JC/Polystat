import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal
from sklearn.base import clone

import polystat as ps


class CohortTests(unittest.TestCase):
    def test_calendar_horizon_and_censoring(self):
        data = pd.DataFrame({
            "t": ["2020-02-29"] * 6,
            "d": ["2021-02-28", "2021-03-01", None, None, "2020-02-29", "2020-05-01"],
            "end": ["2021-03-01", "2021-03-01", "2021-02-28", "2020-12-01",
                    "2021-02-28", "2020-05-01"],
        }, index=list("abcdef"))
        y = ps.default_target(data, reference_col="t", default_date_col="d", observed_until_col="end")
        self.assertEqual(y.fillna(-1).tolist(), [1, 0, 0, -1, -1, 1])
        self.assertTrue(y.index.equals(data.index))

    def test_cohorts_and_duplicates(self):
        data = pd.DataFrame({"batch": [1, 1, 1, 2], "key": [1, 2, 3, 1], "bad": [0, 0, 0, 1]})
        cfg = dict(cohort_col="batch", default_col="bad", id_col="key")
        table, avg = ps.default_rates(data, **cfg)
        assert_allclose(table.rate, [0, 1])
        self.assertAlmostEqual(avg.loc["all", "mean_rate"], .5)
        self.assertAlmostEqual(avg.loc["all", "pooled_rate"], .25)
        with self.assertRaises(ValueError):
            ps.default_rates(data.assign(key=1), **cfg)


class ExposureTests(unittest.TestCase):
    def test_raw_rates_and_full_lines(self):
        balance = pd.Series([50, 50, 100, 110], index=list("dbac"))
        ccf = ps.realized_ccf(balance, 100, [110, 30, 102, 125])
        self.assertTrue(ccf.index.equals(balance.index))
        assert_allclose(ccf, [1.2, -.4, np.nan, np.nan])
        assert_allclose(ps.ead_from_ccf(balance, 100, [.3, -.4, .5, .5]), [65, 30, 100, 110])
        self.assertTrue(np.isnan(ps.realized_ccf(99, 100, 101, min_undrawn=1)))
        assert_allclose(ps.realized_lgd(100, [150, 0], [0, 20]), [-.5, 1.2])
        self.assertAlmostEqual(ps.expected_loss(.02, .4, ps.ead_from_ccf(60, 100, .5)), .64)

    def test_cash_flow_dates_and_unresolved_recoveries(self):
        cases = pd.DataFrame({"id": ["b", "a"], "amount": [500, 1000],
                              "start": ["2021-01-01"] * 2, "rate": [.05, .1]}, index=[5, 7])
        flows = pd.DataFrame({"ref": ["a", "a", "a"], "payment": [550., 110., 50.],
                              "cost": [11., 0., 0.],
                              "t": ["2022-01-01", "2021-01-01", "2023-01-01"]}, index=[6, 8, 3])
        cfg = dict(id_col="id", default_date_col="start", ead_col="amount", flow_id_col="ref",
                   date_col="t", recovery_col="payment", cost_col="cost", discount_rate="rate")
        result = ps.workout_lgd(cases, flows, as_of="2022-01-01", **cfg)
        self.assertEqual(list(result.index), ["b", "a"])
        assert_allclose(result.lgd, [1, .4])
        assert_allclose(result.pv_recoveries, [0, 610])
        assert_allclose(result.n_flows, [0, 2])
        assert_allclose(ps.workout_lgd(cases, flows.iloc[:0], **cfg).lgd, 1)
        for invalid in [flows.assign(ref="x"), flows.assign(t="2020-01-01"), flows.assign(cost=-1)]:
            with self.assertRaises(ValueError):
                ps.workout_lgd(cases, invalid, **cfg)

    def test_invalid_inputs(self):
        for fn, args in [(ps.realized_lgd, (0, 0)), (ps.expected_loss, (1.1, .2, 20)),
                         (ps.ead_from_ccf, (1, 100, -.5)), (ps.expected_loss, ([.2], [.4, .7], 10)),
                         (ps.realized_ccf, ([10, 20], np.nan, 40)),
                         (ps.expected_loss, (pd.Series([.1, .2]), pd.Series([.4, .3], index=[1, 0]), 1))]:
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                fn(*args)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = ps.credit_risk_demo(1800)
        cls.train = data[data.year < 2022]
        cls.cal = data[data.year == 2022]
        cls.test = data[data.year == 2023]
        cls.variables = ["usage", "overdue", "segment", "coverage", "drawn", "limit"]

    def model(self, **options):
        defaults = dict(features=self.variables, default_col="default", lgd_col="lgd", ead_col="ead",
                        drawn_col="drawn", limit_col="limit", lgd_model=ps.LGDModel("fractional"),
                        ccf_model=ps.CCFModel("fractional"))
        return ps.CreditRiskModel(**{**defaults, **options})

    def test_pd_methods_and_calibration(self):
        cols = ["usage", "segment"]
        for method in ("logit", "scorecard", "forest"):
            est = ps.PDModel(method).fit(self.train[cols], self.train.default)
            calibrated = est.calibrate(self.cal[cols], self.cal.default)
            self.assertAlmostEqual(calibrated.predict(self.cal[cols]).mean(), self.cal.default.mean(), places=9)
            calibrated.calibrate(self.cal[cols], self.cal.default, "isotonic")
            assert_allclose(calibrated.predict_proba(self.test[cols]).sum(axis=1), 1)
            self.assertIn("AUC", est.evaluate(self.test[cols], self.test.default))
        self.assertIs(ps.credit.Scorecard, ps.Scorecard)

    def test_relabeling_and_no_future_inputs(self):
        fitted = self.model().fit(self.train).calibrate_pd(self.cal)
        pred = fitted.predict(self.test[self.variables])
        names = {c: f"f{i}" for i, c in enumerate(self.train.columns)}
        renamed = clone(self.model()).set_params(
            default_col=names["default"], lgd_col=names["lgd"], ead_col=names["ead"],
            drawn_col=names["drawn"], limit_col=names["limit"], features=[names[c] for c in self.variables])
        renamed.fit(self.train.rename(columns=names)).calibrate_pd(self.cal.rename(columns=names))
        assert_frame_equal(pred, renamed.predict(self.test.rename(columns=names)))
        assert_frame_equal(pred, fitted.predict(self.test.assign(default=0, ead=12345, lgd=.999)))
        assert_allclose(pred.el, pred.pd * pred.lgd * pred.ead)
        report = fitted.evaluate(self.test)
        self.assertEqual(report.loc["lgd", "n"], self.test.default.sum())
        self.assertEqual(report.loc["pd", "n"], len(self.test))
        self.assertAlmostEqual(report.loc["el", "observed"], (self.test.lgd * self.test.ead).sum()/len(self.test))
        stress = fitted.predict(self.test, margins={"pd": 1., "lgd": .05, "ccf": .05})
        assert_allclose(stress.pd, 1.)
        self.assertTrue((stress.el >= pred.el).all())
        with self.assertRaises(ValueError):
            fitted.predict(self.test, margins={"pd": -.01})

    def test_default_only_and_open_workouts(self):
        data = self.train.copy()
        idx = data.index[data.default.eq(1)]
        data["closed"] = data.default
        data.loc[idx[0], ["lgd", "closed"]] = [np.nan, 0]
        data.loc[idx[1], "drawn"] = data.loc[idx[1], "limit"]
        fitted = self.model(closed_col="closed").fit(data)
        self.assertEqual(fitted.counts_["lgd"], len(idx)-1)
        self.assertEqual(fitted.counts_["ccf"], len(idx)-1)
        result = fitted.predict(data.loc[[idx[1]]])
        self.assertTrue(result.ccf.isna().all())
        self.assertEqual(result.ead.iloc[0], data.loc[idx[1], "drawn"])
        self.assertNotIn("el", fitted.evaluate(data).index)
        dirty = data.copy()
        dirty.loc[dirty.default.eq(0), ["lgd", "ead"]] = [-100., -50.]
        same = clone(fitted).fit(dirty)
        assert_frame_equal(fitted.predict(self.test), same.predict(self.test))

    def test_direct_and_fractional_models(self):
        model = self.model(ccf_model=None, ead_model=ps.EADModel("ridge")).fit(self.train)
        self.assertNotIn("ccf", model.predict(self.test))
        self.assertTrue((model.predict(self.test).ead >= 0).all())
        X = pd.DataFrame({"feature": np.arange(20)})
        for method in ("forest", "ridge", "fractional"):
            est = ps.LGDModel(method).fit(X, np.linspace(0, 1, 20))
            self.assertGreater(est.predict(X)[-1], est.predict(X)[0])
        assert_allclose(ps.CCFModel().fit(X, np.full(20, 1.2)).predict(X), 1.2)
        with self.assertRaises(ValueError):
            ps.LGDModel("fractional").fit(X, np.linspace(0, 1.1, 20))
        self.assertAlmostEqual(ps.credit_metrics([1, 2], [2, 2], weights=[3, 1])["bias"], .75)

    def test_per_component_inputs_and_no_defaults_at_evaluation(self):
        features = {"pd": ["usage"], "lgd": ["coverage"], "ccf": ["overdue", "usage"]}
        model = self.model(features=features).fit(self.train)
        cohort = self.test.loc[self.test.default.eq(0)]
        report = model.evaluate(cohort)
        self.assertEqual(set(report.index), {"pd", "el"})
        self.assertEqual(report.loc["el", "observed"], 0.)
        self.assertAlmostEqual(ps.expected_loss(pd=.10, lgd=.3, ead=500), 15.)
        with self.assertRaises(ValueError):
            ps.credit_metrics([0, 1], .2)
        with self.assertRaises(ValueError):
            model.predict(cohort, margins={"pd": cohort.usage.iloc[::-1]})

    def test_reject_leakage_and_bad_labels(self):
        for c in ["default", "lgd", "ead"]:
            with self.assertRaises(ValueError):
                self.model(features=[c, "coverage"]).fit(self.train)
        with self.assertRaises(ValueError):
            self.model().fit(self.train.assign(default=.1))
        with self.assertRaises(ValueError):
            self.model().fit(self.train.assign(lgd=np.nan))
        with self.assertRaises(ValueError):
            ps.PDModel().fit(self.train[self.variables], self.train.default.iloc[::-1])


class ConservatismTests(unittest.TestCase):
    def test_binomial_zero_defaults_and_separate_adjustment(self):
        report = ps.margin_of_conservatism([0]*10 + [0, 1, 0, 1], parameter="pd",
            segments=["low"]*10 + ["high"]*4, category_a={"low": .01, "high": .02},
            category_b=.005, adjustment=.002)
        self.assertAlmostEqual(report.loc["low", "moc_c"], 1 - .05 ** .1)
        assert_allclose(report.moc_total, report.moc_a + report.moc_b + report.moc_c)
        assert_allclose(report.best_estimate, report["mean"] + .002)
        assert_allclose(report.estimate, (report.best_estimate + report.moc_total).clip(upper=1))
        self.assertEqual(len(ps.moc_plot(report).data), 3)

    def test_bootstrap_whole_clusters_and_reproducibility(self):
        values = [0, 0, .4, .4, .4, .9, .9]
        cfg = dict(parameter="lgd", clusters=[1, 1, 2, 2, 2, 3, 3], n_resamples=500)
        z = ps.margin_of_conservatism(values, **cfg)
        assert_frame_equal(z, ps.margin_of_conservatism(values, **cfg))
        self.assertEqual(z.units.iloc[0], 3)
        self.assertGreater(z.moc_c.iloc[0], 0)
        self.assertAlmostEqual(z["mean"].iloc[0], np.mean(values))

    def test_degenerate_and_invalid_segments(self):
        z = ps.margin_of_conservatism([.2]*20, parameter="ccf")
        self.assertEqual(z.status.iloc[0], "review_zero_c")
        self.assertTrue(z.estimate.isna().all())
        for cfg in [dict(category_b=-.1), dict(clusters=[1]*5), dict(segments=["A", "B"]),
                    dict(segments=["a"]*5, category_a={"b": .1}), dict(confidence=1)]:
            with self.assertRaises(ValueError):
                ps.margin_of_conservatism([0, 0, 0, 1, 1], parameter="pd", **cfg)
