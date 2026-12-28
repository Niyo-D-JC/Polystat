import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

import polystat as ps


class ImpairmentTests(unittest.TestCase):
    def setUp(self):
        self.loans = pd.DataFrame({"id": ["X", "Y", "Z"], "stage": [1, 2, 3], "months": 24,
                                   "eir": 0., "gross": [np.nan, np.nan, 100.]}, index=[9, 0, 3])
        self.paths = pd.MultiIndex.from_product(
            [self.loans.id, ["up", "down"], range(1, 25)], names=["id", "scenario", "month"]
        ).to_frame(index=False).assign(pd=.10, ead=100., lgd=.4, cashflow=2.)
        self.weights = {"up": .3, "down": .7}

    def test_sicr_priority_and_backstops(self):
        audit = ps.ifrs9_stage(pd.Series([30, 31, 89, 90, 90, 0, 0, 0], index=list("abcdefgh")),
                               impaired=[0, 0, 0, 0, 0, 1, 0, 0], rebut_90=[0, 0, 0, 0, 1, 0, 0, 0],
                               qualitative_sicr=[0]*6 + [1, 0], initial_pd=.02,
                               current_pd=[.02]*7 + [.04], relative_threshold=2.)
        self.assertEqual(list(audit.index), list("abcdefgh"))
        self.assertEqual(list(audit.stage), [1, 2, 2, 3, 2, 3, 2, 2])
        self.assertEqual(audit.loc["h", "reason"], "pd_increase")
        self.assertEqual(ps.ifrs9_stage(60, rebut_30=True).stage.iloc[0], 1)
        self.assertEqual(ps.ifrs9_stage(0, defaulted=True).stage.iloc[0], 3)
        with self.assertRaises(ValueError):
            ps.ifrs9_stage(-1)
        with self.assertRaises(ValueError):
            ps.ifrs9_stage(0, initial_pd=.04, current_pd=.08)

    def test_three_stages_and_reconciliation(self):
        result = ps.ifrs9_ecl(self.loans, self.paths.sample(frac=1, random_state=102), self.weights)
        assert_allclose(result.contracts.ecl, [4., 7.6, 52.])
        assert_allclose(result.contracts.ecl_12m, [4., 4., np.nan])
        assert_allclose(result.contracts.lifetime_ecl, [7.6, 7.6, 52.])
        self.assertAlmostEqual(result.total, result.by_stage().ecl.sum())
        self.assertAlmostEqual(result.total, result.scenarios.weighted_loss.sum())
        z = result.schedule
        self.assertAlmostEqual(z[(z.id == "X") & (z.scenario == "up")].marginal_pd.sum(), .19)

    def test_conditional_and_cumulative_curves(self):
        hazard = 1 - .9**(1/12)
        a = ps.ifrs9_ecl(self.loans, self.paths.assign(pd=hazard), self.weights, pd_kind="monthly")
        b = ps.ifrs9_ecl(self.loans, self.paths.assign(pd=1-.9**(self.paths.month/12)),
                         self.weights, pd_kind="cumulative")
        assert_allclose(a.contracts.ecl, b.contracts.ecl)
        assert_allclose(a.contracts.ecl, [4., 7.6, 52.])
        full = ps.ifrs9_ecl(self.loans, self.paths.assign(pd=1.), self.weights)
        assert_allclose(full.contracts.ecl, [40., 40., 52.])
        with self.assertRaises(ValueError):
            ps.ifrs9_ecl(self.loans, self.paths.assign(pd=1-self.paths.month/24),
                         self.weights, pd_kind="cumulative")

    def test_discount_and_short_terms(self):
        data = self.paths[self.paths.month <= 6].copy()
        data["pd"] = (data.month == 6).astype(float)
        data["cashflow"] = data.pd * 55
        result = ps.ifrs9_ecl(self.loans.assign(months=6, eir=.21), data, self.weights, pd_kind="monthly")
        assert_allclose(result.contracts.ecl, [40/1.1, 40/1.1, 50])
        assert_allclose(ps.amortizing_ead(100., 4, 0.), [100, 75, 50, 25])
        assert_allclose(ps.amortizing_ead(100., 4, .10, balloon=100.), 100)
        self.assertAlmostEqual(ps.amortizing_ead(100., 24, .1, balloon=100., prepayment_rate=.2)[12], 80.)

    def test_stage_three_only_and_floor_after_weighting(self):
        paths = self.paths[self.paths.id == "Z"].drop(columns=["pd", "ead", "lgd"])
        paths["cashflow"] = np.where(paths.scenario.eq("up"), 5., 1.)
        result = ps.ifrs9_ecl(self.loans.iloc[2:], paths, self.weights)
        self.assertAlmostEqual(result.total, 100 - .3*120 - .7*24)
        self.assertEqual(ps.ifrs9_ecl(self.loans.iloc[2:], paths.assign(cashflow=5.), self.weights).total, 0)

    def test_invalid_incomplete_or_duplicate_paths(self):
        for invalid in [self.paths.iloc[1:], self.paths.assign(month=1), self.paths.assign(pd=1.5),
                        self.paths.assign(ead=-1.), self.paths.assign(cashflow=np.nan),
                        self.paths.assign(id="orphan")]:
            with self.assertRaises(ValueError):
                ps.ifrs9_ecl(self.loans, invalid, self.weights)
        for w in [{"up": .7, "down": .7}, {"up": 1.1, "down": -.1}, {"up": 1.}]:
            with self.assertRaises(ValueError):
                ps.ifrs9_ecl(self.loans, self.paths, w)

    def test_renamed_columns(self):
        a = self.loans.rename(columns=dict(id="ref", months="duration", eir="rate", stage="s", gross="bal"))
        b = self.paths.rename(columns=dict(id="key", scenario="path", month="t", pd="hazard",
                                           ead="amount", lgd="severity", cashflow="paid"))
        result = ps.ifrs9_ecl(a, b, self.weights, id_col="ref", months_col="duration",
                              stage_col="s", eir_col="rate", gross_col="bal", path_id_col="key",
                              scenario_col="path", month_col="t", pd_col="hazard", ead_col="amount",
                              lgd_col="severity", cashflow_col="paid")
        assert_frame_equal(result.contracts, ps.ifrs9_ecl(self.loans, self.paths, self.weights).contracts)


class MacroTests(unittest.TestCase):
    def test_ttc_pit_and_intercept(self):
        ref = pd.Series([.01, .02, .10], index=[2, 1, 0])
        ttc = ps.calibrate_ttc(ref, .06, weights=[2., 1., 1.])
        self.assertAlmostEqual(np.average(ttc, weights=[2, 1, 1]), .06)
        self.assertTrue(ttc.is_monotonic_increasing)
        adverse = ps.ttc_to_pit(ttc, -1.5, .15)
        self.assertTrue((adverse > ttc).all())
        assert_allclose(ps.pit_to_ttc(adverse, -1.5, .15), ttc)
        assert_allclose(ps.ttc_to_pit([0, 1, .2], 0, 0), [0, 1, .2])
        with self.assertRaises(ValueError):
            ps.ttc_to_pit(.2, 0, 1.)

    def test_migrations(self):
        pairs = pd.DataFrame({"prev": ["A", "A", "B", "B"], "next": ["A", "B", "B", "D"],
                              "n": [9, 1, 8, 2]})
        cfg = dict(from_col="prev", to_col="next", weight_col="n", default_state="D")
        p = ps.transition_matrix(pairs, **cfg)
        assert_allclose(p, [[.9, .1, 0], [0, .8, .2], [0, 0, 1.]])
        pd2 = ps.transition_pd([p, p.iloc[::-1, ::-1]], 2, default_state="D")
        assert_allclose(pd2[2], [.02, .36, 1.])
        with self.assertRaises(ValueError):
            ps.transition_pd(p*.9, 3, default_state="D")
        with self.assertRaises(ValueError):
            ps.transition_matrix(pairs.iloc[:2], **cfg)
        with self.assertRaises(ValueError):
            ps.transition_matrix(pairs.assign(prev="D"), **cfg)

    def test_calendar_pairs_capture_intervening_default_and_skip_gaps(self):
        events = pd.DataFrame({"loan": [1, 1, 2, 1, 2], "date": ["2020-01-31", "2020-07-01",
                               "2020-01-01", "2021-01-01", "2021-02-01"],
                               "risk": ["A", "D", "B", "A", "A"]}, index=[5, 6, 8, 11, 12])
        options = dict(id_col="loan", date_col="date", rating_col="risk", default_state="D")
        pairs = ps.rating_pairs(events, **options)
        self.assertEqual(list(pairs.id), [1])
        self.assertEqual(list(pairs.to_grade), ["D"])
        with self.assertRaises(ValueError):
            ps.rating_pairs(pd.concat([events, events.iloc[:1]]), **options)

    def test_factor_scenarios_with_custom_schema(self):
        baseline = pd.DataFrame({"loan": [7, 7], "age": [1, 2], "probability": .03,
                                 "exposure": [100, 40], "corr": .15, "loss": .4})
        scenarios = pd.DataFrame({"state": ["U", "D", "U", "D"], "h": [2, 1, 1, 2],
                                  "cycle": [1., -1., 1., -1.]})
        paths = ps.scenario_paths(baseline, scenarios, id_col="loan", month_col="age",
                                  scenario_col="state", macro_month_col="h", factor_col="cycle",
                                  correlation="corr", pd_col="probability", ead_col="exposure", lgd_col="loss")
        loans = pd.DataFrame({"id": [7], "stage": [2], "months": [2], "eir": [.05]})
        z = ps.ifrs9_ecl(loans, paths, {"U": .4, "D": .6})
        self.assertGreater(z.scenarios.loss.iloc[1], z.scenarios.loss.iloc[0])
        self.assertAlmostEqual(z.total, np.average(z.scenarios.loss, weights=[.4, .6]))
        self.assertEqual(len(ps.ecl_plot(z).data), 1)

    def test_macro_and_joint_shocks(self):
        history = pd.DataFrame({"unemployment": [4., 5., 6., 7., 8.], "n": 1000, "events": [5, 10, 20, 40, 80]})
        model = ps.MacroPDModel(["unemployment"]).fit(history, defaults_col="events", count_col="n")
        self.assertTrue(model.predict(history).is_monotonic_increasing)
        self.assertAlmostEqual(model.predict(history, baseline_pd=.02).iloc[2], .02)
        baseline = pd.DataFrame({"id": ["c", "c", "d", "d"], "month": [1, 2, 1, 2],
                                 "pd": [.02, .02, np.nan, np.nan], "lgd": [.4, .4, np.nan, np.nan],
                                 "ead": [100, 90, np.nan, np.nan], "cashflow": [0., 0., 50., -5.]})
        scenarios = pd.DataFrame({"scenario": ["good", "good", "bad", "bad"], "month": [1, 2, 1, 2],
                                  "unemployment": [5, 5, 7, 7], "shift": [0, 0, .1, .1],
                                  "ead_x": [1, 1, 1.2, 1.2], "recovery_x": [1, 1, .5, .5]})
        z = ps.scenario_paths(baseline, scenarios, macro_model=model, lgd_shift_col="shift",
                              ead_multiplier_col="ead_x", recovery_multiplier_col="recovery_x")
        self.assertGreater(z.pd.iloc[4], z.pd.iloc[0])
        self.assertEqual(z.lgd.iloc[4], .5)
        self.assertEqual(z.ead.iloc[4], 120.)
        assert_allclose(z.cashflow.iloc[-2:], [25., -5.])
        with self.assertRaises(ValueError):
            ps.scenario_paths(baseline, scenarios.iloc[1:])
        with self.assertRaises(ValueError):
            ps.scenario_paths(baseline, scenarios, macro_model=model, factor_col="shift", correlation=.2)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.cases = pd.DataFrame({"case": ["a", "b", "c", "open", "other"],
                                   "start": ["2020-01-01"]*3 + ["2023-01-01"]*2,
                                   "closed": ["2021-01-01", "2020-02-01", None, "2024-01-01", None],
                                   "bal": [100, 100, 100, 200, 200], "segment": ["S"]*4 + ["T"]})
        self.flows = pd.DataFrame({"ref": ["a", "a", "b", "open", "open"],
                                   "date": ["2020-01-02", "2020-07-01", "2020-01-03",
                                            "2023-02-01", "2023-09-01"],
                                   "paid": [10, 50, 100, 40, 100], "fees": [0, 10, 0, 0, 0]})
        self.cfg = dict(id_col="case", flow_id_col="ref", default_date_col="start",
                        closed_date_col="closed", date_col="date", ead_col="bal",
                        recovery_col="paid", cost_col="fees", discount_rate=0., as_of="2023-04-01",
                        horizon_days=730, segment_col="segment", min_reference=2)

    def test_open_episodes_and_no_future(self):
        z = ps.project_workouts(self.cases, self.flows, **self.cfg)
        self.assertEqual(z.loc["open", "reference_n"], 2)
        self.assertAlmostEqual(z.loc["open", "observed_lgd"], .8)
        self.assertAlmostEqual(z.loc["open", "projected_lgd"], .6)
        self.assertEqual(z.loc["other", "status"], "insufficient_history")
        self.assertTrue(np.isnan(z.loc["other", "projected_lgd"]))
        self.assertEqual(z.loc["a", "status"], "closed")
        self.assertEqual(z.loc["c", "status"], "horizon")
        assert_frame_equal(z, ps.project_workouts(self.cases, self.flows.iloc[:-1], **self.cfg))
        stressed = ps.project_workouts(self.cases, self.flows, **self.cfg, recovery_haircut=.5, cost_uplift=1.)
        self.assertAlmostEqual(stressed.loc["open", "projected_lgd"], .775)

    def test_coverage_and_downturn_floor(self):
        data = pd.DataFrame({"year": [1, 1, 2, 3], "loss": [.2, .4, .3, .7]})
        cfg = dict(lgd_col="loss", period_col="year")
        out = ps.downturn_lgd(data, **cfg, downturn_periods={"early": [1, 2], "late": [3]})
        assert_allclose(out.long_run, .4)
        assert_allclose(out.downturn_lgd, .7)
        floor = ps.downturn_lgd(data, **cfg, downturn_periods={"a": [1]})
        assert_allclose(floor.downturn_lgd, .4)
        missing = ps.downturn_lgd(data, **cfg, downturn_periods={"a": [3, 4]})
        self.assertTrue(missing.downturn_lgd.isna().all())


class CapitalTests(unittest.TestCase):
    def test_basel_cre99_table1(self):
        # Published row for 1% PD, 2.5 years and the two SME turnover levels.
        result = ps.irb_rwa(.01, [.40, .40, .45, .25, .45, .85, .50, .85], 100,
                            asset_class=["corporate"]*2 + ["mortgage"]*2 + ["retail"]*2 + ["revolving"]*2,
                            sales_millions=[50, 5, 50, 50, 50, 50, 50, 50])
        assert_allclose(result.rwa, [82.06, 64.35, 56.40, 31.33, 45.77, 86.46, 19.14, 32.53], atol=.005)
        assert_allclose(result.rwa*.08, result.capital)
        assert_allclose(result.maturity_adjustment.iloc[2:], 1.)

    def test_default_and_parameter_floors(self):
        out = ps.irb_rwa([0, 1, 1], [.12, .5, .5], 100, defaulted=[0, 1, 1],
                         elbe=[0, .4, .6], pd_floor=.001, lgd_floor=.2)
        assert_allclose(out.rwa.iloc[1:], [125., 0.])
        assert_allclose(out.el, [.02, 40., 60.])
        with self.assertRaises(ValueError):
            ps.irb_rwa(1, .4, 100, defaulted=True)
        with self.assertRaises(ValueError):
            ps.irb_rwa(.1, .4, 100, asset_class="unknown")
        with self.assertRaises(ValueError):
            ps.irb_rwa(0, .4, 100)

    def test_aggregate_floor_once(self):
        sa = ps.standardized_rwa([100, 200], [.8, 1.])
        summary = ps.capital_summary([120, 10], sa.rwa, floor_ratio=.6)
        self.assertAlmostEqual(summary.floor_addon, 38.)
        self.assertAlmostEqual(summary.rwa, 168.)
        self.assertAlmostEqual(summary.capital, .08*168.)

    def test_institution_multiplier_and_index_integrity(self):
        ead = pd.Series([250, 400], index=["F", "S"])
        result = ps.irb_rwa(.012, .35, ead, asset_class=["bank", "sovereign"],
                            financial_multiplier=[True, False])
        self.assertAlmostEqual(result.correlation.F / result.correlation.S, 1.25)
        self.assertTrue(result.index.equals(ead.index))
        with self.assertRaises(ValueError):
            ps.irb_rwa(.01, .4, ead, asset_class=pd.Series(["bank", "corporate"], index=["S", "F"]))
        with self.assertRaises(ValueError):
            ps.capital_summary(result.rwa, -1, floor_ratio=.7)
        standard = ps.standardized_rwa(ead, .5)
        self.assertEqual(len(ps.rwa_plot(result, standard).data), 2)
