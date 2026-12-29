import unittest

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import polystat as ps


class ESGDataTests(unittest.TestCase):
    def test_publication_cutoff_revisions_and_staleness(self):
        data = pd.DataFrame(dict(entity=["a", "a", "a", "b"], closing=["2020-12-31"]*2+["2021-12-31"]*2,
                                 known=["2021-03-01", "2021-05-01", "2022-03-02", "2022-04-04"],
                                 carbon=[10, 15, 20, 30]))
        kw = dict(id_col="entity", period_col="closing", published_col="known", as_of="2022-01-15",
                  max_age_days=365)
        latest = ps.esg_snapshot(data, **kw)
        self.assertEqual(latest.index.tolist(), ["a"])
        self.assertEqual(latest.carbon.iloc[0], 15)
        self.assertTrue(latest.stale.iloc[0])
        self.assertEqual(data.known.iloc[0], "2021-03-01")
        with self.assertRaises(ValueError):
            ps.esg_snapshot(pd.concat([data, data]), **kw)
        with self.assertRaises(ValueError):
            ps.esg_snapshot(data.assign(known="2018-01-01"), **kw)

    def test_scores_direction_coverage_and_controversies(self):
        z = pd.DataFrame(dict(co2=[70, 10], water=[np.nan, 0], jobs=[2, 9], board=[.75, .5],
                              severity=[np.nan, 4]))
        rules = [ps.ESGIndicator("co2", "E", 100, 0, 3), ps.ESGIndicator("water", "E", 10, 0),
                 ps.ESGIndicator("jobs", "S", 0, 5), ps.ESGIndicator("board", "G", 0, 1)]
        strict = ps.esg_scores(z, rules)
        self.assertTrue(np.isnan(strict.esg.iloc[0]))
        scores = ps.esg_scores(z, rules, min_coverage=.75, controversy_col="severity", exclusion_at=3)
        self.assertAlmostEqual(scores.esg.iloc[0], (30+40+75)/3)
        self.assertAlmostEqual(scores.E.iloc[1], 92.5)
        self.assertEqual(scores.E_coverage.iloc[0], .75)
        self.assertEqual(scores.S.iloc[1], 100.)
        self.assertTrue(pd.isna(scores.excluded.iloc[0]))
        self.assertTrue(scores.excluded.iloc[1])
        self.assertEqual(ps.esg_plot(scores).data[0].type, "heatmap")
        with self.assertRaises(ValueError):
            ps.esg_scores(z, rules, min_coverage=0)

    def test_book_reconciliation_includes_missing_companies(self):
        exposures = pd.Series(dict(a=200, b=100, c=500, d=200))
        snap = pd.DataFrame({"stale": [True, False, False], "tons": [3., 0., np.nan]},
                            index=["b", "c", "a"])
        z = ps.esg_coverage(exposures, snap, ["tons"]).loc["tons"]
        self.assertAlmostEqual(z.coverage, .5)
        self.assertEqual(z.missing, 200)
        self.assertEqual(z.unreported, 200)
        self.assertEqual(z.stale, 100)
        self.assertEqual(z.covered+z.missing+z.unreported+z.stale, z.total)

    def test_exceedance_not_sum_of_overlapping_probabilities(self):
        self.assertAlmostEqual(ps.exceedance_aal([0, .01, .1, 1], [100, 50, 0, 0]), 3.)
        for p, losses in [([.01, 1], [100, 0]), ([0, 1], [1, 2]), ([0, .2, .2, 1], [3, 2, 1, 0])]:
            with self.assertRaises(ValueError):
                ps.exceedance_aal(p, losses)

    def test_carbon_coverage_and_attribution(self):
        data = pd.DataFrame(dict(issuer=["a", "b", "c"], position=[100, 200, 100], value=[1000, 400, 0],
                                 income=[1e6, 2e6, 0], s1=[25, 30, 30], s2=[5, 10, 0],
                                 s3=[np.nan, 50, np.nan], quality=[1, 2, np.nan], sector=["x", "y", "x"]))
        kwargs = dict(id_col="issuer", exposure_col="position", revenue_col="income", value_col="value",
                      scope1_col="s1", scope2_col="s2", scope3_col="s3", group_col="sector", quality_col="quality")
        fp = ps.carbon_footprint(data, **kwargs)
        self.assertAlmostEqual(fp.summary.financed_12, 23)
        self.assertAlmostEqual(fp.summary.waci_12, (30+2*20)/3)
        self.assertAlmostEqual(fp.summary.waci_coverage_12, .75)
        self.assertAlmostEqual(fp.summary.financed_coverage_3, .5)
        self.assertAlmostEqual(fp.summary.weighted_quality, 5/3)
        self.assertAlmostEqual(fp.by_group.loc["y", "financed_3"], 25)
        self.assertTrue(np.isnan(fp.by_group.loc["x", "financed_3"]))
        self.assertTrue(pd.isna(fp.detail.loc["c", "attribution"]))
        with self.assertRaises(ValueError):
            ps.carbon_footprint(data.assign(value=10), **kwargs)
        with self.assertRaises(ValueError):
            ps.carbon_footprint(data.assign(issuer="a"), **kwargs)

    def test_physical_waterfall_and_curves(self):
        z = pd.DataFrame(dict(co=["a"], site=["12"], risk=["water"], value=[1000], probability=[.1],
                              reduction=[.2], insured=[.75], excess=[20], cap=[100]))
        z["loss"] = ps.damage_curve([1.5], [0, 1, 2], [0, .2, .4])
        args = dict(id_col="co", site_col="site", hazard_col="risk", value_col="value",
                    probability_col="probability", damage_col="loss", adaptation_col="reduction",
                    insured_col="insured", deductible_col="excess", limit_col="cap")
        out = ps.physical_risk(z, **args).iloc[0]
        self.assertAlmostEqual(out.gross_aal, 30)
        self.assertAlmostEqual(out.net_aal, 14)
        self.assertAlmostEqual(out.net_aal + out.avoided_aal + out.insured_aal, out.gross_aal)
        with self.assertRaises(ValueError):
            ps.physical_risk(pd.concat([z, z]), **args)
        with self.assertRaises(ValueError):
            ps.damage_curve([2.1], [1, 2], [.1, .9])
        with self.assertRaises(ValueError):
            ps.physical_risk(z.assign(probability=-.1), **args)


def scenario(year=2030, cost=10.):
    firms = pd.DataFrame(dict(co=["a", "b", "c"], sales=[1000., 500., 200.], pressure=[cost, 0., -cost],
                              beta=[2., 4., 1.]))
    return ps.climate_stress(
        firms, id_col="co", revenue_col="sales", name="synthetic", horizon_year=year,
        source="unit test", transition_cost_col="pressure",
        sensitivity=ps.ClimateSensitivity(pd_log_odds="beta", lgd=2, ccf=3, log_ead=2,
                                         log_recovery=2, log_spot=1, volatility=.4, spread_bps=1000))


class StressTests(unittest.TestCase):
    def test_sources_of_stress_and_no_double_count(self):
        z = pd.DataFrame(dict(name=["x"], rev=[10000], tonnes=[100], cut=[.25], new=[20],
                              share=[.2], ref=[200], net=[350], labour=[35], fine=[15], heat=[100]))
        args = dict(name="A", horizon_year=2040, source="v1", sensitivity=ps.ClimateSensitivity(log_spot=2),
                    id_col="name", revenue_col="rev", emissions_col="tonnes", pass_through_col="share",
                    abatement_col="cut", base_price=10., carbon_price="new", physical_col="net",
                    base_physical_col="ref", chronic_cost_col="heat", social_cost_col="labour",
                    governance_cost_col="fine")
        s = ps.climate_stress(z, **args)
        a = s.effects.loc["x"]
        self.assertAlmostEqual(a.carbon, 400.)
        self.assertAlmostEqual(a.physical, 250.)
        self.assertAlmostEqual(a.net_cost, 700.)
        self.assertAlmostEqual(a.spot_multiplier, np.exp(-.14))
        self.assertEqual(a.pd_logit_shift, 0.)
        self.assertEqual(len(ps.climate_plot(s).data), 4)
        for bad in [z.assign(cut=1.1), z.assign(rev=0), z.assign(net=np.nan), pd.concat([z, z])]:
            with self.assertRaises(ValueError):
                ps.climate_stress(bad, **args)
        with self.assertRaises(ValueError):
            ps.climate_stress(z, **{**args, "base_physical_col": None})
        with self.assertRaises(ValueError):
            s.align(["unknown"])

    def test_multiple_facilities_conversion_and_direct_exposure(self):
        z = pd.DataFrame(dict(id=["b", "a", "a"], risk=[0, .1, 1.], loss=[.4]*3,
                              bal=[30., 10., 50.], line=[100, 100, 50], factor=[.5, .2, np.nan]),
                         index=[3, 5, 1])
        args = dict(issuer_col="id", pd_col="risk", lgd_col="loss", ccf_col="factor",
                    drawn_col="bal", limit_col="line")
        out = ps.stress_credit(z, scenario(), **args)
        self.assertTrue(out.index.equals(z.index))
        self.assertTrue(np.isnan(out.ccf.loc[1]))
        self.assertAlmostEqual(out.pd.loc[5], expit(logit(.1)+.02))
        self.assertAlmostEqual(out.lgd.loc[5], .42)
        self.assertAlmostEqual(out.ead.loc[5], 10 + 90*.23)
        self.assertEqual(out.ead.loc[1], 50)
        self.assertEqual(out.pd.loc[1], 1)
        self.assertEqual(out.pd.loc[3], 0)
        self.assertAlmostEqual(out.base_el.loc[5], .1*.4*28)
        direct = ps.stress_credit(z, scenario(), issuer_col="id", pd_col="risk", lgd_col="loss", ead_col="bal")
        self.assertAlmostEqual(direct.ead.loc[5], 10*np.exp(.02))
        with self.assertRaises(ValueError):
            ps.stress_credit(z.assign(factor=np.nan), scenario(), **args)

    def test_ifrs9_stages_and_year_mapping(self):
        loans = pd.DataFrame(dict(id=[1, 2, 3], months=24, eir=0., gross=100., stage=[1, 2, 3]))
        base = loans.loc[loans.index.repeat(24), ["id", "stage"]].assign(
            month=np.tile(np.arange(1, 25), 3), pd=.03, lgd=.4, ead=100., scenario="one", issuer="a")
        base["year"] = np.where(base.month > 12, 2031, 2030)
        base["cashflow"] = np.where(base.month == 24, -2., 2.)
        trajectory = {2030: scenario(cost=0.), 2031: scenario(2031, cost=50.)}
        args = dict(issuer_col="issuer", stage_col="stage", year_col="year")
        stressed = ps.stress_credit_paths(base, trajectory, **args)
        self.assertEqual(stressed.cashflow.iloc[-1], -2.)
        self.assertAlmostEqual(stressed.cashflow.iloc[-2], 2*np.exp(-.1))
        ref = ps.ifrs9_ecl(loans, base, {"one": 1.}).contracts
        result = ps.ifrs9_ecl(loans, stressed, {"one": 1.}).contracts
        self.assertAlmostEqual(result.ecl.loc[1], ref.ecl.loc[1])
        self.assertGreater(result.ecl.loc[2], ref.ecl.loc[2])
        self.assertGreater(result.ecl.loc[3], ref.ecl.loc[3])
        with self.assertRaises(ValueError):
            ps.stress_credit_paths(base, {2030: scenario()}, **args)

    def test_market_and_pricing(self):
        stress = scenario()
        market = ps.analyze_market(ps.market_demo(), "a")
        out = ps.stress_market(market, stress)
        self.assertAlmostEqual(out.stressed_price.loc["a"], market.indicators.close.iloc[-1]*np.exp(-.01))
        self.assertEqual(out.attrs["disclaimer"], ps.DISCLAIMER)
        opt = ps.stress_option(stress, "a", S=100, K=105, T=2, r=.02, sigma=.22)
        self.assertAlmostEqual(opt.stressed, ps.black_scholes(100*np.exp(-.01), 105, 2, .02, .224))
        curve = ps.ZeroCurve([1, 5], [.02, .02])
        bond = ps.stress_bond(stress, "a", curve, maturity=5, base_spread_bps=20)
        self.assertAlmostEqual(bond.stressed, 100*np.exp(-.023*5))
        self.assertLess(bond.change, 0.)
        self.assertEqual(ps.stress_bond(stress, "b", curve, maturity=1).change, 0.)

    def test_esg_optimization_coverage_and_reconciliation(self):
        p = ps.Portfolio.from_parameters({"a": .1, "b": .05, "c": .07}, np.eye(3))
        intensity = pd.Series({"c": 50, "b": 0, "a": 100})
        scores = pd.Series({"b": 90, "a": 50, "c": 75})
        excluded = pd.Series({"c": True, "b": False, "a": False})
        kw = dict(carbon_budget=30, scores=scores, min_esg=75, excluded=excluded, target_return=.06)
        fit = ps.optimize_esg(p, intensity, **kw)
        np.testing.assert_allclose(fit.weights, [.3, .7, 0.], atol=1e-8)
        self.assertGreaterEqual(fit.weights @ scores, 75.)
        stress = scenario()
        parts = ps.stress_portfolio(fit.weights, stress)
        reval = ps.stress_market(pd.Series(1., index=p.mu.index), stress)
        self.assertAlmostEqual(parts.contribution.sum(), fit.weights @ reval["return"])
        ref = pd.Series({"a": .23, "b": .77, "c": 0})
        track = ps.optimize_esg(p, intensity, benchmark=ref, **kw)
        np.testing.assert_allclose(track.weights, ref, atol=1e-7)
        with self.assertRaises(ValueError):
            ps.optimize_esg(p, intensity, max_weight=.5, **kw)
        with self.assertRaises(ValueError):
            ps.optimize_esg(p, intensity.drop("c"), **kw)
        with self.assertRaises(ValueError):
            ps.optimize_esg(p, intensity, **{**kw, "excluded": excluded.astype("boolean").mask(excluded)})
