import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import polystat as ps


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.before = pd.DataFrame(dict(key=["x", "z"], p=[2., 1.], v=[3., 10.]))
        self.after = pd.DataFrame(dict(key=["y", "x"], p=[2., 4.], v=[4., 7.]))
        self.args = dict(id_col="key", factors={"price": "p", "volume": "v"}, value=lambda d: d.p*d.v)

    def test_exact_interaction_and_reconciliation(self):
        a = ps.financial_attribution(self.before, self.after, **self.args)
        self.assertAlmostEqual(a.detail.loc["x", "price"], (4-2)*(3+7)/2)
        self.assertAlmostEqual(a.detail.loc["x", "volume"], (7-3)*(2+4)/2)
        self.assertAlmostEqual(a.totals.entries, 8.)
        self.assertAlmostEqual(a.totals.exits, -10.)
        self.assertAlmostEqual(a.totals.residual, 0.)
        np.testing.assert_allclose(a.detail.residual, 0.)
        self.assertEqual(len(a.by_group(pd.Series({"x":1, "z":2, "y":1}))), 2)
        self.assertEqual(a.plot().data[0].type, "waterfall")

    def test_sequential_sampled_and_changes(self):
        seq = ps.financial_attribution(self.before, self.after, method="sequential", **self.args)
        self.assertEqual(seq.totals.price, 6.)
        approx = ps.financial_attribution(self.before, self.after, method="sampled", permutations=200, **self.args)
        self.assertGreater(approx.standard_errors.loc["x", "price"], 0.)
        self.assertAlmostEqual(approx.totals.price, 10., delta=1.)
        self.assertAlmostEqual(approx.totals.residual, 0.)
        with self.assertRaises(ValueError):
            ps.financial_attribution(self.before.assign(extra=1), self.after.assign(extra=2), **self.args)
        with self.assertRaises(ValueError):
            ps.financial_attribution(self.before, self.after, **{**self.args, "factors":{"a":"v", "b":"v"}})

    def test_unchanged_book(self):
        a = ps.financial_attribution(self.before, self.before, **self.args)
        np.testing.assert_allclose(a.detail[a.drivers], 0.)
        a = ps.financial_attribution(self.before, self.after.assign(key=["b", "c"]), **self.args)
        self.assertAlmostEqual(a.totals.residual, 0.)

    def test_ifrs9_contract_attribution(self):
        loans = pd.DataFrame(dict(id=["x","y"], stage=[1,2], months=24, eir=.03, gross=100.))
        paths = pd.DataFrame(dict(id=np.repeat(["x","y"], 48), scenario=np.tile(np.repeat(["a","b"],24),2),
                                  month=np.tile(np.arange(1,25),4), pd=.03, lgd=.4, ead=100., cashflow=2.))
        paths.loc[paths.scenario == "b", "lgd"] = .6
        before = (loans, paths, {"a":.8,"b":.2})
        after = (loans.assign(stage=[2,3]), paths.assign(pd=.05), {"a":.2,"b":.8})
        result = ps.ifrs9_attribution(before, after)
        delta = ps.ifrs9_ecl(*after).total-ps.ifrs9_ecl(*before).total
        self.assertAlmostEqual(result.totals[result.drivers].sum(), delta)
        self.assertGreater(result.totals["stage"], 0.)
        self.assertGreater(result.totals["mix"], 0.)
        self.assertAlmostEqual(result.totals["eir"], 0.)
        with self.assertRaises(ValueError):
            ps.ifrs9_attribution((loans, paths.drop(columns="cashflow"), before[2]), after)


class UncertaintyTests(unittest.TestCase):
    def test_reproducibility_and_blocks(self):
        x = np.arange(60.)
        first = ps.bootstrap_interval(np.mean, x, block_size=6, n_resamples=100)
        second = ps.bootstrap_interval(np.mean, x, block_size=6, n_resamples=100)
        pd.testing.assert_frame_equal(first.samples, second.samples)
        self.assertGreater(first.summary.lower.iloc[0], 0.)
        result = ps.bootstrap_interval(lambda a,b: dict(delta=np.mean(a-b)), x, x+1, n_resamples=40,
                                       clusters=np.repeat(range(10), 6))
        self.assertAlmostEqual(result.summary.loc["delta", "upper"], -1.)
        with self.assertRaises(ValueError):
            ps.bootstrap_interval(np.mean, x, clusters=x, block_size=2)

    def test_refit_uncertainty_and_prior(self):
        x = pd.DataFrame(dict(value=np.arange(80.)))
        y = 2*x.value+1
        table = ps.refit_uncertainty(LinearRegression(), x, y, x[:2], n_resamples=20)
        np.testing.assert_allclose(table.lower, y[:2])
        self.assertAlmostEqual(ps.bayesian_rate(0, 10, prior=(1, 1))["mean"], 1/12)
        with self.assertRaises(ValueError):
            ps.bayesian_rate(4, 3)

    def test_split_conformal(self):
        y = np.arange(19.)
        c = ps.SplitConformal(coverage=.9).fit(y, np.zeros(len(y)))
        self.assertAlmostEqual(c.radius_, 17)
        self.assertAlmostEqual(c.predict([4.]).lower.iloc[0], -13.)
        p = ps.SplitConformal("binary", .8).fit([0,1]*20, [.1,.9]*20)
        self.assertEqual(p.evaluate([0,1],[.05,.95]).empirical, 1)
        self.assertTrue(p.predict([0.]).include_0.iloc[0])
        with self.assertRaises(ValueError):
            ps.SplitConformal(coverage=.99).fit([1], [1])


class ScenarioTests(unittest.TestCase):
    def test_hazards_and_collateral(self):
        z = pd.DataFrame(dict(owner=["A","A"], site=["X","Y"], region=["west","west"],
                              amount=[1000.,2000.], asset="shop", share=.5))
        paths = pd.DataFrame(dict(zone="west", hazard="water", year=2030, case="wet",
                                  source="test", p=[.1, 0., 1.], water=[.5, 1., 0.])).rename(columns={"zone":"region"})
        args = dict(issuer_col="owner", site_col="site", region_col="region", value_col="amount",
                    asset_col="asset", hazard_col="hazard", scenario_col="case", year_col="year",
                    probability_col="p", intensity_col="water", source_col="source", insured_col="share")
        curves = {("water","shop"): ([0.,.5,1.],[0.,.2,.6])}
        result = ps.hazard_portfolio(z, paths, curves, **args)
        self.assertAlmostEqual(result.issuers.net_aal.iloc[0], 3000*.13*.5)
        self.assertEqual(len(result.curves), 6)
        with self.assertRaises(ValueError):
            ps.hazard_portfolio(z.assign(region="south"), paths, curves, **args)
        impact = ps.collateral_stress(z.assign(credit=1000, damage=200, recovery=.7, insurance=40),
            ead_col="credit", value_col="amount", damage_col="damage", recovery_rate_col="recovery",
            insurance_col="insurance")
        self.assertAlmostEqual(impact.delta_loss.iloc[0],100.)
        self.assertAlmostEqual(impact.delta_loss.iloc[1],0.)

    def test_historical_and_stochastic_tail(self):
        factors = ps.factor_scenarios({"r": 0., "s":0.}, [[1., .4], [.4, 1.]], draws=25000, df=8)
        self.assertAlmostEqual(factors.cov().iloc[0, 1], .4, delta=.06)
        loss = pd.DataFrame(dict(stock=[1, 2, 4, 2], debt=[0, 0, 0, 2]))
        result = ps.stress_losses(loss, lambda x: x, confidence=.75)
        self.assertEqual(result["expected_shortfall"], 4.)
        self.assertAlmostEqual(result["contributions"].stock, 3.)
        self.assertAlmostEqual(result["tail_weights"].sum(), 1.)
        with self.assertRaises(ValueError):
            ps.factor_scenarios([0.,0.], [[1.,2.],[2.,1.]])

    def test_reverse_stress_and_feedback(self):
        x = ps.reverse_stress(lambda s: 100*(s >= .371), 50)
        self.assertAlmostEqual(x["severity"], .371, places=6)
        self.assertFalse(ps.reverse_stress(lambda s: s**2, 2)["breached"])
        net = pd.DataFrame([[0., .5],[.2,0.]], index=["a","b"], columns=["a","b"])
        y = ps.contagion({"b":0., "a":9.}, net)
        self.assertAlmostEqual(y.loc["b", "total"], 2.)
        with self.assertRaises(ValueError):
            ps.contagion({"b": 0., "a":9.}, net*10)

    def test_trajectory_and_book(self):
        firms = pd.DataFrame(dict(key=["one"], z=["x"], sales=[10000.], carbon=[10.],
                                  profit=[1500], interest=[100.], debt=[4500.], pd=[.03]))
        prices = pd.DataFrame(dict(year=[2030, 2030], case=["a","b"], price=[20., 40.], z="x", src="v1"))
        args = dict(scenario_col="case", year_col="year", source_col="src", price_col="price",
                    join_cols=["z"], id_col="key", revenue_col="sales", emissions_col="carbon", base_price=20.,
                    sensitivity=ps.ClimateSensitivity(log_spot=1., lgd=.5, pd_log_odds=4))
        stresses = ps.climate_paths(firms, prices, **args)
        adj, bridge = ps.climate_accounts(firms, stresses[1], issuer_col="key", ebitda_col="profit",
            interest_col="interest", debt_col="debt", pd_col="pd", coverage_beta=.25)
        self.assertAlmostEqual(bridge.stressed_ebitda.iloc[0], 1300.)
        self.assertAlmostEqual(adj.effects.pd_logit_shift.iloc[0], .5)
        book = pd.DataFrame(dict(pd=[.03], ead=[1000], lgd=[.4]), index=["one"])
        result = ps.stress_book([stresses[0],adj], credit=book, equity=pd.Series({"one":100}),
                                capital={"asset_class":"corporate"}, probabilities={"a":.25,"b":.75})
        self.assertAlmostEqual(result.summary.combined_loss.iloc[0], 0.)
        self.assertGreater(result.summary.delta_rwa.iloc[1], 0.)
        self.assertAlmostEqual(result.summary.weighted_loss.sum(), .75*result.summary.combined_loss.iloc[1])
        self.assertAlmostEqual(result.detail[("b",2030)]["credit"].pd.iloc[0], bridge.stressed_pd.iloc[0])
        with self.assertRaises(ValueError):
            ps.climate_paths(firms, prices.assign(z="bad"), **args)
        with self.assertRaises(ValueError):
            ps.stress_book(stresses, credit=book, probabilities={"a":1., "b":.1})
