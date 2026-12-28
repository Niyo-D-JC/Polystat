import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd

import polystat as ps


class VanillaTests(unittest.TestCase):
    def test_reference_and_limits(self):
        self.assertAlmostEqual(ps.black_scholes(100,100,1,.05,.2),10.450583572185565)
        assert_allclose(ps.black_scholes(100,[90,110],0,.05,.2), [10,0])
        self.assertAlmostEqual(ps.black_scholes(100,100,1,-.01,0,"put"),100*np.expm1(.01))
        self.assertRaises(ValueError, ps.greeks,100,100,0,.03,.2)
        self.assertRaises(ValueError, ps.black_scholes,100,100,1,.03,-.05)
        self.assertRaises(ValueError, ps.black_scholes,100,100,1,.03,.05,"buy")

    def test_parity_and_inversion(self):
        for r,q in ((.05,.03),(-.01,0.)):
            c,p = [ps.black_scholes(91,100,.7,r,.31,s,q) for s in ("call","put")]
            self.assertAlmostEqual(c-p,91*np.exp(-q*.7)-100*np.exp(-r*.7))
            for s,price in (("call",c),("put",p)):
                self.assertAlmostEqual(ps.implied_volatility(price,91,100,.7,r,s,q),.31)
        self.assertRaises(ValueError, ps.implied_volatility,2,110,100,1,.02)
        self.assertRaises(ValueError, ps.implied_volatility,100,100,100,1,.02)
        self.assertEqual(ps.implied_volatility(0,100,110,1,0),0)

    def test_five_greeks_against_finite_differences(self):
        for side in ("call","put"):
            base = (101,98,.7,.04,.27)
            actual = ps.greeks(*base,side,.02)
            numerical = ps.finite_greeks(ps.black_scholes,*base,relative_step=1e-4,option_type=side,q=.02)
            for key in ("delta","gamma","theta","vega","rho"):
                self.assertAlmostEqual(actual[key],numerical[key],places=5)
            self.assertEqual(ps.Pricing.compute_greeks(98,.7,101,.27,.04,side,.02),actual)

    def test_tree(self):
        call = ps.binomial_price(100,100,1,.05,.2,steps=600)
        self.assertAlmostEqual(call,ps.black_scholes(100,100,1,.05,.2),places=2)
        self.assertAlmostEqual(call,ps.binomial_price(100,100,1,.05,.2,steps=600,american=True))
        american = ps.binomial_price(70,100,1,.05,.2,"put",american=True)
        self.assertGreaterEqual(american,30.)
        self.assertGreater(american,ps.black_scholes(70,100,1,.05,.2,"put"))

    def test_spreads(self):
        spots = [80,90,100,110,120]
        assert_allclose(ps.call_spread(spots,90,110,0,.02,.2),[0,0,10,20,20])
        assert_allclose(ps.butterfly_spread(spots,90,100,110,0,.02,.2),[0,0,10,0,0])

    def test_quote_selection(self):
        quotes = pd.DataFrame(dict(S=[100]*5, K=[100]*5, T=[1,1,1,0,1],
            callBid=[8,100,4,1,0],callAsk=[10,101,2,2,0],putBid=[7,5,0,0,0],
            putAsk=[7.2,8,0,0,0],C=[8,6,6,3,200]),index=[5,4,3,2,1])
        result = ps.Pricing(data=quotes).calculate_greeks(0.)
        self.assertEqual(result.iv_status.tolist(),["ok","ok","ok","zero_time","out_of_bounds"])
        self.assertEqual(result.option_type.iloc[:3].tolist(),["put","put","call"])
        self.assertEqual(result.quote_source.iloc[2],"last")
        self.assertEqual(ps.compute_iv(quotes,price="mid").iv_status.iloc[2],"no_quote")
        assert_allclose(result.Price.iloc[:3],[7.1,6.5,6.])
        self.assertTrue(result.Delta.iloc[0]<0)
        self.assertNotIn("IV",quotes)

    def test_surface(self):
        quotes = pd.DataFrame(dict(K=[90,110,90,110], T=[1,1,2,2],IV=[.2,.2,.3,.3]))
        surface = ps.VolatilitySurface(quotes)
        self.assertAlmostEqual(surface.volatility(90,1),.2)
        self.assertAlmostEqual(surface.volatility(100,1.5),np.sqrt((.04+.18)/3))
        self.assertRaises(ValueError,surface.volatility,120,1.5)
        self.assertAlmostEqual(surface.volatility(120,3,extrapolate=True),.3)
        self.assertEqual(ps.Pricing(data=quotes).price_option_by_interpolation(95,1,100),
                         surface.price(100,95,1,.03))

    @patch("polystat.yahoo._provider")
    def test_optional_yahoo(self, provider):
        dates = pd.date_range("2020-01-01",periods=3)
        provider.return_value.download.return_value = pd.DataFrame(
            {("X","Close"):[1,2,3],("Y","Close"):[3,2,1]},index=dates)
        self.assertEqual(list(ps.download_prices(["Y","X"],"2020-01-01")),["Y","X"])
        ticker = provider.return_value.Ticker.return_value
        ticker.history.return_value = pd.DataFrame({"Close":[100,101,102]},index=dates)
        ticker.options = ["2099-01-01"]
        ticker.option_chain.return_value = SimpleNamespace(
            calls=pd.DataFrame({"strike":[100],"lastPrice":[20]}),
            puts=pd.DataFrame({"strike":[110],"lastPrice":[18]}))
        chain = ps.option_chain("X")
        self.assertEqual(len(chain),2)
        self.assertTrue((chain.S == 102).all())
        self.assertEqual(chain.C.isna().sum(),1)


class SimulationTests(unittest.TestCase):
    def test_exact_geometric_control(self):
        args = (100,103,.75,.03,.24,"put")
        for window in (None,.4):
            params = dict(n_steps=25, window=window, q=.01)
            exact = ps.geometric_asian(*args,**params)
            simulated = ps.monte_carlo(*args, product="geometric_asian",**params)
            plain = ps.monte_carlo(*args,product="asian",**params)
            controlled = ps.monte_carlo(*args,product="asian",control_variate=True,**params)
            self.assertLess(abs(simulated.price-exact),4*simulated.standard_error)
            self.assertAlmostEqual(controlled.price,plain.price+(exact-simulated.price))
            self.assertLess(controlled.standard_error,plain.standard_error)

    def test_local_rng_and_confidence(self):
        before = np.random.get_state()
        result = ps.monte_carlo(100,100,1,.03,.25,n_paths=40000)
        self.assertEqual(result, ps.monte_carlo(100,100,1,.03,.25,n_paths=40000))
        self.assertLess(abs(result.price-ps.black_scholes(100,100,1,.03,.25)),4*result.standard_error)
        self.assertAlmostEqual(result.ci_high-result.price,1.95996398454*result.standard_error)
        after = np.random.get_state()
        assert_allclose(before[1],after[1])
        self.assertEqual(before[2:],after[2:])

    def test_barrier_touch_and_partition(self):
        args = (100,98,1,.025,.25)
        s = ps.simulate_black_scholes(100,1,.025,.25,4000,20,123)
        expected = np.exp(-.025)*np.maximum(s[-1]-98,0.).mean()
        prices = [ps.barrier_option(*args,4000,20,120,barrier_type=kind,seed=123)
                  for kind in ("up-and-in","up-and-out")]
        self.assertAlmostEqual(sum(prices),expected)
        self.assertEqual(ps.barrier_option(*args,100,5,100),0.)
        self.assertRaises(ValueError,ps.monte_carlo,*args,product="barrier")

    def test_asian_window_and_greeks(self):
        model = ps.Optional_Excotic()
        value,paths,means,_ = model.asian_option_monte_carlo(100,90,1,.03,0.,10,12,.37)
        self.assertEqual(paths.shape,(13,10))
        self.assertAlmostEqual(paths[1,0],100*np.exp(.03*.63))
        self.assertAlmostEqual(value,(means[0]-90)*np.exp(-.03))
        params = dict(n_steps=16,n_paths=1000,window=.25)
        a = ps.monte_carlo(100,90,1,.03,.25,product="asian",**params)
        b = ps.monte_carlo(100,90,1,.03,.25,product="geometric_asian",**params)
        self.assertGreaterEqual(a.price,b.price)
        delta = model.calculate_greeks_barrier(model.barrier_option,100,90,1,.03,.2,1e9)
        self.assertTrue(.5 < delta < 1)
        self.assertRaises(ValueError,ps.monte_carlo,100,90,1,.03,.2,product="asian",window=2)


class RateTests(unittest.TestCase):
    def test_curve_and_schedule(self):
        curve = ps.ZeroCurve([3,1],[.04,.02])
        self.assertAlmostEqual(curve.discount(0),1)
        self.assertAlmostEqual(curve.zero_rate(2),.035)
        assert_allclose(curve.discount([.5,1,2]),np.exp([-.01,-.02,-.07]))
        f = curve.bond_cashflows(2.25,.04,interval=.5)
        assert_allclose(f.cashflow,[2,2,2,2,101])
        self.assertAlmostEqual(curve.bond_price(2.25,.04,interval=.5),f.cashflow@f.discount)
        self.assertRaises(ValueError,curve.discount,3.01)
        self.assertRaises(ValueError,ps.ZeroCurve,[1,1],[.03,.04])

    def test_flat_yield_and_sensitivity(self):
        curve = ps.ZeroCurve([5],[.04])
        m = curve.bond_metrics(3,.05,interval=.5)
        self.assertAlmostEqual(m["yield_continuous"],.04)
        self.assertAlmostEqual(curve.bond_metrics(3)["duration"],3)
        self.assertAlmostEqual(curve.bond_metrics(3)["convexity"],9)
        diff = [ps.ZeroCurve([5],[.04+bump]).bond_price(3,.05,interval=.5) for bump in (-1e-4,1e-4)]
        self.assertAlmostEqual(m["dv01"],(diff[0]-diff[1])/2,places=8)
        self.assertGreater(ps.ZeroCurve([2],[-.01]).bond_price(2),100)

    def test_par_bootstrap_and_swaps(self):
        times = [.5,1,1.5,2]
        quotes = [.025,.028,.03,.032]
        c = ps.ZeroCurve.from_par(times,quotes)
        assert_allclose([c.swap_rate(t) for t in times],quotes)
        k = c.swap_rate(2,start=.5)
        self.assertAlmostEqual(c.swap_value(k,2,start=.5),0.)
        self.assertAlmostEqual(c.forward_rate(.5,1),(c.discount(.5)/c.discount(1)-1)/.5)
        self.assertAlmostEqual(c.swap_value(.05,2),-c.swap_value(.05,2,payer=False))

    def test_nelson_siegel(self):
        t = np.array([.25,.5,1,2,3,5,7,10,20,30])
        y = ps.nelson_siegel(t,.045,-.02,.015,2.)
        c = ps.ZeroCurve(t,y,method="nelson_siegel")
        assert_allclose(c.zero_rate(t),y,atol=1e-7)
        self.assertAlmostEqual(c.zero_rate(0),.025,places=6)
        self.assertRaises(ValueError,ps.nelson_siegel,t,.01,.02,.03,0)

    def test_original_coupon_interface(self):
        c = ps.Zero_Coupons(.4)
        t,y = c.interpoler_taux_by_loglin([1,2,3],[3,3,3])
        self.assertAlmostEqual(t[-1],3)
        assert_allclose(y,.03)
        self.assertAlmostEqual(c.pricer_obligation_flexible(2,100,.5,2,[3,3]),
                               ps.ZeroCurve([2],[.03]).bond_price(2,.04,interval=.5))
