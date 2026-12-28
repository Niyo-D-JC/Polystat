import unittest

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd

import polystat as ps


def sample():
    gen = np.random.default_rng(102)
    dates = pd.bdate_range("2022-01-03",periods=520)
    r = pd.DataFrame(gen.normal(.0007,.01,(520,3)), columns=["a","b","c"],index=dates)
    prices = (1+r).cumprod()
    index = (1+r @ [.6,.4,0]).cumprod()
    return r,prices,index


class AssetTests(unittest.TestCase):
    def test_return_conventions(self):
        z = pd.DataFrame({"a":[100,20,25], "b":[100,110,121]})
        assert_allclose(ps.price_returns(z),[[-.8,.1],[.25,.1]])
        assert_allclose(np.expm1(ps.price_returns(z,kind="log")),ps.price_returns(z))
        self.assertEqual(len(ps.Portfolio.from_prices(z).mu),2)
        self.assertRaises(ValueError,ps.price_returns,z.assign(a=np.nan))
        self.assertRaises(ValueError,ps.price_returns,z.iloc[::-1])

    def test_sample_dates_and_scaling(self):
        _,p,_ = sample()
        for freq,factor in [("day",252),("week",52),("month",12)]:
            data = ps.price_returns(p,freq,start="2023-01-01")
            m = ps.Management(prices=p)
            mu,cov,names,corr = m.get_parameters(freq,"2023-01-01")
            assert_allclose(mu, data.mean()*factor)
            assert_allclose(cov, data.cov()*factor)
            assert_allclose(corr, data.corr())
            self.assertEqual(names,list(p))
            self.assertTrue(data.index.isin(p.index).all())
            vol,w = m.efficient_portfolio(-10.)
            self.assertAlmostEqual(vol**2,m.portfolio_variance(w))
        self.assertEqual(ps.Portfolio.from_prices(p,periods_per_year=365).periods_per_year,365)

    def test_closed_form_solutions(self):
        p = ps.Portfolio.from_parameters({"X":.06,"Y":.12},np.diag([.01,.04]))
        assert_allclose(p.optimize().weights,[.8,.2],atol=1e-6)
        assert_allclose(p.optimize("max_sharpe",risk_free=.02).weights,[8/13,5/13],atol=1e-6)
        risk = p.optimize("risk_parity")
        assert_allclose(risk.weights,[2/3,1/3],atol=1e-6)
        assert_allclose(risk.risk_contributions,[.5,.5],atol=1e-6)
        result = p.optimize(target_return=.105)
        assert_allclose(result.weights,[.25,.75],atol=1e-6)
        assert_allclose(p.optimize(bounds={"Y":(.4,.8),"X":(.1,.8)}).weights,[.6,.4])
        self.assertAlmostEqual(p.evaluate({"Y":.8,"X":.2}).expected_return,.108)
        self.assertRaises(ValueError,p.evaluate,{"Y":1.})
        self.assertRaises(ValueError,p.optimize,target_return=.15)
        self.assertRaises(ValueError,p.optimize,bounds=(0,.4))
        self.assertRaises(ValueError,p.optimize,"min_cvar")
        frontier = p.efficient_frontier(11)
        self.assertTrue((frontier.volatility.diff().dropna() >= -1e-7).all())
        self.assertAlmostEqual(frontier["return"].iloc[-1],.12)

    def test_external_estimates(self):
        frame = pd.DataFrame([[.01,0],[0,.04]],columns=["a","b"],index=["a","b"])
        p = ps.Portfolio.from_parameters({"b":.1,"a":.1},frame)
        assert_allclose(p.optimize().weights,[.2,.8])
        self.assertRaises(ValueError,ps.Portfolio.from_parameters,[1,1],[[1,2],[2,1]])
        self.assertRaises(ValueError,ps.Portfolio.from_parameters,[1,1],[[1,2],[0,1]])
        self.assertRaises(ValueError,ps.Portfolio.from_parameters,{"x":0},frame)

    def test_cvar_and_shrinkage(self):
        data = pd.DataFrame({"a":[-.1,.1,.1,.1],"b":[.1,-.1,.1,.1]})
        portfolio = ps.Portfolio(data)
        assert_allclose(portfolio.optimize("min_cvar",confidence=.75).weights,[.5,.5])
        self.assertAlmostEqual(ps.historical_risk([-.3,-.1,.1,.3],.625)["CVaR"],.7/3)
        p = ps.Portfolio(data.assign(c=data.a),covariance="ledoit_wolf")
        self.assertGreater(np.linalg.eigvalsh(p.cov).min(),0.)
        self.assertRaises(ValueError,ps.historical_risk,[.1],1)


class TrackingTests(unittest.TestCase):
    def test_error_uses_active_returns(self):
        a = pd.Series([.1,-.1,.1,-.1])
        self.assertAlmostEqual(ps.tracking_error(a,-a,12),2*a.std()*np.sqrt(12))
        self.assertAlmostEqual(ps.tracking_error(a,a+.01),0.)
        self.assertRaises(ValueError,ps.tracking_error,a,a.iloc[1:])

    def test_selection_and_mse(self):
        x,_,_ = sample()
        benchmark = x @ [.6,.4,0.]
        for method in ["tracking_error","mse"]:
            w = ps.replicate_index(x,benchmark,max_assets=2,objective=method)
            assert_allclose(w,[.6,.4,0],atol=1e-6)
        w = ps.replicate_index(x,benchmark,max_assets=1)
        self.assertEqual((w>0).sum(),1)
        self.assertRaises(ValueError,ps.replicate_index,x,benchmark,max_assets=0)

    def test_no_future_and_no_lost_returns(self):
        _,p,b = sample()
        kwargs = dict(freq="day",lookback=80,rebalance="month",max_assets=2)
        original = ps.backtest_replication(p,b,**kwargs)
        modified = p.copy()
        modified.iloc[301:,1] *= 2.
        future = ps.backtest_replication(modified,b,**kwargs)
        cutoff = p.index[300]
        pd.testing.assert_frame_equal(original.weights.loc[:cutoff], future.weights.loc[:cutoff])
        pd.testing.assert_frame_equal(original.returns.loc[:cutoff], future.returns.loc[:cutoff])
        self.assertTrue((original.trades.decision < original.trades.first_test).all())
        self.assertTrue(original.returns.index.equals(p.index[81:]))
        self.assertAlmostEqual(original.growth.benchmark.iloc[-1], b.iloc[-1]/b.iloc[80])
        self.assertTrue(((original.weights > 0).sum(axis=1)<=2).all())
        assert_allclose(original.weights.sum(axis=1),1.)
        self.assertTrue(np.all(original.weights["c"]==0))

    def test_buy_hold_between_rebalances_and_costs(self):
        p = pd.DataFrame({"a":[100,100,100,200,100],"b":[100]*5},
                         index=pd.date_range("2021-01-05",periods=5))
        a = ps.backtest_portfolio(p,method="equal",freq="day",lookback=2,rebalance="month")
        b = ps.backtest_portfolio(p,method="equal",freq="day",lookback=2,rebalance="month",cost_bps=10)
        assert_allclose(a.growth.portfolio,[1.5,1.])
        assert_allclose(b.growth.portfolio,[1.5*.999,.999])
        self.assertAlmostEqual(b.trades.traded.iloc[0],1)
        self.assertEqual(len(a.weights),1)

    def test_legacy_replication(self):
        _,p,_ = sample()
        model = ps.IndexReplication(prices=p,benchmark=p.a,monthly=True)
        a,b,c = model.run_backtest(max_assets=1)
        assert_allclose(b,c,atol=1e-12)
        self.assertEqual(len(model.weights_history),len(a))
        self.assertRaises(ValueError,ps.backtest_replication,p,p.a.iloc[1:])
