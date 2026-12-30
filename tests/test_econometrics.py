"""Numerical forecasts, temporal holdout boundaries and causal imputation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import polystat as ps


class SeriesBasics(unittest.TestCase):
    def test_baselines(self):
        y = pd.Series(np.arange(20.))
        for model, expected in (("naive",[19.]*4), ("drift",[20.,21.,22.,23.]),
                                ("seasonal_naive",[17.,18.,19.,17.])):
            fit = ps.TimeSeriesModel(model,season=3).fit(y)
            np.testing.assert_allclose(fit.forecast(4).prediction,expected)
            with self.assertRaises(ValueError):
                fit.fit(y[::-1])
            with self.assertRaises(ValueError):
                fit.forecast(1)

    def test_reject_future_fill(self):
        d = pd.DataFrame(dict(t=range(60), y=range(60)))
        with self.assertRaises(ValueError):
            ps.run_task(d,"time_series",target="y",time_col="t",target_fill="median")

    def test_notebook(self):
        with tempfile.TemporaryDirectory() as folder:
            p = ps.starter_notebook(pd.DataFrame(dict(t=range(70), y=range(70))),Path(folder)/"t.ipynb",
                task="time_series",target="y",time_col="t",models=["arima"],volatility=["arch"])
            nb = json.loads(p.read_text(encoding="utf-8"))
            code = "".join("".join(c["source"]) for c in nb["cells"])
            self.assertIn("volatility_forecasts",code)
            self.assertIn("correlogram",code)


@unittest.skipUnless(importlib.util.find_spec("statsmodels"), "Optional statsmodels")
class EconometricsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = pd.DataFrame({"factor":rng.normal(size=160).cumsum()})
        self.y = 1.5*self.x.factor + rng.normal(size=len(self.x))
        self.d = self.x.assign(t=np.arange(len(self.x)), y=self.y)

    def test_equilibrium_and_diagnostics(self):
        diag = ps.series_diagnostics(self.y,season=5)
        self.assertTrue({"ADF","KPSS"} <= set(diag["stationarity"].test))
        self.assertTrue(np.allclose(diag["decomposition"].sum(axis=1), self.y))
        systems = ps.cointegration_tests(self.d[["y","factor"]])
        self.assertLess(systems["engle_granger"].p_value.iloc[0],.05)
        self.assertEqual(len(systems["granger_differences"]),2)
        fit = ps.TimeSeriesModel("ecm").fit(self.y,self.x)
        self.assertAlmostEqual(fit.equilibrium_[1],1.5,delta=.1)
        self.assertLess(fit.tables_["coefficients"].loc["correction","estimate"],0)
        with self.assertRaises(ValueError):
            fit.forecast(3)
        path = self.x.tail(3)
        self.assertGreater((fit.forecast(3,future_exog=path+5).prediction-
                            fit.forecast(3,future_exog=path).prediction).min(), 4)

    def test_autoregression_smoothing_and_seasonality(self):
        for name in ("ar","ma","arma","arima","sarima","ets","holt","theta","local_trend","auto_arima"):
            with self.subTest(model=name):
                fit = ps.TimeSeriesModel(name, season=4, order_grid=[[1,1,0],[0,1,1]]).fit(self.y)
                pred = fit.forecast(3)
                self.assertEqual(pred.index.tolist(), [1,2,3])
                self.assertTrue(np.isfinite(pred.prediction).all())
                if name == "auto_arima":
                    self.assertEqual(len(fit.tables_["orders"]),2)
                    self.assertAlmostEqual(fit.bic_, fit.tables_["orders"].bic.min())

    def test_joint_and_conditional_forecasts(self):
        for name in ("vecm","var","var_diff","arimax","sarimax","ardl"):
            with self.subTest(model=name):
                fit = ps.TimeSeriesModel(name, season=4).fit(self.y,self.x)
                path = None if name in ("vecm","var","var_diff") else self.x.tail(4)
                result = fit.forecast(4, future_exog=path)
                self.assertTrue(np.isfinite(result.to_numpy()).all())
                if name == "ardl":
                    self.assertTrue({"bounds","uecm","equilibrium"} <= fit.tables_.keys())
                if name == "vecm":
                    self.assertEqual(fit.tables_["alpha"].shape, (2,1))

    def test_known_paths_are_opt_in(self):
        opts = dict(target="y",time_col="t",features=["factor"],models=["ecm"],horizons=[1,3],step=3,origins=6)
        result = ps.time_series_study(self.d, **opts)
        future = pd.DataFrame(dict(t=[160,161,162], factor=[1.,2.,3.]))
        shocked = ps.time_series_study(self.d, future=future, **opts)
        pd.testing.assert_frame_equal(result.tables["errors"], shocked.tables["errors"])
        known = ps.time_series_study(self.d, future=future, exog_mode="known", **opts)
        self.assertFalse(known.tables["errors"].equals(result.tables["errors"]))
        with self.assertRaises(ValueError):
            ps.time_series_study(self.d, exog_mode="known", **opts)
        with self.assertRaises(ValueError):
            ps.time_series_study(self.d, future=future.head(2), **opts)

    def test_maturity_and_masked_outcomes(self):
        d = self.d.copy()
        d.loc[155,"y"] = np.nan
        d.loc[90,"factor"] = np.nan
        opts = dict(target="y",time_col="t",features=["factor"],models=["ecm","drift"],
                    target_fill="ffill",imputation="predictive",horizons=[1,5],step=2,origins=10)
        before = ps.time_series_study(d, **opts)
        d.loc[159,["y","factor"]] = [1.e3, -3000.]
        after = ps.time_series_study(d, **opts)
        errors = before.tables["errors"]
        self.assertTrue((errors.maturity > errors.origin).all())
        self.assertNotIn(155, errors.maturity.values)
        np.testing.assert_allclose(errors.predicted,after.tables["errors"].predicted)
        pd.testing.assert_series_equal(before.output.model,after.output.model)
        for row in before.tables["backtest"].itertuples():
            valid = errors[(errors.horizon == row.horizon) & (errors.model == row.model)]
            eligible = valid[valid.maturity <= row.validation_start]
            self.assertEqual(len(eligible),row.selection_n)
            self.assertAlmostEqual((eligible.predicted-eligible.actual).abs().mean(), row.selection_mae)
            self.assertTrue(0 <= row.validation_coverage <= 1)
        self.assertEqual(before.metrics["missing"],1)

    def test_fallback_and_failures(self):
        small = ps.time_series_study(self.y,models=["drift","sarima"],origins=3,step=1,horizons=[7],
                                     seasonal_order=[1,0,0,1])
        self.assertTrue(small.output.fallback.all())
        self.assertEqual(small.output.model.iloc[0],"naive")
        self.assertEqual(set(small.tables["failures"].model), {"sarima"})
        self.assertTrue(len(small.plot().data) >= 1)

    @unittest.skipUnless(importlib.util.find_spec("arch"), "Optional ARCH")
    def test_variances_and_reproducibility(self):
        innovations = self.y.diff().dropna()
        for name in ("arch","garch","egarch","gjr","tarch","aparch","figarch","harch","ewma"):
            with self.subTest(model=name):
                fit = ps.VolatilityModel(name,simulations=150,distribution="t").fit(innovations)
                result = fit.forecast(4)
                self.assertTrue((result.variance > 0).all())
                np.testing.assert_allclose(result.volatility**2,result.variance)
                np.testing.assert_allclose(result.variance,fit.forecast(4).variance)
        first = ps.VolatilityModel("garch").fit(innovations).forecast(2)
        scaled = ps.VolatilityModel("garch").fit(innovations/100).forecast(2)
        np.testing.assert_allclose(first.variance,scaled.variance*1.e4,rtol=.001)

    @unittest.skipUnless(importlib.util.find_spec("arch"), "Optional ARCH")
    def test_arima_garch_random_walk_variance(self):
        study = ps.time_series_study(self.y, models=["arima"], order=[0,1,0],
            volatility="garch", volatility_input="residuals", origins=5, step=3, horizons=[1,2,3])
        sigma = study.tables["volatility_forecasts"]
        np.testing.assert_allclose(sigma.variance, sigma.innovation_variance.cumsum())
        errors = study.tables["volatility_errors"]
        observed = self.y.loc[errors.maturity].to_numpy()-self.y.loc[errors.origin].to_numpy()
        np.testing.assert_allclose(errors.realized_proxy, observed**2)

    @unittest.skipUnless(importlib.util.find_spec("arch"), "Optional ARCH")
    def test_volatility_backtest(self):
        result = ps.time_series_study(np.exp(self.y/100),models=["drift"],volatility=["arch","garch"],
            volatility_input="log_return",horizons=[1,3],train_window=100,step=3,origins=5)
        risk = result.tables["volatility_errors"]
        self.assertTrue(np.isfinite(risk.qlike).all())
        np.testing.assert_allclose(risk.qlike,np.log(risk.variance)+risk.realized_proxy/risk.variance)
        self.assertEqual(result.tables["history"].garch_volatility.count(),99)
        self.assertEqual(len(result.tables["volatility_backtest"]),4)
