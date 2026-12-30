"""Conditional variance models in original units with reproducible simulation."""
import warnings

import numpy as np
import pandas as pd

from ..common import DEFAULT_RANDOM_STATE
from .diagnostics import series, residual_tests


VOLATILITY = {"arch","garch","gjr","gjr-garch","egarch","aparch","figarch","harch","tarch","ewma"}


class VolatilityModel:
    """Fit conditional variance on a series of innovations, differences or returns.

    p counts innovation lags, o counts asymmetric terms and q variance lags.
    The HARCH model uses a sequence of positive windows for p. Specify normal,
    t, skewt or ged innovations. The input is never automatically differenced.
    Model parameters are fitted in standardized units with a zero conditional
    mean. Conditional volatility and forecasts are restored to input units.
    """
    def __init__(self, model="garch", *, p=1, o=None, q=1, distribution="normal", decay=.94,
                 simulations=2000, random_state=DEFAULT_RANDOM_STATE):
        """Configure variance family, orders, law, EWMA decay and seeded simulation budget."""
        self.model, self.p, self.o, self.q = model.lower(), p, o, q
        self.distribution, self.decay = distribution.lower(), decay
        self.simulations, self.random_state = simulations, random_state

    def fit(self, innovations):
        """Estimate variance parameters and compute standardized residual tests and information criteria."""
        self.__dict__.pop("conditional_volatility_", None)
        y = series(innovations, 30)
        if self.model not in VOLATILITY or self.distribution not in ("normal","t","skewt","ged"):
            raise ValueError("Famille de volatilité ou distribution inconnue.")
        if not 0 < self.decay < 1 or type(self.simulations) is not int or self.simulations < 1:
            raise ValueError("Décroissance ou nombre de simulations invalide.")
        self.scale_ = float(y.std(ddof=0))
        values = y.to_numpy()/self.scale_
        self.aic_, self.bic_ = np.nan, np.nan
        self.tables_, self.result_, self.warnings_ = {}, None, []
        if self.model == "ewma":
            variance = pd.Series(values**2).ewm(alpha=1-self.decay, adjust=False).mean()
            self.last_ = float(variance.iloc[-1])
            vol = np.sqrt(variance.shift(1).to_numpy())
            self.tables_["coefficients"] = pd.DataFrame(dict(estimate=[self.decay]),index=["decay"])
        else:
            try:
                from arch import arch_model
            except ImportError as exc:
                raise ImportError("Installer polystat[timeseries] pour utiliser ARCH et GARCH.") from exc
            family = "GARCH" if self.model in ("gjr","gjr-garch","tarch") else self.model.upper()
            o = int(self.model in ("gjr","gjr-garch","tarch","egarch")) if self.o is None else self.o
            power = 1. if self.model == "tarch" else 2.
            if family in ("ARCH","HARCH") and o:
                raise ValueError("Cette famille n’admet pas de terme asymétrique.")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fitted = arch_model(values, mean="Zero", vol=family, p=self.p, o=o, q=self.q,
                    power=power, dist=self.distribution, rescale=False).fit(disp="off", show_warning=False)
            self.warnings_ = [str(w.message) for w in caught]
            if fitted.convergence_flag:
                raise ValueError(f"{self.model} non convergé. {fitted.optimization_result.message}")
            self.result_ = fitted
            self.aic_, self.bic_ = fitted.aic, fitted.bic
            vol = np.asarray(fitted.conditional_volatility)
            self.tables_["coefficients"] = pd.DataFrame(dict(estimate=fitted.params,
                std_error=fitted.std_err, p_value=fitted.pvalues))
            if self.model in ("garch", "arch") and o == 0:
                persistence = sum(v for k,v in fitted.params.items() if k.startswith(("alpha[","beta[")))
                self.tables_["persistence"] = pd.DataFrame([dict(persistence=persistence,
                    half_life=np.log(.5)/np.log(persistence) if 0 < persistence < 1 else np.nan)])
        self.conditional_volatility_ = pd.Series(vol*self.scale_, index=y.index, name="volatility")
        self.residuals_ = np.divide(values, vol, out=np.full_like(values,np.nan), where=vol > 0)
        self.tables_["residuals"] = residual_tests(self.residuals_)
        return self

    def forecast(self, steps=1):
        """Return per-step innovation variance and volatility, never cumulative horizon variance.

        Use analytical forecasts where available. Nonlinear multi-step
        recursions use draws from the fitted standardized distribution.
        """
        if not hasattr(self, "conditional_volatility_") or type(steps) is not int or steps < 1:
            raise ValueError("Ajuster le modèle avant une projection d’horizon positif.")
        method = "analytic"
        if self.model == "ewma":
            variance = np.full(steps,self.last_)
        else:
            kwargs = {}
            if steps > 1 and self.model in ("egarch","aparch","tarch"):
                method = "simulation"
                dist = type(self.result_.model.distribution)(seed=self.random_state)
                shape = self.result_.params.loc[dist.parameter_names()].to_numpy()
                kwargs = dict(simulations=self.simulations, rng=dist.simulate(shape))
            forecasts = self.result_.forecast(horizon=steps, method=method, reindex=False, **kwargs)
            variance = forecasts.variance.iloc[-1].to_numpy()
        variance = variance*self.scale_**2
        if not np.isfinite(variance).all() or np.any(variance < 0):
            raise ValueError("Variance conditionnelle invalide.")
        return pd.DataFrame(dict(variance=variance, volatility=np.sqrt(variance), method=method),
                            index=pd.RangeIndex(1,steps+1,name="horizon"))
