"""State-space, smoothing and error-correction models with explicit paths for external drivers."""
from ..acceleration.kernels import product as _product
from itertools import product
import warnings

import numpy as np
import pandas as pd

from .diagnostics import require_statsmodels, series


SARIMAX_FAMILY = {"ar", "ma", "arma", "arima", "arimax", "sarima", "sarimax", "auto_arima"}
JOINT = {"var", "var_diff", "vecm"}
CONDITIONAL = {"arimax", "sarimax", "ecm", "ardl"}
MODELS = SARIMAX_FAMILY | JOINT | CONDITIONAL | {"naive", "seasonal_naive", "drift", "ets", "holt",
                                               "theta", "local_trend"}


def _orders(values, size):
    """Check that orders contain exactly the required number of nonnegative integers.

    Parameters
    ----------
    values : sequence
        Integer model orders to check against the required length.
    size : int
        Required length of the order specification.
    """
    if len(values) != size or any(type(i) is not int or i < 0 for i in values):
        raise ValueError(f"Ordre attendu avec {size} entiers non négatifs.")
    return tuple(values)


def _coefficients(result):
    """Extract coefficient, standard error and asymptotic significance where the estimator reports them.

    Parameters
    ----------
    result : object
        Fitted econometric model exposing coefficients and standard errors.
    """
    names = getattr(result, "param_names", None)
    if names is None:
        names = getattr(result.model, "exog_names", None)
    return pd.DataFrame(dict(estimate=np.asarray(result.params), std_error=np.asarray(result.bse),
                             p_value=np.asarray(result.pvalues)), index=names)


class TimeSeriesModel:
    """Fit one model on an ordered finite series and forecast in observation steps.

    model accepts ar, ma, arma, arima, auto_arima, arimax, sarima, sarimax,
    ets, holt, theta, local_trend, naive, seasonal_naive, drift, ecm, ardl,
    var, var_diff or vecm. The ARDL uses lags for y and driver_lags for
    each driver, with a matching unrestricted ECM and case 3 bounds test.
    order=(p,d,q) and seasonal_order=(P,D,Q,s) describe SARIMAX
    dynamics. For VAR, lags counts levels. For ECM and VECM it counts lagged
    differences. rank is the VECM cointegration rank or 'auto' for a trace test.

    External columns are jointly forecast by VAR/VECM and conditionally supplied
    to ARIMAX/SARIMAX/ECM. ECM estimates a constant long-run regression followed
    by a short-run equation in differences with the prior equilibrium error.
    Establish the order of integration and economic specification separately.

    Parameters
    ----------
    model : str, default='arima'
        Mean-equation family, for example arima, sarimax, ecm, var or vecm.
    order : sequence, default=(1, 1, 1)
        Nonseasonal (p, d, q) orders for autoregression, differencing and moving average.
    seasonal_order : sequence, optional
        Seasonal (P, D, Q, s) orders and observations per season.
    season : int, default=7
        Number of observations in one complete seasonal cycle.
    lags : int, default=1
        Number of lagged observations. VAR uses levels while the error-correction models use lagged
        differences.
    rank : int or str, default=1
        Number of cointegrating relations, or auto for trace-test selection in a vector error
        correction model.
    trend : str, optional
        Deterministic terms to include, such as a constant or time trend.
    maxiter : int, default=200
        Upper bound on numerical optimization iterations.
    order_grid : sequence, optional
        Candidate nonseasonal orders evaluated for automatic model selection.
    driver_lags : int, default=1
        Number of lagged terms for each explanatory series in the ARDL equation.

    Attributes
    ----------
    values_ : array-like
        Ordered response history used for fitting and forecast initialization.
    drivers_ : object
        Aligned exogenous observations retained for conditional or joint forecasts.
    columns_ : sequence
        Fitted input names in the order expected at transformation or prediction time.
    tables_ : dict
        Named diagnostic tables obtained during fitting.
    aic_ : float
        Penalized likelihood criteria. Compare smaller values only for compatible likelihoods and
        estimation samples.
    bic_ : float
        Penalized likelihood criteria. Compare smaller values only for compatible likelihoods and
        estimation samples.
    df_ : int
        Estimated model degrees of freedom for residual diagnostics.
    result_ : object
        Backend estimation result where the chosen family exposes one.
    residuals_ : array-like
        Differences between observed and fitted values on the estimation sample.
    order_ : sequence
        Fitted nonseasonal and seasonal orders respectively for ARIMA-family models.
    seasonal_order_ : sequence
        Fitted nonseasonal and seasonal orders respectively for ARIMA-family models.
    equilibrium_ : array-like
        Long-run regression coefficients for the equilibrium error used in the ECM.
    system_ : 2D array-like
        Historical target and drivers assembled for multivariate estimation.
    """
    def __init__(self, model="arima", *, order=(1,1,1), seasonal_order=None, season=7,
                 lags=1, rank=1, trend=None, maxiter=200, order_grid=None, driver_lags=1):
        """Configure a model, deterministic term and optional bounded auto_arima order search.

        Parameters
        ----------
        model : str, default='arima'
            Mean-equation family, for example arima, sarimax, ecm, var or vecm.
        order : sequence, default=(1, 1, 1)
            Nonseasonal (p, d, q) orders for autoregression, differencing and moving average.
        seasonal_order : sequence, optional
            Seasonal (P, D, Q, s) orders and observations per season.
        season : int, default=7
            Number of observations in one complete seasonal cycle.
        lags : int, default=1
            Number of lagged observations. VAR uses levels while the error-correction models use
            lagged differences.
        rank : int or str, default=1
            Number of cointegrating relations, or auto for trace-test selection in a vector error
            correction model.
        trend : str, optional
            Deterministic terms to include, such as a constant or time trend.
        maxiter : int, default=200
            Upper bound on numerical optimization iterations.
        order_grid : sequence, optional
            Candidate nonseasonal orders evaluated for automatic model selection.
        driver_lags : int, default=1
            Number of lagged terms for each explanatory series in the ARDL equation.
        """
        self.model, self.order, self.seasonal_order = model.lower(), order, seasonal_order
        self.season, self.lags, self.rank = season, lags, rank
        self.trend, self.maxiter, self.order_grid = trend, maxiter, order_grid
        self.driver_lags = driver_lags

    def fit(self, y, exog=None):
        """Fit on known outcomes and matched observed drivers. Return self with tables_ and residuals_.

        Parameters
        ----------
        y : array-like
            Ordered response values in levels or in the transformation chosen before fitting.
        exog : 2D array-like, optional
            Historical explanatory series, in the same time order and length as the target.

        Returns
        -------
        TimeSeriesModel
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        self.__dict__.pop("residuals_", None)
        model = self.model
        if model not in MODELS or type(self.season) is not int or self.season < 1 or type(self.lags) is not int or self.lags < 0:
            raise ValueError("Modèle, période ou retards invalides.")
        target = series(y)
        self.values_ = target.to_numpy()
        self.drivers_, self.columns_, self.tables_ = None, [], {}
        if model in JOINT | CONDITIONAL:
            if exog is None:
                raise ValueError(f"{model} nécessite des séries explicatives.")
            frame = pd.DataFrame(exog)
            if (not frame.index.equals(target.index) or frame.empty or not frame.columns.is_unique
                    or not np.isfinite(frame.to_numpy(float)).all()):
                raise ValueError("Séries explicatives finies, alignées et complètes requises.")
            self.drivers_, self.columns_ = frame.to_numpy(float), list(frame.columns)
        elif exog is not None:
            raise ValueError(f"{model} ne consomme pas de covariables.")
        y = self.values_
        self.aic_, self.bic_, self.df_ = np.nan, np.nan, 0
        self.result_ = None
        if model in ("naive", "seasonal_naive", "drift"):
            lag = self.season if model == "seasonal_naive" else 1
            if len(y) <= lag:
                raise ValueError("Historique inférieur à la période de référence.")
            self.residuals_ = y[lag:]-y[:-lag]
            if model == "drift":
                self.residuals_ -= self.residuals_.mean()
            return self
        require_statsmodels()
        if model in SARIMAX_FAMILY:
            self._sarimax()
        elif model == "ecm":
            self._ecm()
        elif model == "ardl":
            self._ardl()
        elif model in JOINT:
            self._system()
        elif model in ("ets","holt"):
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            seasonal = model == "ets" and self.season > 1
            self.result_ = ExponentialSmoothing(y, trend="add", damped_trend=True,
                seasonal="add" if seasonal else None, seasonal_periods=self.season if seasonal else None,
                initialization_method="estimated").fit()
            self.residuals_ = np.asarray(self.result_.resid)
        elif model == "theta":
            from statsmodels.tsa.forecasting.theta import ThetaModel
            self.result_ = ThetaModel(y, period=self.season, deseasonalize=self.season > 1).fit()
            self.residuals_ = np.array([])
        else:
            from statsmodels.tsa.statespace.structural import UnobservedComponents
            self.result_ = UnobservedComponents(y, level="local linear trend",
                seasonal=self.season if self.season > 1 else None).fit(disp=False, maxiter=self.maxiter)
            self.residuals_ = self.result_.resid[self.result_.loglikelihood_burn:]
            self.tables_["coefficients"] = _coefficients(self.result_)
        if model not in JOINT and self.result_ is not None:
            self.aic_ = getattr(self.result_, "aic", np.nan)
            self.bic_ = getattr(self.result_, "bic", np.nan)
        return self

    def _sarimax(self):
        """Fit stationary/invertible state-space candidates, retaining converged orders by BIC."""
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        p, d, q = _orders(self.order, 3)
        arima_order = {"ar":(p,0,0), "ma":(0,0,max(1,q)), "arma":(p,0,q)}.get(self.model, (p,d,q))
        seasonal = (0,0,0,0)
        if self.model in ("sarima","sarimax"):
            seasonal = _orders(self.seasonal_order if self.seasonal_order is not None else (1,0,0,self.season), 4)
            if seasonal[3] < 2:
                raise ValueError("Période saisonnière supérieure à un requise.")
        orders = [arima_order]
        if self.model == "auto_arima":
            orders = list(product(range(2),repeat=3)) if self.order_grid is None else list(self.order_grid)
            if not orders:
                raise ValueError("Grille d’ordres vide.")
        rows, best = [], np.inf
        for proposed in orders:
            order = _orders(proposed, 3)
            trend = self.trend if self.trend is not None else ("c" if order[1]+seasonal[1] == 0 else "n")
            row = dict(order=str(order), seasonal_order=str(seasonal), converged=False, bic=np.nan, note="")
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = SARIMAX(self.values_, exog=self.drivers_, order=order, seasonal_order=seasonal,
                                  trend=trend).fit(disp=False, maxiter=self.maxiter)
                row.update(converged=bool(fit.mle_retvals.get("converged", True)), bic=fit.bic,
                           note=" ".join(str(w.message) for w in caught))
                if row["converged"] and np.isfinite(fit.bic) and fit.bic < best:
                    self.result_, self.order_, self.seasonal_order_ = fit, order, seasonal
                    best = fit.bic
            except (ValueError, np.linalg.LinAlgError) as exc:
                row["note"] = str(exc)
            rows.append(row)
        self.tables_["orders"] = pd.DataFrame(rows)
        if self.result_ is None:
            raise ValueError(f"Aucun ordre convergé pour {self.model}. {rows[-1]['note']}")
        self.df_ = self.order_[0]+self.order_[2]+seasonal[0]+seasonal[2]
        self.residuals_ = self.result_.resid[self.result_.loglikelihood_burn:]
        self.tables_["coefficients"] = _coefficients(self.result_)

    def _ecm(self):
        """Estimate the equilibrium and conditional difference equations with lagged equilibrium errors."""
        from statsmodels.regression.linear_model import OLS
        from statsmodels.tsa.stattools import coint
        x, y = self.drivers_, self.values_
        long = OLS(y, np.column_stack([np.ones(len(y)),x])).fit()
        delta = np.diff(np.column_stack([y,x]), axis=0)
        k = self.lags
        matrix = np.column_stack([np.ones(len(delta)-k), long.resid[k:-1], delta[k:,1:],
                                  *(delta[k-l:len(delta)-l] for l in range(1,k+1))])
        if len(matrix) <= matrix.shape[1]+1 or np.linalg.matrix_rank(matrix) < matrix.shape[1]:
            raise ValueError("Équation ECM sous-identifiée. Vérifier les retards et la colinéarité.")
        self.result_ = OLS(delta[k:,0], matrix).fit(cov_type="HAC", cov_kwds={"maxlags":max(1,k)})
        self.equilibrium_, self.residuals_ = long.params, self.result_.resid
        names = ["constant", "correction", *[f"diff_{c}" for c in self.columns_]]
        names += [f"L{j}.diff_{c}" for j in range(1,k+1) for c in ["target", *self.columns_]]
        self.tables_["coefficients"] = _coefficients(self.result_).set_axis(names)
        self.tables_["equilibrium"] = pd.DataFrame({"coefficient":long.params}, index=["constant", *self.columns_])
        statistic, p_value, _ = coint(y,x)
        self.tables_["cointegration"] = pd.DataFrame([dict(statistic=statistic, p_value=p_value,
            correction=self.result_.params[1], null="Absence de cointégration")])

    def _ardl(self):
        """Fit a distributed lag model, its equivalent UECM, and the intercept-only PSS bounds test."""
        from statsmodels.tsa.ardl import ARDL, UECM
        if self.lags < 1 or type(self.driver_lags) is not int or self.driver_lags < 1 or self.trend not in (None, "c"):
            raise ValueError("Pour le test de bornes, utiliser une constante et au moins un retard par variable.")
        x = pd.DataFrame(self.drivers_, columns=self.columns_)
        ardl = ARDL(pd.Series(self.values_, name="target"), self.lags, x, self.driver_lags, trend="c")
        result = ardl.fit()
        uecm = UECM.from_ardl(ardl).fit()
        self.tables_["coefficients"] = _coefficients(result)
        self.tables_["uecm"] = _coefficients(uecm)
        self.tables_["equilibrium"] = uecm.ci_params.to_frame("normalized")
        if x.shape[1] <= 9:
            # NamedTuple field names differ between statsmodels 0.14 and 0.15.
            statistic, critical, probabilities = uecm.bounds_test(case=3)[:3]
            self.tables_["bounds"] = critical.assign(statistic=statistic,
                p_lower=probabilities.iloc[0], p_upper=probabilities.iloc[1])
        self.result_, self.residuals_ = result, np.asarray(result.resid)

    def _system(self):
        """Estimate a VAR in levels or a VECM and expose the fitted adjustment and cointegration matrices."""
        from statsmodels.tsa.api import VAR
        from statsmodels.tsa.vector_ar.vecm import VECM, select_coint_rank
        data = np.column_stack([self.values_, self.drivers_])
        if self.model == "var_diff":
            data = np.diff(data, axis=0)
        self.system_ = data
        columns = ["target", *self.columns_]
        if self.model in ("var", "var_diff"):
            if self.lags < 1:
                raise ValueError("Le VAR nécessite au moins un retard.")
            fit = VAR(data).fit(self.lags, trend=self.trend or "c")
            self.tables_["coefficients"] = pd.DataFrame(fit.params, columns=columns, index=fit.exog_names)
            self.tables_["roots"] = pd.DataFrame({"modulus":np.abs(fit.roots)})
        else:
            rank = self.rank
            if rank == "auto":
                rank = select_coint_rank(data, 0, self.lags, method="trace", signif=.05).rank
            if not isinstance(rank, (int,np.integer)) or not 1 <= rank < data.shape[1]:
                raise ValueError("Rang VECM non intermédiaire. Examiner un VAR en différences ou en niveaux.")
            fit = VECM(data, k_ar_diff=self.lags, coint_rank=rank, deterministic=self.trend or "ci").fit()
            self.tables_["alpha"] = pd.DataFrame(fit.alpha, index=columns)
            self.tables_["beta"] = pd.DataFrame(fit.beta, index=columns)
            if fit.det_coef_coint.size:
                self.tables_["equilibrium_constant"] = pd.DataFrame(fit.det_coef_coint)
        self.result_, self.residuals_ = fit, fit.resid[:,0]

    def forecast_variance(self, innovation_variance):
        """Propagate per-step innovation variances through the fitted ARIMA impulse response.

        Supply a vector from VolatilityModel fitted on this model's residuals.
        For each horizon h the forecast error variance is the sum of squared
        impulse responses times the corresponding future innovation variances.
        This treats external scenarios and parameters as fixed, with mutually
        uncorrelated innovations. The first impulse has unit weight.

        Parameters
        ----------
        innovation_variance : array-like
            Expected future shock variance by step, in squared response units.

        Returns
        -------
        pandas.Series
            Forecast variance by horizon in squared response units, propagating each innovation
            through the estimated mean equation.
        """
        values = np.asarray(innovation_variance, float)
        if (self.model not in SARIMAX_FAMILY or not hasattr(self, "residuals_") or values.ndim != 1
                or not len(values) or (values < 0).any() or not np.isfinite(values).all()):
            raise ValueError("Ajuster un modèle de la famille ARIMA et fournir les variances par pas.")
        impulse = np.asarray(self.result_.impulse_responses(steps=len(values)), float).ravel()[:len(values)]
        if len(impulse) != len(values) or not np.isclose(impulse[0],1.) or not np.isfinite(impulse).all():
            raise ValueError("Réponse impulsionnelle incompatible avec la décomposition des variances.")
        return pd.Series(np.convolve(values, impulse**2)[:len(values)],
                         index=pd.RangeIndex(1,len(values)+1,name="horizon"), name="variance")

    def forecast(self, steps=1, *, future_exog=None, confidence=.95):
        """Return point predictions by horizon with model intervals when provided by the estimator.

        Conditional fits require one complete scenario row per step, in the
        original column order. Unknown external paths are never fetched.

        Parameters
        ----------
        steps : int, default=1
            Number of consecutive future observations requested.
        future_exog : 2D array-like, optional
            Assumed future driver path in the fitted column order, one row per requested step.
        confidence : float, default=0.95
            Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.

        Returns
        -------
        pandas.DataFrame
            Response predictions by step, with model-based limits where available. Conditional
            intervals hold supplied driver paths fixed.

        Raises
        ------
        ValueError
            If the model has not been fitted, the horizon or confidence is invalid, or the required
            future driver path is missing or incompatible.

        Notes
        -----
        Horizon 1 denotes the next observation on the fitted sampling grid. A five-step forecast is
        five observations ahead, which may differ from five calendar days. With exogenous
        regressors, supplying the subsequently observed driver values changes the information set
        and can bias a historical forecast evaluation.
        """
        if not hasattr(self,"residuals_") or type(steps) is not int or steps < 1 or not 0 < confidence < 1:
            raise ValueError("Modèle ajusté, horizon positif et confiance valide requis.")
        model, y, result = self.model, self.values_, self.result_
        future = None
        if model in CONDITIONAL:
            frame = pd.DataFrame(future_exog)
            if (list(frame) != self.columns_ or len(frame) != steps or not np.isfinite(frame.to_numpy(float)).all()):
                raise ValueError("Fournir le chemin futur complet des variables explicatives dans l’ordre appris.")
            future = frame.to_numpy(float)
        elif future_exog is not None:
            raise ValueError("Le modèle ne nécessite aucun scénario externe.")
        limits = None
        if model in SARIMAX_FAMILY or model == "local_trend":
            pred = result.get_forecast(steps, exog=future)
            point = pred.predicted_mean
            limits = np.asarray(pred.conf_int(alpha=1-confidence))
        elif model == "ardl":
            point = result.forecast(steps, exog=pd.DataFrame(future, columns=self.columns_))
        elif model == "ecm":
            path = list(np.column_stack([y, self.drivers_]))
            point = []
            for row in future:
                last = path[-1]
                err = last[0]-_product(np.r_[1.,last[1:]], self.equilibrium_)
                values = np.concatenate([[1.,err], row-last[1:],
                    *(path[-lag]-path[-lag-1] for lag in range(1,self.lags+1))])
                level = last[0]+_product(values, result.params)
                point.append(level)
                path.append(np.r_[level,row])
        elif model == "var_diff":
            changes = result.forecast(self.system_[-self.lags:], steps)
            point = y[-1]+np.cumsum(changes[:,0])
        elif model in JOINT:
            if model == "var":
                forecasts = result.forecast_interval(self.system_[-self.lags:], steps, alpha=1-confidence)
            else:
                forecasts = result.predict(steps=steps, alpha=1-confidence)
            point, lower, upper = [np.asarray(v)[:,0] for v in forecasts]
            limits = np.column_stack([lower, upper])
        elif model == "seasonal_naive":
            point = np.resize(y[-self.season:], steps)
        elif model in ("naive", "drift"):
            slope = (y[-1]-y[0])/(len(y)-1) if model == "drift" else 0
            point = y[-1]+slope*np.arange(1,steps+1)
        else:
            point = result.forecast(steps)
        out = pd.DataFrame({"prediction":np.asarray(point)}, index=pd.RangeIndex(1,steps+1,name="horizon"))
        if limits is not None:
            out["lower"], out["upper"] = limits.T
        if not np.isfinite(out.to_numpy()).all():
            raise ValueError("Projection non finie.")
        return out
