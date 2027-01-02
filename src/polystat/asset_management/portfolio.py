"""Portfolio construction on synchronized simple returns, with explicit annualization."""
from ..acceleration.kernels import product as _product
from ..acceleration.runtime import accelerated
from ..progress import track
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog, minimize
from sklearn.covariance import LedoitWolf

from ..yahoo import download_prices, _tickers

PERIODS = {"day":252, "week":52, "month":12}


def _frame(data, name):
    """Convert asset observations to a finite numeric panel and identify invalid inputs by name.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    """
    z = data.to_frame() if isinstance(data, pd.Series) else pd.DataFrame(data)
    if z.empty or not z.columns.is_unique or z.index.has_duplicates or not z.index.is_monotonic_increasing:
        raise ValueError(f"{name} requires nonempty, ordered rows and unique labels.")
    return z.astype(float).copy()


def _prices(data, freq="day", start=None, end=None, missing="raise"):
    """Select and resample price history over the requested dates using the declared missing-price
    policy.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    freq : str, default='day'
        Use day, week or month. The default annualization uses 252, 52 or 12 observations
        respectively.
    start : date-like, optional
        First eligible date in the price history.
    end : date-like, optional
        End of the requested observation window.
    missing : str, default='raise'
        Use raise to reject incomplete rows or drop to retain common observations only.
    """
    z = _frame(data, "prices")
    if freq not in PERIODS or missing not in ("raise","drop"):
        raise ValueError("Use day/week/month and missing='raise' or 'drop'.")
    if start is not None or end is not None:
        z = z.loc[start:end]
    if missing == "drop":
        z = z.dropna()
    if not np.isfinite(z.to_numpy()).all() or (z <= 0).any().any():
        raise ValueError("Prices must be finite and positive. Synchronize missing observations first.")
    if freq != "day":
        if not isinstance(z.index,pd.DatetimeIndex):
            raise ValueError("DatetimeIndex required for weekly or monthly sampling.")
        groups = z.index.tz_localize(None).to_period("W-FRI" if freq == "week" else "M")
        z = z.groupby(groups, sort=False).tail(1)
    if len(z) < 2:
        raise ValueError("Need at least two synchronized price observations.")
    return z


def price_returns(prices, freq="day", *, kind="simple", start=None, end=None, missing="raise"):
    """Time × assets, sampled on the last common observed date in each period.

    Parameters
    ----------
    prices : pandas.DataFrame
        Price history with dates in rows and one column per asset.
    freq : str, default='day'
        Use day, week or month. The default annualization uses 252, 52 or 12 observations
        respectively.
    kind : str, default='simple'
        Use simple for price ratios minus one or log for differences in log prices.
    start : date-like, optional
        First eligible date in the price history.
    end : date-like, optional
        End of the requested observation window.
    missing : str, default='raise'
        Use raise to reject incomplete rows or drop to retain common observations only.

    Returns
    -------
    pandas.DataFrame
        Period returns labeled by the later date of each price pair. The first sampled date has no
        preceding return.
    """
    z = _prices(prices, freq, start, end, missing)
    if kind == "simple":
        return z.pct_change(fill_method=None).iloc[1:]
    if kind == "log":
        return np.log(z).diff().iloc[1:]
    raise ValueError("Choose simple or log returns.")


def _returns(data):
    """Validate a numeric panel of periodic asset returns before estimating moments.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    """
    z = _frame(data, "returns")
    if len(z) < 2 or not np.isfinite(z.to_numpy()).all() or (z < -1).any().any():
        raise ValueError("Provide at least two complete rows of simple returns >= -1.")
    return z


def _align(weights, labels):
    """Order weights by asset labels and reject ambiguous labels or incompatible dimensions.

    Parameters
    ----------
    weights : array-like
        Capital fractions in asset order, matched by label when supplied as a Series.
    labels : sequence
        Asset identifiers in the desired weight order.
    """
    if isinstance(weights, (dict,pd.Series)):
        w = pd.Series(weights,dtype=float)
        if not w.index.is_unique or set(w.index) != set(labels):
            raise ValueError("Weight labels must match all assets exactly.")
        weights = w.reindex(labels).to_numpy()
    a = np.asarray(weights,float)
    if a.shape != (len(labels),) or not np.isfinite(a).all() or abs(a.sum()-1) > 1e-7:
        raise ValueError("Expected finite, fully invested weights.")
    return a


def _bounds(bounds, columns):
    """Expand common or per-asset limits into lower and upper pairs in column order.

    Parameters
    ----------
    bounds : sequence
        Lower and upper weight limits, common or per asset. Negative bounds permit short positions.
    columns : sequence of str
        Names of the variables to use, in design order.
    """
    if isinstance(bounds,dict):
        if set(bounds) != set(columns):
            raise ValueError("Specify bounds for all assets.")
        bounds = [bounds[c] for c in columns]
    if len(bounds) == 2 and all(b is None or np.isscalar(b) for b in bounds):
        bounds = [bounds]*len(columns)
    if len(bounds) != len(columns):
        raise ValueError("Expected one pair of bounds per asset.")
    result = []
    for lo,hi in bounds:
        if ((lo is not None and not np.isfinite(lo)) or (hi is not None and not np.isfinite(hi))
                or (lo is not None and hi is not None and lo > hi)):
            raise ValueError("Invalid weight bounds.")
        result.append((lo,hi))
    return result


def _feasible(mu, bounds, target=None, *, maximize=False):
    """Find a fully invested feasible allocation by linear programming, optionally maximizing
    expected return above a floor.

    Parameters
    ----------
    mu : array-like
        Expected annual returns in asset order, in decimal form.
    bounds : sequence
        Lower and upper weight limits, common or per asset. Negative bounds permit short positions.
    target : float, optional
        Minimum annual expected return expressed as a decimal.
    maximize : bool, default=False
        Seek the highest feasible expected return when true.
    """
    if target is not None and not np.isfinite(target):
        raise ValueError("Finite return target required.")
    res = linprog(-mu if maximize else np.zeros(len(mu)),
                  A_ub=None if target is None else [-mu], b_ub=None if target is None else [-target],
                  A_eq=[np.ones(len(mu))], b_eq=[1.], bounds=bounds, method="highs")
    if not res.success:
        raise ValueError(f"Infeasible or unbounded allocation: {res.message}")
    return res.x


def _solve(fun, initial, bounds, mu, target=None, jac=None):
    """Minimize a smooth weight objective with full investment, individual limits and an optional
    annual return floor.

    Parameters
    ----------
    fun : callable
        Scalar objective evaluated on the proposed portfolio weights.
    initial : array-like
        Candidate asset weights in covariance matrix order.
    bounds : sequence
        Lower and upper weight limits, common or per asset. Negative bounds permit short positions.
    mu : array-like
        Expected annual returns in asset order, in decimal form.
    target : float, optional
        Minimum annual expected return expressed as a decimal.
    jac : callable, optional
        Gradient of the objective with respect to the weights.
    """
    constraints = [dict(type="eq",fun=lambda w:w.sum()-1, jac=lambda w:np.ones_like(w))]
    if target is not None:
        constraints.append(dict(type="ineq", fun=lambda w:_product(mu, w)-target, jac=lambda w:mu))
    result = minimize(fun, initial, jac=jac, method="SLSQP", bounds=bounds, constraints=constraints,
                      options={"ftol":1e-12, "maxiter":1000})
    w = result.x
    if (not result.success or not np.isfinite(result.fun) or abs(w.sum()-1) > 1e-7
            or (target is not None and _product(mu, w) < target-1e-7)
            or any((lo is not None and x < lo-1e-7) or (hi is not None and x > hi+1e-7)
                   for x,(lo,hi) in zip(w,bounds))):
        raise RuntimeError(f"Allocation failed: {result.message}")
    return w


def _min_cvar(samples, bounds, mu, target, confidence):
    # Minimize alpha + mean(max(loss-alpha, 0))/(1-confidence).
    """Solve the historical expected-shortfall linear program for a specified confidence and feasible
    weight bounds.

    Parameters
    ----------
    samples : 2D array-like
        Historical return scenarios with assets in columns.
    bounds : sequence
        Lower and upper weight limits, common or per asset. Negative bounds permit short positions.
    mu : array-like
        Expected annual returns in asset order, in decimal form.
    target : float
        Minimum annual expected return expressed as a decimal.
    confidence : float
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    """
    m, n = samples.shape
    c = np.r_[np.zeros(n), 1., np.full(m,1/(m*(1-confidence)))]
    A = sparse.hstack([-samples,-np.ones((m,1)),-sparse.eye(m)], format="csr")
    b = np.zeros(m)
    if target is not None:
        A = sparse.vstack([A,sparse.csr_matrix(np.r_[-mu,np.zeros(m+1)])])
        b = np.r_[b,-target]
    result = linprog(c, A_ub=A, b_ub=b, A_eq=[np.r_[np.ones(n),np.zeros(m+1)]], b_eq=[1.],
                     bounds=bounds+[(None,None)]+[(0,None)]*m, method="highs")
    if not result.success:
        raise RuntimeError(f"CVaR optimization failed: {result.message}")
    return result.x[:n]


def historical_risk(returns, confidence=.95):
    """Measure the loss threshold and mean tail loss over one return period.

    Parameters
    ----------
    returns : array-like
        Periodic simple returns as fractions, positive for gains.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.

    Returns
    -------
    dict
        VaR is the loss quantile. CVaR is the average loss in the remaining tail, with fractional
        weight at the cutoff.

    Notes
    -----
    Loss is the negative of the supplied simple return. The worst 5% of daily returns define the
    tail at confidence 0.95 when the observations are daily. Neither measure is annualized.
    Fractional mass at the cutoff keeps the tail probability equal to one minus confidence.

    Examples
    --------
    >>> from polystat.asset_management.portfolio import historical_risk
    >>> losses = historical_risk([-0.10, -0.02, 0.01, 0.03], confidence=0.75)
    >>> round(losses["CVaR"], 3)
    0.1
    """
    x = np.asarray(returns,float)
    if not 0 < confidence < 1 or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite series and confidence between 0 and 1.")
    loss = -x
    var = np.quantile(loss, confidence, method="inverted_cdf")
    return {"VaR":float(var), "CVaR":float(var+np.maximum(loss-var,0).mean()/(1-confidence))}


@dataclass
class Allocation:
    """Store labeled weights, annual expected return and volatility, Sharpe ratio and fractional
    variance contributions.

    Attributes
    ----------
    weights : pandas.Series
        Capital fractions in asset order, matched by label when supplied as a Series.
    expected_return : float
        Expected annual portfolio return as a fraction.
    volatility : float
        Annualized standard deviation of portfolio returns.
    sharpe : float
        Annual excess return divided by annual volatility.
    risk_contributions : pandas.Series
        Asset shares of total portfolio variance, including diversification effects.
    """
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float
    risk_contributions: pd.Series


class Portfolio:
    """Static estimation from simple period returns. Rates and targets are annual decimals.

    Parameters
    ----------
    returns : pandas.DataFrame
        Periodic simple returns as fractions, with one column per asset.
    periods_per_year : int, default=252
        Number of return observations per year used for annualization.
    covariance : str, default='sample'
        Use sample for empirical covariance or ledoit_wolf for a shrinkage estimate.

    Attributes
    ----------
    mu : pandas.Series
        Estimated annual arithmetic returns indexed by asset.
    cov : pandas.DataFrame
        Annual return covariance indexed by asset on both axes.
    """
    def __init__(self, returns, *, periods_per_year=252, covariance="sample"):
        """Estimate annual moments from periodic simple returns using the specified annualization and
        covariance estimator.

        Parameters
        ----------
        returns : pandas.DataFrame
            Periodic simple returns as fractions, with one column per asset.
        periods_per_year : int, default=252
            Number of return observations per year used for annualization.
        covariance : str, default='sample'
            Use sample for empirical covariance or ledoit_wolf for a shrinkage estimate.
        """
        self.returns = _returns(returns)
        if not np.isfinite(periods_per_year) or periods_per_year <= 0:
            raise ValueError("Positive periods_per_year required.")
        self.periods_per_year = periods_per_year
        self.mu = self.returns.mean()*periods_per_year
        if covariance == "sample":
            self.cov = self.returns.cov()*periods_per_year
        elif covariance == "ledoit_wolf":
            matrix = LedoitWolf().fit(self.returns).covariance_*periods_per_year
            self.cov = pd.DataFrame(matrix,index=self.mu.index,columns=self.mu.index)
        else:
            raise ValueError("Choose sample or ledoit_wolf covariance.")

    @classmethod
    def from_prices(cls, prices, freq="day", *, start=None, end=None, missing="raise",
                    periods_per_year=None, covariance="sample"):
        """Construct a portfolio from dated prices, sampling frequency and missing-price policy.
        Override the frequency annualization with periods_per_year.

        Parameters
        ----------
        prices : pandas.DataFrame
            Price history with dates in rows and one column per asset.
        freq : str, default='day'
            Use day, week or month. The default annualization uses 252, 52 or 12 observations
            respectively.
        start : date-like, optional
            First eligible date in the price history.
        end : date-like, optional
            End of the requested observation window.
        missing : str, default='raise'
            Use raise to reject incomplete rows or drop to retain common observations only.
        periods_per_year : int, optional
            Number of return observations per year used for annualization.
        covariance : str, default='sample'
            Use sample for empirical covariance or ledoit_wolf for a shrinkage estimate.

        Returns
        -------
        Portfolio
            Annualized return and covariance estimates for allocation. Historical tail optimization
            additionally requires a return sample.
        """
        returns = price_returns(prices, freq, start=start, end=end, missing=missing)
        periods = PERIODS[freq] if periods_per_year is None else periods_per_year
        return cls(returns, periods_per_year=periods, covariance=covariance)

    @classmethod
    def from_parameters(cls, expected_returns, covariance):
        """Use external annual estimates. No sample-based CVaR without observations.

        Parameters
        ----------
        expected_returns : array-like
            Expected annual returns in asset order, in decimal form.
        covariance : str
            Use sample for empirical covariance or ledoit_wolf for a shrinkage estimate.

        Returns
        -------
        Portfolio
            Annualized return and covariance estimates for allocation. Historical tail optimization
            additionally requires a return sample.
        """
        obj = cls.__new__(cls)
        mu = pd.Series(expected_returns, dtype=float)
        if not len(mu) or not mu.index.is_unique or not np.isfinite(mu).all():
            raise ValueError("Finite expected returns with unique labels required.")
        if isinstance(covariance, pd.DataFrame):
            if set(mu.index) != set(covariance.columns) or set(mu.index) != set(covariance.index):
                raise ValueError("Expected return and covariance labels differ.")
            covariance = covariance.loc[mu.index,mu.index]
        a = np.asarray(covariance, float)
        if (a.shape != (len(mu),len(mu)) or not np.isfinite(a).all()
                or not np.allclose(a,a.T,atol=1e-12,rtol=1e-10) or np.linalg.eigvalsh(a).min() < -1e-12):
            raise ValueError("Expected a symmetric positive semidefinite covariance matrix.")
        obj.mu, obj.cov = mu, pd.DataFrame(a, index=mu.index, columns=mu.index)
        obj.returns = obj.periods_per_year = None
        return obj

    @accelerated
    def evaluate(self, weights, *, risk_free=0.):
        """Return an Allocation for aligned weights using risk_free as an annual decimal rate. Zero
        volatility makes Sharpe undefined.

        Parameters
        ----------
        weights : array-like
            Capital fractions in asset order, matched by label when supplied as a Series.
        risk_free : float, default=0.0
            Annual risk-free return in decimal units for excess return calculations.

        Returns
        -------
        Allocation
            Weights, annual return and volatility, risk-adjusted return and component contributions
            in asset order.
        """
        if not np.isfinite(risk_free):
            raise ValueError("Invalid risk-free rate.")
        w = _align(weights, self.mu.index)
        ret = float(_product(w, self.mu))
        component = w*(_product(self.cov.to_numpy(), w))
        var = float(component.sum())
        vol = np.sqrt(max(var,0.))
        return Allocation(pd.Series(w,self.mu.index,name="weight"), ret, float(vol),
                          float((ret-risk_free)/vol) if vol else np.nan,
                          pd.Series(component/var if var > 0 else np.nan, self.mu.index, name="risk_share"))

    @accelerated
    def optimize(self, method="min_variance", *, target_return=None, bounds=(0.,1.),
                 risk_free=0., confidence=.95):
        """Budget = 1. Optional target is a minimum return. Shorting must be explicit.

        Parameters
        ----------
        method : str, default='min_variance'
            Allocation rule such as min_variance, max_sharpe, risk_parity or min_cvar.
        target_return : float, optional
            Minimum annual expected return expressed as a decimal.
        bounds : sequence, default=(0.0, 1.0)
            Lower and upper weight limits, common or per asset. Negative bounds permit short
            positions.
        risk_free : float, default=0.0
            Annual risk-free return in decimal units for excess return calculations.
        confidence : float, default=0.95
            Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.

        Returns
        -------
        Allocation
            Weights, annual return and volatility, risk-adjusted return and component contributions
            in asset order.
        """
        mu, a = self.mu.to_numpy(), self.cov.to_numpy()
        if not np.isfinite(risk_free) or not 0 < confidence < 1:
            raise ValueError("Invalid annual rate or confidence.")
        limits = _bounds(bounds, self.mu.index)
        n = len(mu)
        w0 = np.full(n,1/n)
        if target_return is not None or any((lo is not None and lo > 1/n) or
                                            (hi is not None and hi < 1/n) for lo,hi in limits):
            w0 = _feasible(mu, limits, target_return)
        if method == "min_variance":
            a = a/max(np.diag(a).max(),1e-14)
            w = _solve(lambda x:_product(_product(x, a), x), w0, limits, mu, target_return, jac=lambda x:_product(2*a, x))
        elif method == "max_sharpe":
            excess = mu-risk_free
            if _product(excess, w0) <= 0:
                w0 = _feasible(mu, limits, target_return, maximize=True)
            if _product(excess, w0) <= 0:
                raise ValueError("No feasible portfolio with positive expected excess return.")
            def objective(x):
                """Return negative excess return per unit of volatility for minimization.

                Parameters
                ----------
                x : array-like
                    Candidate asset weights in covariance matrix order.
                """
                return -(_product(excess, x))/np.sqrt(max(_product(_product(x, a), x),1e-20))
            def gradient(x):
                """Differentiate the negative Sharpe ratio with respect to each risky asset weight.

                Parameters
                ----------
                x : array-like
                    Candidate asset weights in covariance matrix order.
                """
                marginal = _product(a, x)
                vol = np.sqrt(max(_product(x, marginal),1e-20))
                return -excess/vol + _product(excess, x)*marginal/vol**3
            w = _solve(objective, w0, limits, mu, target_return, gradient)
            if _product(_product(w, a), w) <= 1e-16:
                raise ValueError("Sharpe ratio undefined at zero volatility.")
        elif method == "risk_parity":
            if any(lo is None or lo < 0 for lo,_ in limits) or np.any(np.diag(a) <= 0):
                raise ValueError("Risk parity requires long-only weights and positive volatilities.")
            def objective(x):
                """Sum squared deviations of fractional variance contributions from equal risk
                shares.

                Parameters
                ----------
                x : array-like
                    Candidate asset weights in covariance matrix order.
                """
                marginal = _product(a, x)
                return np.sum((x*marginal/max(_product(x, marginal),1e-20)-1/n)**2)
            w = _solve(objective, w0, limits, mu, target_return)
            if _product(_product(w, a), w) <= 1e-16:
                raise ValueError("Risk contributions undefined at zero volatility.")
        elif method == "min_cvar":
            if self.returns is None:
                raise ValueError("Historical scenarios required for CVaR.")
            w = _min_cvar(self.returns.to_numpy(), limits, mu, target_return, confidence)
        else:
            raise ValueError("Choose min_variance, max_sharpe, risk_parity or min_cvar.")
        return self.evaluate(w, risk_free=risk_free)

    def efficient_frontier(self, points=20, *, bounds=(0.,1.), risk_free=0.):
        """Trace minimum-variance allocations up to the maximum feasible return. Return one row of
        annual metrics and labeled weights per grid point.

        Parameters
        ----------
        points : int, default=20
            Number of target returns to evaluate along the frontier.
        bounds : sequence, default=(0.0, 1.0)
            Lower and upper weight limits, common or per asset. Negative bounds permit short
            positions.
        risk_free : float, default=0.0
            Annual risk-free return in decimal units for excess return calculations.

        Returns
        -------
        pandas.DataFrame
            Feasible annual risk and return pairs with the corresponding asset allocations.
        """
        if not isinstance(points,int) or points < 2:
            raise ValueError("At least two frontier points required.")
        low = self.optimize(bounds=bounds).expected_return
        mu = self.mu.to_numpy()
        high = _product(mu, _feasible(mu, _bounds(bounds, self.mu.index), maximize=True))
        rows = []
        for target in track(np.linspace(low, high, points), "Frontière efficiente"):
            result = self.optimize(bounds=bounds, target_return=target, risk_free=risk_free)
            rows.append({"return":result.expected_return, "volatility":result.volatility,
                         "sharpe":result.sharpe, **{f"weight:{k}":v for k,v in result.weights.items()}})
        return pd.DataFrame(rows)


class Management:
    """Adapter for the original asset management notebook, now also usable offline.

    Parameters
    ----------
    assets : sequence, optional
        Market symbols defining the investable universe.
    prices : pandas.DataFrame, optional
        Price history with dates in rows and one column per asset.
    start : date-like, default='2010-01-01'
        First eligible date in the price history.
    end : date-like, optional
        End of the requested observation window.

    Attributes
    ----------
    mu : pandas.Series
        Estimated annual arithmetic returns indexed by asset.
    """
    def __init__(self, assets=None, *, prices=None, start="2010-01-01", end=None):
        """Set the asset universe and date window or retain an offline copy of a supplied price
        panel.

        Parameters
        ----------
        assets : sequence, optional
            Market symbols defining the investable universe.
        prices : pandas.DataFrame, optional
            Price history with dates in rows and one column per asset.
        start : date-like, default='2010-01-01'
            First eligible date in the price history.
        end : date-like, optional
            End of the requested observation window.
        """
        if isinstance(assets,pd.DataFrame):
            prices, assets = assets, None
        self.assets = list(prices.columns) if prices is not None else []
        if assets is not None:
            self.assets = list(assets) if prices is not None and not isinstance(assets,str) else _tickers(assets)
        self.start, self.end = start, end
        self.data = prices.copy() if prices is not None else None
        self.returns = self.mu = self.sigma = self.portfolio = None

    def get_data(self, assets=None):
        """Download prices for the chosen assets and clear returns and moments computed from an
        earlier panel.

        Parameters
        ----------
        assets : sequence, optional
            Market symbols defining the investable universe.

        Returns
        -------
        pandas.DataFrame
            Dated component prices. Refreshing this table invalidates the previously estimated
            moments.
        """
        self.assets = _tickers(self.assets if assets is None else assets)
        self.data = download_prices(self.assets, self.start, self.end)
        self.returns = self.mu = self.sigma = self.portfolio = None
        return self.data

    def get_returns(self, assets=None, date_=None, freq="day", *, kind="log"):
        """Return sampled log or simple returns for selected columns from date_ onward, fetching
        prices only when absent.

        Parameters
        ----------
        assets : sequence, optional
            Market symbols defining the investable universe.
        date_ : date-like, optional
            First eligible date in the price history.
        freq : str, default='day'
            Use day, week or month. The default annualization uses 252, 52 or 12 observations
            respectively.
        kind : str, default='log'
            Use simple for price ratios minus one or log for differences in log prices.

        Returns
        -------
        pandas.DataFrame
            Asset return panel indexed by the end date of each sampled period.
        """
        if self.data is None:
            self.get_data()
        columns = self.assets if assets is None else list(assets)
        self.returns = price_returns(self.data[columns],freq,kind=kind,start=date_,missing="drop")
        return self.returns

    def get_parameters(self, freq="day", date_=None, *, covariance="sample"):
        """Estimate annual means and covariance from simple returns and retain the corresponding
        Portfolio for optimization.

        Parameters
        ----------
        freq : str, default='day'
            Use day, week or month. The default annualization uses 252, 52 or 12 observations
            respectively.
        date_ : date-like, optional
            First eligible date in the price history.
        covariance : str, default='sample'
            Use sample for empirical covariance or ledoit_wolf for a shrinkage estimate.

        Returns
        -------
        tuple
            Annual means, covariance, asset names and empirical correlation matrix in common asset
            order.
        """
        self.portfolio = Portfolio(self.get_returns(date_=date_,freq=freq,kind="simple"),
                                   periods_per_year=PERIODS[freq],covariance=covariance)
        self.mu = self.portfolio.mu.to_numpy()
        self.sigma = self.portfolio.cov.to_numpy()
        return self.mu, self.sigma, list(self.returns.columns), self.returns.corr()

    def portfolio_variance(self, weights):
        """Compute portfolio variance with the stored annual covariance matrix and the supplied asset
        weights.

        Parameters
        ----------
        weights : array-like
            Capital fractions in asset order, matched by label when supplied as a Series.

        Returns
        -------
        float
            Annual variance. Take its square root to obtain annualized volatility.
        """
        if self.portfolio is None:
            self.get_parameters()
        w = _align(weights,self.portfolio.mu.index)
        return float(_product(_product(w, self.sigma), w))

    @staticmethod
    def weight_sum_constraint(weights):
        """Return the signed residual of the fully invested weight constraint, zero at feasibility.

        Parameters
        ----------
        weights : array-like
            Capital fractions in asset order, matched by label when supplied as a Series.

        Returns
        -------
        float
            Total weight minus one, positive for an overinvested portfolio.
        """
        return np.sum(weights)-1

    def target_return_constraint(self, weights, mu_target):
        """Return the difference between portfolio expected return and the requested target for the
        optimizer.

        Parameters
        ----------
        weights : array-like
            Capital fractions in asset order, matched by label when supplied as a Series.
        mu_target : float
            Minimum annual expected return expressed as a decimal.

        Returns
        -------
        float
            Expected return minus required return, negative when the target is missed.
        """
        if self.portfolio is None:
            self.get_parameters()
        return float(_product(np.asarray(weights), self.mu)-mu_target)

    def efficient_portfolio(self, mu_target, range_=(0.,1.)):
        """Find the minimum-variance portfolio meeting the annual return target under the specified
        common weight bounds.

        Parameters
        ----------
        mu_target : float
            Minimum annual expected return expressed as a decimal.
        range_ : sequence, default=(0.0, 1.0)
            Lower and upper weight limits, common or per asset. Negative bounds permit short
            positions.

        Returns
        -------
        tuple
            Annual volatility and the asset weight vector of the minimum-risk solution.
        """
        if self.portfolio is None:
            self.get_parameters()
        result = self.portfolio.optimize(target_return=mu_target, bounds=range_)
        return result.volatility, result.weights.to_numpy()
