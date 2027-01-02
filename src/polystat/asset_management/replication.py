"""Index tracking and rolling, fully invested portfolio backtests."""
from ..acceleration.kernels import product as _product
from ..acceleration.runtime import accelerated
from ..progress import track
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..market import DISCLAIMER
from ..yahoo import download_prices, _tickers
from .portfolio import PERIODS, Portfolio, _frame, _prices, _returns, _solve, _align


def _joint(assets, benchmark):
    """Align component observations and benchmark by date for tracking-error calculations.

    Parameters
    ----------
    assets : pandas.DataFrame
        Component observations by date, one column per tradable asset.
    benchmark : pandas.Series
        Dated index levels aligned with the component prices.
    """
    x, y = _frame(assets,"assets"), _frame(benchmark,"benchmark")
    if y.shape[1] != 1 or not x.index.equals(y.index):
        raise ValueError("Provide one benchmark on exactly the same dates as the assets.")
    return x, y.iloc[:,0]


def tracking_error(portfolio_returns, benchmark_returns, periods_per_year=252):
    """Annualized sample standard deviation of synchronized active simple returns.

    Parameters
    ----------
    portfolio_returns : array-like
        Periodic simple portfolio returns aligned with the benchmark.
    benchmark_returns : pandas.Series
        Simple index returns for the same dates as the components.
    periods_per_year : int, default=252
        Number of return observations per year used for annualization.

    Returns
    -------
    float
        Annualized sample standard deviation of portfolio minus benchmark returns. A constant return
        gap has zero tracking error.
    """
    x,y = _joint(portfolio_returns,benchmark_returns)
    if x.shape[1] != 1 or not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("Expected one portfolio and a positive annualization factor.")
    active = x.iloc[:,0]-y
    if len(active) < 2 or not np.isfinite(active).all():
        raise ValueError("At least two complete paired observations required.")
    return float(active.std(ddof=1)*np.sqrt(periods_per_year))


@accelerated
def replicate_index(asset_returns, benchmark_returns, *, max_assets=None, objective="tracking_error",
                    penalty=0.):
    """Long-only tracking. With a cap, select the largest fitted weights and refit.

    Parameters
    ----------
    asset_returns : pandas.DataFrame
        Component observations by date, one column per tradable asset.
    benchmark_returns : pandas.Series
        Simple index returns for the same dates as the components.
    max_assets : int, optional
        Cap on active components after selection and refitting.
    objective : str, default='tracking_error'
        Minimize centered tracking error (tracking_error) or mean squared active return (mse).
    penalty : float, default=0.0
        Nonnegative weight on the allocation penalty.

    Returns
    -------
    pandas.Series
        Component fractions summing to one, including zeros for constituents not retained.
    """
    x,y = _joint(asset_returns, benchmark_returns)
    _returns(x)
    _returns(y)
    if not np.isfinite(penalty) or penalty < 0 or objective not in ("tracking_error","mse"):
        raise ValueError("Use a nonnegative ridge penalty and tracking_error or mse.")
    if max_assets is not None and (not isinstance(max_assets, (int,np.integer)) or max_assets < 1):
        raise ValueError("max_assets must be a positive integer.")
    residuals = x.to_numpy()-y.to_numpy()[:,None]
    if objective == "tracking_error":
        residuals -= residuals.mean(axis=0)
    gram = _product(residuals.T, residuals)/len(x) + penalty*np.eye(x.shape[1])
    gram /= max(np.max(np.diag(gram)),1e-16)

    def fit(matrix):
        """Fit tracking weights for the current subset of component returns against the aligned
        benchmark.

        Parameters
        ----------
        matrix : 2D array-like
            Quadratic objective matrix for the current subset of assets.
        """
        n = len(matrix)
        if n == 1:
            return np.ones(1)
        return _solve(lambda w:_product(_product(w, matrix), w), np.full(n,1/n), [(0.,1.)]*n,
                      np.zeros(n), jac=lambda w:_product(2*matrix, w))

    weights = fit(gram)
    if max_assets is not None and max_assets < len(weights):
        keep = np.argsort(-weights, kind="stable")[:max_assets]
        weights[:] = 0.
        weights[keep] = fit(gram[np.ix_(keep,keep)])
    return pd.Series(weights, index=x.columns, name="weight")


@dataclass
class BacktestResult:
    """Store a rolling portfolio simulation with dated allocations, realized returns, turnover and
    performance diagnostics.

    Attributes
    ----------
    returns : pandas.DataFrame
        Realized period returns for portfolio and comparison series.
    growth : pandas.DataFrame
        Cumulative wealth relative to the starting investment.
    weights : pandas.DataFrame
        Capital allocations by asset and rebalance date.
    trades : pandas.DataFrame
        Rebalancing activity including turnover and transaction costs.
    summary : pandas.Series
        Aggregate results across observations.
    disclaimer : str, default=DISCLAIMER
        Scope and limitations to retain when displaying or exporting results.
    """
    returns: pd.DataFrame
    growth: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    summary: pd.Series
    disclaimer: str = DISCLAIMER


@accelerated
def backtest_portfolio(prices, benchmark=None, *, method="min_variance", freq="week",
                       lookback=None, rebalance="month", cost_bps=0., periods_per_year=None,
                       covariance="sample", **options):
    """Fit on past returns only. Positions drift until the next rebalance.

    The first trade occurs at the closing price preceding the first test return.
    Costs are per unit traded, including the initial purchase.

    Parameters
    ----------
    prices : pandas.DataFrame
        Price history with dates in rows and one column per asset.
    benchmark : pandas.Series, optional
        Dated index levels aligned with the component prices.
    method : str, default='min_variance'
        Portfolio optimizer name, equal for equal weights or replication to track the benchmark.
    freq : str, default='week'
        Use day, week or month. The default annualization uses 252, 52 or 12 observations
        respectively.
    lookback : int, optional
        Number of past return observations available at each estimation date.
    rebalance : str, default='month'
        Trading schedule, one of period, month, quarter or year.
    cost_bps : float, default=0.0
        Trading charge in basis points of turnover. Ten basis points equal 0.1%.
    periods_per_year : int, optional
        Number of return observations per year used for annualization.
    covariance : str, default='sample'
        Use sample for empirical covariance or ledoit_wolf for a shrinkage estimate.
    **options : dict
        Additional arguments for the allocation or replication procedure.

    Returns
    -------
    BacktestResult
        Dated net returns, wealth, weight history, trades and summary statistics under the specified
        rebalance rule.

    Notes
    -----
    Fit weights using only information preceding each rebalance. Between trades relative asset
    returns change the realized weights. For a cost sensitivity, keep the same history, objective
    and rebalance schedule and change only cost_bps.
    """
    if rebalance not in ("period","month","quarter","year"):
        raise ValueError("Choose period, month, quarter or year rebalancing.")
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("Transaction cost must be in [0,10000) basis points.")
    if method == "replication" and benchmark is None:
        raise ValueError("Benchmark required for index replication.")
    z = _frame(prices, "prices")
    if benchmark is not None:
        z,b = _joint(z, benchmark)
        z = pd.concat([z,b],axis=1,ignore_index=True)
    sampled = _prices(z, freq)
    if not isinstance(sampled.index,pd.DatetimeIndex):
        raise ValueError("A DatetimeIndex is required for backtesting.")
    data = sampled.pct_change(fill_method=None).iloc[1:]
    if benchmark is not None:
        b = data.iloc[:,-1]
        data = data.iloc[:,:-1].copy()
        data.columns = _frame(prices,"prices").columns
    periods = PERIODS[freq] if periods_per_year is None else periods_per_year
    window = periods if lookback is None else lookback
    if (not isinstance(window,(int,np.integer)) or not isinstance(periods,(int,np.integer))
            or window < 2 or periods <= 0 or len(data) < window+2):
        raise ValueError("Use integer annualization and lookback, with at least two test returns.")
    dates = data.index.tz_localize(None)
    buckets = dates if rebalance == "period" else dates.to_period({"month":"M","quarter":"Q","year":"Y"}[rebalance])
    actual, weights, trades = np.empty(len(data)-window), [], []
    gross_returns = 1.+data.to_numpy(float)
    held = np.zeros(data.shape[1])
    for i in track(range(window,len(data)), "Réplication glissante"):
        amount = 0.
        if i == window or buckets[i] != buckets[i-1]:
            train = data.iloc[i-window:i]
            if method == "replication":
                target = replicate_index(train, b.iloc[i-window:i], **options)
            elif method == "equal":
                if options:
                    raise ValueError("No optimizer options apply to equal weights.")
                target = pd.Series(1/data.shape[1], index=data.columns)
            else:
                target = Portfolio(train, periods_per_year=periods, covariance=covariance).optimize(
                    method, **options).weights
            amount = np.abs(target.to_numpy()-held).sum()
            held = target.to_numpy()
            weights.append(target.rename(train.index[-1]))
            trades.append([train.index[0],train.index[-1],data.index[i],amount,amount*cost_bps/10000])
        cost = amount*cost_bps/10000
        gross_positions = held*gross_returns[i]
        gross = gross_positions.sum()
        if gross <= 0 or cost >= 1:
            raise ValueError("Portfolio equity exhausted.")
        actual[i-window] = gross*(1-cost)-1
        held = gross_positions/gross
    frame = pd.DataFrame({"portfolio":actual}, index=data.index[window:])
    if benchmark is not None:
        frame["benchmark"] = b.loc[frame.index]
    growth = (1+frame).cumprod()
    wealth = growth.portfolio
    summary = {"total_return":wealth.iloc[-1]-1,
               "annualized_return":wealth.iloc[-1]**(periods/len(frame))-1,
               "volatility":frame.portfolio.std()*np.sqrt(periods),
               "max_drawdown":(wealth/wealth.cummax().clip(lower=1)-1).min()}
    if benchmark is not None:
        active = frame.portfolio-frame.benchmark
        te = tracking_error(frame.portfolio,frame.benchmark,periods)
        summary.update(tracking_error=te, tracking_difference=active.mean()*periods,
                       information_ratio=active.mean()*periods/te if te > 1e-12 else np.nan)
    history = pd.DataFrame(weights).rename_axis("decision")
    orders = pd.DataFrame(trades, columns=["training_start","decision","first_test","traded","cost_fraction"])
    return BacktestResult(frame, growth, history, orders, pd.Series(summary,name="performance"))


def backtest_replication(prices, benchmark, **kwargs):
    """Run benchmark replication on aligned prices using the rolling backtest options supplied in
    kwargs.

    Parameters
    ----------
    prices : pandas.DataFrame
        Price history with dates in rows and one column per asset.
    benchmark : pandas.Series
        Dated index levels aligned with the component prices.
    **kwargs : dict
        Additional arguments for the allocation or replication procedure.

    Returns
    -------
    BacktestResult
        Dated net returns, wealth, weight history, trades and summary statistics under the specified
        rebalance rule.
    """
    return backtest_portfolio(prices, benchmark, method="replication", **kwargs)


class IndexReplication:
    """Compatibility interface with an offline constructor and explicit downloads.

    Parameters
    ----------
    index_ticker : str, optional
        Symbol identifying the index to replicate.
    component_tickers : sequence, optional
        Symbols available as index constituents.
    start_date : date-like, optional
        First eligible date in the price history.
    end_date : date-like, optional
        End of the requested observation window.
    monthly : bool, default=False
        Use monthly sampling for the replication study.
    prices : pandas.DataFrame, optional
        Price history with dates in rows and one column per asset.
    benchmark : pandas.Series, optional
        Dated index levels aligned with the component prices.
    """
    def __init__(self, index_ticker=None, component_tickers=None, start_date=None, end_date=None,
                 monthly=False, *, prices=None, benchmark=None):
        """Configure index and component identifiers or provide local price histories, with optional
        monthly sampling.

        Parameters
        ----------
        index_ticker : str, optional
            Symbol identifying the index to replicate.
        component_tickers : sequence, optional
            Symbols available as index constituents.
        start_date : date-like, optional
            First eligible date in the price history.
        end_date : date-like, optional
            End of the requested observation window.
        monthly : bool, default=False
            Use monthly sampling for the replication study.
        prices : pandas.DataFrame, optional
            Price history with dates in rows and one column per asset.
        benchmark : pandas.Series, optional
            Dated index levels aligned with the component prices.
        """
        self.index_ticker, self.component_tickers = index_ticker, component_tickers
        self.start_date, self.end_date, self.monthly = start_date, end_date, monthly
        self.period, self.weights_history, self.data = 52, [], None
        if prices is not None:
            self._set_data(prices,benchmark)

    def _set_data(self, prices, benchmark):
        """Align price series and refresh the component and benchmark histories used by the
        replication methods.

        Parameters
        ----------
        prices : pandas.DataFrame
            Price history with dates in rows and one column per asset.
        benchmark : pandas.Series
            Dated index levels aligned with the component prices.
        """
        x,b = _joint(prices, benchmark)
        self.portfolio_data = _prices(x,"week")
        self.benchmark_data = _prices(b,"week").iloc[:,0]
        self.data = {"portfolio_data":self.portfolio_data,"benchmark_data":self.benchmark_data}
        return self.data

    def get_data(self):
        """Fetch the configured benchmark and component prices over the selected date range.

        Returns
        -------
        pandas.DataFrame
            Synchronized component and benchmark histories retained on the instance.
        """
        names = _tickers(self.component_tickers)
        ticker = self.index_ticker.upper()
        data = download_prices(names+[ticker],self.start_date,self.end_date).dropna()
        return self._set_data(data[names],data[ticker])

    def get_sub_data(self, start_date, end_date):
        """Restrict the stored histories to a dated estimation or evaluation window.

        Parameters
        ----------
        start_date : date-like
            First eligible date in the price history.
        end_date : date-like
            End of the requested observation window.

        Returns
        -------
        tuple
            Component and index histories restricted to the requested dates.
        """
        if self.data is None:
            self.get_data()
        self.portfolio_data = self.data["portfolio_data"].loc[start_date:end_date]
        self.benchmark_data = self.data["benchmark_data"].loc[start_date:end_date]
        return self.portfolio_data, self.benchmark_data

    @staticmethod
    def calculate_tracking_error(weights, benchmark_returns, portfolio_returns, rho_b_p=None, period=52):
        """Compute annualized tracking risk from benchmark and component returns, weights and
        optional correlation.

        Parameters
        ----------
        weights : array-like
            Holdings used to combine component returns into the portfolio series.
        benchmark_returns : pandas.Series
            Simple index returns for the same dates as the components.
        portfolio_returns : 2D array-like
            Component return observations in weight order.
        rho_b_p : None, optional
            Reserved compatibility argument. Omit because dependence is estimated from paired
            observations.
        period : int, default=52
            Annualization factor in observations per year.

        Returns
        -------
        float
            Annualized sample standard deviation of portfolio minus benchmark returns. A constant
            return gap has zero tracking error.
        """
        if rho_b_p is not None:
            raise ValueError("Tracking error uses realized paired returns. Omit rho_b_p.")
        x,b = _joint(portfolio_returns,benchmark_returns)
        return tracking_error(_product(x, _align(weights,x.columns)), b, period)

    def optimize_tracking_error(self, train_benchmark, train_portfolio, tol=1e-6, max_assets=40):
        """Minimize tracking error on the supplied estimation window with at most max_assets active
        components.

        Parameters
        ----------
        train_benchmark : pandas.Series
            Benchmark index levels on the same dates as the component prices.
        train_portfolio : pandas.DataFrame
            Component prices by date. Period returns are computed from these levels before fitting
            weights.
        tol : float, default=1e-06
            Compatibility parameter retained in the signature. The delegated replicate_index
            calculation does not use this value.
        max_assets : int, default=40
            Cap on active components after selection and refitting.

        Returns
        -------
        dict
            Replication weights keyed by constituent identifier.
        """
        x,b = _joint(train_portfolio,train_benchmark)
        rx = _prices(x).pct_change(fill_method=None).iloc[1:]
        rb = _prices(b).pct_change(fill_method=None).iloc[1:]
        return replicate_index(rx,rb,max_assets=max_assets).to_dict()

    def run_backtest(self, max_assets=40, *, lookback=52, cost_bps=0.):
        """Simulate rolling index replication using only the preceding lookback periods and charging
        cost_bps on trading.

        Parameters
        ----------
        max_assets : int, default=40
            Cap on active components after selection and refitting.
        lookback : int, default=52
            Number of past return observations available at each estimation date.
        cost_bps : float, default=0.0
            Trading charge in basis points of turnover. Ten basis points equal 0.1%.

        Returns
        -------
        tuple
            Summary table and cumulative performance of the portfolio and benchmark over the
            held-out periods.
        """
        if self.data is None:
            self.get_data()
        self.result = backtest_replication(self.portfolio_data,self.benchmark_data,
            freq="week", rebalance="month" if self.monthly else "year", lookback=lookback,
            cost_bps=cost_bps, max_assets=max_assets)
        self.weights_history = self.result.weights.to_dict("records")
        r = self.result.returns
        blocks = r.index.tz_localize(None).to_period("M" if self.monthly else "Y")
        errors = (r.portfolio-r.benchmark).groupby(blocks).std()*np.sqrt(self.period)
        table = pd.DataFrame({"Period":errors.index.astype(str),"Tracking Error":errors.to_numpy()})
        return table, self.result.growth.portfolio-1, self.result.growth.benchmark-1
