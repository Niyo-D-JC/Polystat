"""Risk-neutral Monte Carlo with independent batches and optional antithetic pairs."""
from ..acceleration.kernels import product as _product
from ..acceleration.kernels import paths as _gbm_paths
from ..acceleration.runtime import accelerated
from ..progress import track
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from ..common import DEFAULT_RANDOM_STATE
from .vanilla import _inputs, _sign, black_scholes, butterfly_spread, call_spread


def _count(value, name, minimum=1):
    """Require an integer simulation size above the given minimum and identify the offending
    parameter on failure.

    Parameters
    ----------
    value : int
        Requested simulation count to validate.
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    minimum : int, default=1
        Smallest permissible integer.
    """
    if not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _paths(gen, S, times, r, sigma, q, count, paired):
    """Simulate risk-neutral spot trajectories at the requested times, optionally pairing opposite
    normal innovations.

    Parameters
    ----------
    gen : numpy.random.Generator
        Random stream for Gaussian path increments.
    S : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    times : float or array-like
        Time to maturity in years from the valuation date.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float
        Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
    q : float or array-like
        Continuous annual dividend yield as a decimal.
    count : int
        Number of simulated price paths.
    paired : bool
        Pair each Gaussian shock with its negative to reduce sampling variance.
    """
    dt = np.diff(times)
    noise = gen.standard_normal((len(dt), count))
    if paired:
        noise = np.concatenate([noise, -noise], axis=1)
    return _gbm_paths(noise, sigma*np.sqrt(dt), (r-q-.5*sigma**2)*dt, S)


@accelerated
def simulate_black_scholes(S0, T, r, sigma, n_paths=1000, n_steps=100, seed=None, *, q=0.):
    """Return exact GBM samples of shape (n_steps+1, n_paths), including spot.

    Parameters
    ----------
    S0 : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float
        Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
    n_paths : int, default=1000
        Number of simulated price paths.
    n_steps : int, default=100
        Number of time increments between spot and maturity.
    seed : int, optional
        Seed for reproducible random draws with unchanged data and settings.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    2D array-like
        Simulated prices with time in rows, including the initial spot, and one independent
        trajectory per column.
    """
    _inputs(S0, 1, T, r, sigma, q)
    _count(n_paths, "n_paths")
    _count(n_steps, "n_steps")
    gen = np.random.default_rng(DEFAULT_RANDOM_STATE if seed is None else seed)
    return _paths(gen, S0, np.linspace(0, T, n_steps+1), r, sigma, q, n_paths, False)


@dataclass(frozen=True)
class MonteCarloResult:
    """Report a discounted Monte Carlo estimate, sampling uncertainty and simulation diagnostics.

    Attributes
    ----------
    price : float
        Estimated discounted payoff per option in strike currency.
    standard_error : float
        Estimated sampling standard deviation of the price estimator in price units.
    ci_low : float
        Lower and upper confidence limits for the simulated price respectively.
    ci_high : float
        Lower and upper confidence limits for the simulated price respectively.
    n_paths : int
        Number of simulated price paths.
    confidence : float
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    """
    price: float
    standard_error: float
    ci_low: float
    ci_high: float
    n_paths: int
    confidence: float


def _grid(T, steps, window):
    """Build the exercise or observation grid from maturity, time steps and an optional monitoring
    window.

    Parameters
    ----------
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    steps : int
        Number of time increments between spot and maturity.
    window : float
        Length in years of the final averaging window, at most T. None selects the full life.
    """
    if window is None:
        return np.linspace(0, T, steps+1), 0
    if not 0 < window <= T:
        raise ValueError("Averaging window must lie in (0,T].")
    if window == T:
        return np.linspace(0, T, steps+1), 0
    # Include the exact opening fixing, even between two original grid dates.
    if steps < 2:
        raise ValueError("A partial window needs at least two steps.")
    return np.r_[0., np.linspace(T-window, T, steps)], 1


def geometric_asian(S, K, T, r, sigma, option_type="call", *, q=0., window=None, n_steps=64):
    """Exact price for the geometric average of the same discrete GBM fixings.

    Parameters
    ----------
    S : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    K : float or array-like
        Exercise price per unit of the underlying.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float
        Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
    option_type : str, default='call'
        Exercise direction, call for upside or put for downside.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.
    window : float, optional
        Length in years of the final averaging window, at most T. None selects the full life.
    n_steps : int, default=64
        Number of time increments between spot and maturity.

    Returns
    -------
    float
        Discounted premium per option in strike currency at the specified monitoring frequency.
    """
    S, K, T, r, sigma, q = map(float, _inputs(S, K, T, r, sigma, q))
    _count(n_steps, "n_steps")
    sign = _sign(option_type)
    grid, first = _grid(T, n_steps, window)
    t = grid[first:]
    # In the covariance sum, t[i] is the minimum in 2*(n-i)-1 pairs.
    coefficients = 2*np.arange(len(t), 0, -1)-1
    variance = sigma**2 * (_product(coefficients, t))/len(t)**2
    mean = np.log(S)+(r-q-.5*sigma**2)*t.mean()
    expected = np.exp(mean+.5*variance)
    if variance == 0:
        return float(np.exp(-r*T)*max(sign*(expected-K), 0.))
    d2 = (mean-np.log(K))/np.sqrt(variance)
    d1 = d2+np.sqrt(variance)
    return float(np.exp(-r*T)*sign*(expected*ndtr(sign*d1)-K*ndtr(sign*d2)))


@accelerated
def monte_carlo(S, K, T, r, sigma, option_type="call", *, q=0., product="european",
                n_paths=20000, n_steps=64, seed=DEFAULT_RANDOM_STATE, antithetic=True,
                window=None, barrier=None, barrier_type="up-and-out", confidence=.95,
                control_variate=False):
    """Price a European, Asian or discrete barrier option, with a sampling interval.

    Asian fixings include both endpoints. A touch counts as a barrier hit, including at t=0.

    Parameters
    ----------
    S : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    K : float or array-like
        Exercise price per unit of the underlying.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float
        Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
    option_type : str, default='call'
        Exercise direction, call for upside or put for downside.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.
    product : str, default='european'
        Payoff convention, european, asian, geometric_asian or barrier.
    n_paths : int, default=20000
        Number of simulated price paths.
    n_steps : int, default=64
        Number of time increments between spot and maturity.
    seed : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    antithetic : bool, default=True
        Pair each Gaussian shock with its negative to reduce sampling variance.
    window : float, optional
        Length in years of the final averaging window, at most T. None selects the full life.
    barrier : float, optional
        Price level triggering the contractual barrier event at a monitored time.
    barrier_type : str, default='up-and-out'
        Use up-and-in, up-and-out, down-and-in or down-and-out to specify direction and knock
        convention.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    control_variate : bool, default=False
        Use the known geometric Asian value to reduce arithmetic Asian sampling error.

    Returns
    -------
    MonteCarloResult
        Discounted premium, sampling standard error, confidence limits and path count. The interval
        quantifies simulation noise conditional on the inputs and monitoring grid.

    Notes
    -----
    Increasing n_paths reduces sampling noise. Increasing n_steps refines the observation grid,
    which may change the contractual payoff for an Asian or barrier option. Check grid sensitivity
    separately from the reported confidence interval. A crossing between monitored dates is not
    detected.
    """
    S, K, T, r, sigma, q = map(float, _inputs(S, K, T, r, sigma, q))
    sign = _sign(option_type)
    _count(n_paths, "n_paths", 2)
    _count(n_steps, "n_steps")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0,1).")
    if antithetic and (n_paths < 4 or n_paths % 2):
        raise ValueError("Antithetic sampling requires an even n_paths >= 4.")
    if product not in ("european", "asian", "geometric_asian", "barrier"):
        raise ValueError("Unknown option product.")
    if control_variate and product != "asian":
        raise ValueError("The geometric control is only available for arithmetic Asians.")
    if window is not None and product not in ("asian","geometric_asian"):
        raise ValueError("window is only used for Asian options.")
    if product == "barrier":
        if barrier is None or not np.isfinite(barrier) or barrier <= 0:
            raise ValueError("Positive barrier required.")
        if barrier_type not in ("up-and-out","up-and-in","down-and-out","down-and-in"):
            raise ValueError("Unknown barrier_type.")
    elif barrier is not None:
        raise ValueError("Specify product='barrier' when using a barrier.")
    times, first = _grid(T, 1 if product == "european" else n_steps, window)
    gen = np.random.default_rng(DEFAULT_RANDOM_STATE if seed is None else seed)
    units = n_paths//2 if antithetic else n_paths
    values = np.empty(units)
    batch = min(8192, max(1, 500000//len(times)))
    for i in track(range(0, units, batch), "Lots Monte-Carlo"):
        count = min(batch, units-i)
        paths = _paths(gen, S, times, r, sigma, q, count, antithetic)
        if product == "asian":
            underlying = paths[first:].mean(axis=0)
        elif product == "geometric_asian":
            underlying = np.exp(np.log(paths[first:]).mean(axis=0))
        else:
            underlying = paths[-1]
        payoff = np.maximum(sign*(underlying-K), 0.)
        if control_variate:
            geometric = np.exp(np.log(paths[first:]).mean(axis=0))
            payoff -= np.maximum(sign*(geometric-K), 0.)
        if product == "barrier":
            hit = (paths.max(axis=0) >= barrier if barrier_type.startswith("up")
                   else paths.min(axis=0) <= barrier)
            payoff *= hit if barrier_type.endswith("in") else ~hit
        # The independent observations are pair means, not individual payoffs.
        values[i:i+count] = (payoff[:count]+payoff[count:])/2 if antithetic else payoff
    values *= np.exp(-r*T)
    if control_variate:
        values += geometric_asian(S, K, T, r, sigma, option_type, q=q, window=window, n_steps=n_steps)
    price, se = float(values.mean()), float(values.std(ddof=1)/np.sqrt(units))
    width = float(ndtri((1+confidence)/2)*se)
    return MonteCarloResult(price, se, price-width, price+width, n_paths, confidence)


def finite_greeks(price_fn, S, K, T, r, sigma, *, relative_step=.005, **kwargs):
    """Central differences. Use the same seed across all evaluations for Monte Carlo.

    Parameters
    ----------
    price_fn : callable
        Pricing function to re-evaluate at each parameter perturbation.
    S : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    K : float or array-like
        Exercise price per unit of the underlying.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float
        Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
    relative_step : float, default=0.005
        Relative perturbation for numerical differences. Very small steps can amplify simulation
        noise.
    **kwargs : dict
        Other inputs passed unchanged to the pricing function at each perturbed parameter setting,
        including the simulation seed if applicable.

    Returns
    -------
    dict
        Base price and sensitivities estimated by repricing nearby inputs.
    """
    _inputs(S, K, T, r, sigma, 0)
    if T <= 0 or sigma <= 0 or not 0 < relative_step < 1:
        raise ValueError("Positive T and sigma and a relative_step in (0,1) required.")
    def value(s=S, t=T, rate=r, vol=sigma):
        """Evaluate the same pricing callback after perturbing spot, remaining time, rate or
        volatility.

        Parameters
        ----------
        s : float or array-like, default=S
            Spot price of one underlying unit, in the same currency as the strike.
        t : float or array-like, default=T
            Time to maturity in years from the valuation date.
        rate : float or array-like, default=r
            Continuously compounded annual risk-free rate as a decimal.
        vol : float, default=sigma
            Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
        """
        options = kwargs.copy()
        for key in ("window", "delta"):
            if options.get(key) == T:
                options[key] = t
        v = price_fn(s, K, t, rate, vol, **options)
        if isinstance(v, MonteCarloResult):
            return v.price
        return float(v[0] if isinstance(v, tuple) else v)
    ds, dt, dv, dr = S*relative_step, T*relative_step, sigma*relative_step, .01*relative_step
    mid, up, down = value(), value(S+ds), value(S-ds)
    return dict(price=mid, delta=(up-down)/(2*ds), gamma=(up-2*mid+down)/ds**2,
                vega=(value(vol=sigma+dv)-value(vol=sigma-dv))/(2*dv),
                theta=(value(t=T-dt)-value(t=T+dt))/(2*dt),
                rho=(value(rate=r+dr)-value(rate=r-dr))/(2*dr))


@accelerated
def asian_option_monte_carlo(S0, K, T, r, sigma, n_paths, n_steps, delta, option_type="call",
                             seed=None, *, q=0.):
    """Detailed sample for the original notebook. Prefer monte_carlo for large batches.

    Parameters
    ----------
    S0 : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    K : float or array-like
        Exercise price per unit of the underlying.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float
        Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
    n_paths : int
        Number of simulated price paths.
    n_steps : int
        Number of time increments between spot and maturity.
    delta : float
        Length in years of the final averaging window, at most T. None selects the full life.
    option_type : str, default='call'
        Exercise direction, call for upside or put for downside.
    seed : int, optional
        Seed for reproducible random draws with unchanged data and settings.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    tuple
        Discounted price, simulated paths, average price per path and mean terminal spot minus
        strike.
    """
    _inputs(S0, K, T, r, sigma, q)
    _count(n_paths, "n_paths")
    _count(n_steps, "n_steps")
    times, first = _grid(T, n_steps, delta)
    gen = np.random.default_rng(DEFAULT_RANDOM_STATE if seed is None else seed)
    paths = _paths(gen, S0, times, r, sigma, q, n_paths, False)
    averages = paths[first:].mean(axis=0)
    payoff = np.maximum(_sign(option_type)*(averages-K), 0)
    return np.exp(-r*T)*payoff.mean(), paths, averages, (paths[-1]-K).mean()


@accelerated
def barrier_option(S0, K, T, r, sigma, n_paths, n_steps, barrier, option_type="call",
                   barrier_type="up-and-out", seed=None, *, q=0.):
    """Price a discretely monitored barrier call or put by seeded simulation. Specify the barrier
    direction and knock convention with barrier_type.

    Parameters
    ----------
    S0 : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    K : float or array-like
        Exercise price per unit of the underlying.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float
        Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
    n_paths : int
        Number of simulated price paths.
    n_steps : int
        Number of time increments between spot and maturity.
    barrier : float
        Price level triggering the contractual barrier event at a monitored time.
    option_type : str, default='call'
        Exercise direction, call for upside or put for downside.
    barrier_type : str, default='up-and-out'
        Use up-and-in, up-and-out, down-and-in or down-and-out to specify direction and knock
        convention.
    seed : int, optional
        Seed for reproducible random draws with unchanged data and settings.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    float
        Discounted premium per option in strike currency at the specified monitoring frequency.
    """
    return monte_carlo(S0, K, T, r, sigma, option_type, q=q, product="barrier",
                       n_paths=n_paths, n_steps=n_steps, barrier=barrier, barrier_type=barrier_type,
                       antithetic=False, seed=seed).price


class ExoticOptions:
    """Notebook interface for spreads, trajectories and exotic products."""
    black_scholes_call = staticmethod(black_scholes)
    call_spread = staticmethod(call_spread)
    butterfly_spread = staticmethod(butterfly_spread)
    simulate_black_scholes = staticmethod(simulate_black_scholes)
    asian_option_monte_carlo = staticmethod(asian_option_monte_carlo)
    barrier_option = staticmethod(barrier_option)

    @staticmethod
    def calculate_greeks_asiatique(option_price_fn, S0, K, T, r, sigma, delta=.25, n_paths=1000,
                                   n_steps=100, epsilon=.005, greek="delta", seed=None, option_type="call"):
        """Estimate the selected Asian option sensitivity with paired finite-difference simulations
        using the supplied pricing callback.

        Parameters
        ----------
        option_price_fn : callable
            Pricing function to re-evaluate at each parameter perturbation.
        S0 : float or array-like
            Spot price of one underlying unit, in the same currency as the strike.
        K : float or array-like
            Exercise price per unit of the underlying.
        T : float or array-like
            Remaining time to expiry in years. A quarter year is 0.25.
        r : float or array-like
            Continuously compounded annual risk-free rate as a decimal.
        sigma : float
            Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
        delta : float, default=0.25
            Length in years of the final averaging window, at most T. None selects the full life.
        n_paths : int, default=1000
            Number of simulated price paths.
        n_steps : int, default=100
            Number of time increments between spot and maturity.
        epsilon : float, default=0.005
            Relative perturbation for numerical differences. Very small steps can amplify simulation
            noise.
        greek : str, default='delta'
            Name of the desired price sensitivity, such as delta or gamma.
        seed : int, optional
            Seed for reproducible random draws with unchanged data and settings.
        option_type : str, default='call'
            Exercise direction, call for upside or put for downside.

        Returns
        -------
        float
            Requested finite-difference sensitivity in the price function’s units.
        """
        return finite_greeks(option_price_fn, S0, K, T, r, sigma, n_paths=n_paths, n_steps=n_steps,
                             delta=delta, option_type=option_type, seed=seed, relative_step=epsilon)[greek]

    @staticmethod
    def calculate_greeks_barrier(option_price_fn, S0, K, T, r, sigma, barrier, option_type="call",
                                 barrier_type="up-and-out", delta=None, n_paths=1000, n_steps=100,
                                 epsilon=.005, greek="delta", seed=None):
        """Estimate the selected barrier option sensitivity while holding the monitoring grid and
        barrier convention fixed.

        Parameters
        ----------
        option_price_fn : callable
            Pricing function to re-evaluate at each parameter perturbation.
        S0 : float or array-like
            Spot price of one underlying unit, in the same currency as the strike.
        K : float or array-like
            Exercise price per unit of the underlying.
        T : float or array-like
            Remaining time to expiry in years. A quarter year is 0.25.
        r : float or array-like
            Continuously compounded annual risk-free rate as a decimal.
        sigma : float
            Annualized volatility in decimals. A value of 0.20 corresponds to 20% annual volatility.
        barrier : float
            Price level triggering the contractual barrier event at a monitored time.
        option_type : str, default='call'
            Exercise direction, call for upside or put for downside.
        barrier_type : str, default='up-and-out'
            Use up-and-in, up-and-out, down-and-in or down-and-out to specify direction and knock
            convention.
        delta : object, optional
            Reserved compatibility argument, unused by the barrier sensitivity calculation.
        n_paths : int, default=1000
            Number of simulated price paths.
        n_steps : int, default=100
            Number of time increments between spot and maturity.
        epsilon : float, default=0.005
            Relative perturbation for numerical differences. Very small steps can amplify simulation
            noise.
        greek : str, default='delta'
            Name of the desired price sensitivity, such as delta or gamma.
        seed : int, optional
            Seed for reproducible random draws with unchanged data and settings.

        Returns
        -------
        float
            Requested finite-difference sensitivity in the price function’s units.
        """
        return finite_greeks(option_price_fn, S0, K, T, r, sigma, n_paths=n_paths, n_steps=n_steps,
                             barrier=barrier, barrier_type=barrier_type, option_type=option_type,
                             seed=seed, relative_step=epsilon)[greek]


Optional_Excotic = ExoticOptions
