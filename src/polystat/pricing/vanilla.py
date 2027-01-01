"""Vanilla equity options. Rates, continuous dividends and vols are annual decimals."""
from ..progress import track
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def _sign(option_type):
    """Map call and put designations to payoff signs and reject unsupported contract types.

    Parameters
    ----------
    option_type : str
        Exercise direction, call for upside or put for downside.
    """
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")
    return 1 if option_type == "call" else -1


def _inputs(S, K, T, r, sigma, q):
    """Broadcast spot, strike, maturity, rate, volatility and dividend inputs and validate their
    financial domains.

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
    sigma : float or array-like
        Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
    q : float or array-like
        Continuous annual dividend yield as a decimal.
    """
    args = np.broadcast_arrays(*[np.asarray(x, float) for x in (S, K, T, r, sigma, q)])
    if not all(np.isfinite(v).all() for v in args):
        raise ValueError("Option inputs must be finite.")
    S, K, T, r, sigma, q = args
    if np.any((S <= 0) | (K <= 0) | (T < 0) | (sigma < 0)):
        raise ValueError("Positive spot and strike, nonnegative maturity and volatility required.")
    return args


def _scalar(x):
    """Return a Python scalar for a zero-dimensional result and preserve array outputs otherwise.

    Parameters
    ----------
    x : array-like
        Scalar or array-valued analytic result.
    """
    return float(x) if np.ndim(x) == 0 else x


def _terms(S, K, T, r, sigma, q):
    """Compute shared standardized Black–Scholes terms and discount factors on the broadcast input
    grid.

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
    sigma : float or array-like
        Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
    q : float or array-like
        Continuous annual dividend yield as a decimal.
    """
    width = sigma*np.sqrt(T)
    d1 = ((np.log(S)-np.log(K)) + (r-q)*T) / np.where(width > 0, width, 1.) + .5*width
    return S*np.exp(-q*T), K*np.exp(-r*T), width, d1, d1-width


def black_scholes(S, K, T, r, sigma, option_type="call", q=0.):
    """European price per unit. Supports scalar or broadcastable array inputs.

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
    sigma : float or array-like
        Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
    option_type : str, default='call'
        Exercise direction, call for upside or put for downside.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    float or array-like
        Discounted premium per underlying unit in the strike currency. At expiry the value equals
        the intrinsic payoff.

    Notes
    -----
    The inputs use continuous annual rates, a continuous dividend yield and time in years. The model
    assumes constant volatility over the life of a European option. Spot and strike must share a
    currency and a unit of account.

    Examples
    --------
    >>> from polystat.pricing.vanilla import black_scholes
    >>> round(float(black_scholes(100, 100, 1, 0.05, 0.20)), 4)
    10.4506
    """
    sign = _sign(option_type)
    a, b, width, d1, d2 = _terms(*_inputs(S, K, T, r, sigma, q))
    value = sign*(a*ndtr(sign*d1) - b*ndtr(sign*d2))
    intrinsic = np.maximum(sign*(a-b), 0.)
    return _scalar(np.where(width == 0, intrinsic, np.maximum(intrinsic, value)))


def greeks(S, K, T, r, sigma, option_type="call", q=0.):
    """Analytic Black–Scholes sensitivities. Annual theta, unit vega and rho.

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
    sigma : float or array-like
        Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
    option_type : str, default='call'
        Exercise direction, call for upside or put for downside.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    dict
        Price, delta, gamma, annual theta, vega and rho. For a one percentage point move multiply
        vega or rho by 0.01.

    Notes
    -----
    Delta is the first derivative with respect to spot. Gamma measures the slope of delta. Theta is
    the effect per elapsed year. Vega and rho measure derivatives with respect to a full unit of
    decimal volatility and interest rate respectively. Use 0.0001 times rho for a one basis point
    rate move.

    Examples
    --------
    >>> from polystat.pricing.vanilla import greeks
    >>> sensitivities = greeks(100, 100, 1, 0.05, 0.20)
    >>> round(float(sensitivities["vega"]) * 0.01, 4)
    0.3752
    """
    s = _sign(option_type)
    S, K, T, r, sigma, q = _inputs(S, K, T, r, sigma, q)
    a, b, width, d1, d2 = _terms(S, K, T, r, sigma, q)
    if np.any(width == 0):
        raise ValueError("Greeks require positive maturity and volatility.")
    density = np.exp(-.5*d1**2)/np.sqrt(2*np.pi)
    spot_leg, cash_leg = s*a*ndtr(s*d1), s*b*ndtr(s*d2)
    result = dict(price=spot_leg-cash_leg, delta=spot_leg/S,
                  gamma=np.exp(-q*T)*density/(S*width), vega=a*density*np.sqrt(T),
                  theta=-a*density*width/(2*T) + q*spot_leg-r*cash_leg,
                  rho=T*cash_leg)
    return {k:_scalar(v) for k,v in result.items()}


def implied_volatility(market_price, S, K, T, r, option_type="call", q=0.):
    """Invert one European quote by a bracketed root, rejecting impossible prices.

    Parameters
    ----------
    market_price : float
        Observed premium per unit in the same currency as spot and strike.
    S : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    K : float or array-like
        Exercise price per unit of the underlying.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    option_type : str, default='call'
        Exercise direction, call for upside or put for downside.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    float
        Nonnegative annual volatility reproducing the observed premium under the specified European
        pricing assumptions.
    """
    s = _sign(option_type)
    spot, strike, T, r, _, q = map(float, _inputs(S, K, T, r, 0., q))
    if T <= 0 or not np.isfinite(market_price):
        raise ValueError("A finite price and positive time to expiry are required.")
    a, b = spot*np.exp(-q*T), strike*np.exp(-r*T)
    lower, upper = max(s*(a-b), 0.), a if s > 0 else b
    if not lower <= market_price < upper:
        raise ValueError("Price outside European no-arbitrage bounds for a finite IV.")
    if market_price == lower:
        return 0.
    def error(vol):
        """Return the signed model price discrepancy at a trial annualized volatility.

        Parameters
        ----------
        vol : float or array-like
            Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
        """
        return black_scholes(spot, strike, T, r, vol, option_type, q)-market_price
    high = .5
    while error(high) < 0:
        high *= 2
        if high > 1e5:
            raise ValueError("Could not bracket implied volatility.")
    return brentq(error, 0., high, xtol=1e-12)


def binomial_price(S, K, T, r, sigma, option_type="call", q=0., *, steps=500, american=False):
    """Cox–Ross–Rubinstein lattice with optional exercise at every node.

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
    sigma : float or array-like
        Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
    option_type : str, default='call'
        Exercise direction, call for upside or put for downside.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.
    steps : int, default=500
        Number of binomial time levels before expiry.
    american : bool, default=False
        Permit early exercise at tree nodes when true.

    Returns
    -------
    float
        Tree price at the initial node. Compare increasing step counts to check sensitivity to
        discretization.
    """
    S, K, T, r, sigma, q = map(float, _inputs(S, K, T, r, sigma, q))
    sign = _sign(option_type)
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Use a positive integer number of steps.")
    if T == 0 or sigma == 0:
        times = np.linspace(0, T, steps+1) if american else T
        return float(np.max(black_scholes(S, K, times, r, 0., option_type, q)))
    dt = T/steps
    dx = sigma*np.sqrt(dt)
    p = np.expm1((r-q)*dt+dx)/np.expm1(2*dx)
    if not 0 <= p <= 1:
        raise ValueError("Invalid tree probability. Increase steps.")
    discount = np.exp(-r*dt)
    def exercise(i):
        """Compute intrinsic payoffs for the stock nodes at binomial tree level i.

        Parameters
        ----------
        i : int
            Current level in the recombining price tree.
        """
        spots = S*np.exp(dx*(2*np.arange(i+1)-i))
        return np.maximum(sign*(spots-K), 0.)
    values = exercise(steps)
    for i in track(range(steps-1, -1, -1), "Arbre binomial"):
        values = discount*((1-p)*values[:-1] + p*values[1:])
        if american:
            values = np.maximum(values, exercise(i))
    return float(values[0])


def option_strategy(S, T, r, sigma, legs, q=0.):
    """Value signed (quantity, strike, 'call' or 'put') legs, including T=0 payoffs.

    Parameters
    ----------
    S : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float or array-like
        Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
    legs : sequence
        Signed (quantity, strike, option_type) tuples. Negative quantities represent short
        positions.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    float or array-like
        Combined value of the signed legs at current spot, excluding fees and prior acquisition
        costs.
    """
    legs = list(legs)
    if not legs:
        raise ValueError("At least one leg required.")
    if not all(np.isfinite(qty) for qty, _, _ in legs):
        raise ValueError("Invalid leg quantity.")
    return sum(qty*black_scholes(S, k, T, r, sigma, kind, q) for qty,k,kind in legs)


def call_spread(S, K1, K2, T, r, sigma, q=0.):
    """Return the value of a long call at K1 and short call at K2 for the same maturity and
    underlying.

    Parameters
    ----------
    S : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    K1 : float or array-like
        Strike at this leg of the strategy, ordered from lowest to highest.
    K2 : float or array-like
        Strike at this leg of the strategy, ordered from lowest to highest.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float or array-like
        Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    float or array-like
        Combined value of the signed legs at current spot, excluding fees and prior acquisition
        costs.
    """
    if not K1 < K2:
        raise ValueError("Expected K1 < K2.")
    return option_strategy(S, T, r, sigma, [(1,K1,"call"), (-1,K2,"call")], q)


def butterfly_spread(S, K1, K2, K3, T, r, sigma, q=0.):
    """Return the net value of the three-strike call butterfly for common maturity, rates and
    volatility.

    Parameters
    ----------
    S : float or array-like
        Spot price of one underlying unit, in the same currency as the strike.
    K1 : float or array-like
        Strike at this leg of the strategy, ordered from lowest to highest.
    K2 : float or array-like
        Strike at this leg of the strategy, ordered from lowest to highest.
    K3 : float or array-like
        Strike at this leg of the strategy, ordered from lowest to highest.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float or array-like
        Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    float or array-like
        Combined value of the signed legs at current spot, excluding fees and prior acquisition
        costs.
    """
    if not K1 < K2 < K3:
        raise ValueError("Expected increasing strikes.")
    return option_strategy(S, T, r, sigma, [(1,K1,"call"), (-2,K2,"call"), (1,K3,"call")], q)
