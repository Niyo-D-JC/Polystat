"""Instantaneous option and bond repricing under issuer-specific assumptions."""
from ..acceleration.kernels import product as _product
import numpy as np
import pandas as pd

from .vanilla import black_scholes


def _comparison(base, stressed):
    """Compare base and climate-stressed valuations and calculate the corresponding changes.

    Parameters
    ----------
    base : float or array-like
        Price before and after the scenario respectively, in instrument currency.
    stressed : float or array-like
        Price before and after the scenario respectively, in instrument currency.
    """
    if not np.isfinite([base, stressed]).all():
        raise ValueError("Non-finite valuation under stress.")
    return pd.Series(dict(base=float(base), stressed=float(stressed), change=float(stressed-base)))


def stress_option(stress, issuer, *, S, K, T, r, sigma, option_type="call", q=0.):
    """Black-Scholes revaluation at unchanged time to maturity, rate and dividends.

    Parameters
    ----------
    stress : ClimateStress
        Issuer-level shocks and scenario metadata, aligned by issuer identifier.
    issuer : str
        Issuer identifier selecting one row of climate effects.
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
    pandas.Series
        Base and stressed present values and the signed change, stressed minus base.
    """
    a = stress.align([issuer]).iloc[0]
    base = black_scholes(S, K, T, r, sigma, option_type, q)
    stressed = black_scholes(S*a.spot_multiplier, K, T, r, sigma+a.vol_shift, option_type, q)
    return _comparison(base, stressed)


def stress_bond(stress, issuer, curve, *, maturity, coupon_rate=0., face=100., interval=1.,
                base_spread_bps=0.):
    """Reprice fixed cash flows with an additive continuously compounded spread shock.

    Parameters
    ----------
    stress : ClimateStress
        Issuer-level shocks and scenario metadata, aligned by issuer identifier.
    issuer : str
        Issuer identifier selecting one row of climate effects.
    curve : ZeroCurve
        Baseline zero-coupon term structure used to discount payments.
    maturity : float
        Contract maturity in years from valuation.
    coupon_rate : float, default=0.0
        Annual contractual coupon rate as a decimal fraction of principal.
    face : float, default=100.0
        Face amount repaid at maturity in instrument currency.
    interval : float, default=1.0
        Accrual or coupon spacing in years. Use 0.5 for semiannual payments.
    base_spread_bps : float, default=0.0
        Initial spread over the reference curve in basis points.

    Returns
    -------
    pandas.Series
        Base and stressed present values and the signed change, stressed minus base.
    """
    shock = stress.align([issuer]).spread_bps.iloc[0]
    flows = curve.bond_cashflows(maturity, coupon_rate, face=face, interval=interval)

    def value(spread):
        """Reprice the instrument on a selected curve under the declared cash-flow assumptions.

        Parameters
        ----------
        spread : float
            Trial credit spread for the stressed discount factors.
        """
        return _product(flows.pv.to_numpy(), np.exp(-spread * flows.time.to_numpy()/10000))

    return _comparison(value(base_spread_bps), value(base_spread_bps+shock))
