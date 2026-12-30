"""Instantaneous option and bond repricing under issuer-specific assumptions."""
import numpy as np
import pandas as pd

from .vanilla import black_scholes


def _comparison(base, stressed):
    """Compare base and climate-stressed valuations and calculate the corresponding changes."""
    if not np.isfinite([base, stressed]).all():
        raise ValueError("Non-finite valuation under stress.")
    return pd.Series(dict(base=float(base), stressed=float(stressed), change=float(stressed-base)))


def stress_option(stress, issuer, *, S, K, T, r, sigma, option_type="call", q=0.):
    """Black-Scholes revaluation at unchanged time to maturity, rate and dividends."""
    a = stress.align([issuer]).iloc[0]
    base = black_scholes(S, K, T, r, sigma, option_type, q)
    stressed = black_scholes(S*a.spot_multiplier, K, T, r, sigma+a.vol_shift, option_type, q)
    return _comparison(base, stressed)


def stress_bond(stress, issuer, curve, *, maturity, coupon_rate=0., face=100., interval=1.,
                base_spread_bps=0.):
    """Reprice fixed cash flows with an additive continuously compounded spread shock."""
    shock = stress.align([issuer]).spread_bps.iloc[0]
    flows = curve.bond_cashflows(maturity, coupon_rate, face=face, interval=interval)

    def value(spread):
        """Reprice the instrument on a selected curve under the declared cash-flow assumptions."""
        return flows.pv.to_numpy() @ np.exp(-spread * flows.time.to_numpy()/10000)

    return _comparison(value(base_spread_bps), value(base_spread_bps+shock))
