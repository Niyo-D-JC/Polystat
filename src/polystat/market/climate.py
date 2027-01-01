"""Instantaneous market stress, independent of the statistical price forecasts."""
import numpy as np
import pandas as pd

from .analysis import MarketAnalysis, DISCLAIMER


def stress_market(prices, stress):
    """Revalue issuer-indexed quotes, or the last close of a MarketAnalysis.

    Parameters
    ----------
    prices : object
        Issuer-indexed prices or MarketAnalysis supplying the last closing price for an instrument.
    stress : ClimateStress
        Issuer-level shocks and scenario metadata, aligned by issuer identifier.

    Returns
    -------
    pandas.DataFrame
        Market values before and after the issuer-level equity shock.
    """
    if isinstance(prices, MarketAnalysis):
        prices = pd.Series([prices.indicators.close.iloc[-1]], index=[prices.symbol])
    if (not isinstance(prices, pd.Series) or prices.empty or not prices.index.is_unique
            or not np.isfinite(prices.to_numpy(float)).all() or (prices <= 0).any()):
        raise ValueError("Supply unique, positive issuer-indexed prices.")
    a = stress.align(prices.index)
    out = pd.DataFrame({"price": prices, "stressed_price": prices*a.spot_multiplier,
                        "return": a.spot_multiplier-1, "spread_bps": a.spread_bps,
                        "vol_shift": a.vol_shift})
    out.attrs.update(scenario=stress.name, horizon_year=stress.horizon_year,
                     source=stress.source, disclaimer=DISCLAIMER)
    return out
