"""Chronological market study with paired errors on overlapping forecast horizons."""
from ..acceleration.kernels import product as _product
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..common import bh
from ..market import DISCLAIMER, analyze_market
from ..market.analysis import _bars
from ..market.forecast import MIN_DAYS, _evaluate
from ..monitoring import covariate_shift


@dataclass
class MarketStudy:
    """Collect indicators, forecast tables, historical errors, paired tests, drift and descriptive
    pattern observations.

    Attributes
    ----------
    indicators : pandas.DataFrame
        Technical indicators by observation date, including initial warm-up gaps.
    forecasts : pandas.DataFrame
        Projected prices or returns by model and forecast horizon.
    backtest : pandas.DataFrame
        Historical forecast errors scored on later realized prices.
    errors : pandas.DataFrame
        Prediction errors retained for historical checks.
    comparison : pandas.DataFrame
        Paired forecast errors and comparative model diagnostics by horizon.
    stability : pandas.DataFrame
        Distribution changes over successive market periods.
    patterns : pandas.DataFrame
        Detected candle configurations and subsequent return diagnostics.
    observations : tuple
        Statistical observations for review, without investment recommendations.
    disclaimer : str, default=DISCLAIMER
        Scope and limitations to retain when displaying or exporting results.
    """
    indicators: pd.DataFrame
    forecasts: pd.DataFrame
    backtest: pd.DataFrame
    errors: pd.DataFrame
    comparison: pd.DataFrame
    stability: pd.DataFrame
    patterns: pd.DataFrame
    observations: tuple
    disclaimer: str = DISCLAIMER


def prepare_market(data, plan):
    """Daily dates must be explicit, unique and from a single instrument.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.

    Returns
    -------
    pandas.DataFrame
        Price bars ordered by date with the field names expected by the analysis.
    """
    if pd.api.types.is_numeric_dtype(data[plan.time_col]):
        raise ValueError("Convertir explicitement les dates numériques avant de générer le notebook.")
    dates = pd.DatetimeIndex(pd.to_datetime(data[plan.time_col], errors="raise"))
    dates = dates.tz_localize(None).normalize()
    if dates.hasnans or not dates.is_unique:
        raise ValueError("Une seule clôture par date et par étude. Séparer les actifs.")
    bars = data[list(plan.bars.values())].copy()
    bars.columns = list(plan.bars)
    bars = bars.astype(float).set_axis(dates.rename("date")).sort_index()
    if (len(bars) < MIN_DAYS or not np.isfinite(bars.to_numpy()).all() or (bars.close <= 0).any()
            or "volume" in bars and (bars.volume < 0).any()):
        raise ValueError(f"Prévoir au moins {MIN_DAYS} clôtures positives, complètes et des volumes non négatifs.")
    gaps = bars.index.to_series().diff().dt.days.dropna()
    if ((plan.calendar == "24/7" and (gaps != 1).any()) or
            (plan.calendar == "sessions" and (gaps.median() > 1 or gaps.max() > 10))):
        raise ValueError("Fréquence journalière ou calendrier incompatible avec les données.")
    return _bars(bars, daily=True) if "open" in bars else bars


def _hac_gap(part):
    # Equal predictive accuracy on paired absolute percentage errors.
    """Compare paired absolute relative errors against persistence using Bartlett weights through
    horizon minus one and a disjoint-window sensitivity estimate.

    Parameters
    ----------
    part : pandas.DataFrame
        Matched forecast losses for the horizon under review.
    """
    delta = (part.ensemble_error.abs()-part.baseline_error.abs()).to_numpy()
    n, h = len(delta), int(part.sessions.iloc[0])
    centered = delta-delta.mean()
    lag = min(h-1, n-1)
    long_run = _product(centered, centered)/n
    for k in range(1, lag+1):
        long_run += 2*(1-k/(lag+1))*(_product(centered[k:], centered[:-k]))/n
    se = np.sqrt(max(0., long_run)/n)
    informative = n >= max(30, 3*h) and se > 1e-14
    p = 2*stats.norm.sf(abs(delta.mean()/se)) if informative else np.nan
    return dict(horizon=part.horizon.iloc[0], n=n, lag=lag, gap=delta.mean(),
                se_hac=se, p_value=p, nonoverlap_n=len(delta[::h]),
                nonoverlap_gap=delta[::-h].mean())


def review_market(bars, plan):
    """Audit the existing five forecast methods using only matured outcomes.

    Parameters
    ----------
    bars : pandas.DataFrame
        Chronological closed market bars prepared according to the plan.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.

    Returns
    -------
    MarketStudy
        Technical indicators, forecasts, out-of-sample errors, model comparisons and time stability
        diagnostics.
    """
    if "open" in bars:
        full = analyze_market(bars, symbol=plan.symbol, calendar=plan.calendar, include_history=True)
        forecasts, scores, history = full.forecasts, full.backtest, full.errors
        z, patterns, observations = full.indicators, full.patterns, full.observations
    else:
        forecasts, scores, history = _evaluate(bars.close, plan.calendar, include_history=True)
        z, patterns = bars.copy(), pd.DataFrame()
        observations = ("Clôtures seules. Les figures en chandeliers ne sont pas calculées.",)
    z = z.copy()
    z["log_return"] = np.log(z.close).diff()
    z["momentum_5"] = np.log(z.close).diff(5)
    z["volatility_20"] = z.log_return.rolling(20).std()
    features = ["log_return", "momentum_5", "volatility_20"]
    features += [c for c in ("rsi14", "volume_ratio") if c in z]
    past = z[features].iloc[20:]
    boundary = int(.7*len(past))
    shifts = covariate_shift(past.iloc[:boundary], past.iloc[boundary:])
    shifts["review"] = ((shifts.psi > plan.max_psi)
                        | ((shifts.target_missing-shifts.reference_missing).abs() > plan.max_missing_change))
    comparison = pd.DataFrame([_hac_gap(part) for _, part in history.groupby("sessions", sort=False)])
    comparison["q_value"] = bh(comparison.p_value)
    comparison["interpretation"] = np.select(
        [comparison.q_value.isna(), comparison.q_value >= 1-plan.confidence, comparison.gap < 0],
        ["Précision insuffisante", "Écart non établi", "Erreur plus faible que le cours inchangé"],
        default="Erreur plus forte que le cours inchangé")
    return MarketStudy(z, forecasts, scores, history, comparison, shifts, patterns, observations)
