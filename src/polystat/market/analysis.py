"""Analysis of one symbol. Daily bars passed to analyze_market must be closed."""
from ..acceleration.runtime import accelerated
from ..acceleration.kernels import ewma
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .forecast import HORIZONS, MIN_DAYS, _evaluate

DISCLAIMER = ("Orientations purement statistiques. Ces résultats ne constituent pas des conseils "
              "en investissement. Les prévisions sont incertaines et les pertes possibles.")
OHLC = ["open", "high", "low", "close"]


def _bars(frame, *, daily):
    """Normalize and validate dated OHLC bars, enforcing unique ascending dates, price consistency
    and optional volume support.

    Parameters
    ----------
    frame : pandas.DataFrame
        Chronological bars with open, high, low and close prices, plus volume when available.
    daily : bool
        Apply daily spacing and timestamp checks.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Un tableau OHLC non vide est nécessaire.")
    data = frame.copy()
    data.columns = [str(c).strip().lower() for c in data]
    if not data.columns.is_unique or not set(OHLC).issubset(data):
        raise ValueError("Colonnes open, high, low, close requises et uniques.")
    if "date" in data:
        data = data.set_index("date")
    if pd.api.types.is_numeric_dtype(data.index.dtype):
        raise ValueError("Utilisez un index daté ou une colonne date.")
    # Daily dates identify sessions, not instants. Preserve their local date.
    index = pd.DatetimeIndex(pd.to_datetime(data.index, errors="raise"))
    if daily:
        index = index.tz_localize(None).normalize()
    if index.hasnans or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Dates uniques et croissantes requises. Une seule ligne par période.")
    data.index = index.rename("date")
    has_volume = "volume" in data
    data = data[OHLC + (["volume"] if has_volume else [])].astype(float)
    if not np.isfinite(data.to_numpy()).all() or (data[OHLC] <= 0).any().any():
        raise ValueError("Cours strictement positifs et valeurs finies requis.")
    if (data.low > data[["open", "close"]].min(axis=1)).any() or (data.high < data[["open", "close"]].max(axis=1)).any():
        raise ValueError("Bougie incohérente. Vérifiez le plus bas et le plus haut.")
    if has_volume and (data.volume < 0).any():
        raise ValueError("Volume négatif.")
    return data


def _wilder(series, n=14):
    # Seed with an arithmetic mean, then apply Wilder smoothing.
    """Compute Wilder smoothing from an initial arithmetic mean and recursive updates over observed
    values.

    Parameters
    ----------
    series : pandas.Series
        Ordered observations for one variable.
    n : int, default=14
        Number of observations.
    """
    valid = series.dropna()
    if len(valid) < n:
        return pd.Series(np.nan, index=series.index)
    seed = valid.iloc[n-1:].copy()
    seed.iloc[0] = valid.iloc[:n].mean()
    return pd.Series(ewma(seed.to_numpy(), 1.-1./n), index=seed.index).reindex(series.index)


@accelerated
def market_indicators(frame):
    """Past-only indicators, also suitable for intraday candles.

    Parameters
    ----------
    frame : pandas.DataFrame
        Chronological bars with open, high, low and close prices, plus volume when available.

    Returns
    -------
    pandas.DataFrame
        Closed bars with technical and candle indicators. Initial gaps indicate insufficient
        lookback history.
    """
    z = _bars(frame, daily=False)
    c, o = z.close, z.open
    z["return"] = c.pct_change()
    z["sma20"], z["sma50"] = c.rolling(20).mean(), c.rolling(50).mean()
    width = c.rolling(20).std(ddof=0)*2
    z["lower"], z["upper"] = z.sma20-width, z.sma20+width
    z["ema12"] = c.ewm(span=12, adjust=False, min_periods=12).mean()
    z["ema26"] = c.ewm(span=26, adjust=False, min_periods=26).mean()
    z["macd"] = z.ema12-z.ema26
    z["signal"] = z.macd.ewm(span=9, adjust=False, min_periods=9).mean()
    z["histogram"] = z.macd-z.signal
    gains, losses = _wilder(c.diff().clip(lower=0)), _wilder(-c.diff().clip(upper=0))
    total = gains+losses
    z["rsi14"] = (100*gains/total.where(total != 0)).mask(total == 0, 50)
    tr = pd.concat([z.high-z.low, abs(z.high-c.shift()), abs(z.low-c.shift())], axis=1).max(axis=1)
    z["atr14"] = _wilder(tr)
    z["volatility20"] = np.log(c).diff().rolling(20).std()
    z["drawdown"] = c/c.cummax()-1
    z["support"] = z.low.shift().rolling(20).min()
    z["resistance"] = z.high.shift().rolling(20).max()
    if "volume" in z:
        previous_volume = z.volume.shift().rolling(20).mean()
        z["volume_ratio"] = z.volume/previous_volume.where(previous_volume > 0)
        z["obv"] = (np.sign(c.diff()).fillna(0)*z.volume).cumsum()
    body = abs(c-o)
    span = z.high-z.low
    bottom = np.minimum(c,o)-z.low
    top = z.high-np.maximum(c,o)
    # Shape labels only. No assumed reversal without trend/context.
    z["pattern"] = np.select([
        (span > 0) & (body <= .1*span),
        (c > o) & (c.shift() < o.shift()) & (o <= c.shift()) & (c >= o.shift()),
        (c < o) & (c.shift() > o.shift()) & (o >= c.shift()) & (c <= o.shift()),
        (body > 0) & (bottom >= 2*body) & (top <= .5*body),
        (body > 0) & (top >= 2*body) & (bottom <= .5*body),
        (z.high < z.high.shift()) & (z.low > z.low.shift()),
        (span > 0) & (body >= .9*span),
    ], ["Doji", "Englobante haussière", "Englobante baissière", "Marteau (forme)",
        "Marteau inversé (forme)", "Bougie intérieure", "Marubozu"], default="")
    return z


def _pattern_stats(z, week):
    """Summarize subsequent returns for historical candle patterns using only completed forward
    windows.

    Parameters
    ----------
    z : pandas.DataFrame
        Validated bars and the indicators computed from them.
    week : int
        Number of observations corresponding to the weekly horizon.
    """
    future = z.close.shift(-week)/z.close-1
    rows = []
    for pattern, group in z[z.pattern != ""].groupby("pattern"):
        returns = future.loc[group.index].dropna()
        rows.append([pattern, len(returns), returns.median(), (returns > 0).mean(), group.index[-1].date()])
    return pd.DataFrame(rows, columns=["Forme", "N observé", "Rendement médian à 1 sem.",
                                      "Fréquence de hausse", "Dernière occurrence"])


def _insights(z, scores):
    """Generate local French observations from recent indicators and historical model errors.

    Parameters
    ----------
    z : pandas.DataFrame
        Validated bars and the indicators computed from them.
    scores : array-like
        Model outputs in the order of the corresponding observations.
    """
    row, prev = z.iloc[-1], z.iloc[-2]
    spread = row.sma20/row.sma50-1
    position = ("au-dessus de la résistance" if row.close > row.resistance else
                "sous le support" if row.close < row.support else "dans le canal")
    notes = [
        f"La moyenne sur 20 périodes s’écarte de celle sur 50 de {spread:+.2%}. "
        f"La clôture se situe {position} des 20 périodes précédentes "
        f"({row.support:.6g} à {row.resistance:.6g}).",
        f"RSI à {row.rsi14:.1f}. Écart MACD – signal de {row.histogram:+.5g}. "
        f"L’amplitude moyenne lissée (ATR) vaut {row.atr14/row.close:.2%} du cours.",
    ]
    if prev.histogram <= 0 < row.histogram or prev.histogram >= 0 > row.histogram:
        notes.append("La MACD vient de croiser son signal. Vérifier la persistance du mouvement.")
    if row.rsi14 >= 70 or row.rsi14 <= 30:
        notes.append("Le RSI est en zone extrême. Un retournement reste incertain.")
    if "volume_ratio" in z and np.isfinite(row.volume_ratio):
        notes.append(f"Volume de {row.volume_ratio:.2f} fois la moyenne des 20 périodes précédentes.")
    if row.pattern:
        notes.append(f"Dernière forme détectée « {row.pattern} ». Examiner sa fréquence et ses suites historiques.")
    baseline = scores.loc[scores.Modèle == "Inchangé"].set_index("Horizon").MAE
    ensemble = scores.loc[scores.Modèle == "Ensemble"].set_index("Horizon").MAE
    weak = list(ensemble.index[ensemble >= baseline])
    if weak:
        notes.append("L’ensemble ne réduit pas l’erreur absolue moyenne du cours inchangé sur " + ", ".join(weak) + ".")
    else:
        notes.append("Erreur absolue moyenne inférieure au cours inchangé aux trois horizons sur cet historique uniquement.")
    return tuple(notes)


@dataclass
class MarketAnalysis:
    """Collect symbol, calendar, indicators, forecasts, performance and pattern summaries. When
    requested, errors stores the actual outcomes and predictions by historical origin.

    Attributes
    ----------
    symbol : str
        Instrument identifier used for the series and display labels.
    calendar : str
        Sessions use 1, 5 and 21 observations for the three horizons. The 24/7 calendar uses 1, 7
        and 30 daily observations.
    indicators : pandas.DataFrame
        Technical indicators by observation date, including initial warm-up gaps.
    forecasts : pandas.DataFrame
        Projected prices or returns by model and forecast horizon.
    backtest : pandas.DataFrame
        Historical forecast errors scored on later realized prices.
    patterns : pandas.DataFrame
        Detected candle configurations and subsequent return diagnostics.
    observations : tuple[str, ...]
        Statistical observations for review, without investment recommendations.
    disclaimer : str, default=DISCLAIMER
        Scope and limitations to retain when displaying or exporting results.
    errors : pandas.DataFrame | None, optional
        Prediction errors retained for historical checks.
    """
    symbol: str
    calendar: str
    indicators: pd.DataFrame
    forecasts: pd.DataFrame
    backtest: pd.DataFrame
    patterns: pd.DataFrame
    observations: tuple[str, ...]
    disclaimer: str = DISCLAIMER
    errors: pd.DataFrame | None = None

    def __str__(self):
        """Render the financial disclaimer, latest date, observations and forecast table as plain
        text.
        """
        return "\n".join([self.disclaimer, f"{self.symbol} · {self.indicators.index[-1].date()}",
                           *self.observations, self.forecasts.to_string(index=False)])


@accelerated
def analyze_market(frame, symbol="Série", *, calendar="sessions", include_history=False):
    """Analyze daily closed OHLC[V] bars, oldest first. No data fetching.

    Parameters
    ----------
    frame : pandas.DataFrame
        Chronological bars with open, high, low and close prices, plus volume when available.
    symbol : str, default='Série'
        Instrument identifier used for the series and display labels.
    calendar : str, default='sessions'
        Sessions use 1, 5 and 21 observations for the three horizons. The 24/7 calendar uses 1, 7
        and 30 daily observations.
    include_history : bool, default=False
        Retain individual backtest observations as well as summary scores.

    Returns
    -------
    MarketAnalysis
        Forecasts, historical errors, patterns and statistical observations for one series. Inspect
        backtest performance before interpreting any directional signal.

    Notes
    -----
    Only use bars that have closed by the valuation time. The forecast horizons count observations.
    Sessions use one, five and twenty-one bars. A continuously traded series uses one, seven and
    thirty daily bars. Patterns and projections describe behavior in the supplied history and are
    not investment recommendations.
    """
    if calendar not in HORIZONS:
        raise ValueError("Calendrier attendu : sessions ou 24/7.")
    bars = _bars(frame, daily=True)
    if len(bars) < MIN_DAYS:
        raise ValueError(f"Au moins {MIN_DAYS} clôtures journalières sont nécessaires.")
    gaps = bars.index.to_series().diff().dt.days.iloc[1:]
    if calendar == "24/7" and (gaps != 1).any():
        raise ValueError("Le calendrier 24/7 exige une bougie par jour sans lacune.")
    if calendar == "sessions" and (gaps.median() > 1 or gaps.max() > 10):
        raise ValueError("Vérifiez la fréquence journalière et les lacunes de la série.")
    z = market_indicators(bars)
    forecasts, scores, *history = _evaluate(z.close, calendar, include_history=include_history)
    notes = _insights(z, scores)
    if len(z) < 220:
        notes += ("Historique court. L’évaluation des intervalles mensuels peut manquer d’observations.",)
    return MarketAnalysis(str(symbol), calendar, z, forecasts, scores,
                          _pattern_stats(z, HORIZONS[calendar][1]), notes,
                          errors=history[0] if history else None)
