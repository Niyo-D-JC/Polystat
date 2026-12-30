"""Changes of statistical unit and response with explicit censoring conventions."""
import numpy as np
import pandas as pd

from ..common import survival_target


def _survival(duration, event, cutpoints):
    """Validate paired observations and strictly increasing finite positive follow-up endpoints."""
    if isinstance(duration, pd.Series) and isinstance(event, pd.Series) and not duration.index.equals(event.index):
        raise ValueError("Durées et événements doivent être alignés.")
    t, e = survival_target(np.column_stack([duration, event]))
    edges = np.asarray(cutpoints, float)
    if (edges.ndim != 1 or not len(edges) or not np.isfinite(edges).all()
            or edges[0] <= 0 or np.any(np.diff(edges) <= 0)):
        raise ValueError("Bornes positives, finies et strictement croissantes requises.")
    return t, e, edges


def survival_to_ordinal(duration, event, cutpoints):
    """Return nullable ordered event-time bands numbered 0 through len(cutpoints).

    Intervals are right closed. A subject observed event-free through the
    last endpoint belongs to the last band. Earlier right censoring leaves
    the class unknown, never a false long survival. Dropping these missing
    rows can distort the target population. Prefer survival modelling or
    person_period when the censoring mechanism matters.
    """
    t, e, edges = _survival(duration, event, cutpoints)
    bands = pd.Series(np.searchsorted(edges, t, side="left"), name="band", dtype="Int64",
                      index=duration.index if isinstance(duration, pd.Series) else None)
    bands.loc[(e == 0) & (t < edges[-1])] = pd.NA
    bands.loc[(e == 0) & (t >= edges[-1])] = len(edges)
    return bands


def person_period(duration, event, cutpoints):
    """Expand survival rows into discrete hazards up to the supplied horizon.

    Return positional subject, period, start, stop and binary event. Include
    complete event-free periods and the event period, never the incomplete
    censored tail. Split by subject before model selection.
    """
    t, e, edges = _survival(duration, event, cutpoints)
    counts = np.searchsorted(edges, t, side="right")
    events = np.searchsorted(edges, t, side="left")
    counts = np.where(e == 1, np.minimum(len(edges), events+1), counts)
    ids = np.repeat(np.arange(len(t)), counts)
    period = np.arange(len(ids))-np.repeat(np.cumsum(counts)-counts, counts)
    return pd.DataFrame(dict(subject=ids, period=period, start=np.r_[0., edges[:-1]][period],
                             stop=edges[period], event=((events[ids] == period) & (e[ids] == 1)).astype(int)))


def ordinal_thresholds(values, order):
    """Encode P(Y > threshold) targets for each ordered cut except the last.

    Preserve a Series index and missing labels. The declared levels must be
    distinct and exhaust all observed nonmissing labels.
    """
    s = pd.Series(values)
    ranks = pd.Categorical(s, categories=list(order), ordered=True).codes
    if len(order) < 2 or ((ranks < 0) & s.notna()).any():
        raise ValueError("Ordre incomplet ou invalide.")
    result = pd.DataFrame((ranks[:, None] > np.arange(len(order)-1)).astype(int),
                          index=s.index, columns=list(order)[:-1]).astype("Int64")
    result.loc[s.isna()] = pd.NA
    return result


def lagged_supervised(values, lags=(1, 2, 7), horizon=1):
    """Convert an ordered series to direct forecasting examples indexed by origin.

    lag_1 is the last value known at that origin. The response is horizon
    steps ahead. Incomplete rows are removed only after shifts. Purge training
    outcomes that mature after each forecast origin.
    """
    s = pd.Series(values)
    if (not s.index.is_unique or not s.index.is_monotonic_increasing or not len(lags)
            or len(set(lags)) != len(lags) or any(not isinstance(k, int) or k < 1 for k in [*lags, horizon])):
        raise ValueError("Index unique croissant, retards et horizon entiers positifs requis.")
    frame = pd.DataFrame({f"lag_{k}": s.shift(k-1) for k in lags})
    frame["target"] = s.shift(-horizon)
    return frame.dropna()
