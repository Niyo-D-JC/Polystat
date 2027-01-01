"""Changes of statistical unit and response with explicit censoring conventions."""
import numpy as np
import pandas as pd

from ..common import survival_target


def _survival(duration, event, cutpoints):
    """Validate paired observations and strictly increasing finite positive follow-up endpoints.

    Parameters
    ----------
    duration : array-like
        Positive follow-up time to event or censoring in common units.
    event : array-like
        Event status. One indicates an observed event and zero right censoring.
    cutpoints : array-like
        Increasing time boundaries in the same units as duration.
    """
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

    Parameters
    ----------
    duration : array-like
        Positive follow-up time to event or censoring in common units.
    event : array-like
        Event status. One indicates an observed event and zero right censoring.
    cutpoints : array-like
        Increasing time boundaries in the same units as duration.

    Returns
    -------
    pandas.Series
        Ordered event-time band or a missing value when censoring prevents identification of the
        band.

    Examples
    --------
    >>> from polystat.tasks.transforms import survival_to_ordinal
    >>> labels = survival_to_ordinal([3, 5, 13], [1, 0, 0], [4, 12])
    >>> labels.fillna(-1).tolist()
    [0, -1, 2]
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

    Parameters
    ----------
    duration : array-like
        Positive follow-up time to event or censoring in common units.
    event : array-like
        Event status. One indicates an observed event and zero right censoring.
    cutpoints : array-like
        Increasing time boundaries in the same units as duration.

    Returns
    -------
    pandas.DataFrame
        Follow-up intervals by subject with boundaries and event labels. Account for repeated rows
        from each subject when splitting data.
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

    Parameters
    ----------
    values : array-like
        Observations in their original order.
    order : sequence
        Class labels from lowest to highest according to the analyst’s ordering.

    Returns
    -------
    pandas.DataFrame
        Binary responses for the successive ordered category boundaries.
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

    Parameters
    ----------
    values : array-like
        Observations in their original order.
    lags : sequence, default=(1, 2, 7)
        Positive lookback positions. Lag one denotes the last observation available at the origin.
    horizon : int, default=1
        Number of observations from the forecast origin to the target.

    Returns
    -------
    pandas.DataFrame
        Lagged predictors and future outcome indexed by the forecast origin, after removal of
        incomplete shifted rows.
    """
    s = pd.Series(values)
    if (not s.index.is_unique or not s.index.is_monotonic_increasing or not len(lags)
            or len(set(lags)) != len(lags) or any(not isinstance(k, int) or k < 1 for k in [*lags, horizon])):
        raise ValueError("Index unique croissant, retards et horizon entiers positifs requis.")
    frame = pd.DataFrame({f"lag_{k}": s.shift(k-1) for k in lags})
    frame["target"] = s.shift(-horizon)
    return frame.dropna()
