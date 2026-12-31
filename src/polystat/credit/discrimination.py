"""Rank discrimination for binary and continuous targets, including tied values."""
from ..progress import track
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from ..common import DEFAULT_RANDOM_STATE
from .exposure import _inputs


def _pairs(y, x, weights):
    """Validate and align observed outcomes, prediction scores and optional nonnegative observation
    weights.
    """
    if np.ndim(y) != 1 or np.shape(y) != np.shape(x):
        raise ValueError("Require one prediction per outcome.")
    _, (y, x, w) = _inputs(y, x, 1. if weights is None else weights)
    if (w < 0).any() or w.max() <= 0:
        raise ValueError("Use nonnegative weights with positive sum.")
    return y, x, w / w.max()


def _untied(values):
    """Count unordered observation pairs with different values, removing ties from the denominator."""
    counts = np.unique(values, return_counts=True)[1]
    return (len(values)**2 - counts @ counts) // 2


def _weighted_d(y, x, w):
    # Sort on the conditioning variable. Insert tied blocks only after querying
    # every member so they contribute neither to the numerator nor denominator.
    """Compute directional weighted concordance minus discordance over pairs with different realized
    outcomes.
    """
    order = np.argsort(y, kind="stable")
    y, x, w = y[order], x[order], w[order]
    levels, codes = np.unique(x, return_inverse=True)
    tree = np.zeros(len(levels) + 1)
    mass = np.zeros(len(levels))
    total = numerator = denominator = 0.
    left = 0
    for right in np.r_[np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]:
        for i in range(left, right):
            k = codes[i]
            less = 0.
            while k:
                less += tree[k]
                k -= k & -k
            numerator += w[i] * (2 * less + mass[codes[i]] - total)
            denominator += w[i] * total
        for i in range(left, right):
            mass[codes[i]] += w[i]
            total += w[i]
            k = codes[i] + 1
            while k < len(tree):
                tree[k] += w[i]
                k += k & -k
        left = right
    return np.clip(numerator / denominator, -1., 1.) if denominator > 0 else np.nan


def somers_d(observed, predicted, *, weights=None, condition_on="observed"):
    """Default D(predicted | observed). Pairs tied on observed are excluded.

    A predicted tie gives zero net concordance. Pair weight is w_i * w_j.
    Return NaN when no comparable pair exists. Complexity O(n log n).
    """
    y, x, w = _pairs(observed, predicted, weights)
    if condition_on == "predicted":
        y, x = x, y
    elif condition_on != "observed":
        raise ValueError("condition_on must be observed or predicted.")
    if weights is not None and not np.all(w == w[0]):
        return float(_weighted_d(y, x, w))
    available = _untied(y)
    if not available:
        return np.nan
    ordered = _untied(x)
    if not ordered:
        return 0.
    if len(y)==2:
        # A single comparable pair has no asymptotic variance to estimate.
        return 1. if (x[1]>x[0])==(y[1]>y[0]) else -1.
    # Kendall tau-b has the same numerator but a geometric-mean denominator.
    tau = kendalltau(y, x, method="asymptotic").statistic
    return float(np.clip(tau * np.sqrt(ordered / available), -1., 1.))


def somers_interval(observed, predicted, *, weights=None, clusters=None, condition_on="observed",
                    confidence=.95, n_resamples=1000, random_state=DEFAULT_RANDOM_STATE):
    """Percentile interval on fixed predictions. Resample whole clusters when supplied."""
    point = somers_d(observed, predicted, weights=weights, condition_on=condition_on)
    if (not np.isfinite(point) or not 0 < confidence < 1
            or not isinstance(n_resamples, (int, np.integer)) or n_resamples < 100):
        raise ValueError("Require comparable pairs, valid confidence and at least 100 draws.")
    y, x, w = _pairs(observed, predicted, weights)
    if clusters is None:
        units = len(y)
    else:
        for series in (observed, predicted, weights):
            if isinstance(series, pd.Series) and isinstance(clusters, pd.Series) and not series.index.equals(clusters.index):
                raise ValueError("Misaligned cluster labels.")
        if np.shape(clusters) != y.shape or np.asarray(pd.isna(clusters)).any():
            raise ValueError("One complete cluster label per row required.")
        groups = list(pd.Series(np.arange(len(y))).groupby(np.asarray(clusters), sort=False).indices.values())
        units = len(groups)
        if units < 2:
            raise ValueError("Need at least two clusters.")
    rng = np.random.default_rng(random_state)
    draws = np.full(n_resamples, np.nan)
    for i in track(range(n_resamples), "D de Somers"):
        ix = rng.integers(units, size=units)
        if clusters is not None:
            ix = np.concatenate([groups[j] for j in ix])
        if w[ix].max() > 0:
            draws[i] = somers_d(y[ix], x[ix], weights=None if weights is None else w[ix],
                                condition_on=condition_on)
    valid = np.isfinite(draws)
    tail = (1 - confidence) / 2
    limits = np.quantile(draws[valid], [tail, 1-tail]) if valid.sum() >= 2 else [np.nan, np.nan]
    return pd.Series(dict(somers_d=point, lower=limits[0], upper=limits[1], confidence=confidence,
                          units=units, valid_draws=valid.sum(), draws=n_resamples))
