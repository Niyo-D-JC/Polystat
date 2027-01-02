"""Rank discrimination for binary and continuous targets, including tied values."""
from ..acceleration.kernels import rank_plan, rank_score
from ..acceleration.runtime import accelerated, _OPTIONS
from ..progress import track
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from ..common import DEFAULT_RANDOM_STATE
from .exposure import _inputs


def _pairs(y, x, weights):
    """Validate and align observed outcomes, prediction scores and optional nonnegative observation
    weights.

    Parameters
    ----------
    y : array-like
        Conditioning variable. Pairs equal on this variable are excluded.
    x : array-like
        Ranked variable. Equal values contribute zero net concordance.
    weights : array-like
        Nonnegative case weights with positive total. Pair (i, j) has mass w[i] times w[j].
    """
    if np.ndim(y) != 1 or np.shape(y) != np.shape(x):
        raise ValueError("Require one prediction per outcome.")
    _, (y, x, w) = _inputs(y, x, 1. if weights is None else weights)
    if (w < 0).any() or w.max() <= 0:
        raise ValueError("Use nonnegative weights with positive sum.")
    return y, x, w / w.max()


def _untied(values):
    """Count unordered observation pairs with different values, removing ties from the denominator.

    Parameters
    ----------
    values : array-like
        Values whose distinct pairs form the denominator.
    """
    counts = np.unique(values, return_counts=True)[1]
    return (len(values)**2 - counts @ counts) // 2


def _weighted_d(y, x, w):
    # Sort on the conditioning variable. Insert tied blocks only after querying
    # every member so they contribute neither to the numerator nor denominator.
    """Compute directional weighted concordance minus discordance over pairs with different realized
    outcomes.

    Parameters
    ----------
    y : array-like
        Conditioning variable. Pairs equal on this variable are excluded.
    x : array-like
        Ranked variable. Equal values contribute zero net concordance.
    w : array-like
        Nonnegative case weights with positive total. Pair (i, j) has mass w[i] times w[j].
    """
    return rank_score(rank_plan(y, x), w)


@accelerated
def somers_d(observed, predicted, *, weights=None, condition_on="observed"):
    """Measure whether higher scores correctly rank larger observed outcomes.

    Parameters
    ----------
    observed : array-like
        Realized numeric outcomes, such as default flags or loss rates. Their order defines the
        default set of comparable pairs.
    predicted : array-like
        Numerical ranking scores in the same row order. Larger scores should correspond to larger
        realized outcomes. A matching scale is unnecessary.
    weights : array-like, optional
        Nonnegative case weights with positive total. Pair (i, j) has mass w[i] times w[j].
    condition_on : str, default='observed'
        Use observed to exclude equal outcomes or predicted to exclude equal scores. Switching
        direction changes the denominator.

    Returns
    -------
    float
        Signed concordance in [-1, 1]. One indicates perfect agreement, zero a balance of
        concordance and discordance, and minus one reversed ordering. NaN indicates no comparable
        pairs.

    Raises
    ------
    ValueError
        If lengths differ, a value is nonfinite, the direction is unknown, or the weights are
        negative or have no positive mass.

    Notes
    -----
    Compute (concordant mass - discordant mass) divided by comparable mass. Exclude ties on the
    conditioning variable. A tie on the other variable stays in the denominator and contributes zero
    to the numerator. The default orientation for binary observations agrees with 2 times AUC minus
    one. For continuous LGD this assesses ordering, not whether the average prediction is correct.
    Complexity is O(n log n).

    Examples
    --------
    >>> from polystat.credit.discrimination import somers_d
    >>> losses = [0.10, 0.30, 0.30]
    >>> scores = [0.10, 0.20, 0.40]
    >>> round(somers_d(losses, scores), 3)
    1.0
    >>> round(somers_d(losses, scores, condition_on="predicted"), 3)
    0.667
    """
    y, x, w = _pairs(observed, predicted, weights)
    if condition_on == "predicted":
        y, x = x, y
    elif condition_on != "observed":
        raise ValueError("condition_on must be observed or predicted.")
    if (_OPTIONS.get().engine not in ("python", "auto", "blas")
            or (weights is not None and not np.all(w == w[0]))):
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


@accelerated
def somers_interval(observed, predicted, *, weights=None, clusters=None, condition_on="observed",
                    confidence=.95, n_resamples=1000, random_state=DEFAULT_RANDOM_STATE):
    """Percentile interval on fixed predictions. Resample whole clusters when supplied.

    Parameters
    ----------
    observed : array-like
        Realized numeric outcomes, such as default flags or loss rates. Their order defines the
        default set of comparable pairs.
    predicted : array-like
        Numerical ranking scores in the same row order. Larger scores should correspond to larger
        realized outcomes. A matching scale is unnecessary.
    weights : array-like, optional
        Nonnegative case weights with positive total. Pair (i, j) has mass w[i] times w[j].
    clusters : array-like, optional
        One sampling-unit label per row. Resample all rows of a unit together to retain dependence.
    condition_on : str, default='observed'
        Use observed to exclude equal outcomes or predicted to exclude equal scores. Switching
        direction changes the denominator.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    n_resamples : int, default=1000
        Number of resamples with replacement, at least 100. Degenerate draws are counted separately
        from valid estimates.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    pandas.Series
        Point estimate, lower and upper percentile limits, confidence level and resampling
        diagnostics on the fixed predictions.

    Raises
    ------
    ValueError
        If the original sample has no comparable pairs, fewer than 100 draws are requested, or the
        provided cluster labels are incomplete or have fewer than two distinct units.

    Notes
    -----
    The model is held fixed across replicates. The interval describes sampling uncertainty in
    discrimination on this evaluation population. For repeated loans per borrower, use borrower
    identifiers as clusters and check units and valid_draws. A sample with only one conditioning
    value has no comparable pairs.
    """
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
    # Repeated draws of a row have identical conditioning values. Their mutual
    # comparisons are excluded, so multiplying its weight by its count is exact.
    # Keep SciPy's specialized path for ordinary unweighted CPU samples.
    reuse = (weights is not None or _OPTIONS.get().engine not in ("python", "auto", "blas"))
    if reuse:
        plan = rank_plan(y, x) if condition_on == "observed" else rank_plan(x, y)
        if clusters is not None:
            row_group = np.empty(len(y), dtype=int)
            for j, rows in enumerate(groups):
                row_group[rows] = j
    for i in track(range(n_resamples), "D de Somers"):
        ix = rng.integers(units, size=units)
        if reuse:
            counts = np.bincount(ix,minlength=units)
            sampled = w*(counts if clusters is None else counts[row_group])
            if sampled.max() > 0:
                draws[i] = rank_score(plan, sampled/sampled.max())
            continue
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
