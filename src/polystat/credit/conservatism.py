"""Transparent additive uncertainty analysis for a segment's arithmetic mean."""
from ..progress import track
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import beta

from ..common import DEFAULT_RANDOM_STATE, finite


def _amount(source, label, *, signed=False):
    """Validate a finite source of uncertainty amounts, allowing signed corrections only when
    requested.
    """
    if isinstance(source, (Mapping, pd.Series)):
        if label not in source:
            raise ValueError(f"No amount for segment {label!r}.")
        source = source[label]
    amount = float(source)
    if not np.isfinite(amount) or (not signed and amount < 0):
        raise ValueError("Use finite adjustments and nonnegative margins.")
    return amount


def _bootstrap_upper(values, groups, confidence, n_resamples, generator):
    # Draw entire clusters. Ratio of sums preserves the row-weighted estimand.
    """Estimate the upper bootstrap quantile of a mean using paired group resampling when group
    labels are supplied.
    """
    if groups is None:
        totals = values
        sizes = np.ones(len(values))
    else:
        codes, _ = pd.factorize(groups)
        totals = np.bincount(codes, weights=values)
        sizes = np.bincount(codes)
    n = len(totals)
    if n < 2:
        raise ValueError("Bootstrap requires at least two independent sampling units per segment.")
    draws = np.empty(n_resamples)
    block = max(1, 250000 // n)
    for start in track(range(0, n_resamples, block), "Marges par bootstrap"):
        sample = generator.integers(n, size=(min(block, n_resamples - start), n))
        draws[start:start+block] = totals[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    return np.quantile(draws, confidence), n


def margin_of_conservatism(values, *, parameter, segments=None, category_a=0., category_b=0.,
                           adjustment=0., confidence=.95, method="auto", clusters=None,
                           n_resamples=2000, random_state=DEFAULT_RANDOM_STATE):
    """Estimate a one-sided margin on a mean by calibration segment.

    A and B are supplied residual uncertainties. A signed adjustment is separate.
    C uses an exact binomial upper limit for independent PD observations or a
    bootstrap percentile of the mean. This measures sampling uncertainty only.
    A zero C is flagged and the final estimate withheld pending review.
    """
    if parameter not in ("pd", "lgd", "ccf", "ead") or not .5 < confidence < 1:
        raise ValueError("Use pd, lgd, ccf or ead and a confidence level between .5 and 1.")
    if method == "auto":
        method = "binomial" if parameter == "pd" and clusters is None else "bootstrap"
    if method not in ("binomial", "bootstrap"):
        raise ValueError("Unknown margin method.")
    if method == "binomial" and (parameter != "pd" or clusters is not None):
        raise ValueError("Binomial limits require independent binary default observations.")
    if method == "bootstrap" and (not isinstance(n_resamples, (int, np.integer)) or n_resamples < 100):
        raise ValueError("Provide at least 100 bootstrap draws.")
    x = finite(values, 1)
    if not x.size or (parameter == "pd" and not np.isin(x, [0, 1]).all()):
        raise ValueError("Provide observations, with binary outcomes for PD.")
    if parameter == "ead" and (x < 0).any():
        raise ValueError("EAD must be nonnegative.")
    for key in (segments, clusters):
        if key is not None:
            if isinstance(values, pd.Series) and isinstance(key, pd.Series) and not key.index.equals(values.index):
                raise ValueError("Indices must match observations in the same order.")
            if np.shape(key) != x.shape or np.asarray(pd.isna(key)).any():
                raise ValueError("One complete group label per row required.")
    labels = np.repeat("all", len(x)) if segments is None else np.asarray(segments, object)
    generator = np.random.default_rng(random_state)
    rows = []
    for label, ix in pd.Series(labels).groupby(labels, sort=False).indices.items():
        sample = x[ix]
        n, mean = len(sample), sample.mean()
        if method == "binomial":
            events = int(sample.sum())
            upper = 1. if events == n else beta.ppf(confidence, events + 1, n - events)
            units = n
        else:
            group = None if clusters is None else np.asarray(clusters, object)[ix]
            upper, units = _bootstrap_upper(sample, group, confidence, n_resamples, generator)
        a = _amount(category_a, label)
        b = _amount(category_b, label)
        shift = _amount(adjustment, label, signed=True)
        best = mean + shift
        if (parameter == "pd" and not 0 <= best <= 1) or (parameter == "ead" and best < 0):
            raise ValueError("Adjustment yields an invalid best estimate.")
        c = max(0., upper - mean)
        if np.isclose(c, 0., rtol=0., atol=1e-14):
            c = 0.
        total = a + b + c
        raw = best + total
        final = min(1., raw) if parameter == "pd" else raw
        rows.append(dict(segment=label, parameter=parameter, n=n, units=units, method=method,
                         confidence=confidence, mean=mean, adjustment=shift, best_estimate=best,
                         upper=upper, moc_a=a, moc_b=b, moc_c=c, moc_total=total,
                         before_cap=raw, estimate=final if c > 0 else np.nan,
                         status="ok" if c > 0 else "review_zero_c"))
    return pd.DataFrame(rows).set_index("segment")
