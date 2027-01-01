"""Cross-fitted domain diagnostics and labelled residual monitoring."""
from .progress import track
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from .common import DEFAULT_RANDOM_STATE, bh
from .data import as_frame
from .domain import effective_sample_size
from .features import RobustPreprocessor


def _buckets(ref, cur, bins):
    """Build reference-only numeric thresholds or frequent category levels and assign both samples to
    comparable buckets.

    Parameters
    ----------
    ref : pandas.DataFrame
        Development sample defining the baseline distribution.
    cur : pandas.DataFrame
        Destination population compared with the development sample.
    bins : int
        Requested number of intervals for a numeric variable.
    """
    a, b = pd.Series(ref).reset_index(drop=True), pd.Series(cur).reset_index(drop=True)
    if a.empty or b.empty or not isinstance(bins, int) or bins < 2:
        raise ValueError("Provide two populations and at least two bins.")
    numeric = pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a)
    if numeric:
        a, b = [pd.to_numeric(s, errors="raise").replace([np.inf, -np.inf], np.nan) for s in (a, b)]
        values = a.dropna().to_numpy(float)
        cuts = np.unique(np.quantile(values, np.arange(1, bins)/bins)) if len(values) else np.array([])
        if len(values):
            cuts = np.unique(np.r_[values.min(), cuts, np.nextafter(values.max(), np.inf)])
        def assign(s):
            """Map numeric observations to reference intervals, reserving a separate bucket for
            missing values.

            Parameters
            ----------
            s : pandas.Series
                Values to assign to reference-defined population buckets.
            """
            codes = np.searchsorted(cuts, s.to_numpy(float, na_value=np.nan), side="right")
            return pd.Series(codes).astype(str).where(s.notna(), "missing")
    else:
        levels = a.astype("string").value_counts().head(bins).index
        def assign(s):
            """Preserve frequent reference categories and distinguish other categories from missing
            data.

            Parameters
            ----------
            s : pandas.Series
                Values to assign to reference-defined population buckets.
            """
            s = s.astype("string")
            return ("="+s).where(s.isin(levels), "other").where(s.notna(), "missing")
    return assign(a), assign(b), numeric


def population_stability_index(reference, current, *, bins=10, smoothing=.5, details=False):
    """Reference-only quantiles or most frequent categories, including missing and overflow.

    Parameters
    ----------
    reference : pandas.DataFrame
        Development sample defining the baseline distribution.
    current : pandas.DataFrame
        Destination population compared with the development sample.
    bins : int, default=10
        Requested number of intervals for a numeric variable.
    smoothing : float, default=0.5
        Pseudo-count added to avoid unstable estimates in sparse cells.
    details : bool, default=False
        Include the per-bin frequencies and contributions to the total index.

    Returns
    -------
    float or DataFrame
        Total PSI, or bin shares and their contributions when details=True. Zero indicates identical
        binned shares. Larger values signal distribution change.

    Notes
    -----
    For each bucket, multiply the change in normalized share by the logarithm of the ratio of the
    two shares. Sum the contributions across all buckets. Fix the reference and the smoothing
    convention when comparing periods. PSI alone cannot establish that the conditional relationship
    with the outcome has changed.
    """
    a, b, _ = _buckets(reference, current, bins)
    if not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("Positive pseudocount required.")
    counts = pd.concat([a.value_counts(), b.value_counts()], axis=1).fillna(0).astype(float)
    counts.columns = ["reference", "current"]
    counts.index.name = "bin"
    p = (counts+smoothing)/(counts.sum()+len(counts)*smoothing)
    counts["psi"] = (p.current-p.reference)*np.log(p.current/p.reference)
    return counts if details else float(counts.psi.sum())


def covariate_shift(source, target, *, columns=None, bins=10):
    """Compare predictor distributions using reference-defined PSI bins, missing and unseen shares,
    effects and adjusted tests. Return one row per field ordered by descending PSI.

    Parameters
    ----------
    source : pandas.DataFrame
        Development sample defining the baseline distribution.
    target : pandas.DataFrame
        Destination population compared with the development sample.
    columns : sequence of str, optional
        Names of the variables to use, in design order.
    bins : int, default=10
        Requested number of intervals for a numeric variable.

    Returns
    -------
    pandas.DataFrame
        Predictor shifts sorted by descending PSI. Missingness changes and composition shifts may
        both increase this index.
    """
    a, b = as_frame(source), as_frame(target)
    rows = []
    for c in track(list(a) if columns is None else columns, "Dérive par variable"):
        x, y = a[c], b[c]
        u, v, numeric = _buckets(x, y, bins)
        psi = population_stability_index(x, y, bins=bins)
        diff = p = smd = np.nan
        if numeric:
            x, y = [s.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float) for s in (x, y)]
            if min(len(x), len(y)) > 1:
                diff, p = stats.ks_2samp(x, y, method="asymp")
                sd = np.sqrt((x.var(ddof=1)+y.var(ddof=1))/2)
                smd = (y.mean()-x.mean())/sd if sd else np.nan
        else:
            table = pd.concat([u.value_counts(), v.value_counts()], axis=1).fillna(0)
            if len(table) > 1:
                chi, p, _, expected = stats.chi2_contingency(table.to_numpy(float), correction=False)
                diff = np.sqrt(chi/table.to_numpy().sum())
                if expected.min() < 5:
                    p = np.nan
        rows.append(dict(feature=c, test="ks" if numeric else "chi2", psi=psi, effect=diff, smd=smd,
                         p_value=p, reference_missing=(u == "missing").mean(),
                         target_missing=(v == "missing").mean(), unseen=(~v.isin(u)).mean()))
    out = pd.DataFrame(rows)
    out["q_value"] = bh(out.p_value)
    return out.sort_values("psi", ascending=False, ignore_index=True)


@dataclass
class DomainReport:
    """Store out-of-fold domain probabilities, discrimination, shift diagnostics, effective sample
    size and the decision on importance weighting.

    Attributes
    ----------
    auc : float
        Out-of-fold ability to distinguish domains. Values near 0.5 imply weak separation by this
        classifier.
    weights : pandas.Series
        Nonnegative observation weights. Larger values give an observation more influence.
    probabilities : pandas.DataFrame
        Estimated probability of membership in the destination domain.
    shifts : pandas.DataFrame
        Predictor-level drift measures comparing source and destination.
    effective_n : float
        Equivalent number of equally weighted source observations.
    used : bool
        True when the diagnostic gates accepted the adjusted weights.
    reason : str
        Explanation of the weighting decision.
    """
    auc: float
    weights: pd.Series
    probabilities: pd.DataFrame
    shifts: pd.DataFrame
    effective_n: float
    used: bool
    reason: str


def adversarial_validation(source, target, *, columns, folds=4, group_col=None, estimator=None,
                           clip=(.2, 5.), shrink=.5, min_ess=.5, auc_range=(.55, .93),
                           random_state=DEFAULT_RANDOM_STATE):
    """Out-of-fold P(target|X) with source prior correction and overlap gates.

    Parameters
    ----------
    source : pandas.DataFrame
        Development sample defining the baseline distribution.
    target : pandas.DataFrame
        Destination population compared with the development sample.
    columns : sequence of str
        Names of the variables to use, in design order.
    folds : int, default=4
        Number of validation splits used to estimate performance outside the fitting sample.
    group_col : str, optional
        Entity identifier linking repeated observations that belong together.
    estimator : estimator, optional
        Estimator implementing the fitting and prediction interface required by the study.
    clip : pair, default=(0.2, 5.0)
        Lower and upper limits on density-ratio weights before normalization.
    shrink : float, default=0.5
        Mixing coefficient controlling the strength of the adjustment.
    min_ess : float, default=0.5
        Minimum effective sample size relative to the original source size.
    auc_range : pair, default=(0.55, 0.93)
        Lower and upper discrimination limits for accepting domain adaptation.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    DomainReport
        Domain AUC, estimated membership probabilities, source weights, effective sample size and
        the decision to use or reject weighting.
    """
    a, b = as_frame(source), as_frame(target)
    cols = list(columns)
    n, m = len(a), len(b)
    if (not cols or group_col in cols or len(set(cols)) != len(cols)
            or not 2 <= folds <= min(n, m) or not 0 < clip[0] <= 1 <= clip[1]
            or not 0 < shrink <= 1 or not 0 < min_ess <= 1 or not .5 <= auc_range[0] < auc_range[1] <= 1):
        raise ValueError("Invalid domain features, folds or safety bounds.")
    x = pd.concat([a[cols], b[cols]], ignore_index=True)
    y = np.r_[np.zeros(n, int), np.ones(m, int)]
    if group_col is None:
        splits = StratifiedKFold(folds, shuffle=True, random_state=random_state).split(x, y)
    else:
        groups = pd.concat([a[group_col], b[group_col]], ignore_index=True)
        if groups.isna().any() or groups.nunique() < folds:
            raise ValueError("Incomplete or insufficient domain groups.")
        splits = StratifiedGroupKFold(folds, shuffle=True, random_state=random_state).split(x, y, groups)
    model = LogisticRegression(max_iter=500) if estimator is None else estimator
    p, fold = np.empty(n+m), np.empty(n+m, int)
    for k, (i, j) in enumerate(track(splits, "Validation adversariale")):
        if len(np.unique(y[i])) != 2 or len(np.unique(y[j])) != 2:
            raise ValueError("Each split needs both domains.")
        clf = make_pipeline(RobustPreprocessor(gaussian=False, min_support=0), clone(model))
        try:
            clf.fit(x.iloc[i], y[i])
            p[j] = clf.predict_proba(x.iloc[j])[:, 1]
        except ValueError as exc:
            if str(exc) != "No supported feature.":
                raise
            p[j] = y[i].mean()
        fold[j] = k
    auc = roc_auc_score(y, p)
    odds = np.clip(p[:n], 1e-6, 1-1e-6)
    ratio = odds/(1-odds)*n/m
    w = np.clip(ratio, *clip)
    w = (1-shrink) + shrink*w/w.mean()
    reason = ("weak_shift" if auc < auc_range[0] else
              "poor_overlap" if auc > auc_range[1] or (ratio < .05).mean() > .25 else
              "low_ess" if effective_sample_size(w) < min_ess*n else "accepted")
    if reason != "accepted":
        w = np.ones(n)
    predictions = pd.DataFrame(dict(domain=y, probability=p, fold=fold,
                                    raw_ratio=np.r_[ratio, np.full(m, np.nan)]))
    return DomainReport(auc, pd.Series(w, index=a.index, name="importance_weight"), predictions,
                        covariate_shift(a, b, columns=cols), effective_sample_size(w),
                        reason == "accepted", reason)


def concept_drift(reference, current, *, observed, predicted, bins=5, min_size=15, alpha=.05):
    """Labelled drift signals conditional on a common frozen model's score.

    Welch tests for signed and absolute residuals per reference score band.
    A signal is diagnostic, not proof that the full conditional law has changed.

    Parameters
    ----------
    reference : pandas.DataFrame
        Development sample defining the baseline distribution.
    current : pandas.DataFrame
        Destination population compared with the development sample.
    observed : str
        Outcome and prediction column names respectively, shared across both samples.
    predicted : str
        Outcome and prediction column names respectively, shared across both samples.
    bins : int, default=5
        Requested number of intervals for a numeric variable.
    min_size : int, default=15
        Minimum number of observations supporting a conditional comparison.
    alpha : float, default=0.05
        Test size as a fraction. Smaller values require stronger evidence against the null.

    Returns
    -------
    pandas.DataFrame
        Conditional outcome differences within fixed score bands. Review changes in sample size and
        uncertainty alongside the observed gaps.
    """
    a, b = as_frame(reference), as_frame(current)
    if observed == predicted or min_size < 2 or not 0 < alpha < 1:
        raise ValueError("Invalid drift controls.")
    arrays = [d[[observed, predicted]].to_numpy(float) for d in (a, b)]
    if not all(np.isfinite(v).all() for v in arrays):
        raise ValueError("Mature outcomes and comparable frozen scores required.")
    u, v, _ = _buckets(a[predicted].astype(float), b[predicted].astype(float), bins)
    e, f = [z[:, 0]-z[:, 1] for z in arrays]
    rows = []
    for band in pd.unique(pd.concat([u, v])):
        for kind, transform in [("bias", np.asarray), ("mae", np.abs)]:
            x = transform(e[u.to_numpy() == band])
            y = transform(f[v.to_numpy() == band])
            p = gap = np.nan
            if len(x) and len(y):
                gap = y.mean()-x.mean()
            if min(len(x), len(y)) >= min_size and (np.ptp(x) or np.ptp(y)):
                p = stats.ttest_ind(x, y, equal_var=False).pvalue
            rows.append(dict(band=band, metric=kind, n_reference=len(x), n_current=len(y),
                             difference=gap, p_value=p))
    out = pd.DataFrame(rows)
    out["q_value"] = bh(out.p_value)
    out["status"] = np.select([out.q_value.isna(), out.q_value < alpha],
                              ["insufficient", "signal"], "no_signal")
    return out
