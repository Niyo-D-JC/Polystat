"""Frozen, ordered credit pools and independent validation of their separation."""
from ..progress import track
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, kruskal, mannwhitneyu, norm, t
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ..common import bh
from .discrimination import somers_d
from .exposure import _inputs


@dataclass
class ClassValidation:
    """Collect class-level outcomes, adjacent separation, within-class tests and aggregate
    monotonicity diagnostics.

    Attributes
    ----------
    classes : pandas.DataFrame
        Observed and predicted risk by pool, with sample sizes and uncertainty bounds.
    adjacent : pandas.DataFrame
        Tests comparing successive ordered groups for separation.
    within : pandas.DataFrame
        Tests for residual heterogeneity among observations assigned to the same group.
    summary : pandas.Series
        Overall assessment of calibration and separation across pools.
    subgroups : pandas.DataFrame
        Additional classifications used to check residual differences inside each class.
    """
    classes: pd.DataFrame
    adjacent: pd.DataFrame
    within: pd.DataFrame
    summary: pd.Series
    subgroups: pd.DataFrame


def _interval(y, binary, confidence):
    """Compute uncertainty bounds for a class proportion or continuous mean at the requested
    confidence.

    Parameters
    ----------
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    confidence : float
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    """
    n = len(y)
    if not n:
        return np.nan, np.nan
    mean = y.mean()
    if binary:
        z = norm.ppf((1 + confidence) / 2)
        center = (mean + z*z/(2*n)) / (1 + z*z/n)
        width = z*np.sqrt(mean*(1-mean)/n + z*z/(4*n*n))/(1 + z*z/n)
        return max(0., center-width), min(1., center+width)
    if n < 2:
        return np.nan, np.nan
    width = t.ppf((1 + confidence) / 2, n-1) * y.std(ddof=1) / np.sqrt(n)
    return mean-width, mean+width


class HomogeneousClasses(BaseEstimator):
    """Fit ordered PD, LGD, CCF or EAD pools on a labelled calibration cohort.

    Begin with quantile bins of predictions. Pool neighbouring observations when
    support or monotonicity fails, using the least increase in within-class SSE.
    Equal predictions are never separated. Breakpoints are lower-inclusive.

    Parameters
    ----------
    parameter : str
        Pool pd default probabilities, lgd loss rates, ccf conversion rates or ead monetary
        exposures separately.
    max_classes : int, default=7
        Maximum number of ordered risk pools retained after merging.
    min_size : int, default=30
        Minimum number of calibration rows in a pool.
    min_events : int, default=0
        Minimum number of observed events required for a group.
    prebins : int, default=40
        Initial number of candidate intervals before pooling or selecting cut points.
    min_gap : float, default=0.0
        Minimum separation of adjacent group means, in response units.

    Attributes
    ----------
    cutpoints_ : object
        Frozen boundaries learned from development observations.
    labels_ : array-like
        Pool identifiers in increasing order of predicted risk.
    merges_ : pandas.DataFrame
        Removed thresholds, reason for each merge and increase in within-class squared error.
    reference_ : pandas.DataFrame
        Calibration support and estimated outcomes per frozen class.

    Notes
    -----
    Fit pools on a calibration sample using previously produced scores. Evaluate separation and
    within-pool heterogeneity on independent outcomes. Transform returns pool identifiers. Predict
    returns the calibration mean of each assigned pool. A nonsignificant within-pool comparison can
    also reflect insufficient sample size.
    """
    def __init__(self, parameter, *, max_classes=7, min_size=30, min_events=0,
                 prebins=40, min_gap=0.):
        """Set the parameter, maximum number of ordered pools, minimum support and events, initial
        quantile bins and minimum adjacent outcome gap.

        Parameters
        ----------
        parameter : str
            Pool pd default probabilities, lgd loss rates, ccf conversion rates or ead monetary
            exposures separately.
        max_classes : int, default=7
            Maximum number of ordered risk pools retained after merging.
        min_size : int, default=30
            Minimum number of calibration rows in a pool.
        min_events : int, default=0
            Minimum number of observed events required for a group.
        prebins : int, default=40
            Initial number of candidate intervals before pooling or selecting cut points.
        min_gap : float, default=0.0
            Minimum separation of adjacent group means, in response units.
        """
        self.parameter = parameter
        self.max_classes = max_classes
        self.min_size = min_size
        self.min_events = min_events
        self.prebins = prebins
        self.min_gap = min_gap

    def _values(self, predicted, observed):
        """Check equal-length score and outcome vectors, enforcing the PD or EAD support when
        applicable.

        Parameters
        ----------
        predicted : array-like
            Model estimates paired row by row with the observed outcomes.
        observed : array-like
            Realized outcomes in the same order and units as the predictions.
        """
        if np.ndim(predicted) != 1 or np.shape(predicted) != np.shape(observed):
            raise ValueError("Provide one prediction and observation per row.")
        index, (x, y) = _inputs(predicted, observed)
        if self.parameter == "pd" and (not np.isin(y, [0, 1]).all() or ((x < 0) | (x > 1)).any()):
            raise ValueError("PD classes require probabilities and binary outcomes.")
        if self.parameter == "ead" and (np.minimum(x, y) < 0).any():
            raise ValueError("EAD cannot be negative.")
        return index, x, y

    def fit(self, predicted, observed):
        """Merge adjacent score quantiles on the calibration population until the support and
        ordering constraints hold. Store cutpoints_, labels_, reference_ and the merge history and
        return self.

        Parameters
        ----------
        predicted : array-like
            Model estimates paired row by row with the observed outcomes.
        observed : array-like
            Realized outcomes in the same order and units as the predictions.

        Returns
        -------
        HomogeneousClasses
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        if self.parameter not in ("pd", "lgd", "ccf", "ead"):
            raise ValueError("Expected pd, lgd, ccf or ead.")
        if (not all(isinstance(k, (int, np.integer)) for k in
                    (self.max_classes, self.prebins, self.min_size, self.min_events))
                or self.prebins < self.max_classes or self.max_classes < 1 or self.min_size < 1
                or self.min_events < 0 or (self.parameter != "pd" and self.min_events)
                or not np.isfinite(self.min_gap) or self.min_gap < 0):
            raise ValueError("Invalid pool count, minimum support or separation.")
        _, x, y = self._values(predicted, observed)
        if len(x) < self.min_size or (self.parameter == "pd" and y.sum() < self.min_events):
            raise ValueError("Insufficient calibration support even for a single pool.")
        edges = np.unique(np.quantile(x, np.arange(1, self.prebins)/self.prebins, method="higher"))
        code = np.searchsorted(edges, x, side="right")
        blocks = pd.DataFrame({"x": x, "y": y}).groupby(code).agg(
            lower=("x", "min"), n=("x", "size"), total=("y", "sum"))
        lower, n, total = (blocks[c].to_numpy(copy=True) for c in ("lower", "n", "total"))
        merges = []
        while len(n) > 1:
            means = total / n
            gap = np.diff(means)
            weak = n < self.min_size
            if self.parameter == "pd":
                weak |= total < self.min_events
            if weak.any():
                eligible, reason = weak[:-1] | weak[1:], "support"
            elif (gap <= 0).any():
                eligible, reason = gap <= 0, "monotonicity"
            elif (gap < self.min_gap).any():
                eligible, reason = gap < self.min_gap, "separation"
            elif len(n) > self.max_classes:
                eligible, reason = np.ones(len(gap), bool), "count"
            else:
                break
            cost = gap**2 * n[:-1] * n[1:] / (n[:-1] + n[1:])
            j = int(np.argmin(np.where(eligible, cost, np.inf)))
            merges.append((lower[j+1], reason, cost[j]))
            n[j] += n[j+1]
            total[j] += total[j+1]
            lower, n, total = (np.delete(v, j+1) for v in (lower, n, total))
        self.cutpoints_ = lower[1:].copy()
        self.labels_ = np.array([f"{self.parameter.upper()}{i+1:02d}" for i in range(len(n))])
        self.merges_ = pd.DataFrame(merges, columns=["removed_boundary", "reason", "sse_increase"])
        self.reference_ = pd.DataFrame({
            "lower": np.r_[-np.inf, self.cutpoints_], "upper": np.r_[self.cutpoints_, np.inf],
            "train_n": n, "train_share": n/n.sum(), "estimate": total/n,
        }, index=pd.Index(self.labels_, name="grade"))
        return self

    def transform(self, predicted):
        """Assign new scores to frozen ordered classes with the learned boundary convention and no
        outcome information.

        Parameters
        ----------
        predicted : array-like
            Model estimates paired row by row with the observed outcomes.

        Returns
        -------
        pandas.Series
            Frozen grade assigned to each estimate. Grade boundaries are reused without consulting
            new outcomes.
        """
        check_is_fitted(self, "cutpoints_")
        index, (x,) = _inputs(predicted)
        if x.ndim != 1 or (self.parameter == "pd" and ((x < 0) | (x > 1)).any()) or (
                self.parameter == "ead" and (x < 0).any()):
            raise ValueError("Invalid vector of predicted risk parameters.")
        codes = np.searchsorted(self.cutpoints_, x, side="right")
        return pd.Series(self.labels_[codes], index=index, name=self.parameter + "_class")

    def predict(self, predicted):
        """Return the frozen empirical estimate for each class.

        Parameters
        ----------
        predicted : array-like
            Model estimates paired row by row with the observed outcomes.

        Returns
        -------
        pandas.Series
            Calibration mean of the assigned grade, expressed in the parameter’s original units.
        """
        return self.transform(predicted).map(self.reference_.estimate).rename(self.parameter)

    def validate(self, predicted, observed, *, subgroups=None, confidence=.95, min_group=5,
                 tolerance=None):
        """Report outcomes and drift without changing the calibration.

        Subgroups are externally defined categorical factors. Within-pool rank
        tests compare outcome distributions, with BH correction across tests.
        A separate tolerance, in outcome units, checks practical homogeneity
        using simultaneous mean intervals within each grade and factor.

        Parameters
        ----------
        predicted : array-like
            Model estimates paired row by row with the observed outcomes.
        observed : array-like
            Realized outcomes in the same order and units as the predictions.
        subgroups : pandas.DataFrame, optional
            Additional classifications used to check residual differences inside each class.
        confidence : float, default=0.95
            Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
        min_group : int, default=5
            Minimum observations needed before reporting or fitting a separate group.
        tolerance : float, optional
            Largest absolute discrepancy accepted on the original measurement scale.

        Returns
        -------
        ClassValidation
            Calibration by grade, separation between adjacent classes and remaining subgroup
            heterogeneity. Low support limits the power of the tests.
        """
        check_is_fitted(self, "reference_")
        index, x, y = self._values(predicted, observed)
        if (not 0 < confidence < 1 or not isinstance(min_group, (int, np.integer)) or min_group < 2
                or (tolerance is not None and (not np.isfinite(tolerance) or tolerance <= 0))):
            raise ValueError("Invalid confidence level or subgroup size.")
        factors = {}
        if subgroups is not None:
            if isinstance(subgroups, pd.Series):
                subgroups = subgroups.to_frame()
            if (not isinstance(subgroups, pd.DataFrame) or not subgroups.columns.is_unique
                    or len(subgroups) != len(x) or (index is not None and not subgroups.index.equals(index))):
                raise ValueError("Subgroups must align with observations.")
            factors = {name: pd.factorize(subgroups[name], use_na_sentinel=False) for name in subgroups}
        codes = np.searchsorted(self.cutpoints_, x, side="right")
        samples, rows, comparisons, checks = [], [], [], []
        profiles = []
        residual_ss = 0.
        for code, grade in enumerate(track(self.labels_, "Classes de risque")):
            mask = codes == code
            sample = y[mask]
            samples.append(sample)
            n = len(sample)
            mean = sample.mean() if n else np.nan
            lo, hi = _interval(sample, self.parameter == "pd", confidence)
            if n:
                residual_ss += np.sum((sample - mean)**2)
            events = int(sample.sum()) if self.parameter == "pd" else np.nan
            rows.append(dict(grade=grade, n=n, share=n/len(y), events=events,
                             predicted=x[mask].mean() if n else np.nan, observed=mean,
                             sd=sample.std(ddof=1) if n > 1 else np.nan, lower_ci=lo, upper_ci=hi,
                             low_support=bool(n < self.min_size or events < self.min_events)))
            for name, (labels, values) in factors.items():
                subset = labels[mask]
                groups = []
                for k in np.unique(subset):
                    group = sample[subset == k]
                    groups.append(group)
                    profiles.append((grade, name, values[k], len(group), group.mean(), group.mean()-mean))
                enough = len(groups) >= 2 and min(map(len, groups)) >= min_group
                contrast = np.ptp([g.mean() for g in groups]) if len(groups) >= 2 else np.nan
                p = bound = np.nan
                status = "not_assessed"
                if enough:
                    p = kruskal(*groups).pvalue if np.ptp(sample) else 1.
                    if tolerance is not None:
                        # Bonferroni within this factor and grade. Never certify
                        # equivalence from a non-significant difference test.
                        level = 1 - (1-confidence)/len(groups)
                        if self.parameter == "pd" or all(np.ptp(g) > 0 for g in groups):
                            ci = np.array([_interval(g, self.parameter == "pd", level) for g in groups])
                            bound = ci[:, 1].max() - ci[:, 0].min()
                        status = ("observed_excess" if contrast > tolerance else
                                  "within_tolerance" if bound <= tolerance else "inconclusive")
                checks.append((grade, name, len(groups), enough, contrast, p, bound, tolerance, status))
        table = self.reference_.join(pd.DataFrame(rows).set_index("grade"))
        table["bias"] = table.estimate - table.observed
        for j, (left, right) in enumerate(zip(samples, samples[1:])):
            p = gap = np.nan
            if len(left) and len(right):
                gap = right.mean() - left.mean()
                if self.parameter == "pd":
                    p = fisher_exact([[int(s.sum()), len(s)-int(s.sum())] for s in (left, right)]).pvalue
                else:
                    p = mannwhitneyu(left, right, alternative="two-sided").pvalue
            comparisons.append((self.labels_[j], self.labels_[j+1], gap, p))
        adjacent = pd.DataFrame(comparisons, columns=["lower_grade", "upper_grade", "gap", "p_value"])
        within = pd.DataFrame(checks, columns=["grade", "factor", "groups", "testable", "mean_range",
                                                "p_value", "range_upper", "tolerance", "status"])
        subgroups = pd.DataFrame(profiles, columns=["grade", "factor", "level", "n", "observed", "vs_grade"])
        for tests in (adjacent, within):
            tests["q_value"] = bh(tests.p_value)
        prior = (table.train_n + .5) / (table.train_n.sum() + .5*len(table))
        current = (table.n + .5) / (len(y) + .5*len(table))
        table["psi"] = (current-prior)*np.log(current/prior)
        total_ss = np.sum((y-y.mean())**2)
        summary = pd.Series(dict(n=len(y), classes=len(table), psi=table.psi.sum(),
                                 hhi=table.share.pow(2).sum(), max_share=table.share.max(),
                                 empty_classes=int((table.n == 0).sum()),
                                 inversions=int((adjacent.gap < 0).sum()),
                                 eta_squared=1-residual_ss/total_ss if total_ss > 0 else np.nan,
                                 somers_d=somers_d(y, x), class_somers_d=somers_d(y, codes)))
        return ClassValidation(table, adjacent, within, summary, subgroups)
