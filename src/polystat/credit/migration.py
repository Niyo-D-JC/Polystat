"""Long-run calibration, conditional PDs, macroeconomic paths and rating migrations."""
from ..acceleration.kernels import product as _product
from ..acceleration.runtime import accelerated
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit, ndtr, ndtri
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from .exposure import _inputs, _output
from .ifrs9 import _check_columns


def calibrate_ttc(pd_scores, target_rate, *, weights=1.):
    """Shift log odds to match a representative long-run rate, keeping ranking.

    Parameters
    ----------
    pd_scores : array-like
        Uncalibrated one-year probabilities strictly between zero and one.
    target_rate : float
        Desired weighted long-run default rate on the calibration population.
    weights : float or array-like, default=1.0
        Nonnegative calibration weights. A scalar gives all rows the same influence.

    Returns
    -------
    float or array-like
        Recalibrated probabilities whose weighted mean matches the long-run target while preserving
        the original ordering.
    """
    index, (p, w) = _inputs(pd_scores, weights)
    if (p.ndim != 1 or ((p <= 0) | (p >= 1)).any() or not 0 < target_rate < 1
            or (w < 0).any() or w.sum() <= 0):
        raise ValueError("Require interior probabilities, a long-run rate and positive total weight.")
    scores = logit(p)
    target = logit(target_rate)
    shift = brentq(lambda b: np.average(expit(scores + b), weights=w) - target_rate,
                   target - scores.max() - 1, target - scores.min() + 1)
    return _output(expit(scores + shift), index, "ttc_pd")


def _cycle_probability(probability, factor, correlation, inverse):
    """Compute default probability conditional on the cycle factor and asset correlation.

    Parameters
    ----------
    probability : float or array-like
        Probability of default as a fraction between 0 and 1.
    factor : float or array-like
        Systematic credit-cycle factor in standard normal units. A positive value indicates
        favorable conditions.
    correlation : float or array-like
        Asset correlation in [0, 1), controlling sensitivity to the common factor.
    inverse : bool
        Reverse the conditional transformation to recover a through-the-cycle estimate.
    """
    index, (p, z, rho) = _inputs(probability, factor, correlation)
    if ((p < 0) | (p > 1) | (rho < 0) | (rho >= 1)).any():
        raise ValueError("PD must be in [0,1] and asset correlation in [0,1).")
    exposure = np.sqrt(rho) * z
    scale = np.sqrt(1 - rho)
    q = ndtri(p) * scale + exposure if inverse else (ndtri(p) - exposure) / scale
    return _output(ndtr(q), index, "ttc_pd" if inverse else "pit_pd")


def ttc_to_pit(ttc_pd, factor, correlation):
    """One-factor Gaussian conditioning. Positive systematic factors are favourable.

    Parameters
    ----------
    ttc_pd : float or array-like
        Through-the-cycle probability before conditioning on the systematic factor.
    factor : float or array-like
        Systematic credit-cycle factor in standard normal units. A positive value indicates
        favorable conditions.
    correlation : float or array-like
        Asset correlation in [0, 1), controlling sensitivity to the common factor.

    Returns
    -------
    float or array-like
        Conditional probabilities after applying the common cycle factor.
    """
    return _cycle_probability(ttc_pd, factor, correlation, False)


def pit_to_ttc(pit_pd, factor, correlation):
    """Invert the Gaussian conditioning given a known factor and correlation.

    Parameters
    ----------
    pit_pd : float or array-like
        Point-in-time probability conditional on the supplied economic factor.
    factor : float or array-like
        Systematic credit-cycle factor in standard normal units. A positive value indicates
        favorable conditions.
    correlation : float or array-like
        Asset correlation in [0, 1), controlling sensitivity to the common factor.

    Returns
    -------
    float or array-like
        Implied long-run probabilities with the supplied cycle effect removed.
    """
    return _cycle_probability(pit_pd, factor, correlation, True)


class MacroPDModel(BaseEstimator):
    """Binomial logistic regression on historical macro variables and observed cohort counts.

    A change of log odds relative to a user-provided reference transfers the
    fitted cycle response to a different baseline PD, preserving its risk ordering.

    Parameters
    ----------
    features : sequence of str
        Names of the variables to use, in design order.
    C : float, default=1.0
        Inverse strength of the logistic regularization. A smaller positive value increases
        shrinkage.

    Attributes
    ----------
    columns_ : sequence
        Fitted input names in the order expected at transformation or prediction time.
    coef_ : array-like
        Coefficients in fitted design order, including transformed variables.
    intercept_ : float
        Constant term in the fitted macroeconomic log-odds equation.
    center_ : array-like
        Reference levels used for macroeconomic predictors.
    """
    def __init__(self, features, *, C=1.):
        """Select numeric macro predictors and positive inverse logistic penalty strength C.

        Parameters
        ----------
        features : sequence of str
            Names of the variables to use, in design order.
        C : float, default=1.0
            Inverse strength of the logistic regularization. A smaller positive value increases
            shrinkage.
        """
        self.features = features
        self.C = C

    def fit(self, data, *, defaults_col, count_col):
        """Fit a penalized binomial model from cohort default counts and population sizes.

        defaults_col and count_col must hold integer counts with defaults between
        zero and population size. Each macro feature must vary over the reference
        history. Retain training scaling and coefficients for scenario projection.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        defaults_col : str
            Number of observed defaults for the period or cohort.
        count_col : str
            Number at risk, including the observed defaults.

        Returns
        -------
        MacroPDModel
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        cols = list(self.features)
        _check_columns(data, [*cols, defaults_col, count_col])
        if not cols or not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("Require macro variables and positive regularisation parameter C.")
        x = data[cols].to_numpy(float)
        y, n = (data[c].to_numpy(float) for c in (defaults_col, count_col))
        if (not np.isfinite(x).all() or not np.isfinite([y, n]).all()
                or (n <= 0).any() or (y < 0).any() or (y > n).any()
                or (n % 1).any() or (y % 1).any() or y.sum() in (0, n.sum())):
            raise ValueError("Require finite predictors, integer counts and both outcomes.")
        center, scale = x.mean(axis=0), x.std(axis=0)
        if (scale == 0).any():
            raise ValueError("Constant macro series cannot explain the cycle.")
        z = (x - center) / scale
        penalty = ({"alpha": 1 / self.C} if "alpha" in LogisticRegression().get_params()
                   else {"C": self.C})
        model = LogisticRegression(**penalty, max_iter=1000).fit(
            np.vstack([z, z]), np.r_[np.ones(len(n)), np.zeros(len(n))],
            sample_weight=np.r_[y, n-y])
        self.columns_ = cols
        self.coef_ = pd.Series(model.coef_[0] / scale, index=cols, name="log_odds")
        self.intercept_ = float(model.intercept_[0] - _product(center, self.coef_.to_numpy()))
        self.center_ = pd.Series(center, index=cols)
        return self

    def predict(self, scenarios, *, baseline_pd=None, reference=None):
        """Return absolute cohort PD or shift a baseline relative to reference macro levels.

        Parameters
        ----------
        scenarios : pandas.DataFrame
            Macroeconomic predictor levels in fitted feature order, one row per scenario.
        baseline_pd : float or array-like, optional
            Starting probability to shift by the difference in macroeconomic log odds.
        reference : mapping, optional
            Macro levels corresponding to the baseline probability.

        Returns
        -------
        pandas.Series
            Point-in-time probabilities indexed by the supplied scenario rows.
        """
        check_is_fitted(self, "coef_")
        _check_columns(scenarios, self.columns_)
        x = scenarios[self.columns_].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError("Macro scenarios must be complete.")
        z = _product(x, self.coef_.to_numpy()) + self.intercept_
        if baseline_pd is None:
            if reference is not None:
                raise ValueError("A reference requires baseline_pd.")
        else:
            ref = self.center_ if reference is None else pd.Series(reference).reindex(self.columns_)
            if not np.isfinite(ref.to_numpy(float)).all():
                raise ValueError("Provide complete reference macro levels.")
            _, (delta, p) = _inputs(pd.Series(z, index=scenarios.index), baseline_pd)
            if ((p < 0) | (p > 1)).any():
                raise ValueError("Invalid baseline PD.")
            z = logit(p) + delta - (_product(ref.to_numpy(float), self.coef_.to_numpy()) + self.intercept_)
        return pd.Series(expit(z), index=scenarios.index, name="pit_pd")


def rating_pairs(data, *, id_col, date_col, rating_col, months=12, default_state=None):
    """Pair snapshots exactly N calendar months apart, with optional first-default absorption.

    The horizon must be observed. An intervening default is retained even after a cure.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    id_col : str
        Unique observation or entity key used to align records across tables.
    date_col : str
        Date associated with each record.
    rating_col : str
        Ordered or named rating recorded on each observation date.
    months : int, default=12
        Horizon in whole calendar months.
    default_state : scalar, optional
        Label of the absorbing default grade.

    Returns
    -------
    pandas.DataFrame
        Starting and ending grades for identifiers observed at the requested spacing.
    """
    _check_columns(data, [id_col, date_col, rating_col])
    if not isinstance(months, (int, np.integer)) or months <= 0:
        raise ValueError("Positive integer month spacing required.")
    dates = pd.to_datetime(data[date_col], errors="raise")
    frame = pd.DataFrame({"id": data[id_col].to_numpy(), "period": dates.dt.to_period("M").array,
                          "rating": data[rating_col].to_numpy(dtype=object)})
    if frame.isna().any().any() or frame.duplicated(["id", "period"]).any():
        raise ValueError("Require one complete snapshot per facility and calendar month.")
    frame = frame.sort_values("period")
    if default_state is not None:
        failed = frame.rating.eq(default_state).groupby(frame.id, sort=False).cummax()
        frame.loc[failed, "rating"] = default_state
    start = frame.rename(columns={"rating": "from_grade"})
    end = frame.rename(columns={"rating": "to_grade"})
    end["period"] = end.period - months
    return start.merge(end, on=["id", "period"], validate="one_to_one")


def transition_matrix(data, *, from_col, to_col, default_state, states=None, weight_col=None,
                      smoothing=0., empty="raise"):
    """Estimate a row-stochastic matrix from comparable one-period rating pairs.

    Use first-default data. Cures must be treated separately. With empty='identity',
    an unobserved starting grade is explicitly assumed to remain unchanged.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    from_col : str
        Rating at the start of the transition.
    to_col : str
        Rating at the end of the transition.
    default_state : scalar
        Label of the absorbing default grade.
    states : sequence, optional
        Complete ordered set of grades determining matrix row and column order.
    weight_col : str, optional
        Nonnegative weight attached to each observation.
    smoothing : float, default=0.0
        Pseudo-count added to avoid unstable estimates in sparse cells.
    empty : str, default='raise'
        Choose raise to reject an unobserved starting grade or identity to keep it unchanged.

    Returns
    -------
    pandas.DataFrame
        Conditional probabilities by starting grade in rows and destination in columns. Each row
        sums to one and default is absorbing.
    """
    fields = [from_col, to_col] + ([] if weight_col is None else [weight_col])
    _check_columns(data, fields)
    if empty not in ("identity", "raise") or not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("Invalid smoothing or empty-row policy.")
    start, end = data[from_col], data[to_col]
    if states is None:
        states = list(dict.fromkeys([*start, *end, default_state]))
    labels = pd.Index(states)
    if (labels.hasnans or not labels.is_unique or default_state not in labels
            or not start.isin(labels).all() or not end.isin(labels).all()):
        raise ValueError("Each observation must have a valid start and end grade.")
    if (start.eq(default_state) & ~end.eq(default_state)).any():
        raise ValueError("First default must be absorbing.")
    w = np.ones(len(data)) if weight_col is None else data[weight_col].to_numpy(float)
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be nonnegative with positive sum.")
    counts = np.zeros((len(labels), len(labels)))
    np.add.at(counts, (labels.get_indexer(start), labels.get_indexer(end)), w)
    observed = counts.sum(axis=1) > 0
    observed[labels.get_loc(default_state)] = False
    if empty == "raise" and (~observed).sum() > 1:
        raise ValueError("Unobserved initial rating encountered.")
    counts[observed] += smoothing
    counts[~observed] = np.eye(len(labels))[~observed]
    return pd.DataFrame(counts / counts.sum(axis=1, keepdims=True), index=labels, columns=labels)


@accelerated
def transition_pd(matrix, periods, *, default_state):
    """Cumulative first-default probabilities from one matrix or a dated sequence.

    Parameters
    ----------
    matrix : 2D array-like
        One row-stochastic transition matrix or one per period. Rows are starting grades.
    periods : int
        Number of successive migration periods over which to accumulate default probability.
    default_state : scalar
        Label of the absorbing default grade.

    Returns
    -------
    pandas.DataFrame
        Default probability by initial grade and forecast period from the successive transition
        products.

    Notes
    -----
    Read each row as an initial grade. The column at step k is the cumulative probability of
    reaching absorbing default through that step. Differences of adjacent columns give unconditional
    incremental default probabilities.
    """
    if not isinstance(periods, (int, np.integer)) or periods < 1:
        raise ValueError("Positive integer number of periods required.")
    matrices = [matrix] * periods if isinstance(matrix, pd.DataFrame) else list(matrix)
    if len(matrices) != periods or not isinstance(matrices[0], pd.DataFrame):
        raise ValueError("Provide one matrix or one per period.")
    labels = matrices[0].index
    if labels.hasnans or not labels.is_unique or default_state not in labels:
        raise ValueError("Require distinct rating states including default.")
    default = labels.get_loc(default_state)
    product = np.eye(len(labels))
    result = {}
    for step, table in enumerate(matrices, 1):
        if (not isinstance(table, pd.DataFrame) or not table.columns.is_unique
                or not table.index.is_unique or set(table.index) != set(labels)
                or set(table.columns) != set(labels)):
            raise ValueError("Every matrix must use the same states.")
        p = table.loc[labels, labels].to_numpy(float)
        if (not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(axis=1), 1., atol=1e-10, rtol=0.)
                or not np.array_equal(p[default], np.eye(len(labels))[default])):
            raise ValueError("Require stochastic rows and an absorbing default state.")
        product = _product(product, p)
        result[step] = np.clip(product[:, default], 0., 1.)
    return pd.DataFrame(result, index=labels)
