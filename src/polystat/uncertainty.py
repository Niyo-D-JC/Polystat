"""Resampling, Bayesian rate intervals and split conformal uncertainty."""
from .acceleration.runtime import accelerated
from .progress import track
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.base import clone

from .common import DEFAULT_RANDOM_STATE, finite


def _vectors(*arrays):
    """Convert aligned observations to equal-length finite numeric vectors and reject inconsistent
    pandas indices.

    Parameters
    ----------
    *arrays : sequence
        Aligned input arrays resampled with the same row positions.
    """
    idx = [a.index for a in arrays if isinstance(a, pd.Series)]
    if not arrays or any(not idx[0].equals(i) for i in idx):
        raise ValueError("Provide aligned observations.")
    values = [finite(a, 1) for a in arrays]
    if len({len(v) for v in values}) != 1 or not len(values[0]):
        raise ValueError("Equal nonzero lengths required.")
    return values


def _indices(n, rng, clusters, block_size, periods=None):
    """Build a seeded index sampler for independent rows, intact groups or contiguous moving blocks.

    Parameters
    ----------
    n : int
        Number of observations.
    rng : numpy.random.Generator
        Random stream advanced by this operation.
    clusters : array-like
        One sampling-unit label per row. Resample all rows of a unit together to retain dependence.
    block_size : int
        Length of contiguous blocks sampled together to preserve local time dependence.
    periods : array-like, optional
        Ordered time labels paired with observations for block resampling.
    """
    if periods is not None:
        if (len(periods)!=n or pd.isna(periods).any() or block_size is None or clusters is not None):
            raise ValueError("Choose complete periods with a block length, or clusters.")
        times = pd.Series(periods).reset_index(drop=True)
        parts = list(times.groupby(times,sort=True,observed=True).indices.values())
        draw = _indices(len(parts),rng,None,block_size)
        return lambda: np.concatenate([parts[j] for j in draw()])
    if clusters is not None:
        if block_size is not None or len(clusters) != n or pd.isna(clusters).any():
            raise ValueError("Select complete clusters or a block length.")
        groups = list(pd.Series(range(n)).groupby(np.asarray(clusters), sort=False).indices.values())
        if len(groups) < 2:
            raise ValueError("At least two independent units required.")
        return lambda: np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
    if block_size is None:
        return lambda: rng.integers(n, size=n)
    if not isinstance(block_size, int) or not 1 <= block_size < n:
        raise ValueError("Block length must lie between one and n-1.")
    # Moving blocks preserve the order within each sampled run.
    def draw():
        """Sample enough overlapping blocks to reconstruct the original length and trim the final
        block.
        """
        starts = rng.integers(n-block_size+1, size=(int(np.ceil(n/block_size)), 1))
        return (starts+np.arange(block_size)).ravel()[:n]
    return draw


@dataclass
class BootstrapResult:
    """Store bootstrap estimates, interval limits, standard errors and individual resampled
    statistics.

    Attributes
    ----------
    summary : pandas.DataFrame
        Aggregate results across observations.
    samples : pandas.DataFrame
        Replicate estimates used to derive intervals and assess stability.
    """
    summary: pd.DataFrame
    samples: pd.DataFrame


@accelerated
def bootstrap_interval(statistic, *arrays, n_resamples=500, confidence=.95, clusters=None,
                       block_size=None, periods=None, random_state=DEFAULT_RANDOM_STATE):
    """Paired percentile bootstrap. With periods, block_size counts ordered dates instead of rows.

    Parameters
    ----------
    statistic : callable
        Function returning comparable numerical estimates for each resampled set of inputs.
    *arrays : sequence
        Aligned input arrays resampled with the same row positions.
    n_resamples : int, default=500
        Number of joint resamples, at least 20. Increase this count to stabilize tail percentiles.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    clusters : array-like, optional
        One sampling-unit label per row. Resample all rows of a unit together to retain dependence.
    block_size : int, optional
        Length of contiguous blocks sampled together to preserve local time dependence.
    periods : array-like, optional
        Ordered time labels paired with observations for block resampling.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    BootstrapResult
        Point estimates and uncertainty limits in summary, with replicate estimates in samples for
        inspecting the empirical distribution.

    Notes
    -----
    Resample one aligned index for all arrays so differences remain paired. Select clusters for
    repeated records of a person or facility and temporal blocks for serial dependence. A percentile
    interval for fixed predictions excludes uncertainty from training unless the statistic itself
    repeats the fit.
    """
    vectors = _vectors(*arrays)
    if not 0 < confidence < 1 or not isinstance(n_resamples, int) or n_resamples < 20:
        raise ValueError("Check confidence and use at least 20 resamples.")
    if any(isinstance(k,pd.Series) and isinstance(v,pd.Series) and not k.index.equals(v.index)
           for v in arrays for k in (clusters,periods)):
        raise ValueError("Cluster and period labels must be aligned.")
    sample = _indices(len(vectors[0]), np.random.default_rng(random_state), clusters, block_size,periods)

    def evaluate(ix):
        """Evaluate a scalar or named statistic on the same resampled positions across all paired
        vectors.

        Parameters
        ----------
        ix : array-like
            Row positions selected with replacement.
        """
        res = statistic(*(v[ix] for v in vectors))
        return pd.Series({"value": res} if np.isscalar(res) else res, dtype=float)

    point = evaluate(slice(None))
    draws = pd.DataFrame([evaluate(sample()) for _ in track(range(n_resamples), "Bootstrap")]).replace([np.inf, -np.inf], np.nan)
    if not draws.columns.equals(point.index):
        raise ValueError("Inconsistent bootstrap output names.")
    tail = (1-confidence)/2
    table = pd.DataFrame(dict(estimate=point, lower=draws.quantile(tail), upper=draws.quantile(1-tail),
                              se=draws.std(), valid=draws.count(), draws=n_resamples))
    table.loc[table.valid < 2, ["lower", "upper"]] = np.nan
    return BootstrapResult(table, draws)


@accelerated
def refit_uncertainty(estimator, X, y, evaluation, *, n_resamples=100, confidence=.95,
                      clusters=None, block_size=None, periods=None, probability=False, random_state=DEFAULT_RANDOM_STATE):
    """Re-estimate an entire estimator/pipeline per draw, predict on fixed independent rows.

    Parameters
    ----------
    estimator : estimator
        Estimator implementing the fitting and prediction interface required by the study.
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    evaluation : pandas.DataFrame
        Fixed scoring population used for every replication.
    n_resamples : int, default=100
        Number of bootstrap samples drawn with replacement.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    clusters : array-like, optional
        One sampling-unit label per row. Resample all rows of a unit together to retain dependence.
    block_size : int, optional
        Length of contiguous blocks sampled together to preserve local time dependence.
    periods : array-like, optional
        Ordered time labels paired with observations for block resampling.
    probability : bool, default=False
        Use class probabilities in place of point predictions for each refitted estimator.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    pandas.DataFrame
        Estimate and bootstrap limits for each evaluation case across refitted models. This measures
        fitting variability, excluding new outcome noise.
    """
    if (len(X) != len(y) or not 0 < confidence < 1 or n_resamples < 20 or not len(evaluation)
            or any(isinstance(v, (pd.Series, pd.DataFrame)) and not v.index.equals(X.index)
                   for v in (y, clusters, periods))):
        raise ValueError("Check training alignment, draws and confidence.")
    sample = _indices(len(y), np.random.default_rng(random_state), clusters, block_size,periods)
    target = np.asarray(y)
    if probability and (target.ndim != 1 or set(target) != {0, 1}):
        raise ValueError("Probability intervals require binary labels.")
    def predict(ix):
        """Fit a fresh clone on resampled training observations and predict the fixed evaluation
        matrix.

        Parameters
        ----------
        ix : array-like
            Row positions selected with replacement.
        """
        model = clone(estimator).fit(X.iloc[ix], target[ix])
        return finite(model.predict_proba(evaluation)[:, 1] if probability else model.predict(evaluation), 1)
    point = predict(slice(None))
    rows = []
    for _ in track(range(n_resamples), "Réajustements bootstrap"):
        ix = sample()
        if not probability or len(np.unique(target[ix])) == 2:
            rows.append(predict(ix))
    if len(rows) < 2:
        raise ValueError("Insufficient valid refits.")
    tail = (1-confidence)/2
    lower, upper = np.quantile(rows, [tail, 1-tail], axis=0)
    return pd.DataFrame(dict(estimate=point, lower=lower, upper=upper, valid=len(rows),
                             draws=n_resamples), index=evaluation.index)


def bayesian_rate(events, total, *, prior=(.5, .5), confidence=.95):
    """Equal-tailed posterior credible interval for a binomial rate.

    Parameters
    ----------
    events : int
        Count of observed successes out of total trials.
    total : int
        Total number of binary trials, including successes.
    prior : pair, default=(0.5, 0.5)
        Positive Beta prior shape parameters for successes and failures respectively.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.

    Returns
    -------
    pandas.Series
        Posterior mean, interval bounds and updated Beta shape parameters for the event rate.
    """
    if (not all(isinstance(v, (int, np.integer)) for v in (events, total)) or not 0 <= events <= total
            or len(prior) != 2 or not np.isfinite(prior).all() or min(prior) <= 0 or not 0 < confidence < 1):
        raise ValueError("Check binomial counts, confidence and positive beta prior.")
    a, b = prior[0]+events, prior[1]+total-events
    lo, hi = beta.interval(confidence, a, b)
    return pd.Series(dict(mean=a/(a+b), lower=lo, upper=hi, alpha=a, beta=b, total=total))


class SplitConformal:
    """Calibrate on independent held-out predictions. Binary sets may be empty.

    Parameters
    ----------
    task : str, default='regression'
        Choose regression for response intervals or binary for sets of permissible class labels.
    coverage : float, default=0.9
        Target fraction of future observations covered by the prediction sets.

    Attributes
    ----------
    radius_ : float
        Calibrated nonconformity threshold used to construct prediction sets.
    n_ : int
        Calibration sample size determining the finite-sample quantile.
    """
    def __init__(self, task="regression", coverage=.9):
        """Choose regression intervals or binary prediction sets and their desired marginal coverage.

        Parameters
        ----------
        task : str, default='regression'
            Choose regression for response intervals or binary for sets of permissible class labels.
        coverage : float, default=0.9
            Target fraction of future observations covered by the prediction sets.
        """
        self.task, self.coverage = task, coverage

    def fit(self, observed, predicted):
        """Compute the finite-sample corrected residual quantile on independent calibration scores.
        Raise when the sample cannot resolve the requested coverage.

        Parameters
        ----------
        observed : array-like
            Realized outcomes in the same order and units as the predictions.
        predicted : array-like
            Out-of-sample point estimates or probabilities of class 1.

        Returns
        -------
        SplitConformal
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        y, p = _vectors(observed, predicted)
        if self.task not in ("regression", "binary") or not 0 < self.coverage < 1:
            raise ValueError("Unknown task or invalid coverage.")
        if self.task == "binary" and (not np.isin(y, [0, 1]).all() or ((p < 0) | (p > 1)).any()):
            raise ValueError("Use binary labels and probabilities.")
        k = int(np.ceil((len(y)+1)*self.coverage))
        if k > len(y):
            raise ValueError("Too few calibration rows for this coverage.")
        self.radius_ = float(np.partition(np.abs(y-p), k-1)[k-1])
        self.n_ = len(y)
        return self

    def predict(self, predicted):
        """Return symmetric numeric bounds or inclusion flags for binary classes, preserving the
        supplied Series index.

        Parameters
        ----------
        predicted : array-like
            Out-of-sample point estimates or probabilities of class 1.

        Returns
        -------
        pandas.DataFrame
            Response intervals or inclusion flags for binary classes. Nominal coverage is marginal
            under exchangeability.
        """
        p = finite(predicted, 1)
        ix = predicted.index if isinstance(predicted, pd.Series) else None
        r = self.radius_
        if self.task == "binary":
            if ((p < 0) | (p > 1)).any():
                raise ValueError("Probabilities required.")
            return pd.DataFrame(dict(include_0=p <= r, include_1=1-p <= r), index=ix)
        return pd.DataFrame(dict(lower=p-r, upper=p+r), index=ix)

    def evaluate(self, observed, predicted):
        """Measure empirical coverage and average interval width or prediction set size on labeled
        independent rows.

        Parameters
        ----------
        observed : array-like
            Realized outcomes in the same order and units as the predictions.
        predicted : array-like
            Out-of-sample point estimates or probabilities of class 1.

        Returns
        -------
        pandas.Series
            Empirical coverage and nominal target with interval or set size diagnostics on a fresh
            sample.
        """
        y, p = _vectors(observed, predicted)
        intervals = self.predict(p)
        if self.task == "binary" and not np.isin(y, [0, 1]).all():
            raise ValueError("Binary labels required.")
        size = intervals.sum(axis=1).mean() if self.task == "binary" else 2*self.radius_
        return pd.Series(dict(n=len(p), nominal=self.coverage, empirical=np.mean(np.abs(y-p) <= self.radius_),
                              mean_size=size))
