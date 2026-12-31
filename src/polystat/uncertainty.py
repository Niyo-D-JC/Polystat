"""Resampling, Bayesian rate intervals and split conformal uncertainty."""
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
    """
    idx = [a.index for a in arrays if isinstance(a, pd.Series)]
    if not arrays or any(not idx[0].equals(i) for i in idx):
        raise ValueError("Provide aligned observations.")
    values = [finite(a, 1) for a in arrays]
    if len({len(v) for v in values}) != 1 or not len(values[0]):
        raise ValueError("Equal nonzero lengths required.")
    return values


def _indices(n, rng, clusters, block_size, periods=None):
    """Build a seeded index sampler for independent rows, intact groups or contiguous moving blocks."""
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
    """
    summary: pd.DataFrame
    samples: pd.DataFrame


def bootstrap_interval(statistic, *arrays, n_resamples=500, confidence=.95, clusters=None,
                       block_size=None, periods=None, random_state=DEFAULT_RANDOM_STATE):
    """Paired percentile bootstrap. With periods, block_size counts ordered dates instead of rows."""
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


def refit_uncertainty(estimator, X, y, evaluation, *, n_resamples=100, confidence=.95,
                      clusters=None, block_size=None, periods=None, probability=False, random_state=DEFAULT_RANDOM_STATE):
    """Re-estimate an entire estimator/pipeline per draw, predict on fixed independent rows."""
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
    """Equal-tailed posterior credible interval for a binomial rate."""
    if (not all(isinstance(v, (int, np.integer)) for v in (events, total)) or not 0 <= events <= total
            or len(prior) != 2 or not np.isfinite(prior).all() or min(prior) <= 0 or not 0 < confidence < 1):
        raise ValueError("Check binomial counts, confidence and positive beta prior.")
    a, b = prior[0]+events, prior[1]+total-events
    lo, hi = beta.interval(confidence, a, b)
    return pd.Series(dict(mean=a/(a+b), lower=lo, upper=hi, alpha=a, beta=b, total=total))


class SplitConformal:
    """Calibrate on independent held-out predictions. Binary sets may be empty."""
    def __init__(self, task="regression", coverage=.9):
        """Choose regression intervals or binary prediction sets and their desired marginal coverage."""
        self.task, self.coverage = task, coverage

    def fit(self, observed, predicted):
        """Compute the finite-sample corrected residual quantile on independent calibration scores.
        Raise when the sample cannot resolve the requested coverage.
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
        """
        y, p = _vectors(observed, predicted)
        intervals = self.predict(p)
        if self.task == "binary" and not np.isin(y, [0, 1]).all():
            raise ValueError("Binary labels required.")
        size = intervals.sum(axis=1).mean() if self.task == "binary" else 2*self.radius_
        return pd.Series(dict(n=len(p), nominal=self.coverage, empirical=np.mean(np.abs(y-p) <= self.radius_),
                              mean_size=size))
