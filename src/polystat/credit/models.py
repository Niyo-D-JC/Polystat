"""Estimators for single-horizon default, conditional loss, conversion and exposure."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.utils.validation import check_is_fitted

from ..common import DEFAULT_RANDOM_STATE, binary, finite
from ..features import RobustPreprocessor
from ..discretization.design import BinnedDesign, contrast_table
from ..scorecard import Scorecard, binary_metrics
from .exposure import _inputs
from .discrimination import somers_d


def _check_data(X, y=None, columns=None, *, fitting=False):
    """Validate a predictor DataFrame and its response alignment or compatibility with a previously
    fitted schema.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("Provide a nonempty feature DataFrame with unique columns.")
    if columns is not None and not set(columns).issubset(X):
        raise ValueError(f"Missing predictors: {set(columns).difference(X)}")
    if y is not None:
        if isinstance(y, pd.Series) and not y.index.equals(X.index):
            raise ValueError("Target index must match X in the same order.")
        if (fitting and isinstance(y,pd.Series) and y.name in X
                and X[y.name].astype(object).equals(y.astype(object))):
            raise ValueError("Retirer la colonne cible des covariables.")
        if len(finite(y, 1)) != len(X):
            raise ValueError("One target per row required.")


def credit_metrics(observed, predicted, *, weights=None):
    """Weighted error, out-of-sample R² and D(predicted | observed)."""
    if np.shape(observed) != np.shape(predicted):
        raise ValueError("Provide one prediction per observation.")
    _, (y, p, w) = _inputs(observed, predicted, 1. if weights is None else weights)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be nonnegative with positive sum.")
    error = p - y
    variance = np.average((y - np.average(y, weights=w))**2, weights=w)
    mse = np.average(error ** 2, weights=w)
    rank = somers_d(np.atleast_1d(y), np.atleast_1d(p), weights=np.atleast_1d(w))
    return {"n": y.size, "observed": np.average(y, weights=w),
            "predicted": np.average(p, weights=w), "bias": np.average(error, weights=w),
            "mae": np.average(abs(error), weights=w),
            "rmse": np.sqrt(mse), "r2": 1 - mse / variance if variance > 0 and np.ptp(y[w > 0]) else np.nan,
            "somers_d": rank, "concordance": (1 + rank) / 2}


class PDModel(BaseEstimator):
    """Logistic, WoE scorecard or forest PD with training-only bins and optional held-out calibration.

    discretization=True bins all columns. Pass a method, a Discretizer or
    a configuration with columns and per_column to control the partition.
    False retains continuous preprocessing for logit and forest.
    """
    def __init__(self, method="logit", *, random_state=DEFAULT_RANDOM_STATE, discretization=True):
        """Choose a default probability estimator and seed. Calibration is learned separately on an
        independent sample.
        """
        self.method = method
        self.random_state = random_state
        self.discretization = discretization

    def fit(self, X, y):
        """Learn preprocessing and a probability-of-default model on aligned predictors and binary
        outcomes containing both classes. Reset previous calibration and return self.
        """
        _check_data(X, y, fitting=True)
        labels = binary(y)
        from ..leakage import leakage_audit
        audit = leakage_audit(X, labels)
        if audit.blocked.any():
            raise ValueError(f"Vérifier la disponibilité des variables {list(audit.index[audit.blocked])}.")
        if self.method == "scorecard":
            self.pre_ = None
            self.model_ = Scorecard(random_state=self.random_state,discretization=self.discretization).fit(X,labels)
            self.discretizer_ = self.model_.discretizer_
        else:
            if self.method == "logit":
                model = LogisticRegression(max_iter=1000, random_state=self.random_state)
            elif self.method == "forest":
                leaf = 8 if self.discretization is False else min(8,max(1,len(X)//40))
                model = RandomForestClassifier(n_estimators=150, min_samples_leaf=leaf,
                                               random_state=self.random_state)
            else:
                raise ValueError("Use logit, scorecard or forest for PD.")
            self.pre_ = (RobustPreprocessor(gaussian=False) if self.discretization is False else
                         BinnedDesign("pd",self.discretization,random_state=self.random_state))
            self.model_ = model.fit(self.pre_.fit_transform(X,labels), labels)
            self.discretizer_ = getattr(self.pre_,"discretizer_",None)
        self.columns_ = list(X)
        self.calibration_ = None
        self.classes_ = np.array([0, 1])
        return self

    def contrasts(self):
        """Return log-odds and odds ratios versus each reference before external calibration."""
        check_is_fitted(self,"columns_")
        if self.method == "scorecard":
            return self.model_.contrasts()
        return contrast_table(self.pre_,self.model_,True)

    def _raw(self, X):
        """Return the fitted model's uncalibrated probability of class one after checking predictor
        compatibility.
        """
        check_is_fitted(self, "columns_")
        _check_data(X, columns=self.columns_)
        Z = X if self.pre_ is None else self.pre_.transform(X)
        return self.model_.predict_proba(Z)[:, 1]

    @staticmethod
    def _log_odds(p):
        """Clip probabilities away from zero and one before converting to log odds."""
        return logit(np.clip(p, 1e-10, 1 - 1e-10))

    def calibrate(self, X, y, method="intercept"):
        """Use an independent calibration set, distinct from training and final evaluation."""
        _check_data(X, y)
        labels = binary(y)
        raw = self._raw(X)
        if method == "intercept":
            odds = self._log_odds(raw)
            self.calibration_ = brentq(lambda b: expit(odds + b).mean() - labels.mean(), -80, 80)
        elif method == "isotonic":
            self.calibration_ = IsotonicRegression(out_of_bounds="clip").fit(raw, labels)
        else:
            raise ValueError("Use intercept or isotonic calibration.")
        return self

    def predict(self, X):
        """Estimate probability of default per input row, applying the independent calibration when
        available.
        """
        raw = self._raw(X)
        if self.calibration_ is None:
            return raw
        if isinstance(self.calibration_, IsotonicRegression):
            return self.calibration_.predict(raw)
        return expit(self._log_odds(raw) + self.calibration_)

    predict_pd = predict

    def predict_proba(self, X):
        """Return two probability columns ordered as nondefault and default, summing to one per row."""
        p = self.predict(X)
        return np.column_stack((1 - p, p))

    def evaluate(self, X, y):
        """Evaluate discrimination and probability accuracy on aligned held-out default indicators."""
        _check_data(X, y)
        return binary_metrics(y, self.predict(X))


class _ConditionalModel(BaseEstimator):
    """Fit on observed defaults only. Fractional logit accepts targets including 0 and 1."""
    def __init__(self, method="forest", *, random_state=DEFAULT_RANDOM_STATE, discretization=True):
        """Configure the regression family and random seed for conditional loss, conversion or
        exposure estimation. Set discretization to False, a method, a
        Discretizer or a mapping of global and per-variable options.
        """
        self.method = method
        self.random_state = random_state
        self.discretization = discretization

    def fit(self, X, y):
        """Learn the conditional parameter from finite outcomes and aligned predictors. Store a
        constant predictor when the eligible outcome is constant.
        """
        _check_data(X, y, fitting=True)
        target = finite(y, 1)
        if self.method not in ("fractional", "ridge", "forest"):
            raise ValueError("Use fractional, ridge or forest.")
        if self.method == "fractional" and (isinstance(self, EADModel) or
                                            ((target < 0) | (target > 1)).any()):
            raise ValueError("Fractional logit requires LGD or CCF observations in [0, 1].")
        if isinstance(self, EADModel) and (target < 0).any():
            raise ValueError("EAD cannot be negative.")
        self.columns_ = list(X)
        self.constant_ = float(target[0]) if np.ptp(target) == 0 else None
        parameter = "ead" if isinstance(self,EADModel) else "lgd" if isinstance(self,LGDModel) else "ccf"
        self.discretizer_ = None
        self.pre_ = None
        if self.discretization is not False:
            self.pre_ = BinnedDesign(parameter,self.discretization,random_state=self.random_state).fit(X,target)
            self.discretizer_ = self.pre_.discretizer_
        if self.constant_ is not None:
            self.model_ = None
            return self
        if self.pre_ is None:
            self.pre_ = RobustPreprocessor(gaussian=False, quantiles=(0., 1.)).fit(X)
        Z = self.pre_.transform(X)
        if self.method == "fractional":
            # The weighted binary likelihood equals the fractional logit objective.
            n = len(target)
            self.model_ = LogisticRegression(max_iter=1000, random_state=self.random_state)
            stack = pd.concat([Z,Z],ignore_index=True) if isinstance(Z,pd.DataFrame) else np.vstack([Z,Z])
            self.model_.fit(stack, np.r_[np.ones(n), np.zeros(n)],
                            sample_weight=np.r_[target, 1 - target])
        elif self.method == "ridge":
            self.model_ = Ridge(alpha=1.).fit(Z, target)
        else:
            # A fixed leaf size can exceed every indicator's support on small default cohorts.
            leaf = 5 if self.discretization is False else min(5,max(1,len(X)//40))
            self.model_ = RandomForestRegressor(n_estimators=150, min_samples_leaf=leaf,
                                                random_state=self.random_state).fit(Z, target)
        return self

    def contrasts(self):
        """Return conditional differences before clipping, or log-odds contrasts for fractional logit."""
        check_is_fitted(self,"columns_")
        return contrast_table(self.pre_,self.model_,self.method == "fractional")

    def predict(self, X):
        """Apply fitted preprocessing and regression to compatible new cases, restoring the
        parameter's output scale.
        """
        check_is_fitted(self, "columns_")
        _check_data(X, columns=self.columns_)
        if self.constant_ is not None:
            values = np.full(len(X), self.constant_)
        else:
            Z = self.pre_.transform(X)
            values = (self.model_.predict_proba(Z)[:, 1] if self.method == "fractional"
                      else self.model_.predict(Z))
        return np.maximum(values, 0.) if isinstance(self, (LGDModel, EADModel)) else values

    def evaluate(self, X, y, *, weights=None):
        """Compare observed and fitted conditional amounts or rates, optionally weighting aligned
        cases by exposure.
        """
        _check_data(X, y)
        if isinstance(weights, pd.Series) and not weights.index.equals(X.index):
            raise ValueError("Weights must align with X.")
        return credit_metrics(y, self.predict(X), weights=weights)


class LGDModel(_ConditionalModel):
    """Conditional loss rate. Preserve raw training data and floor predictions at zero."""


class CCFModel(_ConditionalModel):
    """Conditional conversion factor. Ridge and forest allow observations outside [0, 1]."""


class EADModel(_ConditionalModel):
    """Direct nonnegative exposure estimate in currency units, using ridge or forest."""
