"""Group calibration and sequential prediction with delayed, explicitly supplied labels."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from .common import finite
from .leakage import aligned
from .uncertainty import SplitConformal, _vectors


class ConditionalConformal(BaseEstimator):
    """Mondrian split conformal intervals or sets within prespecified, mutually exclusive groups.

    Group coverage requires exchangeability within each group. Global fallback, if requested,
    carries no group-specific guarantee. Choose strata before inspecting calibration errors.

    Parameters
    ----------
    task : str, default='regression'
        Choose regression for response intervals or binary for sets of permissible class labels.
    coverage : float, default=0.9
        Target fraction of future observations covered by the prediction sets.
    min_group : int, default=20
        Minimum observations needed before reporting or fitting a separate group.
    fallback : str, default='raise'
        Choose raise for insufficient support or global to reuse the pooled calibration radius.

    Attributes
    ----------
    global_ : SplitConformal
        Pooled calibration rule used when the fallback policy permits it.
    radii_ : mapping
        Calibrated error tolerance by eligible group.
    support_ : object
        Calibration counts used to check subgroup eligibility.

    Notes
    -----
    Fit on predictions of cases excluded from model training. Group-level coverage relies on
    comparable calibration and scoring observations within each group. Using a pooled fallback
    weakens the interpretation for a small group. Check the fallback flag and support before
    reporting coverage.
    """
    def __init__(self,task="regression",coverage=.9,*,min_group=20,fallback="raise"):
        """Set minimum calibration support and an explicit 'raise' or 'global' fallback policy.

        Parameters
        ----------
        task : str, default='regression'
            Choose regression for response intervals or binary for sets of permissible class labels.
        coverage : float, default=0.9
            Target fraction of future observations covered by the prediction sets.
        min_group : int, default=20
            Minimum observations needed before reporting or fitting a separate group.
        fallback : str, default='raise'
            Choose raise for insufficient support or global to reuse the pooled calibration radius.
        """
        self.task,self.coverage,self.min_group,self.fallback = task,coverage,min_group,fallback

    def fit(self,observed,predicted,groups):
        """Learn a corrected quantile on each sufficiently populated calibration group.

        Parameters
        ----------
        observed : array-like
            Realized outcomes in the same order and units as the predictions.
        predicted : array-like
            Out-of-sample point estimates or probabilities of class 1.
        groups : array-like
            Group label of each observation, used to select the calibration radius.

        Returns
        -------
        ConditionalConformal
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        y,p = _vectors(observed,predicted)
        index = next((v.index for v in (observed,predicted,groups) if isinstance(v,pd.Series)),None)
        g = aligned(groups,index if index is not None else pd.RangeIndex(len(y)),"group")
        if g.isna().any() or self.fallback not in ("global","raise") or not isinstance(self.min_group,int) or self.min_group<1:
            raise ValueError("Check calibration groups and fallback policy.")
        self.global_ = SplitConformal(self.task,self.coverage).fit(y,p)
        self.radii_ = {}
        self.support_ = g.value_counts()
        for key,ix in g.groupby(g,observed=True).indices.items():
            if len(ix)>=self.min_group and (len(ix)+1)*self.coverage<=len(ix):
                self.radii_[key] = SplitConformal(self.task,self.coverage).fit(y[ix],p[ix]).radius_
        return self

    def predict(self,predicted,groups):
        """Return sets or intervals and explicitly flag each use of the pooled radius.

        Parameters
        ----------
        predicted : array-like
            Out-of-sample point estimates or probabilities of class 1.
        groups : array-like
            Group label of each observation, used to select the calibration radius.

        Returns
        -------
        pandas.DataFrame
            Regression intervals or binary label sets with the applied radius and pooled-fallback
            indicator.
        """
        check_is_fitted(self,"radii_")
        p = finite(predicted,1)
        ix = next((v.index for v in (predicted,groups) if isinstance(v,pd.Series)),pd.RangeIndex(len(p)))
        g = aligned(groups,ix,"group")
        radii = g.map(self.radii_).astype(float)
        fallback = radii.isna()
        if fallback.any() and self.fallback=="raise":
            raise ValueError("Unknown group or insufficient calibration support.")
        r = radii.fillna(self.global_.radius_).to_numpy()
        if self.task=="binary":
            if ((p<0)|(p>1)).any():
                raise ValueError("Use probabilities.")
            out = pd.DataFrame(dict(include_0=p<=r,include_1=1-p<=r),index=ix)
        else:
            out = pd.DataFrame(dict(lower=p-r,upper=p+r),index=ix)
        return out.assign(radius=r,fallback=fallback)

    def evaluate(self,observed,predicted,groups):
        """Report empirical coverage, fallback share and mean set size or width on independent data.

        Parameters
        ----------
        observed : array-like
            Realized outcomes in the same order and units as the predictions.
        predicted : array-like
            Out-of-sample point estimates or probabilities of class 1.
        groups : array-like
            Group label of each observation, used to select the calibration radius.

        Returns
        -------
        pandas.DataFrame
            Held-out group sizes and observed coverage. Compare each fraction with the requested
            coverage and its sample support.
        """
        y,p = _vectors(observed,predicted)
        out = self.predict(predicted,groups)
        if isinstance(groups,pd.Series):
            aligned(observed,out.index,"outcome")
        if self.task=="binary" and not np.isin(y,[0,1]).all():
            raise ValueError("Binary labels required.")
        size = (out.include_0.astype(int)+out.include_1.astype(int) if self.task=="binary" else 2*out.radius)
        detail = pd.DataFrame(dict(group=np.asarray(groups),size=size,covered=abs(y-p)<=out.radius,
                                   fallback=out.fallback))
        return detail.groupby("group",dropna=False).agg(n=("covered","size"),empirical=("covered","mean"),
                    mean_size=("size","mean"),fallback=("fallback","mean")).assign(nominal=self.coverage)


class AdaptiveConformal(BaseEstimator):
    """Online adaptive conformal inference with a trailing calibration window.

    Save the radius at prediction time. Supply that radius to update only once the
    corresponding outcome has matured. An infinite radius covers every outcome and
    a negative radius represents the empty set at the two extremes of the controller.

    Parameters
    ----------
    task : str, default='regression'
        Choose regression for response intervals or binary for sets of permissible class labels.
    coverage : float, default=0.9
        Target fraction of future observations covered by the prediction sets.
    step : float, default=0.01
        Learning rate controlling the update after each realized coverage error.
    window : int, default=200
        Number of recent observations retained for the calculation.

    Attributes
    ----------
    scores_ : array-like
        Recent nonconformity scores used to set the next prediction radius.
    alpha_ : float
        Current adaptive miscoverage level before the next update.
    history_ : list
        Sequential error and coverage updates in observation order.
    """
    def __init__(self,task="regression",coverage=.9,*,step=.01,window=200):
        """Set desired coverage, positive adaptation gain and maximum number of past scores.

        Parameters
        ----------
        task : str, default='regression'
            Choose regression for response intervals or binary for sets of permissible class labels.
        coverage : float, default=0.9
            Target fraction of future observations covered by the prediction sets.
        step : float, default=0.01
            Learning rate controlling the update after each realized coverage error.
        window : int, default=200
            Number of recent observations retained for the calculation.
        """
        self.task,self.coverage,self.step,self.window = task,coverage,step,window

    def fit(self,observed,predicted):
        """Initialize from a chronologically ordered calibration sample ending before prediction.

        Parameters
        ----------
        observed : array-like
            Realized outcomes in the same order and units as the predictions.
        predicted : array-like
            Out-of-sample point estimates or probabilities of class 1.

        Returns
        -------
        AdaptiveConformal
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        y,p = _vectors(observed,predicted)
        if not isinstance(self.window,int) or self.window<2 or not 0<self.step<=1:
            raise ValueError("Check adaptation step and window.")
        SplitConformal(self.task,self.coverage).fit(y[-self.window:],p[-self.window:])
        self.scores_ = abs(y-p)[-self.window:].tolist()
        self.alpha_ = 1-self.coverage
        self.history_ = []
        return self

    def predict(self,predicted):
        """Issue intervals with a frozen radius, leaving the online state unchanged.

        Parameters
        ----------
        predicted : array-like
            Out-of-sample point estimates or probabilities of class 1.

        Returns
        -------
        pandas.DataFrame
            Prediction sets using the current error tolerance before the next observed outcome is
            incorporated.
        """
        check_is_fitted(self,"scores_")
        k = int(np.ceil((len(self.scores_)+1)*(1-self.alpha_)))
        radius = (-np.inf if k<=0 else np.inf if k>len(self.scores_) else
                  float(np.partition(self.scores_,k-1)[k-1]))
        frozen = SplitConformal(self.task,self.coverage)
        frozen.radius_ = radius
        return frozen.predict(predicted).assign(radius=radius,alpha=self.alpha_)

    def update(self,observed,predicted,*,radius):
        """Update with one matured outcome using the originally issued radius and prediction.

        Parameters
        ----------
        observed : array-like
            Realized outcomes in the same order and units as the predictions.
        predicted : array-like
            Out-of-sample point estimates or probabilities of class 1.
        radius : float
            Radius used when issuing the prediction, before observing the outcome.

        Returns
        -------
        AdaptiveConformal
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        check_is_fitted(self,"scores_")
        if (not np.isfinite([observed,predicted]).all() or np.isnan(radius) or
                self.task=="binary" and (observed not in (0,1) or not 0<=predicted<=1)):
            raise ValueError("Invalid observed outcome, forecast or issued radius.")
        score = abs(observed-predicted)
        miss = int(score>radius)
        self.alpha_ += self.step*((1-self.coverage)-miss)
        self.scores_ = (self.scores_+[score])[-self.window:]
        self.history_.append(dict(score=score,radius=radius,miss=miss,alpha=self.alpha_))
        return self
