"""Censor-aware pair ranking, weighted Cox, kernels, discrete hazards and stability."""
from .acceleration.kernels import product as _product
from .acceleration.kernels import rank_plan, rank_score
from .acceleration.runtime import accelerated
from .progress import track
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from scipy.spatial.distance import cdist
from scipy.stats import norm
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor
from .common import DEFAULT_RANDOM_STATE,finite,survival_target,rng,StatisticalSummary
from .features import RobustPreprocessor

class ComparablePairs:
    """Event before later time or tied time with censoring. Exact scores, bounded sampled fit pairs.

    Parameters
    ----------
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    """
    def __init__(self,y):
        """Validate two-column follow-up and event indicators and prepare the ordering used for
        concordance calculations.

        Parameters
        ----------
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).
        """
        self.t,self.e=survival_target(y); self.n=len(self.t); self.events=np.flatnonzero(self.e)
    def after(self,i):
        """Return indices with longer follow-up or same-time censoring relative to event observation
        i.

        Parameters
        ----------
        i : int
            Position of the subject defining the comparison time.

        Returns
        -------
        array-like
            Indices comparable with the selected observed event under the follow-up tie convention.
        """
        return np.flatnonzero((self.t>self.t[i])|((self.t==self.t[i])&~self.e))
    @accelerated
    def score(self,risk,weights=None):
        """Compute the weighted fraction of comparable pairs ranked correctly. Earlier observed
        events require higher risk and equal risks receive half credit.

        Parameters
        ----------
        risk : array-like
            One risk score per subject. Higher scores predict earlier events.
        weights : array-like, optional
            Nonnegative observation weights. Larger values give an observation more influence.

        Returns
        -------
        float
            Fraction of comparable pairs ranked correctly, with half credit for tied scores. NaN
            indicates no usable pair.
        """
        r=finite(risk,1); w=np.ones(self.n) if weights is None else finite(weights,1)
        if len(r)!=self.n or len(w)!=self.n or (w<0).any(): raise ValueError("Invalid prediction/weights.")
        return rank_score(rank_plan(-self.t, r, self.e), w)

    def pairs(self,max_pairs=250000,random_state=DEFAULT_RANDOM_STATE):
        """Enumerate or reproducibly sample comparable event pairs up to the requested maximum.

        Parameters
        ----------
        max_pairs : int, default=250000
            Cap on comparable pairs sampled for ranking.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.

        Returns
        -------
        tuple
            Paired row indices, earlier event first, optionally sampled up to the requested cap.
        """
        if max_pairs<1: raise ValueError("max_pairs must be positive.")
        # Each eligible risk set is a suffix when events precede censors at equal times.
        ts=np.sort(self.t); cens=np.sort(self.t[~self.e]); ev_t=self.t[self.events]
        sizes=(self.n-np.searchsorted(ts,ev_t,"right")+np.searchsorted(cens,ev_t,"right")-np.searchsorted(cens,ev_t,"left")).astype(np.int64)
        total=int(sizes.sum())
        if not total: raise ValueError("No comparable pairs.")
        selected = (np.arange(total) if total <= max_pairs else
                    np.sort(rng(random_state).choice(total,max_pairs,replace=False)))
        cumulative = np.cumsum(sizes)
        rows = np.searchsorted(cumulative,selected,side="right")
        # Select the kth original row in each suffix. Stable binary partitions preserve
        # the previous pair order and seeded samples in O((n + selected) log n) time.
        kth = selected-(cumulative[rows]-sizes[rows])
        order = np.lexsort((~self.e, self.t))
        lo = self.n-sizes[rows]
        hi = np.full_like(lo, self.n)
        for bit in range((self.n-1).bit_length()-1,-1,-1):
            low = (order & (1 << bit)) == 0
            prefix = np.r_[0,np.cumsum(low)]
            below = prefix[hi]-prefix[lo]
            take_high = kth >= below
            kth -= np.where(take_high,below,0)
            lo = np.where(take_high, prefix[-1]+lo-prefix[lo], prefix[lo])
            hi = np.where(take_high, prefix[-1]+hi-prefix[hi], prefix[hi])
            order = np.concatenate((order[low],order[~low]))
        return self.events[rows],order[lo]

@accelerated
def concordance(y,risk):
    """Return Harrell-style concordance for positive durations and binary event flags. Larger risks
    predict earlier events.

    Parameters
    ----------
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    risk : array-like
        One risk score per subject. Higher scores predict earlier events.

    Returns
    -------
    float
        Fraction of comparable pairs ranked correctly, with half credit for tied scores. NaN
        indicates no usable pair.
    """
    return ComparablePairs(y).score(risk)
@accelerated
def stratified_concordance(y,risk,domain,return_details=False):
    """Compute concordance within domains and average valid strata equally. Request details to
    inspect individual domain scores.

    Parameters
    ----------
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    risk : array-like
        One risk score per subject. Higher scores predict earlier events.
    domain : array-like
        Population identifier per subject. Compare subjects only within the same population.
    return_details : bool, default=False
        Include domain-specific counts and concordances with the pooled estimate.

    Returns
    -------
    object
        Mean of estimable within-domain concordances, or the per-domain results when requested.
    """
    a=np.asarray(y); r=finite(risk,1); d=pd.Series(domain).astype("string").fillna("<MISSING>").to_numpy()
    values={str(g):concordance(a[d==g],r[d==g]) for g in np.unique(d)}
    valid=[v for v in values.values() if np.isfinite(v)]
    return values if return_details else float(np.mean(valid)) if valid else np.nan

def censor_ipcw(y, floor=.25,cap=5.):
    """Censoring inverse survival at G(t-) squared; capped sensitivity weights for fitting.

    Parameters
    ----------
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    floor : float, default=0.25
        Lower bound on censoring survival before inversion.
    cap : float, default=5.0
        Upper bound on an inverse censoring weight.

    Returns
    -------
    array-like
        Inverse squared censoring survival weights evaluated just before the observed times and
        limited by the specified cap.
    """
    t,e=survival_target(y)
    if not 0<floor<=1 or cap<1: raise ValueError("Invalid IPCW regularization.")
    _,idx,n=np.unique(t,return_inverse=True,return_counts=True)
    still=len(t)-np.cumsum(n)+n; cens=np.bincount(idx,weights=~e,minlength=len(n)); before=np.r_[1.,np.cumprod(1-cens/still)[:-1]]
    return np.minimum(cap,1/np.maximum(before[idx],floor)**2)

def weighted_cox_fit(Z,y,weights=None,alpha=.5,max_iter=300):
    """Estimate ridge-penalized Cox slopes on a numeric design with optional observation weights and
    bounded optimizer iterations.

    Parameters
    ----------
    Z : 2D array-like
        Numeric design with subjects in rows and fitted features in columns.
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    weights : array-like, optional
        Nonnegative observation weights. Larger values give an observation more influence.
    alpha : float, default=0.5
        L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
        more strongly.
    max_iter : int, default=300
        Upper bound on numerical optimization iterations.

    Returns
    -------
    tuple
        Estimated log-hazard coefficients, event timeline and cumulative baseline hazard.
    """
    Z=finite(Z,2); t,e=survival_target(y)
    w=np.ones(len(t)) if weights is None else finite(weights,1)
    if len(Z)!=len(t) or len(w)!=len(t) or (w<=0).any() or not e.any() or alpha<0: raise ValueError("Invalid Cox data.")
    order=np.argsort(-t,kind="stable"); A=Z[order]; ts=t[order]; es=e[order]; w=w[order]; we=w*es; den=we.sum()
    ends=np.r_[np.flatnonzero(ts[1:]!=ts[:-1])+1,len(ts)]-1
    d=np.add.reduceat(we,np.r_[0,ends[:-1]+1]); active=d>0; ends_active=ends[active]; d=d[active]
    target=_product(A.T, we)
    def objective(beta):
        """Evaluate the negative weighted partial log likelihood and its penalized gradient at beta.

        Parameters
        ----------
        beta : array-like
            Trial log-risk coefficients in design-column order.
        """
        eta=_product(A, beta); terms=eta+np.log(w); shift=terms.max(); exp=np.exp(terms-shift)
        risk=np.cumsum(exp)[ends_active]
        if (risk<1e-250).any():
            # Stable fallback for extreme scores.
            lse=[]; means=[]
            for j in ends_active:
                a=terms[:j+1]; u=logsumexp(a); lse.append(u); means.append(_product(np.exp(a-u), A[:j+1]))
            lse=np.asarray(lse); means=np.asarray(means)
        else:
            lse=np.log(risk)+shift; means=np.cumsum(exp[:,None]*A,axis=0)[ends_active]/risk[:,None]
        return float((_product(d, lse)-_product(we, eta))/den+.5*alpha*(_product(beta, beta))),(_product(d, means)-target)/den+alpha*beta
    fit=minimize(objective,np.zeros(Z.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":max_iter,"ftol":1e-10,"gtol":1e-6})
    if not fit.success and np.linalg.norm(fit.jac)>1e-4: raise RuntimeError(f"Cox did not converge: {fit.message}")
    beta=fit.x; logden=np.logaddexp.accumulate(_product(A, beta)+np.log(w))[ends_active]; timeline=ts[ends_active][::-1]
    hazard=np.cumsum(np.exp(np.log(d)-logden)[::-1])
    return beta,timeline,hazard

def pairwise_fit(Z,y,alpha=.35,ipcw=False,max_pairs=250000,random_state=DEFAULT_RANDOM_STATE,max_iter=300):
    """Estimate linear ranking coefficients from comparable pairs using a penalized logistic loss
    with optional censoring weights.

    Parameters
    ----------
    Z : 2D array-like
        Numeric design with subjects in rows and fitted features in columns.
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    alpha : float, default=0.35
        L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
        more strongly.
    ipcw : bool, default=False
        Weight comparable pairs by the inverse probability of remaining uncensored.
    max_pairs : int, default=250000
        Cap on comparable pairs sampled for ranking.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    max_iter : int, default=300
        Upper bound on numerical optimization iterations.

    Returns
    -------
    array-like
        Fitted risk-ranking coefficients aligned with the transformed feature columns.
    """
    Z=finite(Z,2); p=ComparablePairs(y)
    if len(Z)!=p.n or alpha<0: raise ValueError("Invalid pairwise data.")
    i,j=p.pairs(max_pairs,random_state); w=censor_ipcw(y)[i] if ipcw else np.ones(len(i)); w=w/w.sum()
    def objective(beta):
        """Return the penalized pairwise logistic loss and slope gradient for the sampled risk
        differences.

        Parameters
        ----------
        beta : array-like
            Trial log-risk coefficients in design-column order.
        """
        z=_product(Z, beta); diff=z[j]-z[i]; g=w*expit(diff); grad=np.bincount(j,weights=g,minlength=p.n)-np.bincount(i,weights=g,minlength=p.n)
        return float(_product(w, np.logaddexp(0,diff))+.5*alpha*(_product(beta, beta))),_product(Z.T, grad)+alpha*beta
    opt=minimize(objective,np.zeros(Z.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":max_iter,"ftol":1e-10})
    if not opt.success and np.linalg.norm(opt.jac)>1e-4: raise RuntimeError(f"Pairwise fit failed: {opt.message}")
    return opt.x

class WeightedCox(BaseEstimator):
    """Fit a regularized proportional-hazards model with optional case weights and fold-local
    preprocessing.

    Parameters
    ----------
    alpha : float, default=0.5
        L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
        more strongly.
    columns : sequence of str, optional
        Names of the variables to use, in design order.
    prefixes : sequence, optional
        Retain predictors whose names start with one of these prefixes.
    gaussian : bool, default=True
        Map empirical ranks to normal scores using the training distribution.
    max_iter : int, default=300
        Upper bound on numerical optimization iterations.

    Attributes
    ----------
    pre_ : object
        Preprocessor learned on the fitting rows and reused at scoring time.
    coef_ : array-like
        Coefficients in fitted design order, including transformed variables.
    timeline_ : array-like
        Ordered times at which the baseline cumulative hazard is evaluated.
    baseline_hazard_ : array-like
        Estimated cumulative baseline hazard in timeline order.
    """
    def __init__(self,alpha=.5,columns=None,prefixes=None,gaussian=True,max_iter=300):
        """Configure ridge strength, included predictor names or prefixes, normal-score
        transformation and optimizer iteration limit.

        Parameters
        ----------
        alpha : float, default=0.5
            L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
            more strongly.
        columns : sequence of str, optional
            Names of the variables to use, in design order.
        prefixes : sequence, optional
            Retain predictors whose names start with one of these prefixes.
        gaussian : bool, default=True
            Map empirical ranks to normal scores using the training distribution.
        max_iter : int, default=300
            Upper bound on numerical optimization iterations.
        """
        self.alpha=alpha; self.columns=columns; self.prefixes=prefixes; self.gaussian=gaussian; self.max_iter=max_iter
    @accelerated
    def fit(self,X,y,sample_weight=None):
        """Estimate preprocessing, weighted Cox coefficients and the training baseline cumulative
        hazard from duration/event rows. Return self.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).
        sample_weight : array-like, optional
            Case weights aligned with the training rows.

        Returns
        -------
        WeightedCox
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        self.pre_=RobustPreprocessor(columns=self.columns,prefixes=self.prefixes,gaussian=self.gaussian).fit(X); Z=self.pre_.transform(X)
        self.coef_,self.timeline_,self.baseline_hazard_=weighted_cox_fit(Z,y,sample_weight,self.alpha,self.max_iter); return self
    def predict(self,X):
        """Return linear log-risk scores on the fitted standardized predictor scale.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        array-like
            Linear predictor on the log relative-hazard scale. Exponentiating a difference gives the
            fitted hazard ratio.
        """
        return _product(self.pre_.transform(X), self.coef_)
    predict_risk=predict
    def predict_survival(self,X,times):
        """Return one survival probability per row and requested follow-up time using the fitted
        baseline hazard.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        times : array-like
            Prediction horizons in the same time units as follow-up durations.

        Returns
        -------
        2D array-like
            Survival probabilities with subjects in rows and requested follow-up times in columns.
        """
        grid=finite(times,1)
        if (grid<0).any(): raise ValueError("Negative time.")
        i=np.searchsorted(self.timeline_,grid,side="right")-1; h=np.where(i>=0,self.baseline_hazard_[np.maximum(i,0)],0.)
        return np.exp(-np.exp(np.clip(self.predict(X),-700,700))[:,None]*h)
    def summary(self):
        """Summarize fitted penalized log-risk coefficients and relative hazard estimates.

        Returns
        -------
        StatisticalSummary
            Fitted effects, estimation diagnostics and interpretation notes for the selected Cox
            procedure.
        """
        names=self.pre_.get_feature_names_out()
        table=pd.DataFrame({"coefficient":self.coef_,"hazard_ratio_per_transformed_unit":np.exp(np.clip(self.coef_,-700,700))},index=names)
        return StatisticalSummary("Penalized weighted Cox — Breslow",{"Alpha":self.alpha,"Features":len(names),"Distinct event times":len(self.timeline_)},{"Coefficients":table.sort_values("coefficient",key=abs,ascending=False)},["Penalized estimates, no unadjusted Wald p-values.","Hazard ratios refer to transformed feature units; association, not causation."])

class PairwiseRanker(BaseEstimator):
    """Learn a risk ordering directly from observed event comparisons with optional inverse censoring
    weights.

    Parameters
    ----------
    alpha : float, default=0.35
        L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
        more strongly.
    ipcw : bool, default=True
        Weight comparable pairs by the inverse probability of remaining uncensored.
    columns : sequence of str, optional
        Names of the variables to use, in design order.
    prefixes : sequence, optional
        Retain predictors whose names start with one of these prefixes.
    max_pairs : int, default=250000
        Cap on comparable pairs sampled for ranking.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Attributes
    ----------
    pre_ : object
        Preprocessor learned on the fitting rows and reused at scoring time.
    coef_ : array-like
        Coefficients in fitted design order, including transformed variables.
    """
    def __init__(self,alpha=.35,ipcw=True,columns=None,prefixes=None,max_pairs=250000,random_state=DEFAULT_RANDOM_STATE):
        """Set slope shrinkage, censoring adjustment, predictor selection, maximum pair count and
        sampling seed.

        Parameters
        ----------
        alpha : float, default=0.35
            L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
            more strongly.
        ipcw : bool, default=True
            Weight comparable pairs by the inverse probability of remaining uncensored.
        columns : sequence of str, optional
            Names of the variables to use, in design order.
        prefixes : sequence, optional
            Retain predictors whose names start with one of these prefixes.
        max_pairs : int, default=250000
            Cap on comparable pairs sampled for ranking.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        """
        self.alpha=alpha; self.ipcw=ipcw; self.columns=columns; self.prefixes=prefixes; self.max_pairs=max_pairs; self.random_state=random_state
    @accelerated
    def fit(self,X,y):
        """Fit the preprocessing schema and penalized pairwise model on training outcomes and return
        self.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).

        Returns
        -------
        PairwiseRanker
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        self.pre_=RobustPreprocessor(columns=self.columns,prefixes=self.prefixes).fit(X); Z=self.pre_.transform(X)
        self.coef_=pairwise_fit(Z,y,self.alpha,self.ipcw,self.max_pairs,self.random_state); return self
    def predict(self,X):
        """Project new observations onto the fitted ranking direction. Higher values indicate earlier
        events.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        array-like
            Relative risk scores with larger values indicating earlier predicted events. The scale
            is model dependent.
        """
        return _product(self.pre_.transform(X), self.coef_)

class StableCox(BaseEstimator):
    """Subsample preprocessing and sign agreement aligned by name.

    Parameters
    ----------
    alpha : float, default=0.8
        L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
        more strongly.
    repeats : int, default=12
        Number of independent repetitions used to average random perturbations.
    fraction : float, default=0.8
        Share of observations used in each stability subsample.
    agreement : float, default=0.75
        Required frequency of sign agreement across subsample fits.
    min_features : int, default=3
        Smallest predictor subset to retain.
    columns : sequence of str, optional
        Names of the variables to use, in design order.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Attributes
    ----------
    pre_ : object
        Preprocessor learned on the fitting rows and reused at scoring time.
    agreement_ : array-like
        Proportion of resampled fits agreeing on coefficient direction.
    support_ : object
        Selection support and retained design terms after resampling.
    retained_ : object
        Selection support and retained design terms after resampling.
    coef_ : array-like
        Coefficients in fitted design order, including transformed variables.
    """
    def __init__(self,alpha=.8,repeats=12,fraction=.8,agreement=.75,min_features=3,columns=None,random_state=DEFAULT_RANDOM_STATE):
        """Set ridge strength, subsampling fraction and repetitions, sign-agreement threshold,
        minimum feature count and reproducible seed.

        Parameters
        ----------
        alpha : float, default=0.8
            L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
            more strongly.
        repeats : int, default=12
            Number of independent repetitions used to average random perturbations.
        fraction : float, default=0.8
            Share of observations used in each stability subsample.
        agreement : float, default=0.75
            Required frequency of sign agreement across subsample fits.
        min_features : int, default=3
            Smallest predictor subset to retain.
        columns : sequence of str, optional
            Names of the variables to use, in design order.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        """
        self.alpha=alpha; self.repeats=repeats; self.fraction=fraction; self.agreement=agreement; self.min_features=min_features; self.columns=columns; self.random_state=random_state
    def fit(self,X,y):
        """Refit preprocessing on training subsamples, compare coefficient signs by feature name and
        retain a stable risk score.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).

        Returns
        -------
        StableCox
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        t,e=survival_target(y); y=np.asarray(y); self.pre_=RobustPreprocessor(columns=self.columns,gaussian=False).fit(X); Z=self.pre_.transform(X)
        full,*_=weighted_cox_fit(Z,y,alpha=self.alpha); names=list(self.pre_.get_feature_names_out()); agree=np.zeros(len(names)); seen=np.zeros(len(names)); gen=rng(self.random_state)
        if not 0<self.fraction<1 or self.repeats<1 or not 0<=self.agreement<=1: raise ValueError("Invalid stability configuration.")
        for _ in track(range(self.repeats), "Stabilité Cox"):
            ix=gen.choice(len(X),min(len(X),max(3,int(len(X)*self.fraction))),replace=False)
            if not e[ix].any(): continue
            try:
                pre=RobustPreprocessor(columns=self.columns,gaussian=False).fit(X.iloc[ix]); b,*_=weighted_cox_fit(pre.transform(X.iloc[ix]),y[ix],alpha=self.alpha)
            except ValueError: continue
            lookup=dict(zip(pre.get_feature_names_out(),b))
            for j,n in enumerate(names):
                if n in lookup:
                    seen[j]+=1; agree[j]+=np.sign(lookup[n])==np.sign(full[j])
        self.agreement_=agree/np.maximum(seen,1); self.support_=seen; self.retained_=(self.agreement_>=self.agreement)&(abs(full)>1e-5)
        if self.retained_.sum()<self.min_features: self.retained_[np.argsort(-abs(full))[:self.min_features]]=True
        self.coef_=np.zeros(len(full)); self.coef_[self.retained_]=weighted_cox_fit(Z[:,self.retained_],y,alpha=self.alpha)[0]; return self
    def predict(self,X):
        """Return the linear risk score from the retained coefficients and final preprocessing
        specification.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        array-like
            Linear predictor on the log relative-hazard scale. Exponentiating a difference gives the
            fitted hazard ratio.
        """
        return _product(self.pre_.transform(X), self.coef_)
    def summary(self):
        """Report feature support, subsample sign agreement and coefficients. Agreement measures
        stability rather than statistical significance.

        Returns
        -------
        StatisticalSummary
            Fitted effects, estimation diagnostics and interpretation notes for the selected Cox
            procedure.
        """
        table=pd.DataFrame({"coefficient":self.coef_,"sign_agreement":self.agreement_,"subsamples_present":self.support_,"retained":self.retained_},index=self.pre_.get_feature_names_out())
        return StatisticalSummary("Stable Cox",{"Subsamples":self.repeats,"Agreement threshold":self.agreement},{"Stability":table.sort_values("coefficient",key=abs,ascending=False)},["Sign agreement is a descriptive stability diagnostic, not a p-value."])

def multimodal_kernel(A,B,groups,weights=None,gamma=.35):
    """Compute the weighted similarity matrix between numeric row sets A and B using the supplied
    feature groups and bandwidth.

    Parameters
    ----------
    A : 2D array-like
        First and second feature matrices, in a common transformed column order.
    B : 2D array-like
        First and second feature matrices, in a common transformed column order.
    groups : object
        Feature blocks identifying the measurement modalities.
    weights : array-like, optional
        Contribution of each modality to pairwise similarity.
    gamma : float, default=0.35
        Distance scaling in the similarity kernel.

    Returns
    -------
    2D array-like
        Similarities between rows of A and B combined across feature blocks.
    """
    A=finite(A,2); B=finite(B,2); weights=weights or {}; active={k:float(weights.get(k,1.)) for k,v in groups.items() if len(v)}
    if not active or min(active.values())<0 or sum(active.values())<=0 or gamma<=0: raise ValueError("Invalid kernel weights.")
    K=np.zeros((len(A),len(B)))
    for k,w in active.items():
        a=A[:,groups[k]]; b=B[:,groups[k]]; p=a.shape[1]; linear=_product(a, b.T)/p; radial=np.exp(-gamma*cdist(a,b,"sqeuclidean")/p)
        K+=w/sum(active.values())*(.65*(linear+.25*linear**2)+.35*radial)
    return K

class KernelRanker(BaseEstimator):
    """Estimate nonlinear survival risk using a centered combination of modality-specific kernels.

    Parameters
    ----------
    alpha : float, default=0.05
        L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
        more strongly.
    loss : str, default='cox'
        Objective used to estimate the survival ranking in kernel space.
    weights : array-like, optional
        Nonnegative observation weights. Larger values give an observation more influence.
    max_samples : int, default=1500
        Maximum number of subjects retained for fitting the kernel model.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    columns : sequence of str, optional
        Names of the variables to use, in design order.

    Attributes
    ----------
    pre_ : object
        Preprocessor learned on the fitting rows and reused at scoring time.
    Z_ : 2D array-like
        Transformed subjects defining the training kernel.
    colmean_ : array-like
        Training kernel means used to center new cross-kernel evaluations.
    grand_ : float
        Mean of the training kernel entries.
    dual_ : array-like
        Kernel coefficients in training-subject order.
    """
    def __init__(self,alpha=.05,loss="cox",weights=None,max_samples=1500,random_state=DEFAULT_RANDOM_STATE,columns=None):
        """Set the loss, regularization, modality weights, maximum kernel training size and
        reproducible sampling seed.

        Parameters
        ----------
        alpha : float, default=0.05
            L2 penalty applied to the fitted coefficients. Larger values shrink log-risk differences
            more strongly.
        loss : str, default='cox'
            Objective used to estimate the survival ranking in kernel space.
        weights : array-like, optional
            Nonnegative observation weights. Larger values give an observation more influence.
        max_samples : int, default=1500
            Maximum number of subjects retained for fitting the kernel model.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        columns : sequence of str, optional
            Names of the variables to use, in design order.
        """
        self.alpha=alpha; self.loss=loss; self.weights=weights; self.max_samples=max_samples; self.random_state=random_state; self.columns=columns
    @accelerated
    def fit(self,X,y):
        """Learn preprocessing, kernel centering and dual risk coefficients on the selected training
        observations.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).

        Returns
        -------
        KernelRanker
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        if len(X)>self.max_samples: raise ValueError("Exact multimodal kernel exceeds max_samples; use a linear candidate or increase bound deliberately.")
        self.pre_=RobustPreprocessor(columns=self.columns).fit(X); self.Z_=self.pre_.transform(X)
        K=multimodal_kernel(self.Z_,self.Z_,self.pre_.groups_,self.weights); self.colmean_=K.mean(0); self.grand_=K.mean()
        K=K-self.colmean_[None,:]-self.colmean_[:,None]+self.grand_; eig,U=np.linalg.eigh((K+K.T)/2)
        keep=eig>max(1e-9,eig[-1]*1e-7)
        if not keep.any(): raise ValueError("Degenerate kernel.")
        v=U[:,keep]; s=np.sqrt(eig[keep]); Phi=v*s
        if self.loss=="cox": beta=weighted_cox_fit(Phi,y,alpha=self.alpha)[0]
        elif self.loss=="pairwise": beta=pairwise_fit(Phi,y,self.alpha,True,random_state=self.random_state)
        else: raise ValueError("Unknown kernel loss.")
        self.dual_=_product(v/s, beta); return self
    def predict(self,X):
        """Compute scores against the training kernel basis using frozen training centering
        constants.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        array-like
            Relative risk scores with larger values indicating earlier predicted events. The scale
            is model dependent.
        """
        K=multimodal_kernel(self.pre_.transform(X),self.Z_,self.pre_.groups_,self.weights)
        return _product(K-K.mean(1,keepdims=True)-self.colmean_[None,:]+self.grand_, self.dual_)

class DiscreteHazard(BaseEstimator):
    """Logistic hazard with time-bin intercepts, optional time interaction, negative RMST risk.

    Parameters
    ----------
    edges : array-like, optional
        Increasing boundaries of the discrete follow-up intervals.
    n_bins : int, default=8
        Requested number of time intervals when boundaries are learned.
    C : float, default=0.1
        Inverse regularization strength. Smaller positive values penalize coefficients more
        strongly.
    time_interaction : bool, default=True
        Allow predictor effects to vary by follow-up interval.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    columns : sequence of str, optional
        Names of the variables to use, in design order.

    Attributes
    ----------
    pre_ : object
        Preprocessor learned on the fitting rows and reused at scoring time.
    edges_ : array-like
        Fitted boundaries of the discrete follow-up intervals.
    time_z_ : array-like
        Encoded interval positions used for time-dependent effects.
    model_ : estimator
        Estimator fitted to the transformed training inputs.
    """
    def __init__(self,edges=None,n_bins=8,C=.1,time_interaction=True,random_state=DEFAULT_RANDOM_STATE,columns=None):
        """Configure event-time boundaries or a bin count, logistic shrinkage, time interactions and
        predictors.

        Parameters
        ----------
        edges : array-like, optional
            Increasing boundaries of the discrete follow-up intervals.
        n_bins : int, default=8
            Requested number of time intervals when boundaries are learned.
        C : float, default=0.1
            Inverse regularization strength. Smaller positive values penalize coefficients more
            strongly.
        time_interaction : bool, default=True
            Allow predictor effects to vary by follow-up interval.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        columns : sequence of str, optional
            Names of the variables to use, in design order.
        """
        self.edges=edges; self.n_bins=n_bins; self.C=C; self.time_interaction=time_interaction; self.random_state=random_state; self.columns=columns
    def _design(self,Z,bin_id):
        """Combine transformed predictors and period indicators with optional period-by-feature
        interactions.

        Parameters
        ----------
        Z : 2D array-like
            Numeric design with subjects in rows and fitted features in columns.
        bin_id : array-like
            Follow-up interval index for each expanded subject record.
        """
        b=np.asarray(bin_id,int); one=np.eye(len(self.edges_))[b]
        return np.c_[Z,one,.25*Z*self.time_z_[b,None]] if self.time_interaction else np.c_[Z,one]
    def fit(self,X,y):
        """Build the eligible person-period rows, fit their logistic hazards and retain training time
        boundaries.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).

        Returns
        -------
        DiscreteHazard
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        t,e=survival_target(y); self.pre_=RobustPreprocessor(columns=self.columns).fit(X); Z=self.pre_.transform(X)
        raw=np.quantile(t,np.linspace(0,1,self.n_bins+1)[1:]) if self.edges is None else np.asarray(self.edges,float)
        self.edges_=np.unique(np.r_[raw[(raw>0)&(raw<t.max())],t.max()])
        log=np.log1p(self.edges_); self.time_z_=(log-log.mean())/max(log.std(),.1); left=np.r_[0.,self.edges_[:-1]]
        # Only complete event-free bins or bins containing an event. Censoring mid-bin adds no label.
        complete=(t[:,None]>=self.edges_[None,:]); event_bin=e[:,None]&(t[:,None]>left)&(t[:,None]<=self.edges_)
        i,b=np.where(complete|event_bin); response=event_bin[i,b].astype(int)
        if len(np.unique(response))<2: raise ValueError("No event/non-event variation in expanded hazard data.")
        self.model_=LogisticRegression(C=self.C,max_iter=1000,random_state=self.random_state).fit(self._design(Z[i],b),response); return self
    def _surv(self,X):
        """Accumulate predicted conditional survival over the fitted discrete periods.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        """
        Z=self.pre_.transform(X)
        h=np.column_stack([self.model_.predict_proba(self._design(Z,np.full(len(Z),b)))[:,1] for b in range(len(self.edges_))])
        return np.cumprod(1-h,axis=1)
    def predict(self,X):
        """Return negative integrated survival over the fitted time window, so higher scores indicate
        greater risk.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        array-like
            Negative area under the estimated survival curve over the fitted time grid. A larger
            value indicates shorter estimated survival.
        """
        s=self._surv(X); before=np.c_[np.ones(len(s)),s[:,:-1]]
        return _product(-.5*(before+s), np.diff(np.r_[0,self.edges_]))
    def predict_survival(self,X,times):
        """Evaluate each fitted discrete survival curve at the requested time points.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        times : array-like
            Prediction horizons in the same time units as follow-up durations.

        Returns
        -------
        2D array-like
            Survival probabilities with subjects in rows and requested follow-up times in columns.
        """
        g=finite(times,1)
        if (g<0).any() or (g>self.edges_[-1]).any(): raise ValueError("Grid outside training support.")
        i=np.searchsorted(self.edges_,g,side="right"); return np.c_[np.ones(len(X)),self._surv(X)][:,i]

def martingale_target(y):
    """Compute null-model martingale residuals from event flags and cumulative Nelson–Aalen hazard at
    each follow-up time.

    Parameters
    ----------
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).

    Returns
    -------
    array-like
        Observed event indicator minus estimated cumulative hazard at the subject’s follow-up time.
    """
    t,e=survival_target(y); _,idx,n=np.unique(t,return_inverse=True,return_counts=True); risk=len(t)-np.cumsum(n)+n
    return e-np.cumsum(np.bincount(idx,weights=e,minlength=len(n))/risk)[idx]

class MartingaleForest(BaseEstimator):
    """Fit a regression forest to null-model martingale residuals for nonlinear risk ranking.

    Parameters
    ----------
    n_estimators : int, default=150
        Number of trees or boosting rounds.
    min_samples_leaf : int, default=8
        Minimum subjects in each terminal tree node.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    columns : sequence of str, optional
        Names of the variables to use, in design order.

    Attributes
    ----------
    pre_ : object
        Preprocessor learned on the fitting rows and reused at scoring time.
    model_ : estimator
        Estimator fitted to the transformed training inputs.
    """
    def __init__(self,n_estimators=150,min_samples_leaf=8,random_state=DEFAULT_RANDOM_STATE,columns=None):
        """Configure tree count, minimum leaf support, training seed and optional predictor subset.

        Parameters
        ----------
        n_estimators : int, default=150
            Number of trees or boosting rounds.
        min_samples_leaf : int, default=8
            Minimum subjects in each terminal tree node.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        columns : sequence of str, optional
            Names of the variables to use, in design order.
        """
        self.n_estimators=n_estimators; self.min_samples_leaf=min_samples_leaf; self.random_state=random_state; self.columns=columns
    def fit(self,X,y):
        """Estimate the training martingale response and fit a forest to preprocessed observations.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).

        Returns
        -------
        MartingaleForest
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        self.pre_=RobustPreprocessor(columns=self.columns,gaussian=False).fit(X)
        self.model_=ExtraTreesRegressor(n_estimators=self.n_estimators,min_samples_leaf=self.min_samples_leaf,max_features=.6,random_state=self.random_state,n_jobs=1).fit(self.pre_.transform(X),martingale_target(y)); return self
    def predict(self,X):
        """Return fitted martingale-based relative risk scores for each input row.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        array-like
            Relative risk scores with larger values indicating earlier predicted events. The scale
            is model dependent.
        """
        return self.model_.predict(self.pre_.transform(X))

class BoostedSurvival(BaseEstimator):
    """Optional XGBoost Cox or CatBoost AFT, target encoding explicit.

    Parameters
    ----------
    kind : str, default='xgboost_cox'
        Boosting implementation and survival objective to fit.
    n_estimators : int, default=300
        Number of trees or boosting rounds.
    depth : int, default=2
        Maximum tree depth used by the boosting procedure.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    columns : sequence of str, optional
        Names of the variables to use, in design order.

    Attributes
    ----------
    pre_ : object
        Preprocessor learned on the fitting rows and reused at scoring time.
    model_ : estimator
        Estimator fitted to the transformed training inputs.
    """
    def __init__(self,kind="xgboost_cox",n_estimators=300,depth=2,random_state=DEFAULT_RANDOM_STATE,columns=None):
        """Select the optional boosting backend, number and depth of trees, random seed and input
        fields.

        Parameters
        ----------
        kind : str, default='xgboost_cox'
            Boosting implementation and survival objective to fit.
        n_estimators : int, default=300
            Number of trees or boosting rounds.
        depth : int, default=2
            Maximum tree depth used by the boosting procedure.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        columns : sequence of str, optional
            Names of the variables to use, in design order.
        """
        self.kind=kind; self.n_estimators=n_estimators; self.depth=depth; self.random_state=random_state; self.columns=columns
    def fit(self,X,y):
        """Encode censored outcomes for the selected Cox or accelerated-failure-time backend and
        train the ensemble.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).

        Returns
        -------
        BoostedSurvival
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        t,e=survival_target(y); self.pre_=RobustPreprocessor(columns=self.columns,gaussian=False).fit(X); Z=self.pre_.transform(X)
        if self.kind=="xgboost_cox":
            from xgboost import XGBRegressor
            self.model_=XGBRegressor(objective="survival:cox",n_estimators=self.n_estimators,max_depth=self.depth,learning_rate=.03,random_state=self.random_state,n_jobs=1).fit(Z,np.where(e,t,-t))
        elif self.kind=="catboost_aft":
            from catboost import CatBoostRegressor,Pool
            target=np.c_[t,np.where(e,t,-1.)]
            self.model_=CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0",iterations=self.n_estimators,depth=self.depth,learning_rate=.03,random_seed=self.random_state,thread_count=1,verbose=False,allow_writing_files=False).fit(Pool(Z,label=target))
        else: raise ValueError("Unknown boosting survival kind.")
        return self
    def predict(self,X):
        """Return relative risk scores, reversing the sign of accelerated failure-time predictions to
        preserve risk orientation.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        array-like
            Relative risk scores with larger values indicating earlier predicted events. The scale
            is model dependent.
        """
        z=self.model_.predict(self.pre_.transform(X))
        return -z if self.kind=="catboost_aft" else z

class CoxInference(BaseEstimator):
    """Unpenalized Cox PH with Breslow ties and model-based information matrix.
    Inputs must be complete, numeric, full-rank and free from an intercept.

    Parameters
    ----------
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    max_iter : int, default=500
        Upper bound on numerical optimization iterations.

    Attributes
    ----------
    timeline_ : array-like
        Ordered times at which the baseline cumulative hazard is evaluated.
    baseline_hazard_ : array-like
        Estimated cumulative baseline hazard in timeline order.
    coef_ : array-like
        Coefficients in fitted design order, including transformed variables.
    cov_ : 2D array-like
        Estimated coefficient covariance matrix with squared standard errors on the diagonal.
    coefficients_ : pandas.DataFrame
        Coefficient estimates and inferential statistics by model term.
    schoenfeld_ : object
        Residual diagnostics for checking the proportional hazards assumption.
    statistics_ : mapping
        Sample size, fit statistics and model-level diagnostics.
    """
    def __init__(self,confidence=.95,max_iter=500):
        """Configure the confidence level and optimizer iteration limit for unpenalized Cox
        inference.

        Parameters
        ----------
        confidence : float, default=0.95
            Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
        max_iter : int, default=500
            Upper bound on numerical optimization iterations.
        """
        self.confidence=confidence; self.max_iter=max_iter
    @accelerated
    def fit(self,X,y):
        """Estimate proportional-hazards coefficients, uncertainty and baseline cumulative hazard
        from a complete numeric design.

        Parameters
        ----------
        X : 2D array-like
            Finite numeric design in coefficient order, excluding the follow-up duration and event
            flag.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).

        Returns
        -------
        CoxInference
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        from scipy.stats import chi2
        from .common import significance
        A=finite(X,2); t,e=survival_target(y); n,p=A.shape
        if n!=len(t) or e.sum()<=p or np.linalg.matrix_rank(A-A.mean(0))<p or not 0<self.confidence<1: raise ValueError("Full-rank numeric predictors, no intercept, sufficient events required.")
        b,self.timeline_,self.baseline_hazard_=weighted_cox_fit(A,y,alpha=0,max_iter=self.max_iter)
        score = _product(A, b)
        order = np.argsort(-t, kind="stable")
        # Breslow ties share one denominator. Accumulate risk-set moments once,
        # then rearrange the second-moment sum into two dense matrix products.
        event_rows = np.flatnonzero(e)
        event_rows = event_rows[np.argsort(t[event_rows], kind="stable")]
        times = t[event_rows]
        _, group, counts = np.unique(times, return_inverse=True, return_counts=True)
        ends = np.searchsorted(-t[order], -self.timeline_, side="right")-1
        weight = np.exp(score[order]-score.max())
        risk = np.cumsum(weight)[ends]
        null = -float(_product(counts.astype(float), np.log(ends+1)))
        if np.all(risk >= 1e-250):
            centered = A-A.mean(axis=0)
            design = centered[order]
            means = np.cumsum(design*weight[:,None],axis=0)[ends]/risk[:,None]
            increments = np.zeros(n)
            increments[ends] = counts/risk
            exposure = weight*np.cumsum(increments[::-1])[::-1]
            info = (_product(design.T, design*exposure[:,None])
                    - _product(means.T, means*counts[:,None]))
            info = (info+info.T)*.5
            ll = float(score[e].sum()-_product(counts.astype(float), np.log(risk)+score.max()))
            residual = centered[event_rows]-means[group]
        else:
            # A global shift may underflow in sparse late risk sets.
            info = np.zeros((p,p))
            ll = float(score[e].sum())
            means = []
            for end, count in zip(ends, counts):
                ix = order[:end+1]
                lse = logsumexp(score[ix])
                w = np.exp(score[ix]-lse)
                mean = _product(w, A[ix])
                delta = A[ix]-mean
                info += count*_product(delta.T, delta*w[:,None])
                ll -= count*lse
                means.append(mean)
            residual = A[event_rows]-np.asarray(means)[group]
        if np.linalg.cond(info)>1e10 or np.max(abs(b))>30: raise RuntimeError("Ill-conditioned Cox MLE; possible monotone likelihood.")
        self.coef_=b; self.cov_=np.linalg.inv(info); se=np.sqrt(np.diag(self.cov_)); z=b/se; pv=2*norm.sf(abs(z)); q=norm.ppf((1+self.confidence)/2)
        names=list(X.columns) if hasattr(X,"columns") else [f"x{i}" for i in range(p)]
        self.coefficients_=pd.DataFrame({"estimate":b,"std_error":se,"statistic":z,"p_value":pv,"CI_lower":b-q*se,"CI_upper":b+q*se,"hazard_ratio":np.exp(b),"HR_lower":np.exp(b-q*se),"HR_upper":np.exp(b+q*se),"signif":[significance(v) for v in pv]},index=names)
        self.schoenfeld_=pd.DataFrame(residual,columns=names).assign(event_time=times)
        self.statistics_={"Observations":n,"Events":int(e.sum()),"Partial log likelihood":ll,"Null partial log likelihood":null,"LR statistic":2*(ll-null),"LR p-value":chi2.sf(2*(ll-null),p),"AIC (partial likelihood)":2*p-2*ll,"C-index (apparent)":concordance(y,score)}
        return self
    def predict(self,X):
        """Multiply the numeric design by the fitted log hazard ratios to obtain linear risk scores.

        Parameters
        ----------
        X : 2D array-like
            Finite numeric design in coefficient order, excluding the follow-up duration and event
            flag.

        Returns
        -------
        array-like
            Linear predictor on the log relative-hazard scale. Exponentiating a difference gives the
            fitted hazard ratio.
        """
        return _product(finite(X,2), self.coef_)
    def predict_survival(self,X,times):
        """Use the fitted baseline cumulative hazard at each requested time to return
        subject-specific survival curves.

        Parameters
        ----------
        X : 2D array-like
            Finite numeric design in coefficient order, excluding the follow-up duration and event
            flag.
        times : array-like
            Prediction horizons in the same time units as follow-up durations.

        Returns
        -------
        2D array-like
            Survival probabilities with subjects in rows and requested follow-up times in columns.
        """
        g=finite(times,1); i=np.searchsorted(self.timeline_,g,side="right")-1; h=np.where(i>=0,self.baseline_hazard_[np.maximum(i,0)],0.)
        return np.exp(-np.exp(np.clip(self.predict(X),-700,700))[:,None]*h)
    def summary(self):
        """Report coefficient inference, hazard ratios and associated confidence bounds in a
        StatisticalSummary.

        Returns
        -------
        StatisticalSummary
            Fitted effects, estimation diagnostics and interpretation notes for the selected Cox
            procedure.
        """
        return StatisticalSummary("Cox PH regression — Breslow",self.statistics_,{"Coefficients":self.coefficients_},["Unpenalized partial likelihood; model-based Wald inference, asymptotic.","C-index is apparent training performance; evaluate on independent data.","Schoenfeld residuals available as schoenfeld_; examine proportional hazards before inference."])
