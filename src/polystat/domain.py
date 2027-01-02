"""Guarded, explicit covariate-only domain adaptation; no assertion of transportability."""
from .acceleration.kernels import product as _product
from .progress import track
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp,rankdata
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from .common import DEFAULT_RANDOM_STATE,finite,StatisticalSummary
from .features import RobustPreprocessor
from .survival import WeightedCox
from sklearn.base import BaseEstimator

def effective_sample_size(w):
    """Return Kish effective sample size, the squared sum of weights divided by their squared norm.

    Parameters
    ----------
    w : array-like
        Nonnegative observation weights. Larger values give an observation more influence.

    Returns
    -------
    float
        Squared sum of weights divided by the sum of squared weights. Equal positive weights give
        the row count.
    """
    w=finite(w,1)
    if (w<0).any() or w.sum()<=0: raise ValueError("Invalid weights.")
    return float(w.sum()**2/(_product(w, w)))

def domain_audit(source,target,columns=None):
    """Compare source and destination predictors for distribution shift and support on the selected
    fields.

    Parameters
    ----------
    source : pandas.DataFrame
        Development sample defining the baseline distribution.
    target : pandas.DataFrame
        Destination population compared with the development sample.
    columns : sequence of str, optional
        Names of the variables to use, in design order.

    Returns
    -------
    pandas.DataFrame
        Missingness and distribution differences by original variable across the two populations.
    """
    rows=[]
    for c in columns or list(source):
        if c not in source or c not in target: continue
        a=source[c]; b=target[c]; smd=ks=np.nan
        if pd.api.types.is_numeric_dtype(a):
            x=pd.to_numeric(a,errors="coerce").replace([np.inf,-np.inf],np.nan).dropna(); y=pd.to_numeric(b,errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
            if len(x)>1 and len(y)>1:
                sd=np.sqrt((x.var()+y.var())/2); smd=(y.mean()-x.mean())/sd if sd>0 else np.nan; ks=ks_2samp(x,y).statistic
        rows.append({"feature":c,"source_missing":a.isna().mean(),"target_missing":b.isna().mean(),"SMD":smd,"KS":ks})
    return pd.DataFrame(rows,columns=["feature","source_missing","target_missing","SMD","KS"]).sort_values("SMD",key=abs,ascending=False)

class GuardedDomainWeights(BaseEstimator):
    """Estimate source importance weights from shared predictors and neutralize adaptation when
    overlap is inadequate.

    Parameters
    ----------
    anchors : sequence of str, optional
        Variables assumed comparable across domains for estimating population shift.
    min_group : int, default=60
        Minimum observations needed before reporting or fitting a separate group.
    min_anchors : int, default=2
        Minimum number of usable anchor variables needed to enable adaptation.
    auc_range : pair, default=(0.6, 0.9)
        Lower and upper discrimination limits for accepting domain adaptation.
    max_extreme_fraction : float, default=0.25
        Largest acceptable share of extreme estimated density ratios.
    clip : pair, default=(0.5, 2.0)
        Lower and upper limits on density-ratio weights before normalization.
    shrink : float, default=0.5
        Mixing coefficient controlling the strength of the adjustment.
    min_ess_fraction : float, default=0.8
        Minimum effective sample size relative to the original source size.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Attributes
    ----------
    weights_ : array-like
        Accepted source weights, or neutral weights if overlap checks failed.
    report_ : object
        Domain discrimination, overlap and effective-sample-size checks.
    """
    def __init__(self,anchors=None,min_group=60,min_anchors=2,auc_range=(.60,.90),max_extreme_fraction=.25,clip=(.5,2.),shrink=.5,min_ess_fraction=.8,random_state=DEFAULT_RANDOM_STATE):
        """Set shared anchors, minimum population sizes, acceptable domain AUC, extreme-weight
        controls, clipping, shrinkage and minimum effective sample fraction.

        Parameters
        ----------
        anchors : sequence of str, optional
            Variables assumed comparable across domains for estimating population shift.
        min_group : int, default=60
            Minimum observations needed before reporting or fitting a separate group.
        min_anchors : int, default=2
            Minimum number of usable anchor variables needed to enable adaptation.
        auc_range : pair, default=(0.6, 0.9)
            Lower and upper discrimination limits for accepting domain adaptation.
        max_extreme_fraction : float, default=0.25
            Largest acceptable share of extreme estimated density ratios.
        clip : pair, default=(0.5, 2.0)
            Lower and upper limits on density-ratio weights before normalization.
        shrink : float, default=0.5
            Mixing coefficient controlling the strength of the adjustment.
        min_ess_fraction : float, default=0.8
            Minimum effective sample size relative to the original source size.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        """
        self.anchors=anchors; self.min_group=min_group; self.min_anchors=min_anchors; self.auc_range=auc_range; self.max_extreme_fraction=max_extreme_fraction; self.clip=clip; self.shrink=shrink; self.min_ess_fraction=min_ess_fraction; self.random_state=random_state
    def fit(self,source,target):
        """Return source case weights, estimated by cross-fitted domain probabilities.

        Parameters
        ----------
        source : pandas.DataFrame
            Development sample defining the baseline distribution.
        target : pandas.DataFrame
            Destination population compared with the development sample.

        Returns
        -------
        GuardedDomainWeights
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        if not 0<self.clip[0]<=1<=self.clip[1] or not 0<=self.shrink<=1 or not 0<self.min_ess_fraction<=1: raise ValueError("Invalid adaptation settings.")
        n,m=len(source),len(target); self.weights_=np.ones(n); self.report_={"used":False,"reason":"small_group","domain_auc":None,"ess":float(n)}
        if min(n,m)<max(3,self.min_group): return self
        cols=[c for c in (self.anchors if self.anchors is not None else list(source)) if c in source and c in target and source[c].notna().mean()>.65 and target[c].notna().mean()>.65 and source[c].nunique()>1]
        if len(cols)<self.min_anchors: self.report_["reason"]="few_anchors"; return self
        X=pd.concat([source[cols],target[cols]],ignore_index=True); y=np.r_[np.zeros(n,int),np.ones(m,int)]
        folds=StratifiedKFold(min(5,n,m),shuffle=True,random_state=self.random_state)
        model=Pipeline([("pre",RobustPreprocessor(gaussian=False,min_support=.005)),("lr",LogisticRegression(C=.05,max_iter=500,random_state=self.random_state))])
        p=cross_val_predict(model,X,y,cv=folds,method="predict_proba")[:,1]; auc=roc_auc_score(y,p)
        ps=np.clip(p[:n],1e-5,1-1e-5); raw=ps/(1-ps)*n/m; extreme=float(np.mean((raw<.2)|(raw>5)))
        self.report_.update(domain_auc=float(auc),anchors=cols,extreme_fraction=extreme)
        if not self.auc_range[0]<=auc<=self.auc_range[1] or extreme>self.max_extreme_fraction:
            self.report_["reason"]="weak_overlap_or_no_detectable_shift"; return self
        w=np.sqrt(np.clip(raw,*self.clip)); w/=w.mean(); w=self.shrink*w+(1-self.shrink); w/=w.mean(); ess=effective_sample_size(w)
        self.report_["candidate_ess"]=ess
        if ess<self.min_ess_fraction*n: self.report_["reason"]="low_ess"; return self
        self.weights_=w; self.report_.update(used=True,reason="bounded_density_ratio",ess=ess); return self

def quantile_align(source,target,columns,alpha=.25,min_count=30):
    """Target-batch rank alignment only on explicitly allowed measurement variables.

    Parameters
    ----------
    source : pandas.DataFrame
        Development sample defining the baseline distribution.
    target : pandas.DataFrame
        Destination population compared with the development sample.
    columns : sequence of str
        Names of the variables to use, in design order.
    alpha : float, default=0.25
        Strength of the domain transformation or model penalty as specified by the procedure.
    min_count : int, default=30
        Required nonmissing observations to estimate a quantile mapping.

    Returns
    -------
    tuple
        Adjusted data and record of the feature mappings actually applied.
    """
    if not 0<=alpha<=1: raise ValueError("Invalid alignment strength.")
    out=target.copy(); applied=[]
    for c in columns:
        if c not in source or c not in out: continue
        a=pd.to_numeric(source[c],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna(); z=pd.to_numeric(out[c],errors="coerce").replace([np.inf,-np.inf],np.nan); b=z.dropna()
        if min(len(a),len(b))<min_count or min(a.nunique(),b.nunique())<8: continue
        ia=a.quantile(.75)-a.quantile(.25); ib=b.quantile(.75)-b.quantile(.25); sd=np.sqrt((a.var()+b.var())/2)
        if ia<=0 or not .5<=ib/ia<=2.5 or sd<=0 or abs(a.mean()-b.mean())/sd<.25 or ks_2samp(a,b).statistic<.15: continue
        mapped=np.quantile(a,(rankdata(b)-.5)/len(b)); out[c]=z.astype(float); out.loc[z.notna(),c]=(1-alpha)*b.to_numpy()+alpha*mapped; applied.append(c)
    return out,applied

class DomainBridge(BaseEstimator):
    """Explicit transductive target-batch adaptation. No labels from that batch.

    Parameters
    ----------
    alpha : float, default=0.9
        Strength of the domain transformation or model penalty as specified by the procedure.
    anchors : sequence of str, optional
        Variables assumed comparable across domains for estimating population shift.
    align_columns : sequence of str, default=()
        Fields to transform using matched empirical quantiles.
    adaptation_strength : float, default=0.25
        Fraction of the domain adjustment applied to the original estimates.
    min_group : int, default=60
        Minimum observations needed before reporting or fitting a separate group.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Attributes
    ----------
    source_ : pandas.DataFrame
        Source predictors defining the original training distribution.
    y_ : array-like
        Source outcomes in fitted order.
    raw_ : object
        Unadapted model used as a comparator or fallback.
    last_report_ : object
        Diagnostics of the most recent population adaptation.
    """
    def __init__(self,alpha=.9,anchors=None,align_columns=(),adaptation_strength=.25,min_group=60,random_state=DEFAULT_RANDOM_STATE):
        """Specify regularization, stable anchors, columns for marginal alignment and blending
        strength for target-batch adaptation.

        Parameters
        ----------
        alpha : float, default=0.9
            Strength of the domain transformation or model penalty as specified by the procedure.
        anchors : sequence of str, optional
            Variables assumed comparable across domains for estimating population shift.
        align_columns : sequence of str, default=()
            Fields to transform using matched empirical quantiles.
        adaptation_strength : float, default=0.25
            Fraction of the domain adjustment applied to the original estimates.
        min_group : int, default=60
            Minimum observations needed before reporting or fitting a separate group.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        """
        self.alpha=alpha; self.anchors=anchors; self.align_columns=align_columns; self.adaptation_strength=adaptation_strength; self.min_group=min_group; self.random_state=random_state
    def fit(self,X,y):
        """Fit the baseline survival risk estimator and retain source observations for later
        unlabeled batch comparisons.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.
        y : array-like
            Response in the same row order as X. Exclude it from the predictors.

        Returns
        -------
        DomainBridge
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        self.source_=X.copy(); self.y_=np.asarray(y).copy(); self.raw_=WeightedCox(alpha=self.alpha,columns=self.anchors,gaussian=False).fit(X,y); return self
    def predict(self,X):
        """Predict baseline survival risks without using the target batch to modify the fitted
        estimator.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.

        Returns
        -------
        array-like
            Risk scores in input order under the requested source or adaptation policy.
        """
        return self.raw_.predict(X)
    def predict_adapted(self,target):
        """Use the unlabeled target distribution to gate alignment and reweighting, then combine
        adapted and baseline risk ranks.

        Parameters
        ----------
        target : pandas.DataFrame
            Destination population compared with the development sample.

        Returns
        -------
        array-like
            Risk scores in input order under the requested source or adaptation policy.
        """
        from .competition import empirical_percentile
        if not 0<=self.adaptation_strength<=1: raise ValueError("Invalid adaptation strength.")
        raw=self.predict(target); gate=GuardedDomainWeights(anchors=self.anchors,min_group=self.min_group,random_state=self.random_state).fit(self.source_,target)
        aligned,changed=quantile_align(self.source_,target,self.align_columns,min_count=self.min_group)
        dropped=[c for c in self.raw_.pre_.specs_ if (c not in target or target[c].isna().mean()>.9) and self.source_[c].notna().mean()>.5] if len(target)>=self.min_group else []
        keep=[c for c in self.raw_.pre_.specs_ if c not in dropped]
        self.last_report_={**gate.report_,"aligned":changed,"dropped":dropped,"transductive":True}
        if not keep or (not gate.report_["used"] and not changed and not dropped): return raw
        mod=WeightedCox(alpha=self.alpha,columns=keep,gaussian=False).fit(self.source_,self.y_,gate.weights_)
        r=empirical_percentile(self.raw_.predict(self.source_),raw); a=empirical_percentile(mod.predict(self.source_),mod.predict(aligned))
        return (1-self.adaptation_strength)*r+self.adaptation_strength*a

def validate_domain_bridge(X,y,scenarios=(),folds=3,anchors=None,align_columns=(),min_group=60,random_state=DEFAULT_RANDOM_STATE,min_gain=.001,max_clean_degradation=.005):
    """Source-only CV gate; target covariates are used within held-out source proxy batches.
    Returns a gate/report; actual external labels are never read.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor matrix with one row per observation. At scoring time keep the fitted column names
        and units.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    scenarios : sequence, default=()
        Alternative conditions under which to evaluate the same observations.
    folds : int, default=3
        Number of validation splits used to estimate performance outside the fitting sample.
    anchors : sequence of str, optional
        Variables assumed comparable across domains for estimating population shift.
    align_columns : sequence of str, default=()
        Fields to transform using matched empirical quantiles.
    min_group : int, default=60
        Minimum observations needed before reporting or fitting a separate group.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    min_gain : float, default=0.001
        Required improvement in validation score under population shift.
    max_clean_degradation : float, default=0.005
        Largest accepted score reduction on unperturbed observations.

    Returns
    -------
    dict
        Unadjusted and adjusted objectives and a decision against the gain and degradation
        thresholds.
    """
    from .competition import survival_folds,empirical_percentile
    from .survival import concordance
    y=np.asarray(y); rows=[]
    for k,(a,b) in enumerate(track(survival_folds(y,folds,random_state), "Validation par domaine")):
        ref=X.iloc[a]; hold=X.iloc[b]; m=DomainBridge(anchors=anchors,align_columns=align_columns,min_group=min_group,random_state=random_state).fit(ref,y[a])
        batches=[("clean",hold,np.arange(len(hold)))]
        for j,s in enumerate(scenarios):
            z,ix=s.apply(hold,ref,random_state+100*k+j); batches.append((s.name,z,ix))
        for name,z,ix in batches:
            raw=concordance(y[b][ix],m.predict(z)); adapted=concordance(y[b][ix],m.predict_adapted(z))
            rows.append({"fold":k,"scenario":name,"raw":raw,"adapted":adapted})
    table=pd.DataFrame(rows); agg=table.groupby("scenario")[["raw","adapted"]].mean(); clean=agg.loc["clean"]; stress=agg.drop(index="clean")
    if len(stress) and stress.notna().all().all():
        raw=.45*clean.raw+.40*stress.raw.mean()+.15*stress.raw.min()
        adapted=.45*clean.adapted+.40*stress.adapted.mean()+.15*stress.adapted.min()
        approved=bool(adapted>raw+min_gain and clean.adapted>=clean.raw-max_clean_degradation)
    else: raw=adapted=np.nan; approved=False
    return {"approved":approved,"raw_objective":raw,"adapted_objective":adapted,"fold_scores":table,"scenario_scores":agg,"note":"source proxy gate, not evidence on external target outcomes"}
