"""Guarded, explicit covariate-only domain adaptation; no assertion of transportability."""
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
    """Return Kish effective sample size, the squared sum of weights divided by their squared norm."""
    w=finite(w,1)
    if (w<0).any() or w.sum()<=0: raise ValueError("Invalid weights.")
    return float(w.sum()**2/(w@w))

def domain_audit(source,target,columns=None):
    """Compare source and destination predictors for distribution shift and support on the selected
    fields.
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
    """
    def __init__(self,anchors=None,min_group=60,min_anchors=2,auc_range=(.60,.90),max_extreme_fraction=.25,clip=(.5,2.),shrink=.5,min_ess_fraction=.8,random_state=DEFAULT_RANDOM_STATE):
        """Set shared anchors, minimum population sizes, acceptable domain AUC, extreme-weight
        controls, clipping, shrinkage and minimum effective sample fraction.
        """
        self.anchors=anchors; self.min_group=min_group; self.min_anchors=min_anchors; self.auc_range=auc_range; self.max_extreme_fraction=max_extreme_fraction; self.clip=clip; self.shrink=shrink; self.min_ess_fraction=min_ess_fraction; self.random_state=random_state
    def fit(self,source,target):
        """Return source case weights, estimated by cross-fitted domain probabilities."""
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
    """Target-batch rank alignment only on explicitly allowed measurement variables."""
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
    """Explicit transductive target-batch adaptation. No labels from that batch."""
    def __init__(self,alpha=.9,anchors=None,align_columns=(),adaptation_strength=.25,min_group=60,random_state=DEFAULT_RANDOM_STATE):
        """Specify regularization, stable anchors, columns for marginal alignment and blending
        strength for target-batch adaptation.
        """
        self.alpha=alpha; self.anchors=anchors; self.align_columns=align_columns; self.adaptation_strength=adaptation_strength; self.min_group=min_group; self.random_state=random_state
    def fit(self,X,y):
        """Fit the baseline survival risk estimator and retain source observations for later
        unlabeled batch comparisons.
        """
        self.source_=X.copy(); self.y_=np.asarray(y).copy(); self.raw_=WeightedCox(alpha=self.alpha,columns=self.anchors,gaussian=False).fit(X,y); return self
    def predict(self,X):
        """Predict baseline survival risks without using the target batch to modify the fitted
        estimator.
        """
        return self.raw_.predict(X)
    def predict_adapted(self,target):
        """Use the unlabeled target distribution to gate alignment and reweighting, then combine
        adapted and baseline risk ranks.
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
