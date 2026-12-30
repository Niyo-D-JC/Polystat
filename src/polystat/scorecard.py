"""General scorecard: ChiMerge, train-only WOE, points, grades and stability."""
from inspect import signature
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency,norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,roc_curve,average_precision_score,brier_score_loss,log_loss
from sklearn.base import BaseEstimator,TransformerMixin
from .common import DEFAULT_RANDOM_STATE,binary,StatisticalSummary

class ChiMerge(BaseEstimator,TransformerMixin):
    """Greedy adjacent-bin merging: merge most similar (largest p-value) first."""
    def __init__(self,max_intervals=5,significance_level=.05,num_quantiles=50,min_fraction=.02):
        """Configure initial quantile bins, adjacent chi-square merging, maximum bin count and
        minimum population share.
        """
        self.max_intervals=max_intervals; self.significance_level=significance_level; self.num_quantiles=num_quantiles; self.min_fraction=min_fraction
    def fit(self,X,y):
        """Learn ordered cutpoints by merging adjacent numeric intervals on a binary training
        response. Store the resulting partition and return self.
        """
        x=np.asarray(X,float).reshape(-1); y=binary(y)
        if len(x)!=len(y) or self.max_intervals<1 or self.num_quantiles<2 or not 0<self.significance_level<1 or not 0<=self.min_fraction<1: raise ValueError("Invalid ChiMerge parameters.")
        good=np.isfinite(x); a=x[good]; b=y[good]
        edges=np.unique(np.quantile(a,np.linspace(0,1,self.num_quantiles+1)))[1:-1] if len(a) else np.array([])
        edges=edges[(edges>a.min())&(edges<a.max())] if len(a) else edges
        code=np.searchsorted(edges,a,side="right"); counts=np.zeros((len(edges)+1,2),int); np.add.at(counts,(code,b),1)
        cuts=list(edges)
        def pvalue(a,b):
            """Compare two adjacent event and nonevent counts and return their chi-square p-value."""
            tab=np.stack([a,b]); tab=tab[:,tab.sum(axis=0)>0]
            if len(tab.T)<2 or np.any(tab.sum(axis=1)==0): return 1.
            return chi2_contingency(tab,correction=False).pvalue
        minimum=max(1,int(np.ceil(self.min_fraction*len(a))))
        while len(counts)>1:
            pv=np.array([pvalue(counts[i],counts[i+1]) for i in range(len(counts)-1)])
            small=counts.sum(axis=1)<minimum
            if small.any(): allowed=small[:-1]|small[1:]; i=int(np.argmax(np.where(allowed,pv,-1)))
            else: i=int(np.argmax(pv))
            if len(counts)<=self.max_intervals and not small.any() and pv[i]<self.significance_level: break
            counts[i]+=counts[i+1]; counts=np.delete(counts,i+1,axis=0); cuts.pop(i)
        self.cutpoints_=np.asarray(cuts); self.bins_=np.r_[-np.inf,self.cutpoints_,np.inf]; self.counts_=counts
        return self
    def transform(self,X):
        """Map observations to the frozen interval labels with separate handling of missing
        observations.
        """
        x=np.asarray(X,float).reshape(-1)
        out=np.array([f"B{i+1:02d}" for i in np.searchsorted(self.cutpoints_,x,side="right")],object)
        out[np.isnan(x)]="MISSING"; out[np.isposinf(x)]="+INF"; out[np.isneginf(x)]="-INF"
        return out
    def summary(self):
        """Summarize the fitted intervals and training populations for inspection."""
        return pd.DataFrame({"bin":[f"B{i+1:02d}" for i in range(len(self.counts_))],"lower":self.bins_[:-1],"upper":self.bins_[1:],"non_event":self.counts_[:,0],"event":self.counts_[:,1]})
def regroup_modalities(X,mapping):
    """mapping={column:{new_label:[old_labels]}}; reject ambiguous mappings."""
    out=X.copy()
    for c,groups in mapping.items():
        inverse={}
        for new,old in groups.items():
            for value in old:
                if value in inverse: raise ValueError(f"{c}: duplicated category: {value}")
                inverse[value]=new
        out[c]=out[c].astype(object).map(lambda value:inverse.get(value,value))
    return out

def woe_table(bins,y,smoothing=.5):
    """Return bin counts, smoothed weight of evidence and information-value contributions for a
    binary outcome.
    """
    y=binary(y); a=pd.Series(np.asarray(bins,object),name="bin").fillna("MISSING")
    if len(a)!=len(y) or smoothing<=0: raise ValueError("Invalid inputs.")
    tab=pd.crosstab(a,y).reindex(columns=[0,1],fill_value=0); tab.columns=["non_event","event"]
    tab["n"]=tab.event+tab.non_event; tab["event_rate"]=tab.event/tab.n
    p=(tab.non_event+smoothing)/(tab.non_event.sum()+smoothing*len(tab)); q=(tab.event+smoothing)/(tab.event.sum()+smoothing*len(tab))
    tab["woe"]=np.log(p/q); tab["iv"]=(p-q)*tab.woe; tab["frequency"]=tab.n/tab.n.sum(); return tab

def bin_performance(data,bin_col,target_col,time_col=None,freq="M",confidence=.95):
    """Aggregate observation counts and event rates with Wilson intervals by bin and optionally by
    calendar period.
    """
    frame=data[[bin_col,target_col]+([time_col] if time_col else [])].copy(); frame[bin_col]=frame[bin_col].astype("string").fillna("MISSING")
    if not frame[target_col].isin([0,1]).all(): raise ValueError("Binary labels required.")
    keys=[bin_col]
    if time_col:
        frame["period"]=pd.to_datetime(frame[time_col],errors="raise").dt.to_period(freq).astype(str); keys=["period",bin_col]
    t=frame.groupby(keys,observed=True)[target_col].agg(n="size",events="sum",event_rate="mean").reset_index()
    z=norm.ppf((1+confidence)/2); n=t.n; p=t.event_rate; den=1+z*z/n
    center=(p+z*z/(2*n))/den; width=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    t["ci_lower"]=(center-width).clip(lower=0); t["ci_upper"]=(center+width).clip(upper=1)
    t["frequency"]=t.n/t.n.sum() if not time_col else t.n/t.groupby("period").n.transform("sum")
    if not time_col:
        t=t.sort_values("event_rate"); t["relative_rate_change"]=t.event_rate.pct_change().replace([np.inf,-np.inf],np.nan)
    return t

def binary_metrics(y,p):
    """Compute held-out discrimination and probability-error metrics for aligned 0/1 outcomes and
    predicted event probabilities.
    """
    y=binary(y); p=np.asarray(p,float)
    if len(p)!=len(y) or not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError("Invalid probabilities.")
    fpr,tpr,_=roc_curve(y,p); auc=roc_auc_score(y,p)
    return {"AUC":auc,"Gini":2*auc-1,"KS":float(np.max(tpr-fpr)),"Average precision":average_precision_score(y,p),"Brier":brier_score_loss(y,p),"Log loss":log_loss(y,p,labels=[0,1])}

def categorical_psi(reference,current,epsilon=1e-6):
    """Compare two categorical distributions on their combined support with epsilon smoothing and
    return the population stability index.
    """
    a=pd.Series(np.asarray(reference,object)).fillna("MISSING").value_counts(); b=pd.Series(np.asarray(current,object)).fillna("MISSING").value_counts()
    a,b=a.align(b,fill_value=0); p=(a+epsilon)/(a.sum()+epsilon*len(a)); q=(b+epsilon)/(b.sum()+epsilon*len(b))
    return float(((q-p)*np.log(q/p)).sum())

class Scorecard(BaseEstimator):
    """Penalized logit on train-fitted WoE differences from declared reference classes.

    By default use ChiMerge on the selected predictors. The discretization
    configuration accepts a method name, a Discretizer or per-feature options.
    Unselected predictors use a separate numerical or categorical encoder.
    """
    def __init__(self,numeric=None,max_intervals=5,min_fraction=.05,C=1.,base_score=600.,base_odds=50.,pdo=20.,n_grades=5,random_state=DEFAULT_RANDOM_STATE,exclude=(),discretization=True):
        """Configure numeric binning, rare levels, logistic regularization and the additive point
        scale. base_odds is the good-to-bad odds at base_score and pdo the points per doubling.
        """
        self.numeric=numeric; self.max_intervals=max_intervals; self.min_fraction=min_fraction; self.C=C; self.base_score=base_score; self.base_odds=base_odds; self.pdo=pdo; self.n_grades=n_grades; self.random_state=random_state; self.exclude=exclude
        self.discretization=discretization
    def _raw_bins(self,X):
        """Apply learned numeric cutpoints and retained categorical levels before weight-of-evidence
        mapping.
        """
        if hasattr(self,"discretizer_"):
            return self.discretizer_.transform_bins(X)
        out={}
        for c in self.columns_:
            if c not in X: raise ValueError(f"Missing scorecard variable: {c}")
            if c in self.binners_: out[c]=self.binners_[c].transform(pd.to_numeric(X[c],errors="coerce"))
            else:
                a=X[c].astype("string").fillna("MISSING"); out[c]=a.where(a.isin(self.categories_[c]),"OTHER").to_numpy()
        return pd.DataFrame(out,index=X.index)
    def fit(self,X,y):
        """Learn bins, training weight-of-evidence tables, penalized logistic coefficients, grade
        cutpoints and reference distributions. Return the fitted scorecard.
        """
        from .discretization.design import BinnedDesign, configured
        if isinstance(y,pd.Series) and not y.index.equals(X.index):
            raise ValueError("Target index must match X.")
        if (isinstance(y,pd.Series) and y.name in X and y.name not in self.exclude
                and X[y.name].astype(object).equals(y.astype(object))):
            raise ValueError("Retirer la colonne cible des covariables.")
        y=binary(y)
        if self.base_odds<=0 or self.pdo<=0 or self.n_grades<1 or len(X)!=len(y): raise ValueError("Invalid score scale or data.")
        self.columns_=[c for c in X if c not in self.exclude]
        options = self.discretization
        if options is False:
            raise ValueError("Une scorecard WoE nécessite des classes. Utiliser PDModel('logit', discretization=False).")
        if options is True or isinstance(options,(str,dict)):
            params = {} if options is True else {"method":options} if isinstance(options,str) else options
            options = {"method":"chimerge","max_bins":self.max_intervals,"min_size":self.min_fraction,**params}
        disc = configured(options,"pd",self.random_state,"woe")
        if self.numeric is not None:
            overrides = dict(disc.per_column or {})
            for c in self.columns_ if disc.columns is None else disc.columns:
                v = overrides.get(c,{})
                settings = {"method":v} if isinstance(v,str) else v
                overrides[c] = {"categorical":c not in self.numeric,**settings}
            disc.set_params(per_column=overrides)
        self.design_ = BinnedDesign("pd",disc,encoding="woe",random_state=self.random_state).fit(X[self.columns_],y)
        self.discretizer_ = self.design_.discretizer_
        self.tables_ = self.discretizer_.tables_
        self.woe_ = {c:t.woe.to_dict() for c,t in self.tables_.items()}
        b=self._raw_bins(X)
        if not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("Positive regularization parameter required.")
        penalty = {"alpha":1/self.C} if "alpha" in signature(LogisticRegression).parameters else {"C":self.C}
        Z=self.transform(X)
        self.model_=LogisticRegression(**penalty,max_iter=1000,random_state=self.random_state).fit(Z,y)
        self.factor_=self.pdo/np.log(2); self.offset_=self.base_score-self.factor_*np.log(self.base_odds)
        scores=self.score_points(X); self.score_min_,self.score_max_=float(scores.min()),float(scores.max()); self.grade_cutpoints_=np.unique(np.quantile(scores,np.linspace(0,1,self.n_grades+1)))[1:-1]
        self.reference_bins_=b.copy(); self.reference_grades_=self.grade(X)
        return self
    def fit_split(self,split):
        """Fit exclusively on the train partition and retain the other roles for later scoring."""
        X,y=split.xy("train"); self.split_=split; return self.fit(X,y)
    def evaluate_split(self,role="test"):
        """Evaluate the fitted scorecard on the named labeled partition, rejecting unlabeled data."""
        X,y=self.split_.xy(role)
        if y is None: raise ValueError("Partition is unlabeled.")
        return self.evaluate(X,y)
    def predict_split(self,role="test"):
        """Return default probabilities for the named saved partition in original observation order."""
        X,_=self.split_.xy(role); return self.predict(X)
    def transform(self,X):
        """Return training WoE minus the reference WoE, with neutral raw WoE for unseen classes."""
        if hasattr(self,"design_"):
            return self.design_.transform(X)
        b=self._raw_bins(X)
        return pd.DataFrame({c:b[c].map(self.woe_[c]).fillna(0.).astype(float) for c in self.columns_},index=X.index)
    def contrasts(self):
        """Return log-odds differences, odds ratios and point changes relative to each reference."""
        from .discretization.design import contrast_table
        table = contrast_table(self.design_,self.model_,True)
        table["points"] = -self.factor_*table.effect
        return table
    def predict_proba(self,X):
        """Return nondefault and default probabilities as a two-column array in class order."""
        return self.model_.predict_proba(self.transform(X))
    def predict(self,X):
        """Return class-one default probabilities, one per observation, without thresholding."""
        return self.predict_proba(X)[:,1]
    predict_pd=predict
    def score_points(self,X):
        """Convert the fitted log default odds to additive points. Higher values indicate lower
        modeled default risk.
        """
        return self.offset_-self.factor_*self.model_.decision_function(self.transform(X))
    def score_1000(self,X):
        """Train-anchored bounded presentation scale; not the additive PDO scale."""
        span=self.score_max_-self.score_min_
        if span<=0: return np.full(len(X),500.)
        return np.clip(1000*(self.score_points(X)-self.score_min_)/span,0,1000)
    def grade_report(self,X,y):
        """Compare observed default frequency and mean predicted probability within each frozen
        grade.
        """
        return grade_calibration(self.grade(X),y,self.predict(X))
    def grade(self,X):
        """Assign ordered grade labels using cutpoints learned on the training score distribution."""
        return np.array([f"G{i+1:02d}" for i in np.searchsorted(self.grade_cutpoints_,self.score_points(X),side="right")])
    def explain(self,X):
        """Decompose each additive score into its base value, per-variable contributions and
        reconciled total.
        """
        z=self.transform(X); parts=-self.factor_*z*self.model_.coef_[0]; parts.insert(0,"BASE",self.offset_-self.factor_*self.model_.intercept_[0]); parts["TOTAL"]=parts.sum(axis=1)
        return parts
    def stability(self,X):
        """Return descending categorical PSI values by predictor and grade relative to the stored
        training distributions.
        """
        bins=self._raw_bins(X); result={c:categorical_psi(self.reference_bins_[c],bins[c]) for c in bins}; result["__grade__"]=categorical_psi(self.reference_grades_,self.grade(X))
        return pd.Series(result,name="PSI").sort_values(ascending=False)
    def evaluate(self,X,y):
        """Evaluate discrimination and probability accuracy on a separate labeled sample."""
        return binary_metrics(y,self.predict(X))
    def summary(self):
        """Return a StatisticalSummary of logistic coefficients, training information value and
        point-scale parameters.
        """
        names=self.design_.get_feature_names_out() if hasattr(self,"design_") else self.columns_
        co=pd.DataFrame({"coefficient":self.model_.coef_[0],"IV_train":[self.tables_[c].iv.sum() if c in self.tables_ else np.nan for c in names]},index=names)
        return StatisticalSummary("WOE credit scorecard",{"Features":len(co),"Intercept":self.model_.intercept_[0],"Base score":self.base_score,"PDO":self.pdo,"Base good:bad odds":self.base_odds},{"Coefficients and information value":co.sort_values("IV_train",ascending=False)},["Penalized coefficients: no naive p-values. IV is calculated on train, not a held-out performance estimate.","Unknown bins receive neutral WOE=0; report drift before deployment."])

def grade_calibration(grades,y,p,confidence=.95):
    """Observed Wilson CI and mean fitted PD by grade; not regulatory MoC."""
    y=np.asarray(y); p=np.asarray(p,float)
    if len(y)!=len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError("Invalid probabilities.")
    d=pd.DataFrame({"grade":np.asarray(grades),"event":y,"pd":p})
    report=bin_performance(d,"grade","event",confidence=confidence)
    mean=d.groupby("grade").pd.mean(); report["mean_pd"]=report.grade.map(mean).astype(float); report["observed_minus_expected"]=report.event_rate-report.mean_pd
    return report.sort_values("grade")

def score_distribution(scores,y,width=25.):
    """Group numeric score points into fixed-width intervals and report the binary outcome
    distribution in each.
    """
    s=np.asarray(scores,float); y=np.asarray(y)
    if width<=0 or len(s)!=len(y) or not np.isfinite(s).all(): raise ValueError("Invalid score distribution.")
    d=pd.DataFrame({"score_band":np.floor(s/width)*width,"event":y})
    report=bin_performance(d,"score_band","event")
    report["score_band"]=pd.to_numeric(report["score_band"])
    return report.sort_values("score_band")
