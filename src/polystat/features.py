"""Configurable feature engineering with explicit temporal cutoffs."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm, theilslopes
from sklearn.base import BaseEstimator, TransformerMixin

def safe_ratio(a,b,zero="missing"):
    a=pd.to_numeric(a,errors="coerce"); b=pd.to_numeric(b,errors="coerce")
    if zero not in ("missing","infinite"): raise ValueError("Unknown zero policy.")
    with np.errstate(divide="ignore",invalid="ignore"):
        z=a/b
    return z.replace([np.inf,-np.inf],np.nan) if zero=="missing" else z

class FeatureRecipe(BaseEstimator,TransformerMixin):
    """Declarative recipes ordered by dependency; no global date or target."""
    def __init__(self,operations=()): self.operations=operations
    def fit(self,X,y=None):
        self.input_columns_=list(X.columns); self.transform(X); return self
    def transform(self,X):
        out=X.copy()
        for op in self.operations:
            kind=op["kind"]; name=op["name"]
            if name in X: raise ValueError(f"Would overwrite input feature: {name}")
            a=out[op["a"]]; b=out[op["b"]] if "b" in op else None
            if kind=="ratio": out[name]=safe_ratio(a,b,op.get("zero","missing"))
            elif kind=="difference": out[name]=pd.to_numeric(a,errors="coerce")-pd.to_numeric(b,errors="coerce")
            elif kind=="relative_change": out[name]=safe_ratio(pd.to_numeric(a,errors="coerce")-pd.to_numeric(b,errors="coerce"),b)
            elif kind=="date_difference": out[name]=(pd.to_datetime(a,errors="coerce",format=op.get("format_a"))-pd.to_datetime(b,errors="coerce",format=op.get("format_b"))).dt.total_seconds()/86400
            elif kind=="quarter": out[name]=pd.to_datetime(a,errors="coerce").dt.quarter
            elif kind=="nonzero":
                x=pd.to_numeric(a,errors="coerce"); out[name]=(x!=0).astype(float).where(x.notna())
            elif kind=="prefix": out[name]=a.astype("string").str[:op.get("length",1)]
            elif kind=="product": out[name]=pd.to_numeric(a,errors="coerce")*pd.to_numeric(b,errors="coerce")
            else: raise ValueError(f"Unknown operation: {kind}")
        return out

def _anchors(entities,id_col,anchor):
    if isinstance(entities,pd.DataFrame):
        if entities[id_col].duplicated().any(): raise ValueError("Entity IDs must be unique.")
        if isinstance(anchor,str): return pd.Series(pd.to_numeric(entities[anchor],errors="raise").to_numpy(),index=entities[id_col],name="anchor")
        return pd.Series(float(anchor),index=entities[id_col])
    if isinstance(anchor,str): raise ValueError("Anchor column needs entity DataFrame.")
    ids=pd.Index(entities,name=id_col)
    if ids.has_duplicates: raise ValueError("IDs must be unique.")
    return pd.Series(float(anchor),index=ids)

def longitudinal_features(table,entities,id_col,time_col,values,anchor=0.,baseline_window=(-30,0),late_window=(-30,0),scale=30.,bounds=None,prefix="visit",baseline_reference=0.):
    """Time axis is numeric; windows relative to per-entity anchor. Exclude all observations later than anchor."""
    a=_anchors(entities,id_col,anchor); bounds=bounds or {}
    if a.isna().any() or not np.isfinite(a).all(): raise ValueError("Missing or non-finite anchor.")
    if any(w[0]>w[1] or w[1]>0 for w in (baseline_window,late_window)): raise ValueError("Windows must end at or before the landmark.")
    d=table[[id_col,time_col,*values]].copy()
    d["_relative"]=pd.to_numeric(d[time_col],errors="coerce")-d[id_col].map(a).astype(float)
    d=d[np.isfinite(d["_relative"]) & (d["_relative"]<=0)]
    result={}
    labels=["baseline","late","delta","pct","slope","mean","median","min","max","std","first","last","n","span","last_time"]
    for v in values:
        z=pd.to_numeric(d[v],errors="coerce").replace([np.inf,-np.inf],np.nan)
        if v in bounds: z=z.where(z.between(*bounds[v]))
        frame=d.assign(_value=z).dropna(subset=["_value"]).groupby([id_col,"_relative"],as_index=False)["_value"].median()
        out=pd.DataFrame(np.nan,index=a.index,columns=labels); out["n"]=0.
        for key,g in frame.groupby(id_col,sort=False):
            g=g.sort_values("_relative"); t=g["_relative"].to_numpy(); x=g["_value"].to_numpy()
            ii=np.flatnonzero((t>=baseline_window[0])&(t<=baseline_window[1])); jj=np.flatnonzero((t>=late_window[0])&(t<=late_window[1]))
            base=x[ii[np.lexsort((t[ii],abs(t[ii]-baseline_reference)))[0]]] if len(ii) else np.nan
            late=x[jj[-1]] if len(jj) else np.nan
            slope=theilslopes(x,t).slope*scale if len(x)>1 else np.nan
            out.loc[key]=[base,late,late-base,(late-base)/abs(base) if np.isfinite(base) and base!=0 else np.nan,slope,x.mean(),np.median(x),x.min(),x.max(),x.std(ddof=1) if len(x)>1 else np.nan,x[0],x[-1],len(x),t[-1]-t[0],t[-1]]
        for k in labels: result[f"{prefix}__{v}__{k}"]=out[k]
    return pd.DataFrame(result,index=a.index)

class HistoryFeatures(BaseEstimator):
    """Event history clipped as of anchor; category levels are learned only in fit."""
    def __init__(self,id_col,start_col,end_col=None,category_col=None,taus=(30.,180.,365.),prefix="history",levels=None):
        self.id_col=id_col; self.start_col=start_col; self.end_col=end_col; self.category_col=category_col; self.taus=taus; self.prefix=prefix; self.levels=levels
    def _past(self,table,entities,anchor):
        a=_anchors(entities,self.id_col,anchor)
        d=table.copy(); d["_start"]=pd.to_numeric(d[self.start_col],errors="coerce")-d[self.id_col].map(a).astype(float)
        d=d[np.isfinite(d["_start"]) & (d["_start"]<=0)].copy()
        if self.end_col:
            e=pd.to_numeric(d[self.end_col],errors="coerce")-d[self.id_col].map(a).astype(float)
            d["_ended"]=e.where(e<=0)
            d["_duration"]=(d["_ended"]-d["_start"]).where(d["_ended"]>=d["_start"])
        return d,a
    def fit(self,table,entities,anchor=0.):
        d,_=self._past(table,entities,anchor)
        self.levels_=([str(v) for v in self.levels] if self.levels is not None else sorted(d[self.category_col].dropna().astype(str).unique())) if self.category_col else []
        return self
    def transform(self,table,entities,anchor=0.):
        d,a=self._past(table,entities,anchor); g=d.groupby(self.id_col); ids=a.index
        cols={"n":g.size().reindex(ids,fill_value=0),"last_recency":-g["_start"].max().reindex(ids),"span":(g["_start"].max()-g["_start"].min()).reindex(ids)}
        for tau in self.taus:
            if tau<=0: raise ValueError("Recency scale must be positive.")
            cols[f"recency_{tau:g}"]=np.exp(-cols["last_recency"]/tau)
        if self.end_col:
            cols["completed"]=g["_ended"].count().reindex(ids,fill_value=0)
            cols["duration_mean"]=g["_duration"].mean().reindex(ids)
        if self.category_col:
            labels=d[self.category_col].astype("string")
            for level in self.levels_:
                sub=d[labels==level]; cols[f"cat_{level}_n"]=sub.groupby(self.id_col).size().reindex(ids,fill_value=0)
                cols[f"cat_{level}_recency"]=-sub.groupby(self.id_col)["_start"].max().reindex(ids)
            cols["unknown_category_n"]=d[~labels.isin(self.levels_)].groupby(self.id_col).size().reindex(ids,fill_value=0)
            # Equal-time categories have no identifiable ordering: drop ties for transitions.
            ordered=d[labels.notna()].copy(); ordered=ordered[~ordered.duplicated([self.id_col,"_start"],keep=False)].sort_values([self.id_col,"_start"])
            previous=ordered.groupby(self.id_col)[self.category_col].shift()
            cols["switches"]=ordered[previous.notna()&(previous!=ordered[self.category_col])].groupby(self.id_col).size().reindex(ids,fill_value=0)
        return pd.DataFrame({f"{self.prefix}__{k}":v for k,v in cols.items()},index=ids)

class RobustPreprocessor(BaseEstimator,TransformerMixin):
    """Fold-local support filtering, median imputation, winsorization, rank Gaussian transform, categorical one-hot."""
    def __init__(self,columns=None,prefixes=None,min_nonmissing=.1,min_support=.01,quantiles=(.01,.99),gaussian=True,missing_flags=True,max_categories=30):
        self.columns=columns; self.prefixes=prefixes; self.min_nonmissing=min_nonmissing; self.min_support=min_support
        self.quantiles=quantiles; self.gaussian=gaussian; self.missing_flags=missing_flags; self.max_categories=max_categories
    def fit(self,X,y=None):
        if not isinstance(X,pd.DataFrame) or not X.columns.is_unique: raise ValueError("Unique DataFrame columns required.")
        if not 0<=self.min_nonmissing<=1 or not 0<=self.min_support<1 or not 0<=self.quantiles[0]<self.quantiles[1]<=1 or self.max_categories<1: raise ValueError("Invalid preprocessing configuration.")
        self.specs_={}; self.feature_names_=[]; self.groups_={}
        cols=self.columns if self.columns is not None else list(X.columns)
        for c in cols:
            if c not in X: raise ValueError(f"Missing column {c}")
            if self.prefixes and not str(c).startswith(tuple(self.prefixes)): continue
            s=X[c]
            if pd.api.types.is_numeric_dtype(s):
                a=pd.to_numeric(s,errors="coerce").replace([np.inf,-np.inf],np.nan); v=a.dropna()
                if len(v)<max(2,self.min_nonmissing*len(X)) or v.nunique()<2 or len(v)-v.value_counts().max()<max(1,self.min_support*len(X)): continue
                q=v.quantile(list(self.quantiles)).to_numpy(); m=v.median()
                clipped=np.clip(v.to_numpy(),*q); levels=np.sort(clipped) if self.gaussian and v.nunique()>10 else None
                spec={"kind":"num","lo":q[0],"hi":q[1],"med":m,"levels":levels,"flag":self.missing_flags and a.isna().any()}
                z=self._numeric(a,spec); spec["mu"]=z.mean(); spec["sd"]=max(z.std(),1e-8)
                names=[str(c)]+([str(c)+"__missing"] if spec["flag"] else [])
            else:
                a=s.astype("string"); counts=a.value_counts()
                if len(counts)<2 or a.notna().mean()<self.min_nonmissing: continue
                levels=[str(k) for k,v in counts.items() if v>=max(1,self.min_support*len(X))][:self.max_categories]
                if not levels: continue
                spec={"kind":"cat","levels":levels}; names=[f"{c}={v}" for v in levels]+[f"{c}=<OTHER_OR_MISSING>"]
            self.specs_[c]=spec; start=len(self.feature_names_); self.feature_names_.extend(names)
            self.groups_.setdefault(str(c).split("__")[0],[]).extend(range(start,start+len(names)))
        if not self.feature_names_: raise ValueError("No supported feature.")
        return self
    @staticmethod
    def _numeric(s,spec):
        z=np.clip(s.fillna(spec["med"]).to_numpy(float),spec["lo"],spec["hi"])
        levels=spec["levels"]
        if levels is not None:
            r=.5*(np.searchsorted(levels,z,"left")+np.searchsorted(levels,z,"right"))
            z=norm.ppf(np.clip((r+.5)/(len(levels)+1),.002,.998))
        return z
    def transform(self,X):
        blocks=[]
        for c,spec in self.specs_.items():
            s=X[c] if c in X else pd.Series(np.nan,index=X.index)
            if spec["kind"]=="num":
                s=pd.to_numeric(s,errors="coerce").replace([np.inf,-np.inf],np.nan)
                blocks.append(np.clip((self._numeric(s,spec)-spec["mu"])/spec["sd"],-8,8)[:,None])
                if spec["flag"]: blocks.append(s.isna().to_numpy(float)[:,None])
            else:
                a=s.astype("string"); b=np.column_stack([(a==v).fillna(False).to_numpy(float) for v in spec["levels"]])
                blocks.append(np.c_[b,1-b.sum(axis=1)])
        return np.column_stack(blocks)
    def get_feature_names_out(self): return np.asarray(self.feature_names_,object)

def historical_count(events,observations,id_col,event_time,observation_time,include_anchor=False):
    """Count past entity records at each observation; no future full-sample client count.
    Event and observation time axes must be comparable (numbers or uniform timestamps).
    """
    if events[event_time].isna().any() or observations[observation_time].isna().any(): raise ValueError("Missing time.")
    index={k:np.sort(g[event_time].to_numpy()) for k,g in events.groupby(id_col)}
    return pd.Series([np.searchsorted(index[k],v,side="right" if include_anchor else "left") if k in index else 0 for k,v in zip(observations[id_col],observations[observation_time])],index=observations.index,name="past_count")
