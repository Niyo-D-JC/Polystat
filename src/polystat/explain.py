"""Out-of-sample interpretation; block permutations preserve within-block relationships."""
from .progress import track
import numpy as np
import pandas as pd
from .common import DEFAULT_RANDOM_STATE,rng,finite

def grouped_permutation(predict,X,y,metric,groups=None,repeats=5,higher_is_better=True,random_state=DEFAULT_RANDOM_STATE):
    """Permute related predictor columns together and summarize repeated changes in the supplied
    validation performance measure.
    """
    if repeats<1: raise ValueError("Positive repeats required.")
    groups=groups or {c:[c] for c in X}; gen=rng(random_state); base=float(metric(y,predict(X))); rows=[]
    for name,cols in track(groups.items(), "Permutations groupées"):
        cols=list(cols)
        if not cols or not set(cols).issubset(X): raise ValueError(f"Unknown or empty group {name}")
        values=[]
        for _ in range(repeats):
            z=X.copy(); ix=gen.permutation(len(z))
            # Assign by position while preserving each column's dtype.
            for c in cols: z[c]=X[c].iloc[ix].to_numpy()
            value=float(metric(y,predict(z))); values.append((base-value)*(1 if higher_is_better else -1))
        rows.append({"feature":name,"mean_drop":np.mean(values),"std":np.std(values,ddof=1) if repeats>1 else 0.,"repeats":repeats,"baseline":base})
    return pd.DataFrame(rows).sort_values("mean_drop",ascending=False)

def partial_dependence(predict,X,feature,grid=None,n_grid=20):
    """Evaluate mean fitted response over a grid by replacing one predictor while retaining all other
    observed values.
    """
    a=pd.to_numeric(X[feature],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
    grid=np.unique(np.quantile(a,np.linspace(.02,.98,n_grid))) if grid is None else finite(grid,1)
    rows=[]
    for g in track(grid, "Dépendance partielle"):
        z=X.copy(); z[feature]=float(g); p=finite(predict(z),1)
        rows.append({"value":g,"mean_prediction":p.mean()})
    return pd.DataFrame(rows)
def ale(predict,X,feature,bins=10):
    """First-order accumulated local effects on numeric feature; centered on empirical mass."""
    a=pd.to_numeric(X[feature],errors="coerce"); valid=np.isfinite(a); z=X.loc[valid].copy(); a=a[valid].to_numpy()
    edges=np.unique(np.quantile(a,np.linspace(0,1,bins+1)))
    if len(edges)<2: raise ValueError("ALE needs variation.")
    idx=np.searchsorted(edges[1:-1],a,side="right"); rows=[]
    for i in track(range(len(edges)-1), "Effets locaux"):
        block=z.iloc[np.flatnonzero(idx==i)].copy()
        if block.empty: continue
        low=block.copy(); high=block.copy(); low[feature]=edges[i]; high[feature]=edges[i+1]
        effect=np.mean(finite(predict(high),1)-finite(predict(low),1))
        rows.append({"lower":edges[i],"upper":edges[i+1],"value":(edges[i]+edges[i+1])/2,"local_effect":effect,"n":len(block)})
    table=pd.DataFrame(rows); acc=table.local_effect.cumsum()-.5*table.local_effect
    table["ALE"]=acc-np.average(acc,weights=table.n); return table

def native_importance(estimator,feature_names=None):
    """Tree impurity/algorithm-native importance—not permutation importance."""
    if hasattr(estimator,"feature_importances_"):
        z=np.asarray(estimator.feature_importances_); kind="native_tree_importance"
    elif hasattr(estimator,"coef_"):
        z=np.asarray(estimator.coef_); z=np.mean(abs(z),axis=0) if z.ndim>1 else abs(z); kind="absolute_coefficient"
    else: raise ValueError("Estimator does not expose a native importance.")
    return pd.DataFrame({"feature":list(feature_names) if feature_names is not None else list(range(len(z))),"importance":z,"method":kind}).sort_values("importance",ascending=False)

def shap_values(model,X,background=None,random_state=DEFAULT_RANDOM_STATE):
    """Optional SHAP integration; model-agnostic masker uses a caller-selected training background."""
    try: import shap
    except ImportError as exc: raise ImportError("Install polystat[shap] or shap.") from exc
    if background is None: raise ValueError("Provide background from training data.")
    predict=model if callable(model) else model.predict
    return shap.Explainer(predict,background,seed=random_state)(X)
