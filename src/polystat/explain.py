"""Out-of-sample interpretation; block permutations preserve within-block relationships."""
from .progress import track
import numpy as np
import pandas as pd
from .common import DEFAULT_RANDOM_STATE,rng,finite

def grouped_permutation(predict,X,y,metric,groups=None,repeats=5,higher_is_better=True,random_state=DEFAULT_RANDOM_STATE):
    """Permute related predictor columns together and summarize repeated changes in the supplied
    validation performance measure.

    Parameters
    ----------
    predict : callable
        Function mapping a predictor table to one prediction per row.
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    metric : callable
        Score function evaluated on observed outcomes and model predictions.
    groups : mapping, optional
        Feature families mapped to columns that must be perturbed together.
    repeats : int, default=5
        Number of independent repetitions used to average random perturbations.
    higher_is_better : bool, default=True
        True for a score to maximize, false for a loss. Positive importance denotes deterioration
        after shuffling.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    pandas.DataFrame
        Loss of performance after shuffling each feature family together. Larger positive drops
        indicate greater reliance on that family.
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

    Parameters
    ----------
    predict : callable
        Function mapping a predictor table to one prediction per row.
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    feature : str
        Original predictor whose marginal influence is summarized.
    grid : array-like, optional
        Predictor values at which to average the modified predictions.
    n_grid : int, default=20
        Number of evaluation points when no explicit grid is supplied.

    Returns
    -------
    pandas.DataFrame
        Mean prediction at each imposed predictor level. This can involve implausible combinations
        of correlated fields.
    """
    a=pd.to_numeric(X[feature],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
    grid=np.unique(np.quantile(a,np.linspace(.02,.98,n_grid))) if grid is None else finite(grid,1)
    rows=[]
    for g in track(grid, "Dépendance partielle"):
        z=X.copy(); z[feature]=float(g); p=finite(predict(z),1)
        rows.append({"value":g,"mean_prediction":p.mean()})
    return pd.DataFrame(rows)
def ale(predict,X,feature,bins=10):
    """First-order accumulated local effects on numeric feature; centered on empirical mass.

    Parameters
    ----------
    predict : callable
        Function mapping a predictor table to one prediction per row.
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    feature : str
        Original predictor whose marginal influence is summarized.
    bins : int, default=10
        Requested number of intervals for a numeric variable.

    Returns
    -------
    pandas.DataFrame
        Centered accumulated local changes in the model output by predictor interval.
    """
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
    """Tree impurity/algorithm-native importance—not permutation importance.

    Parameters
    ----------
    estimator : estimator
        Estimator implementing the fitting and prediction interface required by the study.
    feature_names : sequence of str, optional
        Labels in the estimator’s fitted column order.

    Returns
    -------
    pandas.DataFrame
        Model-specific importance values aligned to predictor labels.
    """
    if hasattr(estimator,"feature_importances_"):
        z=np.asarray(estimator.feature_importances_); kind="native_tree_importance"
    elif hasattr(estimator,"coef_"):
        z=np.asarray(estimator.coef_); z=np.mean(abs(z),axis=0) if z.ndim>1 else abs(z); kind="absolute_coefficient"
    else: raise ValueError("Estimator does not expose a native importance.")
    return pd.DataFrame({"feature":list(feature_names) if feature_names is not None else list(range(len(z))),"importance":z,"method":kind}).sort_values("importance",ascending=False)

def shap_values(model,X,background=None,random_state=DEFAULT_RANDOM_STATE):
    """Optional SHAP integration; model-agnostic masker uses a caller-selected training background.

    Parameters
    ----------
    model : estimator
        Model used to compute predictions for the requested sample.
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    background : pandas.DataFrame, optional
        Reference rows defining the distribution for SHAP explanations.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    shap.Explanation
        Feature contributions relative to the explainer’s reference distribution.
    """
    try: import shap
    except ImportError as exc: raise ImportError("Install polystat[shap] or shap.") from exc
    if background is None: raise ValueError("Provide background from training data.")
    predict=model if callable(model) else model.predict
    return shap.Explainer(predict,background,seed=random_state)(X)
