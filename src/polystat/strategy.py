"""Descriptive competition diagnostics and explicit, direction-aware Pareto selection."""
from .acceleration.kernels import product as _product
import numpy as np
import pandas as pd

from .monitoring import covariate_shift


def pareto_frontier(table, *, maximize, minimize):
    """Return all nondominated rows, keeping exact ties. Every criterion must be finite.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    maximize : sequence of str
        Objective columns for which larger and smaller values respectively are preferred.
    minimize : sequence of str
        Objective columns for which larger and smaller values respectively are preferred.

    Returns
    -------
    pandas.DataFrame
        Nondominated rows. No retained alternative is worse on every objective than another retained
        alternative.
    """
    columns = list(maximize)+list(minimize)
    if (not columns or len(set(columns))!=len(columns) or not table.index.is_unique or
            not table.columns.is_unique or table.empty):
        raise ValueError("Provide unique criteria and candidate labels.")
    values = table[columns].to_numpy(float,copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Pareto comparisons require finite values.")
    values[:,len(maximize):] *= -1.
    keep = [not ((values>=row).all(axis=1)&(values>row).any(axis=1)).any() for row in values]
    return table.loc[keep].copy()


def structure(d, features, task, y, *, time=None, group=None, domain=None, history=None):
    """Profile a training block. Conflicting replicate labels are a noise screen, not an error rate.

    Parameters
    ----------
    d : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    features : sequence of str
        Names of the variables to use, in design order.
    task : str
        Statistical problem determining the response format, fitting procedure and metrics.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    time : str, optional
        Time, grouping, population and longitudinal roles used to diagnose dependence.
    group : str, optional
        Time, grouping, population and longitudinal roles used to diagnose dependence.
    domain : str, optional
        Time, grouping, population and longitudinal roles used to diagnose dependence.
    history : str, optional
        Time, grouping, population and longitudinal roles used to diagnose dependence.

    Returns
    -------
    pandas.Series
        Development-sample diagnostics for choosing candidate methods and split policies.
    """
    x = d[features]
    n, p = x.shape
    numeric = x.select_dtypes(include="number")
    outliers = 0.
    if numeric.shape[1]:
        low, high = numeric.quantile(.25),numeric.quantile(.75)
        outliers = float(((numeric<low-3*(high-low))|(numeric>high+3*(high-low))).any(axis=1).mean())
    key = history or group
    rows = dict(rows=n, features=p, observations_per_feature=n/p,
                extreme_fraction=outliers, missing_fraction=x.isna().mean().mean(),
                repeated_fraction=x.duplicated(keep=False).mean(),
                groups=d[key].nunique() if key else np.nan,
                domains=d[domain].nunique() if domain else np.nan,
                periods=d[time].nunique() if time else np.nan,
                minority_fraction=pd.Series(y).value_counts(normalize=True).min()
                    if task in ("binary","multiclass") else np.nan,
                censored_fraction=1-y[:,1].mean() if task=="survival" else np.nan,
                longitudinal_fraction=np.nan, nested_in_domains=np.nan,
                within_group_pairs=np.nan, conflicting_labels=np.nan, lag1_dependence=np.nan)
    if key:
        if time:
            rows["longitudinal_fraction"] = d.groupby(key,observed=True)[time].nunique().gt(1).mean()
        if domain:
            rows["nested_in_domains"] = d.groupby(key,observed=True)[domain].nunique().eq(1).mean()
        counts = d[key].value_counts()
        rows["within_group_pairs"] = float((counts*(counts-1)).sum()/max(1,n*(n-1)))
    if task in ("binary","multiclass"):
        ids = pd.util.hash_pandas_object(x,index=False)
        conflict = pd.Series(y,index=x.index).groupby(ids).transform("nunique")
        rows["conflicting_labels"] = (conflict>1).mean()
    if time and task in ("regression","binary"):
        levels = pd.Series(y,index=x.index).groupby(d[time]).mean()
        if len(levels)>3 and levels.iloc[:-1].nunique()>1 and levels.iloc[1:].nunique()>1:
            rows["lag1_dependence"] = levels.autocorr()
    return pd.Series(rows,dtype=float,name="training")


def complexity(fitted, n_features):
    """Count active weights or tree nodes. Transparency tiers are heuristics, not measured fidelity.

    Parameters
    ----------
    fitted : estimator
        Trained candidate for which complexity is estimated.
    n_features : int
        Width of the design presented to the estimator.

    Returns
    -------
    tuple
        Estimated size and interpretability proxies for relative candidate comparisons.
    """
    model = fitted.steps[-1][1] if hasattr(fitted,"steps") else fitted
    if hasattr(model,"coef_"):
        return float(np.count_nonzero(model.coef_)),1.
    if hasattr(model,"tree_"):
        return float(model.tree_.node_count),.75
    if hasattr(model,"estimators_"):
        return float(sum(getattr(getattr(t,"tree_",None),"node_count",1)
                         for t in np.asarray(model.estimators_,dtype=object).ravel())),.25
    if type(model).__name__.startswith("Dummy"):
        return 0.,1.
    return float(n_features),.5


def _score_uncertainty(study,source):
    """Approximate conditional standard error of equal-fold scores, treating fitted models as fixed.

    Aggregate loss influences by independent entity or date when available.
    Concordance is pairwise, so survival retains the descriptive between-fold error.

    Parameters
    ----------
    study : AutoCompetition
        Candidate study containing common folds, models and comparison metrics.
    source : object
        Source sample or score history underlying the comparison.
    """
    clean = study.scores_.loc[study.scores_.scenario.eq("clean")]
    if study.task_=="survival":
        return clean.groupby("model").score.sem()
    errors = {}
    unit = study.group_col or study.history_col or study.time_col
    for model,block in study.oof_.groupby("model"):
        rows = source.iloc[block.row.to_numpy()]
        y = rows[study.response_].to_numpy()
        if study.task_=="multiclass":
            cols = [f"p{i}" for i in range(len(study.labels_))]
            predicted = block[cols].to_numpy()[np.arange(len(y)),pd.Index(study.labels_).get_indexer(y)]
            loss = -np.log(np.clip(predicted,np.finfo(float).eps,1.))
        else:
            loss = (y.astype(float)-block.prediction.to_numpy())**2
        frame = pd.DataFrame(dict(loss=loss,fold=block.fold.to_numpy()))
        groups = frame.groupby("fold").loss
        center = groups.transform("mean")
        influence = (frame.loss-center)/(groups.transform("size")*frame.fold.nunique())
        if study.task_=="regression":
            influence = (influence/(2*np.sqrt(center.replace(0,np.nan)))).fillna(0.)
        if unit is not None:
            frame["unit"] = rows[unit].to_numpy()
            if frame.groupby("fold").unit.nunique().min()<2:
                errors[model] = clean.loc[clean.model.eq(model),"score"].sem()
                continue
            influence = influence.groupby(rows[unit].to_numpy(),observed=True).sum()
        n = len(influence)
        errors[model] = np.sqrt((_product(influence, influence))*n/(n-1)) if n>1 else np.nan
    return pd.Series(errors)


def compare_strategies(study, records, deployment, source):
    """Rank fold-level solutions and choose a normalized minimax compromise if explicitly requested.

    Parameters
    ----------
    study : AutoCompetition
        Candidate study containing common folds, models and comparison metrics.
    records : object
        Validation measurements for the competing procedures.
    deployment : pandas.DataFrame
        Representative sample of the destination population.
    source : object
        Source sample or score history underlying the comparison.

    Returns
    -------
    str
        Winning candidate identifier under the configured objective or Pareto rule.
    """
    measured = pd.DataFrame(records).groupby("model").mean(numeric_only=True)
    table = study.leaderboard_[["clean","stressed","worst","dispersion"]].join(measured)
    table["uncertainty"] = _score_uncertainty(study,source)
    directions = {"clean":1,"stressed":1,"worst":1,"dispersion":-1,"uncertainty":-1,
                  "complexity":-1,"seconds":-1,"interpretability":1}
    weights = study.pareto_weights
    if weights is None:
        weights = dict(clean=1.,stressed=.7,worst=.7,dispersion=.4,uncertainty=.4,
                       complexity=.25,seconds=.1,interpretability=.25)
    if (not weights or set(weights)-set(directions) or
            any(not np.isfinite(v) or v<=0 for v in weights.values())):
        raise ValueError("Choose known Pareto criteria and positive weights.")
    front = pareto_frontier(table,maximize=[c for c in weights if directions[c]>0],
                           minimize=[c for c in weights if directions[c]<0])
    benefit = table[list(weights)]*pd.Series({c:directions[c] for c in weights})
    regret = (benefit.max()-benefit)/(benefit.max()-benefit.min()).replace(0,1)
    weighted = regret*pd.Series(weights)
    table["max_regret"],table["mean_regret"] = weighted.max(axis=1),weighted.mean(axis=1)
    table["pareto"] = table.index.isin(front.index)
    study.strategies_ = table
    study.frontier_ = table.loc[front.index].sort_values(["max_regret","mean_regret"],kind="stable")
    study.deployment_shift_ = (pd.DataFrame() if deployment is None else
                               covariate_shift(source,deployment,columns=study.features_))
    return study.frontier_.index[0] if study.selection=="pareto" else study.leaderboard_.index[0]
