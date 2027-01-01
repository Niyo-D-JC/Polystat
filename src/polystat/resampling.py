"""Clustered refits and paired uncertainty for inferred partitions and credit portfolios."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone

from .common import DEFAULT_RANDOM_STATE
from .data import as_frame
from .leakage import aligned
from .progress import track
from .uncertainty import _indices, BootstrapResult


def _sampler(index,random_state,clusters,block_size,periods):
    """Sample intact individuals or moving blocks of distinct ordered dates, preserving all rows per date.

    Parameters
    ----------
    index : pandas.Index
        Row labels used to align values and restore the output order.
    random_state : int
        Seed for reproducible random draws with unchanged data and settings.
    clusters : array-like
        One sampling-unit label per row. Resample all rows of a unit together to retain dependence.
    block_size : int
        Length of contiguous blocks sampled together to preserve local time dependence.
    periods : array-like
        Ordered time labels paired with observations for block resampling.
    """
    rng = np.random.default_rng(random_state)
    if clusters is not None:
        clusters = aligned(clusters,index,"clusters")
    dates = None if periods is None else aligned(periods,index,"periods")
    return _indices(len(index),rng,clusters,block_size,dates)


def _check(draws,confidence):
    """Check requested coverage and minimum simulation count.

    Parameters
    ----------
    draws : int
        Number of attempted replications, including rejected draws.
    confidence : float
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    """
    if not isinstance(draws,int) or draws<20 or not 0<confidence<1:
        raise ValueError("Use at least twenty replicates and a confidence level in (0,1).")


def _summary(point,samples,confidence,draws):
    """Calculate percentile bounds and valid counts on a common parameter index.

    Parameters
    ----------
    point : object
        Estimates from the original sample before resampling.
    samples : pandas.DataFrame
        Replicate estimates used to derive intervals and assess stability.
    confidence : float
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    draws : int
        Number of attempted replications, including rejected draws.
    """
    tail = (1-confidence)/2
    table = pd.DataFrame(dict(estimate=point,mean=samples.mean(),lower=samples.quantile(tail),
                              upper=samples.quantile(1-tail),se=samples.std(),valid=samples.count(),draws=draws))
    table.loc[table.valid<2,["lower","upper"]] = np.nan
    return table


@dataclass
class PartitionUncertainty:
    """Summaries, matched replicate values, class-count changes and refits rejected by constraints.

    Attributes
    ----------
    summary : pandas.DataFrame
        Aggregate results across observations.
    samples : pandas.DataFrame
        Replicate estimates used to derive intervals and assess stability.
    counts : pandas.DataFrame
        Support counts recording the replicates available for each estimate.
    failures : pandas.DataFrame
        Record of fits that did not produce usable estimates.
    """
    summary: pd.DataFrame
    samples: pd.DataFrame
    counts: pd.DataFrame
    failures: pd.DataFrame


def selection_uncertainty(selector,X,y,*,n_resamples=100,clusters=None,block_size=None,
                          periods=None,random_state=DEFAULT_RANDOM_STATE):
    """Recompute every configured selection rule on fresh training draws, including internal CV.

    Individual frequencies in the result are descriptive. Group the draws by original
    observation when no time/group role is configured, preventing duplicated individuals
    entering both sides of the selector's internal validation. For panels supply the
    actual entity key and use a clustered or time-block design.

    Parameters
    ----------
    selector : estimator
        Unfitted selection rule cloned and trained in each replicate.
    X : pandas.DataFrame
        Predictor matrix with one row per observation. At scoring time keep the fitted column names
        and units.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    n_resamples : int, default=100
        Number of bootstrap samples drawn with replacement.
    clusters : array-like, optional
        One sampling-unit label per row. Resample all rows of a unit together to retain dependence.
    block_size : int, optional
        Length of contiguous blocks sampled together to preserve local time dependence.
    periods : array-like, optional
        Ordered time labels paired with observations for block resampling.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    BootstrapResult
        Selection frequencies and replicate indicators per original feature. Values near one
        indicate consistent inclusion under the resampling scheme.
    """
    _check(n_resamples,.95)
    d = as_frame(X)
    target = aligned(y,d.index,"target")
    if clusters is None and selector.group_col and periods is None:
        clusters = d[selector.group_col]
    if periods is None and selector.time_col and block_size is not None:
        periods = d[selector.time_col]
    sample = _sampler(d.index,random_state,clusters,block_size,periods)
    ids = aligned(clusters,d.index,"cluster") if clusters is not None else pd.Series(np.arange(len(d)))
    rows = []
    for draw in track(range(n_resamples),"Réestimation complète de la sélection"):
        ix = sample()
        frame = d.iloc[ix].reset_index(drop=True)
        fitted = clone(selector)
        if not selector.time_col and not selector.group_col:
            name = "_sampling_unit"
            while name in frame:
                name += "_"
            frame[name] = ids.iloc[ix].to_numpy()
            fitted.set_params(group_col=name)
        fitted.fit(frame,target.iloc[ix].reset_index(drop=True))
        rows.append(fitted.audit_[["decision","reason","conditional_gain","permutation"]]
                    .reset_index().assign(draw=draw))
    samples = pd.concat(rows,ignore_index=True)
    counts = pd.crosstab(samples.variable,samples.decision).reindex(
        columns=["Conserver","Réexaminer","Exclure"],fill_value=0)
    summary = counts.div(n_resamples).rename(columns={"Conserver":"selection_frequency",
        "Réexaminer":"review_frequency","Exclure":"exclusion_frequency"})
    summary["draws"] = n_resamples
    return BootstrapResult(summary,samples)


def binning_uncertainty(discretizer,X,y,*,n_resamples=200,confidence=.95,clusters=None,
                        block_size=None,periods=None,random_state=DEFAULT_RANDOM_STATE):
    """Refit the whole partition on each development sample.

    Compare cut ranks only when the number of cuts matches the full sample.
    Measure WoE at a fixed observed representative of each original bin, even
    when bin counts vary. IV is the sum over the current fitted partition.
    Failed fits and counts of usable draws are exposed rather than replaced.

    Parameters
    ----------
    discretizer : Discretizer
        Binning specification refitted in every replicate, including its reference choice.
    X : pandas.DataFrame
        Predictor matrix with one row per observation. At scoring time keep the fitted column names
        and units.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    n_resamples : int, default=200
        Number of bootstrap samples drawn with replacement.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    clusters : array-like, optional
        One sampling-unit label per row. Resample all rows of a unit together to retain dependence.
    block_size : int, optional
        Length of contiguous blocks sampled together to preserve local time dependence.
    periods : array-like, optional
        Ordered time labels paired with observations for block resampling.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    PartitionUncertainty
        Replicate estimates, intervals, support and fit failures. Check support when different
        samples yield different numbers of groups.
    """
    _check(n_resamples,confidence)
    d = as_frame(X)
    target = aligned(y,d.index,"target")
    sample = _sampler(d.index,random_state,clusters,block_size,periods)
    initial = clone(discretizer).fit(d,target)
    labels = initial.transform_bins(d)
    probes = {}
    for c,t in initial.tables_.items():
        if "woe" not in t:
            continue
        for label in t.index[t.n>0]:
            values = d[c].loc[labels[c]==label]
            if pd.api.types.is_numeric_dtype(values) and values.notna().any():
                values = values.sort_values()
            probes[c,label] = values.iloc[len(values)//2]
    def collect(model):
        """Map one partition to common original class anchors and comparable order statistics.

        Parameters
        ----------
        model : estimator
            Model used to compute predictions for the requested sample.
        """
        from .discretization.rules import assign
        row = {}
        for c,table in model.tables_.items():
            cuts = model.cutpoints_.get(c,[])
            for j in range(len(initial.cutpoints_.get(c,[]))):
                row[c,"cut",str(j+1)] = cuts[j] if len(cuts)==len(initial.cutpoints_[c]) else np.nan
            if "iv" in table:
                row[c,"iv","all"] = table.iv.sum()
            row[c,"classes","regular"] = float(table.kind.eq("regular").sum())
        for (c,label),anchor in probes.items():
            b = assign(pd.Series([anchor],name=c),model.specs_[c])[0]
            table = model.tables_[c]
            row[c,"woe",label] = table.loc[b,"woe"] if table.loc[b,"n"] else np.nan
        return row
    point = pd.Series(collect(initial))
    point.index.names = ["variable","statistic","anchor"]
    records,errors,counts = {},[],[]
    for i in track(range(n_resamples),"Réestimation des coupures"):
        ix = sample()
        try:
            model = clone(discretizer).fit(d.iloc[ix].reset_index(drop=True),target.iloc[ix].reset_index(drop=True))
        except ValueError as exc:
            errors.append(dict(draw=i,reason=str(exc)))
            continue
        records[i] = collect(model)
        counts.extend(dict(draw=i,variable=c,classes=int(t.kind.eq("regular").sum())) for c,t in model.tables_.items())
    if len(records)<2:
        raise ValueError("Insufficient valid refits. Check event counts and protected cuts.")
    samples = pd.DataFrame.from_dict(records,orient="index").reindex(columns=point.index)
    samples.columns = point.index
    return PartitionUncertainty(_summary(point,samples,confidence,n_resamples),samples,
                                pd.DataFrame(counts),pd.DataFrame(errors,columns=["draw","reason"]))


def scenario_uncertainty(parameters,evaluate,*,confidence=.95):
    """Evaluate one method on each joint parameter draw. Preserve correlations across parameters.

    parameters contains equally weighted draws. evaluate receives a copy of one Series
    and returns a finite scalar or a named vector with a fixed schema. The reported
    range describes the supplied distribution, not a confidence guarantee.

    Parameters
    ----------
    parameters : pandas.DataFrame
        Joint parameter draws, one row per scenario realization.
    evaluate : callable
        Function mapping a single parameter draw to named numerical outputs.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.

    Returns
    -------
    BootstrapResult
        Empirical estimates and dispersion across the supplied joint parameter draws.
    """
    data = as_frame(parameters)
    if len(data)<2 or not 0<confidence<1 or data.isna().any().any():
        raise ValueError("Provide at least two complete joint parameter draws.")
    rows = []
    for _,row in track(data.iterrows(),"Scénarios paramétriques",total=len(data)):
        result = evaluate(row.copy())
        values = pd.Series({"value":result} if np.isscalar(result) else result,dtype=float)
        if values.empty or not values.index.is_unique or not np.isfinite(values).all() or (
                rows and not rows[0].index.equals(values.index)):
            raise ValueError("Parameter draws need comparable finite outputs.")
        rows.append(values)
    draws = pd.DataFrame(rows,index=data.index)
    summary = _summary(draws.mean(),draws,confidence,len(draws)).rename(columns={"se":"sd"})
    return BootstrapResult(summary,draws)


def credit_uncertainty(estimator,training,evaluation,*,n_resamples=100,confidence=.95,
                       clusters=None,block_size=None,periods=None,scenario_draws=None,
                       scenario=None,random_state=DEFAULT_RANDOM_STATE):
    """Jointly refit PD, LGD and EAD/CCF on each resample, then aggregate on a fixed book.

    Optional scenario_draws supplies exactly one parameter row per bootstrap draw.
    scenario receives (component_predictions, parameter_row) and returns aligned
    PD, LGD and EAD columns. Portfolio EL is recomputed contract by contract.
    Component means and total exposure are returned for every paired draw.

    Parameters
    ----------
    estimator : estimator
        Estimator implementing the fitting and prediction interface required by the study.
    training : pandas.DataFrame
        Development observations resampled before each component refit.
    evaluation : pandas.DataFrame
        Fixed scoring population used for every replication.
    n_resamples : int, default=100
        Number of bootstrap samples drawn with replacement.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    clusters : array-like, optional
        One sampling-unit label per row. Resample all rows of a unit together to retain dependence.
    block_size : int, optional
        Length of contiguous blocks sampled together to preserve local time dependence.
    periods : array-like, optional
        Ordered time labels paired with observations for block resampling.
    scenario_draws : pandas.DataFrame, optional
        Joint parameter draws in replicate order. Supply one row per resample when the scenario
        function uses uncertain parameters.
    scenario : callable, optional
        Function of predicted components and a parameter row returning aligned stressed PD, LGD and
        EAD.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    BootstrapResult
        Joint draw-level PD, LGD, total EAD and loss diagnostics. Comparing total loss across
        replicates retains dependence between components.
    """
    from .credit import expected_loss
    _check(n_resamples,confidence)
    data,book = as_frame(training),as_frame(evaluation)
    params = as_frame(scenario_draws) if scenario_draws is not None else None
    if ((params is None)!=(scenario is None) or book.empty or
            params is not None and (len(params)!=n_resamples or params.isna().any().any())):
        raise ValueError("Supply a book and one joint scenario per draw when using scenario.")
    sample = _sampler(data.index,random_state,clusters,block_size,periods)
    def aggregate(model,draw):
        """Recompute losses on aligned scenario-adjusted components, ignoring stale EL columns.

        Parameters
        ----------
        model : estimator
            Model used to compute predictions for the requested sample.
        draw : object
            Parameter row paired with this refit.
        """
        output = model.predict(book)
        if draw is not None and scenario is not None:
            output = scenario(output.copy(),params.iloc[draw].copy())
        if not output.index.equals(book.index):
            raise ValueError("Scenario changed portfolio row alignment.")
        losses = expected_loss(output["pd"],output["lgd"],output["ead"])
        return dict(pd_mean=output["pd"].mean(),lgd_mean=output.lgd.mean(),
                    ead_total=output.ead.sum(),el_total=np.sum(losses))
    point = pd.Series(aggregate(clone(estimator).fit(data),None))
    records = []
    for i in track(range(n_resamples),"Réestimation conjointe du portefeuille"):
        refit = clone(estimator).fit(data.iloc[sample()].reset_index(drop=True))
        records.append(aggregate(refit,i))
    samples = pd.DataFrame(records)
    return BootstrapResult(_summary(point,samples,confidence,n_resamples),samples)
