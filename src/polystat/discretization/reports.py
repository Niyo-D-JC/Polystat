"""Descriptive bin summaries and independent tests for frozen discretizations."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..common import bh
from .splits import pair_test


@dataclass
class BinValidation:
    """Hold omnibus between-class, adjacent-pair and within-class diagnostics, including adjusted p-values.

    Attributes
    ----------
    between : pandas.DataFrame
        Omnibus tests comparing the outcome across the fitted groups.
    adjacent : pandas.DataFrame
        Tests comparing successive ordered groups for separation.
    within : pandas.DataFrame
        Tests for residual heterogeneity among observations assigned to the same group.
    """
    between: pd.DataFrame
    adjacent: pd.DataFrame
    within: pd.DataFrame


@dataclass
class BinStability:
    """Store PSI totals and class-level population contributions, frequencies and outcome changes by period.

    Attributes
    ----------
    summary : pandas.DataFrame
        Aggregate results across observations.
    detail : pandas.DataFrame
        Row-level contributions underlying the aggregate results.
    """
    summary: pd.DataFrame
    detail: pd.DataFrame


def table(spec):
    """Rebuild a labeled table from training aggregates, using smoothing only on supported classes.

    Parameters
    ----------
    spec : mapping
        Frozen boundaries, group labels and training statistics for one variable.

    Returns
    -------
    pandas.DataFrame
        Group boundaries, support and fitted target summaries, indexed by group code.
    """
    edges = [-np.inf, *spec["cuts"], np.inf]
    rows = []
    for i, label in enumerate(spec["labels"]):
        kind = "regular" if label.startswith("B") else "special" if label.startswith("SPECIAL") else label.lower()
        numeric = kind == "regular" and not spec["categorical"]
        members = spec["groups"][i] if kind == "regular" and spec["categorical"] else []
        if kind == "special":
            members = [spec["special"][int(label.split("_")[1])-1]]
        bounds = (edges[i], edges[i+1]) if numeric else (np.nan,np.nan)
        description = f"[{bounds[0]}, {bounds[1]})" if numeric else ", ".join(map(str,members)) or label
        rows.append(dict(bin=label, kind=kind, lower=bounds[0], upper=bounds[1], members=members,
                         description=description, locked_left=numeric and bounds[0] in spec["fixed"],
                         n=spec["counts"][i], target_mean=spec["means"][i], reference=label == spec["reference"]))
    out = pd.DataFrame(rows).set_index("bin")
    out["target_mean"] = out.target_mean.astype(float)
    out["frequency"] = out.n/out.n.sum()
    out["delta_vs_reference"] = out.target_mean-out.loc[spec["reference"],"target_mean"]
    if spec["events"] is not None:
        out["event"], out["event_rate"] = spec["events"], out.target_mean
        out["non_event"] = out.n-out.event
        supported = out.n > 0
        smooth = spec["smoothing"]
        good = (out.non_event+smooth)/(out.non_event.sum()+smooth*supported.sum())
        bad = (out.event+smooth)/(out.event.sum()+smooth*supported.sum())
        out["woe"] = np.where(supported, np.log(good/bad), 0.)
        out["iv"] = (good-bad)*out.woe
        out["woe_vs_reference"] = out.woe-out.loc[spec["reference"],"woe"]
    return out


def _omnibus(samples, binary):
    """Test group independence by Pearson chi-square or Kruskal–Wallis and flag small expected cells.

    Parameters
    ----------
    samples : sequence
        Outcome vectors grouped by fitted class.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    """
    name = "chi2" if binary else "kruskal"
    samples = [v for v in samples if len(v)]
    if len(samples) < 2:
        return name, np.nan, np.nan, "Insufficient groups"
    if np.ptp(np.concatenate(samples)) == 0:
        return name, 0., 1., "Constant outcome"
    if binary:
        stat, p, _, expected = stats.chi2_contingency([[len(a)-a.sum(), a.sum()] for a in samples], correction=False)
        return name, stat, p, "Small expected counts" if expected.min() < 5 else ""
    stat, p = stats.kruskal(*samples)
    return name, stat, p, "Small samples" if min(map(len,samples)) < 5 else ""


def validate(specs, frame, bins, y, binary, subgroup, alpha):
    """Compare regular groups, consecutive pairs and subgroups inside each supported bin.

    Parameters
    ----------
    specs : mapping
        Fitted bin definitions keyed by predictor.
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    bins : pandas.DataFrame
        Bin labels assigned to each observation by the fitted transformer.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    subgroup : array-like
        Aligned comparison labels for testing residual heterogeneity inside each bin.
    alpha : float
        Test size as a fraction. Smaller values require stronger evidence against the null.

    Returns
    -------
    BinValidation
        Test tables with multiplicity adjustments for separation and residual subgroup differences.
    """
    between, adjacent, within = [], [], []
    for name,spec in specs.items():
        labels = bins[name].to_numpy()
        regular = [v for v in spec["labels"] if v.startswith("B")]
        samples = [y[labels == v] for v in regular]
        test, stat, p, note = _omnibus(samples,binary)
        between.append([name,sum(map(len,samples)),test,stat,p,note])
        for a,b,left,right in zip(regular,regular[1:],samples,samples[1:]):
            if len(left) and len(right):
                test,stat,p = pair_test(left,right,binary,spec["test"])
                delta = right.mean()-left.mean()
                note = _omnibus([left,right],True)[3] if binary else ""
            else:
                test,stat,p,delta,note = None,np.nan,np.nan,np.nan,"Empty class"
            adjacent.append([name,a,b,len(left),len(right),delta,test,stat,p,note])
        for label in spec["labels"]:
            ix = labels == label
            if not ix.any():
                continue
            if subgroup is not None:
                key = subgroup[ix]
            elif spec["categorical"] or not label.startswith("B"):
                key = frame[name].to_numpy()[ix]
            else:
                x = frame[name].to_numpy()[ix].astype(float)
                key = x >= np.unique(x)[len(np.unique(x))//2]
            indices = pd.Series(key).groupby(pd.Series(key),sort=False,observed=True,dropna=False).indices
            test,stat,p,note = _omnibus([y[ix][idx] for idx in indices.values()],binary)
            within.append([name,label,int(ix.sum()),len(indices),test,stat,p,note])
    def adjusted(rows, fields):
        """Correct separately across each diagnostic family, retaining untestable rows as missing.

        Parameters
        ----------
        rows : list
            Individual test records to adjust together.
        fields : sequence of str
            Test-result fields to include in multiplicity correction.
        """
        result = pd.DataFrame(rows,columns=fields+["test","statistic","p_value","note"])
        result["q_value"] = bh(result.p_value)
        result["reject"] = (result.q_value <= alpha).astype("boolean").where(result.q_value.notna())
        return result
    return BinValidation(adjusted(between,["variable","n"]),
        adjusted(adjacent,["variable","left","right","n_left","n_right","delta_mean"]),
        adjusted(within,["variable","bin","n","subgroups"]))


def stability(tables, bins, y, period, epsilon):
    """Compute PSI on the complete fixed support with additive smoothing of proportions.

    Parameters
    ----------
    tables : dict
        Named result tables, keyed by diagnostic or report section.
    bins : pandas.DataFrame
        Bin labels assigned to each observation by the fitted transformer.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    period : array-like
        Reporting period for each row, used to track population and response changes.
    epsilon : float
        Positive floor used to stabilize logarithms for cells with zero frequency.

    Returns
    -------
    BinStability
        Aggregate indices and group-level contributions by period.
    """
    keys = pd.Series(period)
    rows, totals = [], []
    for date, ix in keys.groupby(keys,observed=True,sort=True).indices.items():
        for name,base in tables.items():
            labels = bins[name].iloc[ix].to_numpy()
            n = pd.Series(labels).value_counts().reindex(base.index,fill_value=0)
            p = (base.frequency+epsilon)/(1+len(base)*epsilon)
            q = (n/len(ix)+epsilon)/(1+len(base)*epsilon)
            psi = (q-p)*np.log(q/p)
            totals.append(dict(period=date, variable=name, n=len(ix), psi=psi.sum()))
            means = pd.Series(y[ix]).groupby(labels).mean().reindex(base.index)
            rows.append(pd.DataFrame(dict(period=date,variable=name,n=n,frequency=n/len(ix),
                train_frequency=base.frequency,psi=psi,target_mean=means,train_mean=base.target_mean,
                delta_mean=means-base.target_mean,reference=base.reference)).reset_index())
    return BinStability(pd.DataFrame(totals),pd.concat(rows,ignore_index=True))


def plot(tables, name, monitoring):
    """Overlay bin population and target levels or draw both paths across monitoring periods.

    Parameters
    ----------
    tables : dict
        Named result tables, keyed by diagnostic or report section.
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    monitoring : BinStability
        Out-of-sample class proportions and response means returned by stability.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    from plotly.subplots import make_subplots
    fig = make_subplots(specs=[[{"secondary_y":True}]])
    t = tables[name]
    if monitoring is None:
        labels = [str(i)+(" ★" if ref else "") for i,ref in t.reference.items()]
        fig.add_bar(x=labels,y=t.frequency,name="Population",customdata=t.description.to_numpy(),
                    hovertemplate="%{x} · %{customdata}<br>%{y:.2%}<extra></extra>")
        fig.add_scatter(x=labels,y=t.target_mean,name="Cible moyenne",mode="lines+markers",secondary_y=True)
    else:
        subset = monitoring.detail[monitoring.detail.variable == name]
        for label,group in subset.groupby("bin",sort=False):
            periods = group.period.astype(str) if isinstance(group.period.dtype,pd.PeriodDtype) else group.period
            fig.add_bar(x=periods,y=group.frequency,name=label,legendgroup=label)
            fig.add_scatter(x=periods,y=group.target_mean,mode="lines+markers",name=label+" · cible",
                            secondary_y=True,legendgroup=label)
        fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Part de la population",tickformat=".0%",secondary_y=False)
    fig.update_yaxes(title="Cible moyenne",secondary_y=True)
    return fig.update_layout(title=f"{name} · référence {t.index[t.reference][0]}",template="plotly_white")
