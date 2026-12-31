"""Reproducible backtesting by exercise and segment against a declared threshold policy."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..monitoring import population_stability_index
from ..progress import track
from ..validation import _performance
from .sources import read_table


@dataclass(frozen=True)
class BacktestRule:
    """Define one metric, its objective and its outer tolerance on a common scale.

    min requires higher values, max lower values, abs smaller magnitudes and
    range nested [low, high] pairs. Boundaries are inclusive. min_events is
    the minimum number of positive outcomes in a binary cohort.
    """
    metric: str
    direction: str
    target: object
    limit: object = None
    min_n: int = 1
    min_events: int = 0
    source: str = "interne"

    def __post_init__(self):
        """Reject inconsistent policies before consulting any outcomes."""
        if (not isinstance(self.metric,str) or not self.metric.strip() or self.direction not in ("min","max","abs","range")
                or not isinstance(self.min_n,(int,np.integer)) or self.min_n<1
                or not isinstance(self.min_events,(int,np.integer)) or self.min_events<0):
            raise ValueError("Check metric, direction and minimum support.")
        if self.limit is None:
            object.__setattr__(self,"limit",self.target)
        bounds = np.asarray([self.target,self.limit],float)
        if not np.isfinite(bounds).all():
            raise ValueError("Thresholds must be finite.")
        if self.direction=="range":
            if bounds.shape!=(2,2) or not bounds[1,0]<=bounds[0,0]<=bounds[0,1]<=bounds[1,1]:
                raise ValueError("The target band must lie inside the limit band.")
            object.__setattr__(self,"target",tuple(bounds[0].tolist()))
            object.__setattr__(self,"limit",tuple(bounds[1].tolist()))
        else:
            if (bounds.ndim!=1 or (bounds[0]<bounds[1] if self.direction=="min" else bounds[0]>bounds[1])
                    or self.direction=="abs" and bounds[0]<0):
                raise ValueError("Inconsistent target and limit.")
            object.__setattr__(self,"target",float(bounds[0]))
            object.__setattr__(self,"limit",float(bounds[1]))

    def evaluate(self,value):
        """Return pass, watch, fail or unavailable without rounding the observation."""
        if value is None or pd.isna(value) or not np.isfinite(value):
            return "unavailable"
        for bound,status in ((self.target,"pass"),(self.limit,"watch")):
            if self.direction=="range":
                ok = bound[0]<=value<=bound[1]
            elif self.direction=="min":
                ok = value>=bound
            else:
                ok = (abs(value) if self.direction=="abs" else value)<=bound
            if ok:
                return status
        return "fail"


def policies(value):
    """Normalize rules from a file, table or sequence, rejecting ambiguous duplicates."""
    if isinstance(value,BacktestRule):
        value = [value]
    if isinstance(value,dict):
        value = [value]
    if not isinstance(value,(list,tuple)):
        value = read_table(value).to_dict("records")
    rules = []
    for item in value:
        if not isinstance(item,BacktestRule):
            config = {k:v for k,v in item.items() if not (pd.api.types.is_scalar(v) and pd.isna(v))}
            if config.get("direction")=="range":
                import json
                for k in ("target","limit"):
                    if isinstance(config.get(k),str):
                        config[k] = json.loads(config[k])
            for k in ("min_n","min_events"):
                if k in config and float(config[k]).is_integer():
                    config[k] = int(config[k])
            item = BacktestRule(**config)
        rules.append(item)
    if not rules or len({r.metric for r in rules})!=len(rules):
        raise ValueError("Specify a nonempty policy with one rule per metric.")
    return rules


def _policy_gap(rule,row,tolerance):
    """Check declared targets and limits against the independent policy on their original scale."""
    if rule is None or row is None:
        return "non fourni"
    compared = 0
    for key in ("direction","target","limit"):
        v = row.get(key)
        if pd.api.types.is_scalar(v) and pd.isna(v):
            continue
        compared += 1
        if key=="direction":
            if v!=rule.direction:
                return "écart"
        else:
            if isinstance(v,str) and rule.direction=="range":
                import json
                v = json.loads(v)
            actual,expected = np.asarray(v,float),np.asarray(getattr(rule,key),float)
            if actual.shape!=expected.shape or not np.allclose(actual,expected,rtol=0,atol=tolerance):
                return "écart"
    return "rapproché" if compared==3 else "partiel" if compared else "non fourni"


def _label(v):
    """Use a stable text key for numbers and timestamps from separate tables."""
    if isinstance(v,(pd.Timestamp,np.datetime64)):
        stamp = pd.Timestamp(v)
        if stamp.tz is None and stamp==stamp.normalize():
            return str(stamp.date())
        return stamp.isoformat()
    if isinstance(v,(float,np.floating)) and np.isfinite(v) and v.is_integer():
        return str(int(v))
    return str(v)


def _exercises(submitted,period,segment):
    """Index declared results by explicit, unique exercise, population and metric labels."""
    if submitted is None:
        return {}
    frame = read_table(submitted)
    if not {"metric","result"}<=set(frame):
        raise ValueError("Expected exercise columns metric and result.")
    for name,key in (("period",period),("segment",segment)):
        if name not in frame:
            if key and key in frame:
                frame[name] = frame[key]
            else:
                frame[name] = "ALL"
    if frame[["metric","period","segment"]].isna().any().any():
        raise ValueError("Incomplete exercise keys.")
    records = {}
    for position,row in enumerate(frame.to_dict("records"),1):
        row["_record"] = position
        key = tuple(_label(row[k]) for k in ("period","segment","metric"))
        if key in records:
            raise ValueError(f"Duplicate exercise {key}.")
        records[key] = row
    return records


def _groups(d,period,segment,expected):
    """Emit the pooled population and every expected period/segment cell including empty cells."""
    def categories(key):
        """Map levels to presentation labels, reserving ALL for the pooled population."""
        if key is None:
            return []
        values = d[key]
        levels = values.dropna().unique()
        if values.isna().any() or "ALL" in map(_label,levels) or len(set(map(_label,levels)))!=len(levels):
            raise ValueError("Use unique, non-null backtest levels other than ALL.")
        try:
            return [_label(v) for v in sorted(levels)]
        except TypeError:
            return [_label(v) for v in levels]
    dates,parts = categories(period),categories(segment)
    if expected is not None:
        if not period or isinstance(expected,str) or "ALL" in map(str,expected):
            raise ValueError("Expected periods require a period column and valid labels.")
        dates = list(dict.fromkeys([*map(_label,expected),*dates]))
    date_keys = d[period].map(_label) if period else None
    for date in (["ALL"]+dates if dates else ["ALL"]):
        cohort = d if date=="ALL" else d[date_keys==date]
        for group in ["ALL",*parts]:
            yield date,group,cohort if group=="ALL" else cohort[cohort[segment].map(_label)==group]


def valid_rows(d,observed,predicted,exposure,parameter):
    """Check finite outcomes, score support and nonnegative exposure without dropping evidence."""
    values = [pd.to_numeric(d[c],errors="coerce").to_numpy(float,na_value=np.nan)
              for c in (observed,predicted)]
    y,p = values
    w = np.ones(len(d)) if exposure is None else pd.to_numeric(
        d[exposure],errors="coerce").to_numpy(float,na_value=np.nan)
    valid = np.isfinite([y,p,w]).all(axis=0)&(w>=0)
    if parameter in ("binary","pd"):
        valid &= np.isin(y,[0.,1.])&(p>=0)&(p<=1)
    if parameter=="ead":
        valid &= (y>=0)&(p>=0)
    return y,p,w,valid


class BacktestEngine:
    """Recalculate threshold outcomes on pooled, period, segment and period-by-segment cohorts.

    For score-only evidence without observations, pass submitted results as a long table.
    Reported figures remain unverified until matched to a calculable population.
    """
    def __init__(self,rules,*,parameter,observed,predicted,period=None,segment=None,
                 exposure=None,tolerance=1e-8,expected_periods=None):
        """Configure a frozen set of objectives and absolute reconciliation tolerance."""
        self.rules = policies(rules)
        self.parameter,self.observed,self.predicted = parameter,observed,predicted
        self.period,self.segment,self.exposure = period,segment,exposure
        self.tolerance,self.expected_periods = tolerance,expected_periods
        self.binary = parameter in ("binary","pd")
        if (observed==predicted or not 0<=tolerance<np.inf or
                parameter not in ("binary","pd","lgd","ccf","ead","regression") or
                not self.binary and any(r.min_events for r in self.rules)):
            raise ValueError("Check backtest fields, parameter, support and tolerance.")

    def run(self,data=None,*,reference=None,submitted=None):
        """Return one row per rule and exercise including declared, measured and threshold outcomes.

        Invalid inputs invalidate the corresponding cohort. Minimum support applies to
        positive-weight rows. For PSI the comparison uses unweighted score distributions.
        """
        reported = _exercises(submitted,self.period,self.segment)
        ref = read_table(reference) if reference is not None else None
        policy = {r.metric:r for r in self.rules}
        results = []
        def record(key,row,metrics,n,events,reason):
            """Keep the original report distinct from the independent recalculation."""
            date,group,metric = key
            rule = policy.get(metric)
            stated = float(row["result"]) if row and pd.notna(row["result"]) else np.nan
            value = metrics.get(metric,np.nan)
            if rule is None:
                reason = "indicateur sans règle"
            elif not reason and n<rule.min_n:
                reason = "effectif insuffisant"
            elif not reason and events<rule.min_events:
                reason = "défauts insuffisants"
            elif not reason and not np.isfinite(value):
                reason = "indicateur indisponible"
            measured = not reason and np.isfinite(value)
            gap = value-stated if measured and np.isfinite(stated) else np.nan
            match = ("non fourni" if not row else "non vérifiable" if not np.isfinite(gap)
                     else "écart" if abs(gap)>self.tolerance else "rapproché")
            results.append(dict(period=date,segment=group,metric=metric,n=n,events=events,
                direction=rule.direction if rule else "",target=rule.target if rule else None,
                limit=rule.limit if rule else None,source=rule.source if rule else "",
                measured=value,reported=stated,gap=gap,reconciliation=match,
                submitted_record=row["_record"] if row else None,
                policy_match=_policy_gap(rule,row,self.tolerance),
                reported_target=row.get("target") if row else None,reported_limit=row.get("limit") if row else None,
                reported_direction=row.get("direction") if row else None,
                status=rule.evaluate(value) if measured else "unavailable",
                reported_status=rule.evaluate(stated) if rule else "unavailable",reason=reason))
        if data is not None:
            d = read_table(data)
            for date,group,part in track(_groups(d,self.period,self.segment,self.expected_periods),"Exercices"):
                y,p,w,valid = valid_rows(part,self.observed,self.predicted,self.exposure,self.parameter)
                n = int((w>0).sum())
                events = int(((y==1)&(w>0)).sum()) if self.binary else np.nan
                reason = ("cohorte absente" if not len(part) else "données invalides" if not valid.all()
                          else "poids nuls" if not n else "")
                metrics = {}
                if not reason:
                    metrics = _performance(y,p,w,self.binary)
                    metrics.update(n=n,abs_bias=abs(metrics["bias"]),mse=metrics["rmse"]**2,
                                   oe=metrics["observed"]/metrics["predicted"] if metrics["predicted"] else np.nan)
                    if "psi" in policy and ref is not None and self.predicted in ref:
                        base = ref if group=="ALL" else ref[ref[self.segment].map(_label)==group]
                        if len(base):
                            scores = pd.to_numeric(base[self.predicted],errors="coerce")
                            if np.isfinite(scores).all():
                                metrics["psi"] = population_stability_index(scores,p)
                for metric in policy:
                    key = (date,group,metric)
                    record(key,reported.pop(key,None),metrics,n,events,reason)
        for key,row in reported.items():
            record(key,row,{},row.get("n",np.nan),row.get("events",np.nan),"résultat déclaré seul")
        if not results:
            raise ValueError("Provide evaluation data or declared exercises.")
        return pd.DataFrame(results)


def backtest_plot(results,metric,*,segment="ALL"):
    """Plot measured and reported exercise results against target and limit lines."""
    d = results.loc[(results.metric==metric)&(results.segment==str(segment))]
    if d.empty:
        raise ValueError("Unknown metric or segment.")
    if d.period.ne("ALL").any():
        d = d[d.period!="ALL"]
    fig = go.Figure()
    for field,name,mode in (("measured","Recalculé","lines+markers"),("reported","Déclaré","markers")):
        values = d[field].where(d.status!="unavailable") if field=="measured" else d[field]
        if values.notna().any():
            fig.add_scatter(x=d.period.tolist(),y=values.tolist(),mode=mode,name=name,
                            text=d.reconciliation.tolist(),connectgaps=False)
    for field,title,color in (("target","Cible","#09776e"),("limit","Seuil","#a83144")):
        bound = d.iloc[0][field]
        if bound is None:
            continue
        limits = np.atleast_1d(bound)
        if d.iloc[0].direction=="abs":
            limits = [-bound,bound]
        for i,v in enumerate(limits):
            fig.add_scatter(x=d.period.tolist(),y=[v]*len(d),mode="lines",name=title,
                            line=dict(color=color,dash="dot"),legendgroup=title,showlegend=i==0)
    return fig.update_layout(title=f"Backtesting · {metric} · {segment}",xaxis_type="category",
                             template="plotly_white",height=390)
