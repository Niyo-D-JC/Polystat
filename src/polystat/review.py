"""Independent reviews of frozen external predictors and score files."""
from pathlib import Path
import numpy as np
import pandas as pd

from .common import load_model
from .data import as_frame
from .leakage import aligned, leakage_audit
from .progress import track
from .validation import ModelValidation, _performance


def _scores(source,d,features,binary):
    """Call a frozen estimator, aligned callback, score column or Series without exposing outcomes."""
    if isinstance(source,str):
        p = d[source]
    elif isinstance(source,pd.Series):
        p = source
    else:
        x = d[features].copy()
        if binary and hasattr(source,"predict_proba"):
            labels = list(source.classes_)
            if set(labels)!={0,1}:
                raise ValueError("Provide a callback mapping the positive class to a probability.")
            raw = source.predict_proba(x)
            if isinstance(raw,pd.DataFrame) and not raw.index.equals(x.index):
                raise ValueError("Misaligned probabilities.")
            p = np.asarray(raw)[:,labels.index(1)]
        else:
            p = source.predict(x) if hasattr(source,"predict") else source(x)
    values = aligned(p,d.index,"score").to_numpy(float)
    if not np.isfinite(values).all() or binary and ((values<0)|(values>1)).any():
        raise ValueError("Scores must be complete and valid on the target scale.")
    return values


def _fairness(data, fields, y,p,w,binary,cut):
    """Compare weighted cohort errors and threshold rates, retaining small and undefined groups."""
    rows = []
    for field in fields:
        for label, ix in data.groupby(field,dropna=False,observed=True).indices.items():
            a,b,v = y[ix],p[ix],w[ix]
            def mean(z,mask=None):
                """Average over observations satisfying a group-specific condition."""
                use = np.ones(len(a),bool) if mask is None else mask
                return np.average(z[use],weights=v[use]) if v[use].sum()>0 else np.nan
            r = dict(field=field,level=str(label),n=len(ix),weight=v.sum(),observed=mean(a),
                     predicted=mean(b),bias=mean(b-a),mae=mean(abs(b-a)))
            if binary:
                r.update(positive_rate=mean(b>=cut),tpr=mean(b>=cut,a==1),fpr=mean(b>=cut,a==0))
            rows.append(r)
    table = pd.DataFrame(rows)
    for name in (["bias","mae","positive_rate","tpr","fpr"] if binary else ["bias","mae"]):
        table[name+"_gap"] = table.groupby("field")[name].transform(
            lambda z:z.max()-z.min() if z.count()>1 else np.nan)
    return table


def _breaks(d, period, y,p,w):
    """Screen all temporal cuts by the exposure-weighted change in mean residual."""
    frame = pd.DataFrame({"period":d[period].to_numpy(),"error":(p-y)*w,"mass":w,"n":1})
    by = frame.groupby("period",observed=True).sum().sort_index()
    left = by.cumsum().iloc[:-1]
    right = by.sum()-left
    before = left.error/left.mass.replace(0,np.nan)
    after = right.error/right.mass.replace(0,np.nan)
    return pd.DataFrame(dict(n_before=left.n,n_after=right.n,before=before,after=after,
                             change=after-before)).reset_index()


class IndependentValidation(ModelValidation):
    """Review a fixed probability or regression model with the ModelValidation configuration.

    Supply observed and predicted field names at construction. With model=, predicted
    names the score generated internally. A joblib path requires explicit trust. Callbacks
    consume only features. Frozen challengers and parameter variants are never fitted on
    validation outcomes. All diagnostic thresholds are analyst choices.
    """
    def run(self,data,*,model=None,trusted=False,reference=None,scale=None,n_resamples=300,
            block_size=None,design=None,benchmarks=None,variants=None,implementations=None,
            id_col=None,protected=(),decision_threshold=.5,scenarios=(),tolerance=1e-8,
            max_group_gap=None,max_break=None,max_loss_increase=None,ranges=None,actions=None):
        """Return a ValidationResult including evidence, checks, remediation and sensitivity tables.

        design records purpose, method, assumptions and limitations. benchmarks and variants
        map labels to score columns, indexed Series or fitted predictors. implementations
        may also map names to keyed DataFrames containing id_col and the predicted field.
        scenarios are StressScenario objects using an independent reference as their baseline.
        """
        d = as_frame(data)
        ref = as_frame(reference) if reference is not None else None
        binary = self.parameter in ("pd","binary")
        if (not 0<=decision_threshold<=1 or not 0<=tolerance<np.inf or
                any(v is not None and not 0<=v<np.inf for v in (max_break,max_group_gap,max_loss_increase))
                or isinstance(protected,str) or not d.index.is_unique or
                id_col is not None and (d[id_col].isna().any() or not d[id_col].is_unique)):
            raise ValueError("Check review thresholds, identifiers and protected fields.")
        if self.period and d[self.period].isna().any():
            raise ValueError("Complete validation periods are required.")
        if isinstance(model,(str,Path)):
            if trusted is not True:
                raise ValueError("A local joblib file requires trusted=True.")
            model = load_model(model)
        if model is not None:
            if not self.features:
                raise ValueError("Specify approved input features for external predictors.")
            d[self.predicted] = _scores(model,d,self.features,binary)
            if ref is not None:
                ref[self.predicted] = _scores(model,ref,self.features,binary)
        if scenarios and (model is None or ref is None):
            raise ValueError("Perturbations need a frozen model and an independent reference.")
        report = super().run(d,reference=ref,scale=scale,n_resamples=n_resamples,block_size=block_size)
        t = report.tables
        y,p = (d[k].to_numpy(float) for k in (self.observed,self.predicted))
        w = np.ones(len(d)) if self.exposure is None else d[self.exposure].to_numpy(float)
        issues = []
        def check(name,value,limit,action):
            """Record a threshold breach separately from a missing diagnostic."""
            if limit is not None:
                state = "unavailable" if not np.isfinite(value) else "review" if value>limit else "ok"
                issues.append(dict(control=name,value=value,criterion="≤",threshold=limit,status=state,action=action))
        meta = design or {}
        needed = ("purpose","method","assumptions","limitations")
        t["Conception"] = pd.Series({k:str(meta.get(k,"")).strip() for k in dict.fromkeys([*needed,*meta])},
                                    name="description").rename_axis("field").to_frame()
        check("Justifications absentes",sum(not str(meta.get(k) or "").strip() for k in needed),0,
              "Documenter le périmètre, la méthode, les hypothèses et leurs limites.")
        check("Lignes identiques",int(d.duplicated().sum()),0,"Vérifier l’unité statistique des observations.")
        if id_col and ref is not None and id_col in ref:
            check("Clés communes",int(d[id_col].isin(ref[id_col]).sum()),0,
                  "Justifier les observations communes aux deux populations.")
        if self.features:
            leak = leakage_audit(d[self.features],d[self.observed])
            t["Fuites potentielles"] = leak
            check("Proxys de cible",int(leak.blocked.sum()),0,"Examiner l’origine et la disponibilité des champs.")
        for name,(lo,hi) in (ranges or {}).items():
            if lo>hi:
                raise ValueError("Reversed admissible range.")
            check("Hors limites · "+name,int((d[name].notna() & ~d[name].between(lo,hi)).sum()),0,
                  "Rapprocher avec la règle métier et le système source.")
        if self.period:
            changes = _breaks(d,self.period,y,p,w)
            t["Ruptures de biais"] = changes
            check("Rupture maximale",changes.change.abs().max(),max_break,"Vérifier la date et la cause du changement.")
            report.notes.append("La rupture maximale est descriptive après exploration des dates.")
        if protected:
            groups = _fairness(d,protected,y,p,w,binary,decision_threshold)
            t["Écarts entre populations"] = groups
            for key in ("tpr_gap","fpr_gap") if binary else ("bias_gap","mae_gap"):
                check(key,groups[key].max(),max_group_gap,"Contrôler les dénominateurs et l’incertitude par population.")
            report.notes.append("Les écarts descriptifs entre groupes ne déterminent pas leur cause.")
        if binary:
            check("Paramètres de calibration non estimables",
                  int(not np.isfinite(report.metrics.calibration_slope)),0,
                  "Examiner les classes absentes, les scores constants ou la séparation.")
        rows = []
        def assess(name,kind,q,ix):
            """Measure paired deterioration on the same positions and with the same weights."""
            a,b,v = y[ix],p[ix],w[ix]
            if not v.sum():
                raise ValueError("No positive exposure in a stress scenario.")
            metrics = _performance(a,q,v,binary)
            delta = np.average((a-q)**2-(a-b)**2,weights=v)
            rows.append(dict(name=name,kind=kind,delta_mse=delta,
                             mean_abs_change=np.average(abs(q-b),weights=v),**metrics))
            if kind!="baseline":
                check(kind+" · "+name,delta,max_loss_increase,"Analyser la sensibilité et documenter les écarts.")
        full = np.arange(len(d))
        assess("Modèle examiné","baseline",p,full)
        if ref is not None and self.observed in ref:
            avg = np.average(ref[self.observed],weights=ref[self.exposure] if self.exposure else None)
            assess("Moyenne de référence","benchmark",np.full(len(y),avg),full)
        for kind,sources in (("benchmark",benchmarks),("variant",variants)):
            for name,source in (sources or {}).items():
                if isinstance(source,str) and source==self.observed:
                    raise ValueError("An outcome is not a benchmark.")
                assess(name,kind,_scores(source,d,self.features,binary),full)
        if model is not None:
            rng = np.random.default_rng(self.random_state)
            for c in track(self.features,"Sensibilité du modèle figé"):
                modified = d.copy()
                modified[c] = rng.permutation(modified[c].to_numpy())
                assess(c,"permutation",_scores(model,modified,self.features,binary),full)
            for i,scenario in enumerate(scenarios):
                shifted,ix = scenario.apply(d[self.features],ref[self.features],self.random_state+i)
                assess(scenario.name,"stress",_scores(model,shifted,self.features,binary),ix)
        t["Sensibilité et références"] = pd.DataFrame(rows)
        checks = []
        for name,source in (implementations or {}).items():
            if isinstance(source,pd.DataFrame):
                if (not id_col or source[id_col].isna().any() or not source[id_col].is_unique or
                        len(source)!=len(d) or not source[id_col].isin(d[id_col]).all()):
                    raise ValueError("Implementation must have the same unique observation keys.")
                source = d[id_col].map(source.set_index(id_col)[self.predicted])
            q = _scores(source,d,self.features,binary)
            error = abs(q-p)
            checks.append(dict(environment=name,max_abs=error.max(),mean_abs=error.mean(),
                               mismatches=int((error>tolerance).sum()),n=len(p)))
            check("Écart · "+name,error.max(),tolerance,"Réconcilier les clés, arrondis et transformations.")
        if checks:
            t["Réconciliation"] = pd.DataFrame(checks)
        t["Paramètres de revue"] = pd.Series(dict(cutoff=decision_threshold,tolerance=tolerance,
            max_break=max_break,max_group_gap=max_group_gap,max_loss_increase=max_loss_increase,
            predictor=type(model).__name__ if model is not None else "scores",
            protected=", ".join(protected)),name="setting").to_frame()
        report.issues = pd.concat([report.issues,pd.DataFrame(issues)],ignore_index=True)
        plan = report.issues.loc[report.issues.status!="ok",["control","status","action"]].copy()
        plan = plan.assign(owner="",due_date="",evidence="",disposition="à instruire")
        for control,record in (actions or {}).items():
            if control not in set(plan.control) or set(record)-{"owner","due_date","evidence","disposition"}:
                raise ValueError("Unknown action or remediation field.")
            if record.get("disposition")=="clos" and not (record.get("evidence") and record.get("owner")):
                raise ValueError("Closed actions require an owner and evidence.")
            for key,value in record.items():
                plan.loc[plan.control==control,key] = value
        t["Plan de remédiation"] = plan
        return report
