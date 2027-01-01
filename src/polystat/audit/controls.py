"""Audit controls on lineage, statistical evidence, assumptions and regulatory traceability."""
import numpy as np
import pandas as pd
from scipy import stats

from ..diagnostics import correlations, vif
from ..interpretation import local_explanation
from ..leakage import leakage_audit
from ..monitoring import covariate_shift
from ..review import _scores
from ..validation import _performance
from .backtest import valid_rows
from .sources import read_table


def present(value):
    """Treat blank strings and missing scalars as missing evidence.

    Parameters
    ----------
    value : scalar
        Observed value to classify without rounding.

    Returns
    -------
    bool
        True when the field contains usable evidence according to the blank-value checks.
    """
    if isinstance(value,(dict,list,tuple)):
        return bool(value)
    return value is not None and not pd.isna(value) and bool(str(value).strip())


def status(value,limit,*,critical=False):
    """Map a measured excess to a technical result while retaining missing diagnostics.

    Parameters
    ----------
    value : scalar
        Observed value to classify without rounding.
    limit : float or array-like
        Outer policy bound beyond which the check fails.
    critical : bool, default=False
        Mark an excess as fail when true or watch when false.

    Returns
    -------
    str
        Technical outcome. An unmeasurable check remains unavailable.
    """
    if pd.isna(value):
        return "unavailable"
    return ("fail" if critical else "watch") if value>limit else "pass"


def audit_design(result,design):
    """Check that the purpose, sample, outcome, assumptions and implementation are documented.

    Parameters
    ----------
    result : AuditResult
        Evidence accumulator to which controls and supporting tables are added.
    design : mapping
        Declared scope, methodology, assumptions and implementation rationale.
    """
    rows = []
    for key in ("purpose","population","outcome","horizon","method","assumptions","limitations","version"):
        value = design.get(key)
        rows.append(dict(field=key,description=str(value) if present(value) else "",
                         documented=present(value)))
    result.tables["Conception"] = pd.DataFrame(rows)
    missing = [r["field"] for r in rows if not r["documented"]]
    result.add("design","Conception","unavailable" if missing else "pass",
               ", ".join(missing) or "8 rubriques renseignées","Conception",
               "Documenter les rubriques manquantes et examiner la justification du choix de modèle.")


def _rebuild(d,operation,sources):
    """Recreate a declared transformation using a closed set of operations and no Python evaluation.

    Parameters
    ----------
    d : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    operation : str
        Declared transformation selected from the supported operations.
    sources : sequence of str
        Fields used to reconstruct the derived variable, in operand order.
    """
    arities = {"identity":1,"log1p":1,"ratio":2,"sum":2,"difference":2,"product":2}
    if operation not in arities or len(sources)!=arities[operation] or not set(sources)<=set(d):
        return None
    if operation=="identity":
        return d[sources[0]]
    args = [pd.to_numeric(d[s],errors="raise").astype(float) for s in sources]
    a = args[0]
    if operation=="log1p":
        return np.log1p(a.where(a>-1))
    b = args[1]
    if operation=="ratio":
        return a/b.replace(0,np.nan)
    return {"sum":a+b,"difference":a-b,"product":a*b}[operation]


def audit_features(result,audit,samples,variables):
    """Reconstruct declared variables, test empirical direction and check time availability on both samples.

    Parameters
    ----------
    result : AuditResult
        Evidence accumulator to which controls and supporting tables are added.
    audit : ModelAudit
        Audit configuration defining roles, tolerances and policies.
    samples : mapping
        Submitted sample names mapped to their observations.
    variables : str or mapping
        Declared predictors with source fields, construction rules and availability evidence.
    """
    rows,proxies,signs = [],[],[]
    if set(variables)-set(audit.features):
        raise ValueError("The variable dictionary must describe final features only.")
    for label,d in samples.items():
        if d is None or d.empty:
            continue
        if audit.observed in d and not d[audit.observed].isna().any() and audit.features:
            checks = leakage_audit(d[audit.features],d[audit.observed])
            proxies.append(checks.reset_index().assign(sample=label))
        for name in audit.features:
            rule = variables.get(name,{})
            sources = rule.get("sources",[])
            if not isinstance(sources,(list,tuple)) or not all(isinstance(s,str) for s in sources):
                raise ValueError("Variable sources must be a list of field names.")
            op = rule.get("operation")
            rebuilt = _rebuild(d,op,sources)
            label_at = rule.get("available_at")
            late = missing_dates = mismatch = np.nan
            decision = audit.decision_col or audit.period
            if label_at in d and decision in d:
                known,cut = d[label_at],d[decision]
                if not pd.api.types.is_numeric_dtype(cut):
                    known,cut = [pd.to_datetime(v,utc=True,errors="raise") for v in (known,cut)]
                late = int((known>cut).sum())
                missing_dates = int((known.isna()|cut.isna()).sum())
            if rebuilt is not None:
                x = d[name]
                if pd.api.types.is_numeric_dtype(rebuilt):
                    ok = np.isclose(rebuilt.to_numpy(float,na_value=np.nan),
                        pd.to_numeric(x,errors="raise").to_numpy(float,na_value=np.nan),
                        atol=audit.tolerance,rtol=0,equal_nan=True)
                else:
                    ok = x.eq(rebuilt).fillna(False)|(x.isna()&rebuilt.isna())
                mismatch = int((~ok).sum())
            target = bool({audit.observed,audit.predicted}.intersection(sources))
            state = ("fail" if target or late>0 or mismatch>0 else "unavailable" if
                     rebuilt is None or not present(rule.get("definition")) or
                     not (present(rule.get("availability_evidence")) or missing_dates==0) else
                     "watch" if missing_dates>0 or name in sources else "pass")
            rows.append(dict(sample=label,variable=name,definition=rule.get("definition",""),
                inputs=", ".join(sources),operation=op,availability=label_at or rule.get("availability_evidence",""),
                future=late,unknown_dates=missing_dates,mismatches=mismatch,target_input=target,status=state))
            if "sign" in rule:
                expected = rule["sign"]
                if expected not in (-1,1):
                    raise ValueError("Expected signs must be -1 or +1.")
                rho = np.nan
                if audit.observed in d and pd.api.types.is_numeric_dtype(d[name]):
                    z = d[[name,audit.observed]].dropna()
                    if len(z)>2 and z.nunique().min()>1:
                        rho = stats.spearmanr(z[name],z[audit.observed]).statistic
                signs.append(dict(sample=label,variable=name,expected=expected,spearman=rho,
                    status="unavailable" if pd.isna(rho) else "pass" if rho*expected>0 else "watch"))
    for control,title,values,action in [
        ("lineage","Construction des variables",rows,"Justifier les transformations, leurs sources et leur antériorité."),
        ("hypotheses","Hypothèses de signe",signs,"Examiner les écarts aux hypothèses avec les effets conditionnels.")]:
        if values:
            result.tables[title] = pd.DataFrame(values)
        unusual = sum(r["status"]!="pass" for r in values)
        result.add(control,title,result.worst([r["status"] for r in values]),
                   f"{unusual} / {len(values)} à instruire",title,action)
    if proxies:
        result.tables["Proxys de cible"] = pd.concat(proxies,ignore_index=True)
    total = sum(v.blocked.sum() for v in proxies)
    result.add("leakage","Fuites potentielles",status(total,0,critical=True) if proxies else "unavailable",
               total if proxies else None,"Proxys de cible","Contrôler la provenance des copies et des masques révélant la cible.")


def audit_dependence(result,audit,data):
    """Compute pairwise Pearson and Spearman coefficients and complete-case VIF on the final design.

    Parameters
    ----------
    result : AuditResult
        Evidence accumulator to which controls and supporting tables are added.
    audit : ModelAudit
        Audit configuration defining roles, tolerances and policies.
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    """
    if data is not None:
        numeric = data[audit.features].select_dtypes(include=["number","bool"]).astype(float).replace(
            [np.inf,-np.inf],np.nan)
    if data is None or numeric.shape[1]<2:
        result.add("correlation","Dépendances","unavailable",None,"Corrélations",
                   "Fournir au moins deux prédicteurs numériques ou documenter les dépendances qualitatives.")
        return
    pairs = pd.concat([correlations(numeric,method=m).assign(method=m)
                       for m in ("pearson","spearman")],ignore_index=True)
    result.tables["Corrélations"] = pairs
    absolute = pairs.correlation.abs().max()
    result.add("correlation","Dépendances",status(absolute,audit.policy["max_corr"]),absolute,
               "Corrélations","Étudier la redondance sur la population de développement.")
    complete = numeric.dropna()
    maximum = np.nan
    if len(complete)>numeric.shape[1]+1:
        v = vif(complete)
        result.tables["VIF"] = v.rename_axis("variable").reset_index().assign(n=len(complete),singular=np.isinf(v.to_numpy()))
        maximum = v.max()
    result.add("vif","Colinéarité",status(maximum,audit.policy["max_vif"]),str(maximum),
               "VIF","Vérifier la stabilité des coefficients et le nombre de cas complets.")


def audit_population(result,audit,development,population):
    """Compare the modeling sample with the intended population using distribution and coverage shifts.

    Parameters
    ----------
    result : AuditResult
        Evidence accumulator to which controls and supporting tables are added.
    audit : ModelAudit
        Audit configuration defining roles, tolerances and policies.
    development : pandas.DataFrame
        Sample used to estimate the model, kept separate from independent validation.
    population : pandas.DataFrame
        Target population against which sample representativeness is measured.
    """
    features = list(audit.features)
    if audit.segment and audit.segment not in features:
        features.append(audit.segment)
    psi = np.nan
    if features and population is not None and development is not None:
        missing = set(features)-set(population)
        if missing:
            raise ValueError(f"Missing comparison fields {missing}.")
        t = covariate_shift(development,population,columns=features)
        result.tables["Représentativité"] = t
        psi = t.psi.max()
        if audit.segment:
            shares = pd.concat([d[audit.segment].value_counts(normalize=True,dropna=False).rename(k)
                         for d,k in [(development,"sample"),(population,"population")]],axis=1).fillna(0.)
            shares["gap"] = shares["sample"]-shares.population
            result.tables["Couverture des segments"] = shares.rename_axis("segment").reset_index()
            uncovered = shares.loc[shares["sample"]==0,"population"].sum()
            result.add("coverage","Segments absents",status(uncovered,0),uncovered,"Couverture des segments",
                       "Justifier les exclusions et la couverture de la population visée.")
    result.add("population","Représentativité",status(psi,audit.policy["max_psi"]),psi,
               "Représentativité","Comparer le recrutement, les exclusions et les distributions avec la population cible.")


def audit_fit(result,audit,development,validation):
    """Compare weighted training and independent losses to the same training-only constant.

    Parameters
    ----------
    result : AuditResult
        Evidence accumulator to which controls and supporting tables are added.
    audit : ModelAudit
        Audit configuration defining roles, tolerances and policies.
    development : pandas.DataFrame
        Sample used to estimate the model, kept separate from independent validation.
    validation : pandas.DataFrame
        Held-out observations used to evaluate a frozen model.
    """
    rows = []
    for label,d in (("Développement",development),("Validation",validation)):
        if d is None or d.empty or not {audit.observed,audit.predicted}<=set(d):
            continue
        y,p,w,valid = valid_rows(d,audit.observed,audit.predicted,audit.exposure,audit.parameter)
        if not valid.all() or not w.sum():
            continue
        values = _performance(y,p,w,audit.binary)
        if label=="Développement":
            mean = np.average(y,weights=w)
        baseline = (np.average((y-mean)**2,weights=w)
                    if label=="Développement" or rows else np.nan)
        loss = np.average((y-p)**2,weights=w)
        skill = 1-loss/baseline if baseline>0 else np.nan
        rows.append(dict(sample=label,loss=loss,baseline_loss=baseline,skill=skill,**values))
    if rows:
        result.tables["Généralisation"] = pd.DataFrame(rows)
    gap = rows[0]["skill"]-rows[1]["skill"] if len(rows)==2 else np.nan
    best = np.maximum(rows[0]["skill"],rows[1]["skill"]) if len(rows)==2 else np.nan
    result.add("overfit","Surapprentissage possible",status(gap,audit.policy["max_skill_gap"]),gap,
               "Généralisation","Examiner l’écart de gain et les changements de population ou de définition.")
    result.add("underfit","Sous-apprentissage possible","unavailable" if pd.isna(best) else
               "watch" if best<=audit.policy["min_skill"] else "pass",best,
               "Généralisation","Comparer les deux échantillons à la constante et à des modèles concurrents.")


def audit_explanations(result,audit,d,dev,model,contributions):
    """Reconcile submitted additive explanations or estimate local Shapley effects against a real reference row.

    Parameters
    ----------
    result : AuditResult
        Evidence accumulator to which controls and supporting tables are added.
    audit : ModelAudit
        Audit configuration defining roles, tolerances and policies.
    d : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    dev : pandas.DataFrame
        Development observations defining the explanation baseline.
    model : estimator
        Model used to compute predictions for the requested sample.
    contributions : pandas.DataFrame
        Submitted feature effects aligned to validation records for reconciliation.
    """
    residual = np.nan
    if contributions is not None and d is not None and audit.predicted in d:
        table = read_table(contributions)
        key = audit.id_col
        if (not key or table[key].isna().any() or not table[key].is_unique or
                d[key].isna().any() or not d[key].is_unique or len(d)!=len(table) or not d[key].isin(table[key]).all()):
            raise ValueError("Use the same exhaustive, unique IDs for XAI and evaluation.")
        table = table.set_index(key).loc[d[key]]
        z = table[audit.features].astype(float)
        reconstructed = table.base_value.to_numpy(float)+z.sum(axis=1).to_numpy()
        if not np.isfinite(z).all().all() or not np.isfinite(reconstructed).all():
            raise ValueError("Incomplete XAI data.")
        residual = float(np.max(abs(reconstructed-d[audit.predicted].to_numpy(float))))
        result.tables["Contributions externes"] = pd.DataFrame({"mean":z.mean(),"mean_abs":z.abs().mean()}).rename_axis(
            "variable").reset_index()
    elif model is not None and dev is not None and d is not None and len(d) and audit.features:
        rows = []
        predict = lambda x:_scores(model,x,audit.features,audit.binary)
        anchor = dev[audit.features].iloc[[0]]
        order = np.argsort(d[audit.predicted].to_numpy())
        for label,i in (("bas",order[0]),("médian",order[len(order)//2]),("haut",order[-1])):
            out = local_explanation(predict,d[audit.features].iloc[[i]],anchor,permutations=32)
            submitted = float(d[audit.predicted].iloc[i])
            rows.append(out.assign(profile=label,reference=out.attrs["reference"],score=out.attrs["prediction"],
                                   submitted=submitted,score_gap=out.attrs["prediction"]-submitted,
                                   residual=out.attrs["residual"]))
        result.tables["Explications locales"] = pd.concat(rows,ignore_index=True)
        residual = float(result.tables["Explications locales"][["residual","score_gap"]].abs().max().max())
    result.add("xai","Réconciliation XAI",status(residual,audit.tolerance,critical=True),residual,
               "Explications locales" if contributions is None else "Contributions externes",
               "Fournir une explication additive à la même échelle que la sortie et vérifier le profil de référence.")


def audit_regulations(result,regulations,as_of):
    """Cross-reference supplied requirements with dated evidence. No automated compliance opinion.

    Parameters
    ----------
    result : AuditResult
        Evidence accumulator to which controls and supporting tables are added.
    regulations : str or mapping
        Dated obligations and evidence references supplied by the reviewer.
    as_of : date-like
        Information cutoff. Exclude data that became available after this date.
    """
    rows = []
    controls = {r["id"]:r["status"] for r in result.records}
    evidence = {k for k,t in result.tables.items() if not t.empty}
    evidence.update(result.tables["Pièces"].file)
    if result.validation is not None:
        evidence.update(k for k,t in result.validation.tables.items() if not t.empty)
    for item in regulations:
        keys = item.get("controls",[])
        if not isinstance(keys,(list,tuple)) or not all(isinstance(k,str) for k in keys):
            raise ValueError("Supply control IDs as a list.")
        fields = ("reference","jurisdiction","version","requirement","evidence","owner")
        missing = [k for k in fields if not present(item.get(k))]
        unknown = set(keys)-set(controls)
        supported = item.get("evidence") in evidence
        dates = [pd.Timestamp(item[k]).date() if present(item.get(k)) else None for k in ("valid_from","valid_to")]
        if all(dates) and dates[0]>dates[1]:
            raise ValueError("Reversed validity window.")
        current = pd.Timestamp(as_of).date() if as_of is not None else None
        dated = current is not None and (not dates[0] or current>=dates[0]) and (not dates[1] or current<=dates[1])
        linked = [controls[k] for k in keys if k in controls]
        if missing or unknown or not dated or not keys or not supported:
            linked.append("unavailable")
        rows.append({**{k:item.get(k,"") for k in fields}, "controls":", ".join(keys),
            "valid_from":str(dates[0] or ""),"valid_to":str(dates[1] or ""),"dated":dated,
            "evidence_found":supported,"missing":", ".join(missing+sorted(unknown)),"status":result.worst(linked)})
    if rows:
        result.tables["Matrice réglementaire"] = pd.DataFrame(rows)
    result.add("framework","Couverture documentaire",result.worst([r["status"] for r in rows]),
               f"{len(rows)} exigence(s)","Matrice réglementaire",
               "Faire confirmer l’applicabilité du texte, sa version, les preuves et les dérogations par un spécialiste.")
