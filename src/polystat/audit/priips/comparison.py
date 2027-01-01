"""Reconcile DIC line items and attach checkable evidence to draft findings."""
from pathlib import Path
import json
import re
import tokenize
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd
import numpy as np

from ..sources import _redacted, MAX_SOURCE
from ..evidence import digest

SCENARIOS = ("stress","unfavourable","moderate","favourable")
REQUIRED = ("category",*SCENARIOS,*(s+"_return" for s in SCENARIOS),"mrm","sri",
            "entry_cost","exit_cost","total_cost","riy")


def _unit(metric):
    """Distinguish dimensionless classes, percentages in decimal form and monetary units.

    Parameters
    ----------
    metric : str
        Identifier of the statistic to measure or reconcile.
    """
    if metric in {"category","sri","mrm"}:
        return "class"
    return "ratio" if metric.endswith("_return") or metric in ("vev","riy") else "amount"


def _alternative(metric):
    """Return a targeted additional audit procedure per risk family.

    Parameters
    ----------
    metric : str
        Identifier of the statistic to measure or reconcile.
    """
    if metric=="category":
        return "Reprendre l’arbre de classement depuis les conditions définitives et la liste des exceptions."
    if metric in ("sri","mrm","vev"):
        return "Reconstituer la queue actualisée et contrôler les bornes, la classe de crédit et la grille."
    if metric in ("entry_cost","exit_cost","total_cost","riy"):
        return "Réconcilier la juste valeur datée, les frais et les flux de rendement avec la comptabilité."
    return "Rejouer les tirages avec la même fenêtre puis vérifier la première date de rappel et le flux net."


def _diagnosis(metric,producer,terms,policy,seed,paths,stats):
    """List observed differences only. A difference is not proof of causation.

    Parameters
    ----------
    metric : str
        Identifier of the statistic to measure or reconcile.
    producer : dict
        Producer assumptions used to investigate reconciliation differences.
    terms : dict
        Dated contractual terms and product facts supplied in the dossier.
    policy : dict
        Explicit calculation conventions and thresholds supplied for the reference date.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.
    paths : int
        Number of simulated paths in the scenario or pricing calculation.
    stats : dict
        Intermediate diagnostics from the scenario recalculation.
    """
    if not producer:
        return "Justification du producteur absente. Cause indéterminée."
    keys = {"as_of":terms.get("as_of"),"payoff":terms.get("payoff")}
    if metric in ("entry_cost","total_cost","riy"):
        keys["reference_fair_value"] = terms.get("reference_fair_value")
    if metric in ("exit_cost","total_cost","riy"):
        keys["redemption_fee"] = terms.get("redemption_fee")
    if metric not in ("category","entry_cost","exit_cost","total_cost"):
        keys.update(history_start=policy.get("history_start"),protection=terms.get("protection"),
                    paths=paths,seed=seed,history_sha256=stats.get("history_sha256"),
                    observations=terms.get("observations"))
        if metric.startswith("stress"):
            keys["stress_window"] = policy.get("stress_window")
    if metric=="sri":
        keys["crm"] = terms.get("crm")
    diffs = [f"{k} ({producer[k]} / {v})" for k,v in keys.items() if k in producer and v is not None
             and producer[k]!=v]
    missing = [k for k in keys if k not in producer]
    result = "Différences à isoler, producteur / revue : "+", ".join(diffs) if diffs else "Cause non établie."
    if missing:
        result += " Manquent chez le producteur : "+", ".join(missing)+"."
    return result


def compare_dic(data,values,terms,policy,producer,seed,paths,stats,tolerances,issues):
    """Perform a full outer reconciliation including missing or unsupported line items.

    Parameters
    ----------
    data : pandas.DataFrame
        Transcribed DIC amounts and metrics, preserving reported precision and source references.
    values : mapping
        Recomputed metrics keyed by the same identifiers as the DIC.
    terms : dict
        Dated contractual terms and product facts supplied in the dossier.
    policy : dict
        Explicit calculation conventions and thresholds supplied for the reference date.
    producer : dict
        Producer assumptions used to investigate reconciliation differences.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.
    paths : int
        Number of simulated paths in the scenario or pricing calculation.
    stats : dict
        Intermediate diagnostics from the scenario recalculation.
    tolerances : dict
        Absolute tolerance per published metric, in that metric’s reporting units.
    issues : list
        Missing inputs, unsupported cases or numerical failures to retain in the review.

    Returns
    -------
    pandas.DataFrame
        Reconciliation by metric. Gap equals recalculated minus stated value in the indicated unit.
        Missing evidence remains unresolved.
    """
    if "metric" not in data:
        if len(data):
            issues.append("dic.csv sans colonne metric")
        data = pd.DataFrame(columns=["metric"])
    if data.metric.isna().any():
        issues.append("DIC · lignes sans indicateur : "+str((data.index[data.metric.isna()]+1).tolist()))
    extra = [str(x) for x in data.metric.dropna() if str(x) not in REQUIRED]
    rows = []
    for metric in dict.fromkeys([*REQUIRED,*extra]):
        subset = data.loc[data.metric==metric]
        actual = values.get(metric)
        unit = _unit(metric)
        row = subset.iloc[0] if len(subset)==1 else {}
        why,place = [],""
        if len(subset)!=1:
            why.append("Ligne DIC absente ou non unique")
        try:
            stated = float(row.get("value",np.nan))
            if not np.isfinite(stated):
                raise ValueError
        except (ValueError,TypeError):
            stated = np.nan
            why.append("Valeur DIC absente ou invalide")
        for field in ("document","page","location","as_of"):
            if pd.isna(row.get(field)) or not str(row.get(field)).strip():
                why.append("Repère absent : "+field)
        if len(subset)==1:
            place = f'dic.csv enregistrement {int(subset.index[0])+1}, {row.get("document")} p. {row.get("page")} {row.get("location")}'
            page = pd.to_numeric(row.get("page"),errors="coerce")
            if not np.isfinite(page) or page<1 or page!=int(page):
                why.append("Page du DIC invalide")
            if row.get("as_of")!=terms.get("as_of"):
                why.append("Date du DIC différente de la date de valorisation")
        if actual is None or not np.isfinite(actual):
            why.append("Recalcul indisponible. Voir les réserves de calcul")
        defaults = policy.get("tolerances",{})
        tolerance = tolerances.get(metric,tolerances.get(unit,defaults.get(metric,defaults.get(unit))))
        digits = 0 if unit=="class" else policy.get("rounding",{}).get(unit)
        if not isinstance(tolerance,(float,int)) or not np.isfinite(tolerance) or tolerance<0:
            why.append("Tolérance manquante ou invalide")
        if not isinstance(digits,int) or not 0<=digits<=12:
            why.append("Règle d’arrondi absente ou invalide")
        gap = actual-stated if actual is not None else np.nan
        rounded = np.nan
        state = "indisponible"
        if not why:
            rounded = float(Decimal(str(actual)).quantize(Decimal(1).scaleb(-digits),rounding=ROUND_HALF_UP))
            if abs(Decimal(str(rounded))-Decimal(str(stated)))<=Decimal(str(tolerance)):
                state = "rapproché"
                why = ["Écart expliqué par l’arrondi" if stated==rounded and gap!=0 else "Dans la tolérance"]
            else:
                state = "écart"
                why = [_diagnosis(metric,producer,terms,policy,seed,paths,stats)]
        cost = metric in ("entry_cost","total_cost","exit_cost","riy")
        source = "R1" if metric=="category" else "R3" if cost else "R2"
        rows.append(dict(metric=metric,unit=unit,displayed=stated,recalculated=actual,rounded=rounded,
                         gap=gap,tolerance=tolerance,status=state,reason=". ".join(why),
                         location=place,proof_refs=f"DIC | KID | TERMS | FINAL | POLICY | LEGAL | {source}"+
                         (" | PAYOFF" if source=="R2" else "")+
                         (" | HISTORY | CURVE" if source=="R2" or metric=="riy" else "")+
                         (" | R4" if metric=="sri" else "")+(" | PRODUCER" if producer else "")))
    return pd.DataFrame(rows)


def locate_control(root,row):
    """Resolve explicit line/cell or a unique DIC:<id> marker in a local Python file or notebook.

    Parameters
    ----------
    root : str or Path
        Local dossier containing the submitted evidence.
    row : mapping
        One declared exercise or control with its identifiers and supporting details.

    Returns
    -------
    dict
        File fingerprint and source coordinates of the control, including its code excerpt.
    """
    filename = row.get("evidence")
    if not isinstance(filename,str) or not filename or Path(filename).name!=filename or ":" in filename:
        raise ValueError("Nom de pièce locale absent ou invalide.")
    path = root/filename
    if path.is_symlink() or not path.is_file() or path.stat().st_size>MAX_SOURCE or path.resolve().parent!=root:
        raise ValueError("Pièce absente, extérieure au dossier ou trop volumineuse.")
    if path.suffix==".py":
        with tokenize.open(path) as stream:
            cells = {0:stream.read()}
    elif path.suffix==".ipynb":
        cells = {i:"".join(c.get("source","")) for i,c in enumerate(
            json.loads(path.read_bytes())["cells"],1) if c.get("cell_type")=="code"}
    else:
        raise ValueError("Pièce attendue au format .py ou .ipynb.")
    if pd.notna(row.get("line")):
        cell = int(row["cell"]) if pd.notna(row.get("cell")) else 0
        number = int(row["line"])
    else:
        marker = re.compile(r"#\s*DIC:\s*"+re.escape(str(row["id"]))+r"(?=\s|$)")
        hits = [(i,j) for i,code in cells.items() for j,v in enumerate(code.splitlines(),1) if marker.search(v)]
        if len(hits)!=1:
            raise ValueError("Repère de contrôle absent ou ambigu.")
        cell,number = hits[0]
    if cell not in cells or not 1<=number<=len(cells[cell].splitlines()):
        raise ValueError("Cellule ou ligne absente.")
    text = _redacted(cells[cell])[number-1]
    if not text or text=="⟪masqué⟫":
        raise ValueError("Aucune instruction exploitable à cette ligne.")
    return dict(file=filename,cell=cell,line=number,excerpt=text,sha256=digest(path))


def challenge_controls(root,controls,comparison,issues,as_of,*,journal):
    """Assess controls individually. A code excerpt alone cannot demonstrate actual execution.

    Parameters
    ----------
    root : str or Path
        Local dossier containing the submitted evidence.
    controls : table-like
        Documented controls and associated test evidence.
    comparison : pandas.DataFrame
        Published and independently recomputed values, gaps and assessment status.
    issues : list
        Missing inputs, unsupported cases or numerical failures to retain in the review.
    as_of : date-like
        Information cutoff. Exclude data that became available after this date.
    journal : list
        Log of source checks, exceptions and review decisions.

    Returns
    -------
    pandas.DataFrame
        Test objectives, supporting evidence, limitations, alternatives and conclusions by control.
    """
    records = []
    if not len(controls):
        issues.append("Registre des contrôles absent ou vide.")
    for i,row in enumerate(controls.to_dict("records"),1):
        keys = str(row.get("metrics","")).split("|")
        check = comparison[comparison.metric.isin(keys)]
        gaps = []
        if not set(keys)<=set(comparison.metric):
            gaps.append("Indicateur hors périmètre")
        fields = ["id","metrics","objective","risk","test","limits"]
        gaps.extend("Champ absent : "+k for k in fields if pd.isna(row.get(k)) or not str(row.get(k)).strip())
        if "id" in controls and controls.id.eq(row.get("id")).sum()>1:
            gaps.append("Identifiant non unique")
        proof = {}
        try:
            proof = locate_control(root,row)
        except (ValueError,TypeError,KeyError,OSError,SyntaxError) as exc:
            gaps.append(str(exc))
        differences = check.loc[check.status!="rapproché","metric"].tolist()
        alternatives = list(dict.fromkeys(_alternative(m) for m in keys))
        if differences:
            gaps.append("Écarts ou calculs absents : "+", ".join(differences))
        conclusion = "insuffisant" if gaps else "à améliorer"
        if not gaps:
            # Evidence of performance must itself be a bound, dated artifact.
            try:
                logs,record,_ = journal
                if record["status"]!="lu":
                    raise ValueError("Journal d’exécution absent")
                runs = logs[(logs.id==str(row["id"]))&(logs.sha256==proof["sha256"])&
                            (logs.as_of==as_of)]
                if len(runs)!=1 or runs.iloc[0].result!="pass":
                    raise ValueError("Exécution datée non rapprochée")
                proof.update(run_ref=f"executions.csv enregistrement {runs.index[0]+1}",run_sha256=record["sha256"])
                conclusion = "satisfaisant"
            except (ValueError,KeyError,AttributeError,OSError) as exc:
                gaps.append(str(exc))
        records.append({**{k:row.get(k) for k in fields},**proof,"alternative":" ".join(alternatives),
            "conclusion":conclusion,"reason":" · ".join(gaps) or "Résultats et exécution rapprochés",
            "proof_refs":f"CONTROLS enregistrement {i} | DIC "+", ".join(keys)+
                         (f" | {proof['file']} cellule {proof['cell']} ligne {proof['line']}" if proof else "")})
    return pd.DataFrame(records)

def draft_findings(comparison,controls,models,issues):
    """Separate measured discrepancies, missing evidence and model sensitivity reservations.

    Parameters
    ----------
    comparison : pandas.DataFrame
        Published and independently recomputed values, gaps and assessment status.
    controls : table-like
        Documented controls and associated test evidence.
    models : pandas.DataFrame
        Independent valuations used only to assess pricing sensitivity.
    issues : list
        Missing inputs, unsupported cases or numerical failures to retain in the review.

    Returns
    -------
    pandas.DataFrame
        Draft findings, causes, impacts, recommendations, severity and proof for analyst review.
    """
    rows = []
    def add(fact,cause,impact,recommendation,severity,proof):
        """Keep a deterministic six-column draft for subsequent human review.

        Parameters
        ----------
        fact : str
            Observed deficiency or discrepancy.
        cause : str
            Supported explanation or remaining uncertainty about the cause.
        impact : str
            Potential consequence of the finding.
        recommendation : str
            Proposed corrective action.
        severity : str
            Criticality assigned for human review.
        proof : str
            Reference to evidence supporting this draft finding.
        """
        rows.append(dict(finding=fact,cause=cause,impact=impact,recommendation=recommendation,
                         severity=severity,proof_refs=proof))
    for row in comparison.itertuples():
        if row.status=="rapproché":
            continue
        impact = (f"Recalcul moins DIC = {row.gap:+.8g} ({row.unit})" if row.status=="écart"
                  else "Montant ou classe impossible à valider")
        add(row.metric+" · "+row.status,row.reason,impact,_alternative(row.metric),
            "élevée" if row.status=="écart" else "à qualifier",row.proof_refs+" | "+row.location)
    for row in controls.itertuples():
        if row.conclusion!="satisfaisant":
            add(f"Contrôle {row.id} · {row.conclusion}",row.reason,row.risk,row.alternative,
                "élevée" if row.conclusion=="insuffisant" else "modérée",row.proof_refs)
    for row in models.to_dict("records"):
        flags = []
        if row.get("status")=="calculé":
            if row["boundary"]:
                flags.append("Calibrage en borne")
            if row["feller"] is not None and pd.notna(row["feller"]) and not row["feller"]:
                flags.append("Condition de Feller non satisfaite")
            if not row["converged"]:
                flags.append("Écart de raffinement significatif")
        if row.get("detail"):
            flags.append(row["detail"])
        if flags:
            add("Sensibilité indépendante · "+row["model"]," · ".join(flags),
                "Incertitude sur la valorisation indépendante",
                "Revoir les cotations, la discrétisation et la stabilité hors échantillon.",
                "à qualifier","Q1 | OPTIONS | CURVE | "+row["model"])
    for problem in issues:
        add("Réserve de dossier",problem,"Périmètre de revue limité",
            "Compléter et faire valider les pièces référencées puis relancer.",
            "à qualifier","Inventaire | Journal de revue")
    return pd.DataFrame(rows,columns=["finding","cause","impact","recommendation","severity","proof_refs"])
