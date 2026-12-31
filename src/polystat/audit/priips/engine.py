"""Offline PRIIPs evidence review. One independent price comparison and one DIC recalculation."""
from dataclasses import dataclass
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy

from ...reporting import RiskReport
from ..evidence import digest,implementation
from .contract import Autocall, Carry, classify_priip, require
from .regulatory import costs, regulatory_case, risk_class
from .models import MODELS, challenge_models, challenge_model, _simulate, _fit
from .comparison import compare_dic, challenge_controls, draft_findings, REQUIRED

VERSION = "autocall-1.0"
FILES = {"TERMS":"contract.json","POLICY":"policy.json","DIC":"dic.csv","HISTORY":"history.csv",
         "CURVE":"curves.csv","OPTIONS":"options.csv","BONDS":"bonds.csv","CONTROLS":"controls.csv",
         "PRODUCER":"producer.json","LOG":"executions.csv"}


def _read(root,issues):
    """Read only fixed local files. Hash the bytes actually parsed and retain missing evidence."""
    records,items = [],{}
    for key,name in FILES.items():
        path = root/name
        info = dict(ref=key,file=name,sha256="",locator="",status="absent")
        items[key] = {} if name.endswith(".json") else pd.DataFrame()
        try:
            if path.is_symlink() or path.resolve().parent!=root:
                raise ValueError("Lien hors périmètre")
            if not path.is_file():
                if key!="LOG":
                    issues.append(name+" absent")
                continue
            if path.stat().st_size>64*1024**2:
                raise ValueError("Pièce supérieure à 64 Mio")
            raw = path.read_bytes()
            info["sha256"] = digest(raw)
            if name.endswith(".json"):
                parsed = json.loads(raw,parse_constant=lambda k:None)
                if not isinstance(parsed,dict):
                    raise ValueError("Objet JSON attendu")
                info["locator"] = ", ".join(parsed)
            else:
                from io import BytesIO
                parsed = pd.read_csv(BytesIO(raw),nrows=250001)
                if len(parsed)>250000 or not len(parsed):
                    raise ValueError("Table vide ou supérieure à 250 000 lignes")
                info["locator"] = f"{len(parsed)} enregistrements"
            items[key] = parsed
            info["status"] = "lu"
        except (OSError,ValueError,TypeError) as exc:
            issues.append(name+" · "+str(exc))
            info["status"] = "inexploitable"
        finally:
            records.append(info)
    for ref,filename in {"KID":"dic.pdf","LEGAL":"rules.pdf","FINAL":"terms.pdf"}.items():
        path = root/filename
        available = not path.is_symlink() and path.is_file() and path.resolve().parent==root
        if not available:
            issues.append(filename+" absent. Rapprocher la transcription de l’original.")
        records.append(dict(ref=ref,file=filename,status="empreinte seule" if available else "absent",
                            sha256=digest(path) if available else "",locator="Lecture humaine"))
    for k,fn in {"R1":classify_priip,"R2":regulatory_case,"R3":costs,"R4":risk_class,
                 "PAYOFF":Autocall.redeem,"Q1":challenge_model,"Q2":_fit,"Q3":_simulate,
                 "D1":compare_dic,"C1":challenge_controls,"ENGINE":PRIIPSAudit.run}.items():
        records.append(dict(ref=k,status=VERSION,**implementation(fn)))
    return items,pd.DataFrame(records)


@dataclass
class PRIIPSResult:
    """Expose the auditable intermediate tables, line items and evidence-based draft separately."""
    comparison: pd.DataFrame
    models: pd.DataFrame
    controls: pd.DataFrame
    findings: pd.DataFrame
    tables: dict

    def report(self):
        """Create a portable report with strictly separate regulatory and risk-neutral pages."""
        report = RiskReport("Polystat | Revue du DIC","Autocall sur indice · projet de constats")
        report.add("Constats","Revue technique. Vérifier les annexes applicables et les pièces originales avant signature.",
            facts={"Écarts":int(self.comparison.status.eq("écart").sum()),
                   "Non vérifiables":int(self.comparison.status.eq("indisponible").sum()),
                   "Modèles calculés":int(self.models.status.eq("calculé").sum())},
            tables={"Projet de constats":self.findings,"Journal de revue":self.tables["Journal de revue"]})
        charts = {}
        m = self.comparison.loc[self.comparison.unit.eq("amount")]
        if len(m):
            fig = go.Figure()
            for field,title in [("displayed","DIC"),("recalculated","Recalcul")]:
                fig.add_bar(name=title,x=m.metric.tolist(),y=m[field].tolist())
            charts["Montants du DIC"] = fig.update_layout(barmode="group",template="plotly_white")
        report.add("Recalcul DIC","Calcul sous conventions documentées. Référentiel juridique à confirmer sur pièces.",
            tables={"Écarts":self.comparison,**{k:self.tables[k] for k in ("Classement","Scénarios","Calcul du risque")
                                               if not self.tables[k].empty}},charts=charts)
        model_charts = {}
        prices = self.models.loc[self.models.status.eq("calculé")]
        if len(prices):
            model_charts["Justes valeurs indépendantes et IC à 95 %"] = go.Figure(go.Scatter(
                x=prices.model.tolist(),y=prices.fair_value.tolist(),mode="markers",
                error_y=dict(type="data",array=(1.96*prices.se).tolist()))).update_layout(template="plotly_white")
        report.add("Valorisation indépendante","Sensibilités risque-neutres hors scénarios PRIIPs. "
                   "Les intervalles concernent le tirage Monte-Carlo conditionnel aux modèles calibrés.",
                   tables={"Modèles":self.models,**{k:self.tables[k] for k in ("Dispersion","Rappels","Revalorisation")
                                                    if not self.tables[k].empty}},charts=model_charts)
        if not self.controls.empty:
            report.add("Contrôles","Le journal daté et les extraits portent sur les contrôles du producteur.",
                       tables={"Contrôles challengés":self.controls})
        report.add("Preuves","Les empreintes identifient les données et le code utilisés.",
                   tables={k:self.tables[k] for k in ("Inventaire","Exécution","Paramètres")})
        return report

    def export(self,path):
        """Export the complete HTML or XLSX report, or an executive office-document extract."""
        return self.report().export(path)


class PRIIPSAudit:
    """Run the scoped DIC review from an explicit local dossier without invoking submitted code.

    Paths for resampling must be at least 10,000. The separate Monte Carlo sample and
    per-year step count are refined against a second, coarser independently seeded run.
    Tolerances are absolute, keyed by metric or by amount, ratio and class.
    """
    def __init__(self,*,paths=10000,mc_paths=12000,steps=96,seed=102,models=MODELS,tolerances=None):
        """Validate numerical settings and freeze the selected challenger names."""
        if (not all(isinstance(v,int) for v in (paths,mc_paths,steps,seed)) or paths<10000 or
                mc_paths<200 or steps<4 or seed<0 or isinstance(models,str)):
            raise ValueError("Invalid simulation budget or seed.")
        self.models = tuple(models)
        if set(self.models)-set(MODELS) or len(set(self.models))!=len(self.models):
            raise ValueError("Unknown or duplicate pricing models.")
        self.paths,self.mc_paths,self.steps,self.seed = paths,mc_paths,steps,seed
        self.tolerances = dict(tolerances or {})
        if set(self.tolerances)-set(REQUIRED)-{"amount","ratio","class","vev"} or any(
                not np.isfinite(v) or v<0 for v in self.tolerances.values()):
            raise ValueError("Unknown metric or invalid absolute tolerance.")

    def run(self,folder):
        """Return partial results and explicit blockers for incomplete or unsupported dossiers."""
        if str(folder).startswith(("//","\\\\")) or "://" in str(folder):
            raise ValueError("Répertoire local requis.")
        root = Path(folder).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Dossier attendu.")
        issues = ["Conventions du référentiel non certifiées. Contrôler les annexes applicables sur pièces."]
        items,inventory = _read(root,issues)
        terms,policy,producer = items["TERMS"],items["POLICY"],items["PRODUCER"]
        note,carry = None,None
        values,stats = {},{}
        scenarios = pd.DataFrame()
        reason = "Classement non documenté"
        errors = (ValueError,TypeError,KeyError,IndexError,OverflowError,FloatingPointError)
        try:
            require(terms,"classification")
            values["category"],reason = classify_priip(terms["classification"])
            if values["category"]!=3:
                raise ValueError("Ce premier cas ne recalcule que la catégorie 3.")
            note = Autocall.parse(terms)
            carry = Carry(items["CURVE"],note.as_of)
        except errors as exc:
            issues.append("TERMS / CURVE / R1 · "+str(exc))
        if note is not None and carry is not None:
            try:
                require(policy,"version source as_of")
                if policy["as_of"]!=note.as_of:
                    raise ValueError("Date de politique non rapprochée")
                recalc,scenarios,stats = regulatory_case(note,items["HISTORY"],carry,terms,policy,
                                                          self.paths,self.seed)
                values.update(recalc)
                stats["history_sha256"] = inventory.loc[inventory.ref=="HISTORY","sha256"].item()
                if stats["stress_order_warning"]:
                    issues.append("R2 · stress supérieur au défavorable. Vérifier la convention applicable.")
            except errors as exc:
                issues.append("R2 / HISTORY / POLICY · "+str(exc))
            if "vev" in values:
                try:
                    require(terms,"crm credit_date credit_source")
                    require(policy,"sri_matrix")
                    if terms["credit_date"]!=note.as_of:
                        raise ValueError("Classe de crédit non datée à la référence")
                    _,values["sri"] = risk_class(values["vev"],policy["vev_bounds"],terms["crm"],
                                                policy["sri_matrix"])
                except errors as exc:
                    issues.append("R4 / TERMS / POLICY · "+str(exc))
            try:
                require(terms,"reference_fair_value fair_value_source redemption_fee")
                values.update(costs(terms,values.get("moderate")))
                if "moderate" not in values:
                    issues.append("R3 · Scénario intermédiaire indisponible pour la réduction de rendement")
            except errors as exc:
                issues.append("R3 / TERMS · "+str(exc))
        if not isinstance(policy.get("tolerances",{}),dict) or not isinstance(policy.get("rounding",{}),dict):
            issues.append("POLICY · Tolérances ou règles d’arrondi invalides")
            policy = dict(policy,tolerances={},rounding={})
        comparison = compare_dic(items["DIC"],values,terms,policy,producer,self.seed,self.paths,
                                 stats,self.tolerances,issues)
        controls = challenge_controls(root,items["CONTROLS"],comparison,issues,terms.get("as_of"))
        probs,checks = pd.DataFrame(),pd.DataFrame()
        if self.models and note is not None and carry is not None:
            models,probs,checks = challenge_models(self.models,note,carry,items["OPTIONS"],items["BONDS"],
                                                  self.mc_paths,self.steps,self.seed)
        else:
            models = pd.DataFrame([dict(model=m,status="indisponible",detail="Contrat ou courbe inexploitable")
                                   for m in self.models],columns=["model","status","detail"])
        models["version"] = VERSION
        models["as_of"] = terms.get("as_of")
        models["proof_refs"] = ["TERMS | CURVE | OPTIONS | PAYOFF | Q1 | Q2 | Q3"+
                                (" | BONDS" if m=="Hull-White" else "") for m in models.model]
        dispersion = pd.DataFrame()
        if "fair_value" in models:
            prices = models.fair_value.dropna()
            if len(prices)>1:
                dispersion = pd.DataFrame([dict(n=len(prices),low=prices.min(),high=prices.max(),
                                           spread=prices.max()-prices.min(),std=prices.std(ddof=1),
                                           median=prices.median())])
        settings = dict(version=VERSION,as_of=terms.get("as_of"),index=terms.get("index"),
                        currency=terms.get("currency"),seed=self.seed,paths=self.paths,mc_paths=self.mc_paths,
                        steps=self.steps,models=list(self.models),tolerances=self.tolerances,
                        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
        settings["run_id"] = digest([settings,inventory.sha256.tolist(),controls.to_json()])
        for table in (comparison,controls,models,scenarios,probs,checks,dispersion):
            if not table.empty:
                table["run_id"] = settings["run_id"]
        run = pd.DataFrame({"parameter":list(settings),"value":[str(v) for v in settings.values()]})
        parameters = pd.DataFrame([dict(ref=key,parameter=k,value=json.dumps(v,ensure_ascii=False))
                                   for key in ("TERMS","POLICY","PRODUCER") for k,v in items[key].items()],
                                  columns=["ref","parameter","value"])
        classification = pd.DataFrame([dict(category=values.get("category"),rationale=reason,
                    proof_refs="TERMS.classification | R1")])
        findings = draft_findings(comparison,controls,models,issues)
        findings["run_id"] = settings["run_id"]
        tables = {"Inventaire":inventory,"Exécution":run,"Paramètres":parameters,
                  "Classement":classification,"Scénarios":scenarios,
                  "Calcul du risque":pd.DataFrame([{**stats,**{k:values.get(k) for k in ("vev","mrm","sri")},
                                                  "crm":terms.get("crm")}]),
                  "Rappels":probs,"Revalorisation":checks,"Dispersion":dispersion,
                  "Journal de revue":pd.DataFrame({"issue":issues})}
        return PRIIPSResult(comparison,models,controls,findings,tables)
