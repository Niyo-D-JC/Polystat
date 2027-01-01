"""Offline PRIIPs evidence review. One independent price comparison and one DIC recalculation."""
from dataclasses import dataclass
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy

from ...execution import Lazy, defer, lazy_option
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


def _directory(folder):
    """Check the local directory only when a requested branch needs it.

    Parameters
    ----------
    folder : str or Path
        Local dossier containing the submitted evidence.
    """
    if str(folder).startswith(("//","\\\\")) or "://" in str(folder):
        raise ValueError("Répertoire local requis.")
    root = Path(folder).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Dossier attendu.")
    return root


def _piece(root,key):
    """Read and hash one evidence item exactly once per graph, recording its own blockers.

    Parameters
    ----------
    root : str or Path
        Local dossier containing the submitted evidence.
    key : str
        Identifier used to retrieve or register the evidence item.
    """
    name = FILES[key]
    items,issues = {},[]
    path = root/name
    info = dict(ref=key,file=name,sha256="",locator="",status="absent")
    items[key] = {} if name.endswith(".json") else pd.DataFrame()
    try:
        if path.is_symlink() or path.resolve().parent!=root:
            raise ValueError("Lien hors périmètre")
        if not path.is_file():
            if key!="LOG":
                issues.append(name+" absent")
            return items[key],info,issues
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
            parsed = pd.read_csv(BytesIO(raw),nrows=250001,dtype=str if key=="LOG" else None)
            if len(parsed)>250000 or not len(parsed):
                raise ValueError("Table vide ou supérieure à 250 000 lignes")
            info["locator"] = f"{len(parsed)} enregistrements"
        items[key] = parsed
        info["status"] = "lu"
    except (OSError,ValueError,TypeError) as exc:
        issues.append(name+" · "+str(exc))
        info["status"] = "inexploitable"
    return items[key],info,issues


def _documents(root):
    """Fingerprint original documents and implementation only for a complete report.

    Parameters
    ----------
    root : str or Path
        Local dossier containing the submitted evidence.
    """
    records,issues = [],[]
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
    return pd.DataFrame(records),issues


@dataclass
class PRIIPSResult:
    """Expose the auditable intermediate tables, line items and evidence-based draft separately.

    Attributes
    ----------
    comparison : pandas.DataFrame
        Published and independently recomputed values, gaps and assessment status.
    models : pandas.DataFrame
        Pricing sensitivities, calibration quality and numerical uncertainty by challenger.
    controls : pandas.DataFrame
        Documented controls and associated test evidence.
    findings : pandas.DataFrame
        Located concerns with identifiers and supporting evidence.
    tables : dict
        Named result tables, keyed by diagnostic or report section.
    """
    comparison: pd.DataFrame
    models: pd.DataFrame
    controls: pd.DataFrame
    findings: pd.DataFrame
    tables: dict

    def report(self):
        """Create a portable report with strictly separate regulatory and risk-neutral pages.

        Returns
        -------
        RiskReport
            Local report with separate scenario and independent model sections.
        """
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

    @lazy_option
    def export(self,path):
        """Export the complete HTML or XLSX report, or an executive office-document extract.

        Parameters
        ----------
        path : str or Path
            Local file location, resolved from the working directory when relative.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.

        Returns
        -------
        str or Path
            Destination of the review with separate DIC reconciliation and valuation sections.
        """
        return self.report().export(path)


class PRIIPSAudit:
    """Run the scoped DIC review from an explicit local dossier without invoking submitted code.

    Paths for resampling must be at least 10,000. The separate Monte Carlo sample and
    per-year step count are refined against a second, coarser independently seeded run.
    Tolerances are absolute, keyed by metric or by amount, ratio and class.

    Parameters
    ----------
    paths : int, default=10000
        Number of simulated paths in the scenario or pricing calculation.
    mc_paths : int, default=12000
        Number of paths per independent valuation, separate from the DIC recalculation.
    steps : int, default=96
        Time subdivisions for simulation before alignment to observation dates.
    seed : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    models : sequence, default=MODELS
        Names of independent pricing models to run.
    tolerances : dict, optional
        Absolute tolerance per published metric, in that metric’s reporting units.

    Notes
    -----
    Use a self-contained local dossier. The supported contractual case is a one-year index autocall
    with discrete observation dates and a final downside test. Reconciliation follows the supplied
    dated policy. Independent model prices and event probabilities are sensitivities and must remain
    separate from reported performance scenarios. Check missing evidence and calibration status
    before interpreting differences.
    """
    def __init__(self,*,paths=10000,mc_paths=12000,steps=96,seed=102,models=MODELS,tolerances=None):
        """Validate numerical settings and freeze the selected challenger names.

        Parameters
        ----------
        paths : int, default=10000
            Number of simulated paths in the scenario or pricing calculation.
        mc_paths : int, default=12000
            Number of paths per independent valuation, separate from the DIC recalculation.
        steps : int, default=96
            Time subdivisions for simulation before alignment to observation dates.
        seed : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        models : sequence, default=MODELS
            Names of independent pricing models to run.
        tolerances : dict, optional
            Absolute tolerance per published metric, in that metric’s reporting units.
        """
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

    @classmethod
    def _lazy_new(cls,*args,**kwargs):
        """Preserve branch selection when called through the generic lazy namespace.

        Parameters
        ----------
        *args : sequence
            Positional arguments forwarded in the order received.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.
        """
        return _DeferredConfiguration(cls,args,kwargs)

    def run(self,folder,*,lazy=False):
        """Review the local dossier, optionally returning a branch-selective PRIIPSPlan.

        Parameters
        ----------
        folder : str or Path
            Local dossier containing the submitted evidence.
        lazy : bool, default=False
            Return a deferred computation. Work starts when the result is collected.

        Returns
        -------
        PRIIPSResult or PRIIPSPlan
            With lazy=False, return the complete review. With lazy=True, return a graph whose
            comparison, controls and model branches can be collected separately.
        """
        if not isinstance(lazy,bool):
            raise TypeError("lazy must be a boolean.")
        plan = PRIIPSPlan(self,folder)
        return plan if lazy else plan.collect()

    def _contract(self,terms,curve):
        """Classify the note once for scenario and valuation branches.

        Parameters
        ----------
        terms : dict
            Dated contractual terms and product facts supplied in the dossier.
        curve : pandas.DataFrame
            Dated tenor, interest-rate and dividend inputs covering the full contract.
        """
        issues = []
        note,carry = None,None
        values = {}
        reason = "Classement non documenté"
        errors = (ValueError,TypeError,KeyError,IndexError,OverflowError,FloatingPointError)
        try:
            require(terms,"classification")
            values["category"],reason = classify_priip(terms["classification"])
            if values["category"]!=3:
                raise ValueError("Ce premier cas ne recalcule que la catégorie 3.")
            note = Autocall.parse(terms)
            carry = Carry(curve,note.as_of)
        except errors as exc:
            issues.append("TERMS / CURVE / R1 · "+str(exc))
        return note,carry,values,reason,issues

    def _regulatory(self,core,terms,policy,source):
        """Compute only the scenario, charge and risk calculations.

        Parameters
        ----------
        core : object
            Validated classification, contract and carry inputs shared across calculations.
        terms : dict
            Dated contractual terms and product facts supplied in the dossier.
        policy : dict
            Explicit calculation conventions and thresholds supplied for the reference date.
        source : object
            Dated historical series with its provenance.
        """
        note,carry,classification,_,_ = core
        values,stats,issues = dict(classification),{},[]
        scenarios = pd.DataFrame()
        history = source[0]
        errors = (ValueError,TypeError,KeyError,IndexError,OverflowError,FloatingPointError)
        if note is not None and carry is not None:
            try:
                require(policy,"version source as_of")
                if policy["as_of"]!=note.as_of:
                    raise ValueError("Date de politique non rapprochée")
                recalc,scenarios,stats = regulatory_case(note,history,carry,terms,policy,
                                                          self.paths,self.seed)
                values.update(recalc)
                stats["history_sha256"] = source[1]["sha256"]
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
        return values,stats,scenarios,issues

    def _compare(self,reg,terms,policy,dic,producer):
        """Compare line items without reading control scripts or option quotes.

        Parameters
        ----------
        reg : object
            Regulatory recalculation and associated execution diagnostics.
        terms : dict
            Dated contractual terms and product facts supplied in the dossier.
        policy : dict
            Explicit calculation conventions and thresholds supplied for the reference date.
        dic : table-like
            Declared DIC figures with evidence locators.
        producer : dict
            Producer assumptions used to investigate reconciliation differences.
        """
        values,stats,_,_ = reg
        issues = []
        if not isinstance(policy.get("tolerances",{}),dict) or not isinstance(policy.get("rounding",{}),dict):
            issues.append("POLICY · Tolérances ou règles d’arrondi invalides")
            policy = dict(policy,tolerances={},rounding={})
        comparison = compare_dic(dic,values,terms,policy,producer,self.seed,self.paths,
                                 stats,self.tolerances,issues)
        return comparison,issues

    def _value(self,core,name,quotes,bonds):
        """Calibrate and simulate just one independent challenge.

        Parameters
        ----------
        core : object
            Validated classification, contract and carry inputs shared across calculations.
        name : str
            Human-readable identifier used in tables and diagnostic messages.
        quotes : pandas.DataFrame
            Same-date index option observations for volatility calibration.
        bonds : pandas.DataFrame
            Same-date bond options for the interest-rate calibration.
        """
        note,carry = core[:2]
        if note is None or carry is None:
            return (pd.DataFrame([dict(model=name,status="indisponible",detail="Contrat ou courbe inexploitable")]),
                    pd.DataFrame(),pd.DataFrame())
        return challenge_models([name],note,carry,quotes,bonds,self.mc_paths,self.steps,self.seed)

    def _assemble(self,pieces,documents,core,reg,comp,control,valuation):
        """Assemble the complete trace without modifying any projected intermediate.

        Parameters
        ----------
        pieces : mapping
            Loaded inputs and fingerprints for the requested computation.
        documents : object
            Document fingerprints and implementation references.
        core : object
            Validated classification, contract and carry inputs shared across calculations.
        reg : object
            Regulatory recalculation and associated execution diagnostics.
        comp : pandas.DataFrame
            Published and independently recomputed values, gaps and assessment status.
        control : object
            Control challenges and linked evidence.
        valuation : object
            Independent valuation results and calibration diagnostics.
        """
        _,doc_issues = documents
        inventory = _inventory(pieces,documents)
        items = {key:v[0] for key,v in pieces.items()}
        terms = items["TERMS"]
        reason = core[3]
        values,_,scenarios,_ = reg
        comparison,controls = comp[0],control[0]
        models,probs,checks,dispersion = valuation
        issues = ["Conventions du référentiel non certifiées. Contrôler les annexes applicables sur pièces."]
        for value in pieces.values():
            issues.extend(value[2])
        for extra in (doc_issues,core[-1],reg[-1],comp[-1],control[-1]):
            issues.extend(extra)
        settings = dict(version=VERSION,as_of=terms.get("as_of"),index=terms.get("index"),
                        currency=terms.get("currency"),seed=self.seed,paths=self.paths,mc_paths=self.mc_paths,
                        steps=self.steps,models=list(self.models),tolerances=self.tolerances,
                        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
        settings["run_id"] = digest([settings,inventory.sha256.tolist(),controls.to_json()])
        comparison,controls,models,scenarios,probs,checks,dispersion = (
            table.assign(run_id=settings["run_id"]) if not table.empty else table.copy()
            for table in (comparison,controls,models,scenarios,probs,checks,dispersion))
        run = pd.DataFrame({"parameter":list(settings),"value":[str(v) for v in settings.values()]})
        parameters = _parameters(items)
        classification = pd.DataFrame([dict(category=values.get("category"),rationale=reason,
                    proof_refs="TERMS.classification | R1")])
        findings = draft_findings(comparison,controls,models,issues)
        findings["run_id"] = settings["run_id"]
        tables = {"Inventaire":inventory,"Exécution":run,"Paramètres":parameters,
                  "Classement":classification,"Scénarios":scenarios,
                  "Calcul du risque":_risk_table(reg,terms),
                  "Rappels":probs,"Revalorisation":checks,"Dispersion":dispersion,
                  "Journal de revue":pd.DataFrame({"issue":issues})}
        return PRIIPSResult(comparison,models,controls,findings,tables)


class _DeferredConfiguration(Lazy):
    """Keep the constructor deferred, exposing a selective graph for literal settings."""
    def run(self,folder):
        """With computed configuration, wait for the settings before scheduling the review.

        Parameters
        ----------
        folder : str or Path
            Local dossier containing the submitted evidence.
        """
        if self._parents:
            return self.__getattr__("run")(folder)
        args,kwargs = self._inputs
        # Only configuration validation is needed to know which branches exist.
        return self._fn(*args,**kwargs).run(folder,lazy=True)


def _controls(root,controls,comparison,terms,log):
    """Read control excerpts only for the control assessment.

    Parameters
    ----------
    root : str or Path
        Local dossier containing the submitted evidence.
    controls : table-like
        Documented controls and associated test evidence.
    comparison : pandas.DataFrame
        Published and independently recomputed values, gaps and assessment status.
    terms : dict
        Dated contractual terms and product facts supplied in the dossier.
    log : list
        Review journal receiving control verification events.
    """
    issues = []
    table = challenge_controls(root,controls,comparison,issues,terms.get("as_of"),journal=log)
    return table,issues


def _valuations(results,terms):
    """Combine the requested simulations in a stable order and retain failed fits.

    Parameters
    ----------
    results : sequence
        Individual pricing runs including calibration failures.
    terms : dict
        Dated contractual terms and product facts supplied in the dossier.
    """
    def stack(i):
        """Concatenate nonempty tables without modifying cached model outputs.

        Parameters
        ----------
        i : int
            Position of the table to concatenate from each model result.
        """
        parts = [v[i] for v in results if not v[i].empty]
        return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
    models,probs,checks = (stack(i) for i in range(3))
    if models.empty:
        models = pd.DataFrame(columns=["model","status","detail"])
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
    return models,probs,checks,dispersion

def _project(table,scope,pieces,settings):
    """Trace a partial computation using only evidence actually read by the branch.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    scope : str
        Name of the requested branch recorded in its audit trail.
    pieces : mapping
        Loaded inputs and fingerprints for the requested computation.
    settings : mapping
        Effective settings used by the requested calculation.
    """
    evidence = {k:v[1]["sha256"] for k,v in pieces.items()}
    trace = dict(scope=scope,sources=evidence,version=VERSION,**settings)
    if "sha256" in table:
        trace["checks"] = table.sha256.fillna("").tolist()
    result = table.copy()
    result["run_id"] = digest(trace)
    result.attrs["trace"] = trace
    return result


def _classification(terms):
    """Classify without a curve, simulations or the DIC transcription.

    Parameters
    ----------
    terms : dict
        Dated contractual terms and product facts supplied in the dossier.
    """
    try:
        category,reason = classify_priip(terms.get("classification",{}))
    except (ValueError,TypeError) as exc:
        category,reason = None,str(exc)
    return pd.DataFrame([dict(category=category,rationale=reason,proof_refs="TERMS.classification | R1")])


def _risk_table(reg,terms):
    """Project the risk calculation before reading the producer's publication.

    Parameters
    ----------
    reg : object
        Regulatory recalculation and associated execution diagnostics.
    terms : dict
        Dated contractual terms and product facts supplied in the dossier.
    """
    values,stats = reg[:2]
    return pd.DataFrame([{**stats,**{k:values.get(k) for k in ("vev","mrm","sri")},"crm":terms.get("crm")}])


def _parameters(items):
    """Build the input convention table independently of pricing and simulations.

    Parameters
    ----------
    items : mapping
        Effective settings used by the requested calculation.
    """
    return pd.DataFrame([dict(ref=key,parameter=k,value=json.dumps(v,ensure_ascii=False))
                         for key in ("TERMS","POLICY","PRODUCER") for k,v in items[key].items()],
                        columns=["ref","parameter","value"])


def _inventory(pieces,documents):
    """Join original document and execution evidence without running any simulations.

    Parameters
    ----------
    pieces : mapping
        Loaded inputs and fingerprints for the requested computation.
    documents : object
        Document fingerprints and implementation references.
    """
    return pd.concat([pd.DataFrame([v[1] for v in pieces.values()]),documents[0]],ignore_index=True)


class _Tables(Lazy):
    """Select a known intermediate table without forcing the complete printable report.

    Parameters
    ----------
    result : Lazy
        Deferred full result supporting fallback table access.
    partial : mapping
        Table names mapped to selectively executable computations.
    """
    def __init__(self,result,partial):
        """Keep whole-dictionary collection available for all report pages.

        Parameters
        ----------
        result : Lazy
            Deferred full result supporting fallback table access.
        partial : mapping
            Table names mapped to selectively executable computations.
        """
        self._partial = partial
        super().__init__(getattr,(result,"tables"),label="audit tables")

    def __getitem__(self,key):
        """Route known projections to their upstream computation.

        Parameters
        ----------
        key : str
            Identifier used to retrieve or register the evidence item.
        """
        if isinstance(key,str) and key in self._partial:
            return self._partial[key]
        return super().__getitem__(key)


class PRIIPSPlan(Lazy):
    """Deferred DIC review with independently collectable components and a shared run graph.

    A projection carries its own scoped run_id and attrs["trace"]. The complete
    result uses the full inventory fingerprint. Request related projections in
    one collect call for a single snapshot of each input.

    Parameters
    ----------
    audit : PRIIPSAudit
        Frozen audit settings shared by the graph.
    folder : str or Path
        Local dossier containing the submitted evidence.

    Attributes
    ----------
    scenarios : Lazy
        Independently collectable recalculation, reconciliation, control and valuation branches
        respectively.
    comparison : Lazy
        Independently collectable recalculation, reconciliation, control and valuation branches
        respectively.
    controls : Lazy
        Independently collectable recalculation, reconciliation, control and valuation branches
        respectively.
    models : Lazy
        Independently collectable recalculation, reconciliation, control and valuation branches
        respectively.
    tables : mapping
        Named evidence projections, evaluated on demand.
    """
    def __init__(self,audit,folder):
        """Build the graph without checking for files or reading any submitted content.

        Parameters
        ----------
        audit : PRIIPSAudit
            Frozen audit settings shared by the graph.
        folder : str or Path
            Local dossier containing the submitted evidence.
        """
        root = defer(_directory,folder)
        pieces = {key:Lazy(_piece,(root,key),label="read "+key) for key in FILES}
        data = {key:part[0] for key,part in pieces.items()}
        terms = data["TERMS"]
        core = defer(audit._contract,terms,data["CURVE"])
        reg = defer(audit._regulatory,core,terms,data["POLICY"],pieces["HISTORY"])
        comp = defer(audit._compare,reg,terms,data["POLICY"],data["DIC"],data["PRODUCER"])
        control = defer(_controls,root,data["CONTROLS"],comp[0],terms,pieces["LOG"])
        prices = {name:Lazy(audit._value,(core,name,data["OPTIONS"],
                              data["BONDS"] if name=="Hull-White" else None),label="price "+name)
                  for name in audit.models}
        valuation = defer(_valuations,list(prices.values()),terms)
        documents = defer(_documents,root)
        super().__init__(audit._assemble,(pieces,documents,core,reg,comp,control,valuation),
                         label="full PRIIPs review")
        def scoped(table,scope,keys,models=None):
            """Include only branch-specific settings and files in each partial trace.

            Parameters
            ----------
            table : pandas.DataFrame
                Input table with the labels used to locate columns.
            scope : str
                Name of the requested branch recorded in its audit trail.
            keys : sequence
                Evidence identifiers required for this calculation.
            models : sequence, optional
                Names of independent pricing models to run.
            """
            options = dict(seed=audit.seed)
            if models is None:
                options.update(paths=audit.paths,tolerances=audit.tolerances)
            else:
                options.update(models=list(models),mc_paths=audit.mc_paths,steps=audit.steps)
                if "Hull-White" in models:
                    keys = (*keys,"BONDS")
            return Lazy(_project,(table,scope,{k:pieces[k] for k in keys},options),label=scope)
        risk = ("TERMS","CURVE","HISTORY","POLICY")
        inputs = (*risk,"DIC","PRODUCER")
        market = ("TERMS","CURVE","OPTIONS")
        self.scenarios = scoped(reg[2],"scenarios",risk)
        self.comparison = scoped(comp[0],"comparison",inputs)
        self.controls = scoped(control[0],"controls",(*inputs,"CONTROLS","LOG"))
        self.models = scoped(valuation[0],"models",market,audit.models)
        self._individual = {k:scoped(defer(_valuations,[v],terms)[0],k,market,[k]) for k,v in prices.items()}
        params = {k:data[k] for k in ("TERMS","POLICY","PRODUCER")}
        self.tables = _Tables(self,{"Scénarios":self.scenarios,
            "Classement":scoped(defer(_classification,terms),"classification",("TERMS",)),
            "Calcul du risque":scoped(defer(_risk_table,reg,terms),"risk",risk),
            "Paramètres":defer(_parameters,params),"Inventaire":defer(_inventory,pieces,documents),**{
            key:scoped(valuation[j],key,market,audit.models)
            for j,key in enumerate(("Rappels","Revalorisation","Dispersion"),1)}})

    def model(self,name):
        """Return a plan for exactly one model selected in the audit configuration.

        Parameters
        ----------
        name : str
            Exact identifier of one pricing model enabled in the parent audit.

        Returns
        -------
        Lazy
            One selected model’s fit and valuation. Collecting it does not request the other pricing
            models.
        """
        if name not in self._individual:
            raise ValueError(f"Model {name!r} is not in this plan.")
        return self._individual[name]
