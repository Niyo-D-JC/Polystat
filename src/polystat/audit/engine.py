"""Evidence-based modeling audit combining static inspection and independent validation."""
from ..execution import lazy_option
from dataclasses import dataclass,field
import hashlib
import json

import numpy as np
import pandas as pd

from ..common import DEFAULT_RANDOM_STATE
from ..governance import data_fingerprint
from ..reporting import RiskReport
from ..review import IndependentValidation, _scores
from .backtest import BacktestEngine, backtest_plot, valid_rows, policies
from .controls import (audit_design,audit_features,audit_dependence,audit_population,audit_fit,
                       audit_explanations,audit_regulations,status)
from .sources import inspect_sources, read_table
from .evidence import bind_evidence


@dataclass
class AuditResult:
    """Hold inspectable evidence, technical findings and optional independent validation.

    Attributes
    ----------
    records : list
        Control decisions and references to their evidence.
    tables : dict
        Named result tables, keyed by diagnostic or report section.
    validation : object, optional
        Optional quantitative validation of the frozen scores.
    backtests : pandas.DataFrame
        Policy thresholds and measured performance by exercise.
    """
    records: list = field(default_factory=list)
    tables: dict = field(default_factory=dict)
    validation: object = None
    backtests: pd.DataFrame = field(default_factory=pd.DataFrame)

    @staticmethod
    def worst(states):
        """Keep failed checks visible and never treat an empty evidence set as a pass.

        Parameters
        ----------
        states : sequence
            Technical statuses to consolidate, including unavailable controls.

        Returns
        -------
        str
            Highest-severity outcome among the controls, including unavailable evidence.
        """
        return max(states,key=("pass","watch","unavailable","fail").index,default="unavailable")

    def add(self,key,axis,state,value,evidence,action):
        """Register one stable control identifier and its supporting table or missing document.

        Parameters
        ----------
        key : str
            Identifier used to retrieve or register the evidence item.
        axis : str
            Review dimension such as data quality or implementation.
        state : str
            Recorded outcome for this control.
        value : scalar
            Observed value to classify without rounding.
        evidence : sequence
            References identifying the supporting records.
        action : str
            Proposed follow-up for the reviewer.
        """
        if any(r["id"]==key for r in self.records):
            raise ValueError(f"Duplicate control ID {key}.")
        self.records.append(dict(id=key,axis=axis,status=state,value=value,evidence=evidence,action=action))

    @property
    def verdict(self):
        """Summarize technical evidence without assigning regulatory approval.

        Returns
        -------
        str
            Most severe technical result across controls, with unavailable evidence kept visible.
        """
        return self.worst([r["status"] for r in self.records])

    def findings(self):
        """Return all controls for filtering, audit tracking and Dataiku output.

        Returns
        -------
        pandas.DataFrame
            Control identifiers, evidence, technical status and proposed follow-up.
        """
        return pd.DataFrame(self.records)

    def proofs(self,control):
        """Resolve the evidence IDs for a control without returning raw individual observations.

        Parameters
        ----------
        control : str
            Stable control identifier for which to retrieve proof.

        Returns
        -------
        pandas.DataFrame
            Located proof for the requested control. Use the file, locator and excerpt to verify it
            against the original.
        """
        refs = self.findings().set_index("id").at[control,"proof_refs"].split(", ")
        table = self.tables["Pièces probantes"]
        return table[table.ref.isin(refs)].copy()

    def summary(self):
        """Count controlled outcomes including explicitly unavailable assessments.

        Returns
        -------
        pandas.Series
            Control counts by status. Unavailable evidence is counted separately from successful
            checks.
        """
        return self.findings().status.value_counts().reindex(["fail","unavailable","watch","pass"],fill_value=0)

    def plot(self,metric,*,segment="ALL"):
        """Plot a backtest series and its declared policy for one population.

        Parameters
        ----------
        metric : str
            Identifier of the statistic to measure or reconcile.
        segment : scalar, default='ALL'
            Segment label selecting a backtest series.

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive figure ready for notebook display or export as HTML.
        """
        if self.backtests.empty:
            raise ValueError("No backtesting data.")
        return backtest_plot(self.backtests,metric,segment=segment)

    def report(self):
        """Build a portable RiskReport from all evidence without copying raw code or source rows.

        Returns
        -------
        RiskReport
            Report assembled from review tables for subsequent local export.
        """
        report = RiskReport(title="Polystat | Audit de modèle",subtitle="Approche, preuves et backtesting")
        checks = self.findings()
        view = checks.loc[checks.status!="pass",["id","axis","status","action"]]
        counts = self.summary()
        report.add("Avis technique","La synthèse porte sur les pièces examinées. Une preuve absente reste à instruire. "
                   "Toute conclusion réglementaire exige une revue humaine.",
                   facts={"Échecs":counts.fail,"Indéterminés":counts.unavailable,
                          "Vigilance":counts.watch,"Satisfaits":counts["pass"]},
                   tables={"Contrôles":checks,"Actions":self.tables["Actions"]},display=view)
        if not self.backtests.empty:
            bt = self.backtests
            charts = {m:self.plot(m) for m in pd.unique(bt.loc[bt.segment.eq("ALL"),"metric"])[:8]}
            report.add("Backtesting","Les résultats recalculés sont comparés aux cibles et limites déclarées. "
                       "Un exercice déclaré seul reste non vérifié.",charts=charts,
                       tables={"Exercices":bt,"Politique":self.tables["Seuils"]},
                       display=bt[["period","segment","metric","measured","reported","status"]])
        grouped = {
            "Dossier":["Conception","Matrice réglementaire","Politique de revue","Empreintes",
                        *(["Seuils"] if self.backtests.empty else [])],
            "Qualité":["Qualité des données","Maturité","Représentativité","Couverture des segments","Proxys de cible"],
            "Variables":["Construction des variables","Hypothèses de signe","Corrélations","VIF"],
            "Performance":["Généralisation","Réconciliation du score","Explications locales","Contributions externes"],
            "Code":["Pièces","Constats de code","Opérations","Pièces probantes"]}
        for page,names in grouped.items():
            tables = {n:self.tables[n] for n in names if n in self.tables and len(self.tables[n])}
            if tables:
                show = next(iter(tables.values()))
                report.add(page,"Examiner les hypothèses, le périmètre et les limites de chaque contrôle.",
                           tables=tables,display=show.reset_index(drop=True).iloc[:,:6])
        if self.validation is not None:
            detail = RiskReport.from_validation(self.validation)
            for page in detail.pages:
                page.title = "Validation · "+page.title
                report.pages.append(page)
        return report

    @lazy_option
    def export(self,path):
        """Export one HTML, XLSX, DOCX, PDF or PPTX report using the existing Polystat writers.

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
            Destination file containing the exported audit report.
        """
        return self.report().export(path)


class ModelAudit:
    """Review model design and frozen scores, or an incomplete evidence package.

    parameter accepts pd, binary, lgd, ccf, ead and regression. Supply field names
    as they exist in the project. rules is a sequence of BacktestRule or a table.
    policy sets internal review thresholds, never jurisdiction-specific legal rules.

    Parameters
    ----------
    parameter : str
        Use pd or binary for event risk. Use lgd, ccf, ead or regression for numerical responses.
    observed : str
        Realized outcome field used to check the submitted predictions.
    predicted : str
        Frozen model score field, in the same units as the outcome.
    features : sequence of str, default=()
        Names of the variables to use, in design order.
    period : str, optional
        Observation period used to define reporting cohorts.
    segment : str, optional
        Population segment used for separate estimates and comparisons.
    id_col : str, optional
        Unique observation or entity key used to align records across tables.
    exposure : str, optional
        Exposure or sample weight field for weighted diagnostics.
    cluster : str, optional
        Entity key for whole-cluster resampling.
    rules : str or mapping, optional
        BacktestRule policies or a table of objectives, limits and minimum sample sizes.
    expected_periods : sequence, optional
        Required reporting periods including periods with no observations.
    decision_col : str, optional
        Decision timestamp used to check predictor availability.
    maturity_col : str, optional
        Date when the full performance window is observable.
    policy : mapping, optional
        Overrides for technical review thresholds.
    tolerance : float, default=1e-08
        Largest absolute discrepancy accepted on the original measurement scale.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    """
    def __init__(self, *, parameter,observed,predicted,features=(),period=None,segment=None,
                 id_col=None,exposure=None,cluster=None,rules=None,expected_periods=None,
                 decision_col=None,maturity_col=None,
                 policy=None,tolerance=1e-8,confidence=.95,random_state=DEFAULT_RANDOM_STATE):
        """Declare column roles, policy, expected exercises and absolute reconciliation tolerance.

        Parameters
        ----------
        parameter : str
            Use pd or binary for event risk. Use lgd, ccf, ead or regression for numerical
            responses.
        observed : str
            Realized outcome field used to check the submitted predictions.
        predicted : str
            Frozen model score field, in the same units as the outcome.
        features : sequence of str, default=()
            Names of the variables to use, in design order.
        period : str, optional
            Observation period used to define reporting cohorts.
        segment : str, optional
            Population segment used for separate estimates and comparisons.
        id_col : str, optional
            Unique observation or entity key used to align records across tables.
        exposure : str, optional
            Exposure or sample weight field for weighted diagnostics.
        cluster : str, optional
            Entity key for whole-cluster resampling.
        rules : str or mapping, optional
            BacktestRule policies or a table of objectives, limits and minimum sample sizes.
        expected_periods : sequence, optional
            Required reporting periods including periods with no observations.
        decision_col : str, optional
            Decision timestamp used to check predictor availability.
        maturity_col : str, optional
            Date when the full performance window is observable.
        policy : mapping, optional
            Overrides for technical review thresholds.
        tolerance : float, default=1e-08
            Largest absolute discrepancy accepted on the original measurement scale.
        confidence : float, default=0.95
            Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        """
        self.parameter,self.observed,self.predicted = parameter,observed,predicted
        self.binary = parameter in ("binary","pd")
        self.features = list(features)
        self.period,self.segment,self.id_col = period,segment,id_col
        self.exposure,self.cluster = exposure,cluster
        self.decision_col,self.maturity_col = decision_col,maturity_col
        self.rules,self.expected_periods,self.tolerance = rules,expected_periods,tolerance
        self.confidence,self.random_state = confidence,random_state
        self.policy = dict(max_corr=.85,max_vif=10.,max_psi=.20,max_missing=.20,
                           max_skill_gap=.10,min_skill=.0,min_n=30)
        if (set(policy or {})-set(self.policy) or not 0<=tolerance<np.inf or
                isinstance(features,str) or len(set(features))!=len(features)
                or set(features)&{observed,predicted,id_col,maturity_col} or not 0<confidence<1 or
                parameter not in ("pd","binary","lgd","ccf","ead","regression") or observed==predicted):
            raise ValueError("Invalid audit specification, predictor roles or policy.")
        self.policy.update(policy or {})
        if any(not np.isfinite(v) or v<0 for v in self.policy.values()) or max(
                self.policy["max_corr"],self.policy["max_missing"])>1:
            raise ValueError("Invalid audit threshold.")

    def _quality(self,r,samples):
        """Profile the actual submitted samples and flag missing, nonfinite and constant fields.

        Parameters
        ----------
        r : AuditResult
            Evidence accumulator to which controls and supporting tables are added.
        samples : mapping
            Submitted sample names mapped to their observations.
        """
        info,hashes,failures = [],[],None
        for name,d in samples.items():
            if d is None:
                continue
            fingerprint = data_fingerprint(d)
            hashes.append(dict(sample=name,n=len(d),sha256=fingerprint["fingerprint"]))
            for c,x in d.items():
                missing = x.isna().mean()
                numeric = pd.api.types.is_numeric_dtype(x)
                infinite = int(np.isinf(x.to_numpy(float,na_value=np.nan)).sum()) if numeric else 0
                info.append(dict(sample=name,variable=c,dtype=str(x.dtype),n=len(d),missing=missing,
                                 infinite=infinite,distinct=x.nunique(),feature=c in self.features))
        r.tables["Empreintes"] = pd.DataFrame(hashes)
        if info:
            z = pd.DataFrame(info)
            r.tables["Qualité des données"] = z
            z = z[z.feature]
            failures = int(((z.missing>self.policy["max_missing"])|(z.infinite>0)|(z.distinct<=1)).sum())
        r.add("quality","Qualité des prédicteurs",status(failures,0) if info and len(z) else "unavailable",
              failures,"Qualité des données","Revoir les champs constants, absents ou non finis.")

    def _maturity(self,r,samples,as_of):
        """Invalidate incomplete cohorts rather than scoring just their early observed cases.

        Parameters
        ----------
        r : AuditResult
            Evidence accumulator to which controls and supporting tables are added.
        samples : mapping
            Submitted sample names mapped to their observations.
        as_of : date-like
            Information cutoff. Exclude data that became available after this date.
        """
        rows = []
        if self.maturity_col:
            if as_of is None:
                raise ValueError("A maturity column requires an as_of date.")
            cutoff = pd.to_datetime(as_of,utc=True,errors="raise")
            if pd.isna(cutoff):
                raise ValueError("Invalid as_of date.")
            for name,d in samples.items():
                if d is None or self.observed not in d:
                    continue
                known = pd.to_datetime(d[self.maturity_col],utc=True,errors="coerce")
                bad = known.isna() | (known>cutoff)
                early = pd.Series(False,index=d.index)
                if self.decision_col:
                    decision = pd.to_datetime(d[self.decision_col],utc=True,errors="coerce")
                    early = (known<decision)|decision.isna()
                    bad |= early
                rows.append(dict(sample=name,n=len(d),not_mature=int((known>cutoff).sum()),
                                 invalid_date=int(known.isna().sum()),invalid_order=int(early.sum()),invalid=int(bad.sum())))
                if bad.any():
                    d[self.observed] = d[self.observed].mask(bad)
        if rows:
            r.tables["Maturité"] = pd.DataFrame(rows)
        invalid = sum(row["invalid"] for row in rows)
        r.add("maturity","Maturité des cibles",status(invalid,0,critical=True) if rows else "unavailable",
              invalid if rows else None,"Maturité","Vérifier la date de connaissance du résultat et la date d’arrêté.")

    def _scored(self,d,label,model,r):
        """Retain submitted scores, independently reproducing them when a model is available.

        Parameters
        ----------
        d : pandas.DataFrame
            Rows under analysis, indexed in observation order.
        label : str
            Human-readable identifier used in tables and diagnostic messages.
        model : estimator
            Model used to compute predictions for the requested sample.
        r : AuditResult
            Evidence accumulator to which controls and supporting tables are added.
        """
        if d is None or d.empty:
            return False
        if model is not None:
            q = _scores(model,d,self.features,self.binary)
            if self.predicted in d:
                delta = abs(pd.to_numeric(d[self.predicted],errors="coerce").to_numpy(float,na_value=np.nan)-q)
                r.tables.setdefault("Réconciliation du score",[]).append(dict(
                    sample=label,n=len(d),max_error=delta.max(),
                    mismatches=int((~np.isfinite(delta)|(delta>self.tolerance)).sum())))
            else:
                d[self.predicted] = q
        if not {self.predicted,self.observed}<=set(d):
            return False
        y,p,w,valid = valid_rows(d,self.observed,self.predicted,self.exposure,self.parameter)
        if not valid.all() or not w.sum():
            r.add("invalid_"+label,"Valeurs hors domaine","fail",int((~valid).sum()),"Qualité des données",
                  "Vérifier valeurs manquantes, support des scores, cibles matures et poids positifs.")
            return False
        d[self.observed],d[self.predicted] = y,p
        return True

    @lazy_option
    def run(self,validation=None,*,development=None,population=None,model=None,sources=(),
            design=None,variables=None,regulations=None,submitted=None,as_of=None,
            contributions=None,actions=None,n_resamples=100,validation_options=None):
        """Audit frozen predictions and evidence, without executing submitted scripts or notebooks.

        development is the estimation sample. population is the intended deployment population,
        optionally unlabeled. validation must contain mature outcomes. A separate trusted, already
        fitted Python estimator or callable may be supplied as model. JSON metadata cannot select
        local files or execute callbacks. validation_options forwards controls to IndependentValidation.

        Parameters
        ----------
        validation : ValidationResult, optional
            Optional quantitative validation of the frozen scores.
        development : pandas.DataFrame, optional
            Sample used to estimate the model, kept separate from independent validation.
        population : pandas.DataFrame, optional
            Target population against which sample representativeness is measured.
        model : estimator, optional
            Model used to compute predictions for the requested sample.
        sources : sequence, default=()
            Local evidence files or named in-memory contents, inspected without executing submitted
            code.
        design : mapping, optional
            Declared scope, methodology, assumptions and implementation rationale.
        variables : str or mapping, optional
            Declared predictors with source fields, construction rules and availability evidence.
        regulations : str or mapping, optional
            Dated obligations and evidence references supplied by the reviewer.
        submitted : table-like, optional
            Reported backtest values keyed by period, segment and metric.
        as_of : date-like, optional
            Information cutoff. Exclude data that became available after this date.
        contributions : pandas.DataFrame, optional
            Submitted feature effects aligned to validation records for reconciliation.
        actions : table-like, optional
            Remediation log linking controls, owners and follow-up status.
        n_resamples : int, default=100
            Number of bootstrap samples drawn with replacement.
        validation_options : dict, optional
            Additional arguments for the independent quantitative validation.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.

        Returns
        -------
        AuditResult
            Control findings, linked evidence and recomputed backtests. Inspect proofs for each
            finding before attributing a cause.

        Notes
        -----
        Use development for the original fit, validation for mature out-of-sample observations and
        population for the representativeness check. The model input must already be trusted.
        Submitted source files are evidence to inspect statically. Review a control with
        result.proofs(control) and retain the original dated file for verification.
        """
        r = AuditResult()
        src = inspect_sources(sources)
        manifest = src.declarations
        supported = {"design","variables","regulations","rules","exercises"}
        if set(manifest)-supported:
            raise ValueError(f"Unknown evidence sections {set(manifest)-supported}.")
        def section(name,explicit,default):
            """Reject conflicting sources and prevent manifest-directed file access.

            Parameters
            ----------
            name : str
                Human-readable identifier used in tables and diagnostic messages.
            explicit : object
                Value directly supplied by the caller, checked against declarations in the evidence.
            default : object
                Fallback when no declaration or explicit value is available.
            """
            if name in manifest and explicit is not None:
                raise ValueError(f"Specify {name} in one place only.")
            if name in manifest and not isinstance(manifest[name],type(default)):
                raise ValueError(f"Invalid manifest field {name}.")
            return manifest[name] if name in manifest else explicit if explicit is not None else default
        design = section("design",design,{})
        variables = section("variables",variables,{})
        regulations = section("regulations",regulations,[])
        rules = section("rules",self.rules,[])
        submitted = section("exercises",submitted,[]) if submitted is not None or "exercises" in manifest else None
        r.tables.update({"Pièces":src.inventory,"Constats de code":src.findings,"Opérations":src.operations})
        code = src.inventory.loc[src.inventory.format.isin([".py",".ipynb"])]
        r.add("code","Qualité du code",r.worst(src.findings.status.replace({"review":"watch"}).tolist()) if len(src.findings)
              else "pass" if len(code) else "unavailable",len(src.findings),"Constats de code",
              "Revoir les lignes signalées, les tests et la reproductibilité dans un environnement isolé.")
        audit_design(r,design)
        if isinstance(model,(str,bytes)) or model is not None and not self.features:
            raise ValueError("Provide a fitted predictor with approved feature names, not an executable file.")
        frames = [read_table(v) if v is not None else None for v in (development,validation,population)]
        dev,d,pop = frames
        for value in (dev,d):
            if value is not None:
                needed = {*self.features,self.period,self.segment,self.id_col,self.exposure,self.cluster,
                          self.maturity_col,self.decision_col}-{None}
                if needed-set(value):
                    raise ValueError(f"Missing audit fields {needed-set(value)}.")
        if any(v is not None and (v.empty or not v.index.is_unique) for v in frames):
            raise ValueError("Provide nonempty tables with unique indices.")
        samples = {"Développement":dev,"Validation":d}
        self._quality(r,{**samples,"Population":pop})
        self._maturity(r,samples,as_of)
        a,b = self._scored(dev,"dev",model,r),self._scored(d,"validation",model,r)
        reconciliation = pd.DataFrame(r.tables.get("Réconciliation du score",[]))
        r.tables["Réconciliation du score"] = reconciliation
        mismatch = reconciliation.mismatches.sum() if len(reconciliation) else np.nan
        compared = "validation" in set(reconciliation["sample"]) if len(reconciliation) else False
        r.add("outputs","Reproduction des sorties",status(mismatch,0,critical=True) if compared else "unavailable",mismatch,
              "Réconciliation du score","Fournir le modèle figé et ses scores pour vérifier l’implémentation.")
        r.add("scores","Validité des résultats","pass" if b else "unavailable",len(d) if b else None,
              "Qualité des données","Fournir des prédictions et réalisations matures alignées.")
        if self.id_col:
            count = sum(int((v[self.id_col].duplicated()|v[self.id_col].isna()).sum())
                        for v in (dev,d) if v is not None)
            r.add("keys","Clés invalides",status(count,0,critical=True) if d is not None else "unavailable",
                  count,"Qualité des données","Résoudre les collisions de clés avant rapprochement.")
            if dev is not None and d is not None:
                # Do not publish individual identifiers. A repeat at a later date may be legitimate.
                shared = int(d.loc[d[self.id_col].isin(dev[self.id_col]),self.id_col].nunique())
                stamp = self.decision_col or self.period
                repeated = 0
                if stamp and stamp!=self.id_col:
                    keys = [self.id_col,stamp]
                    left,right = [pd.MultiIndex.from_frame(v[keys].dropna()) for v in (dev,d)]
                    repeated = len(left.intersection(right))
                state = "fail" if repeated else "watch" if shared else "unavailable" if count else "pass"
                r.add("overlap","Séparation des échantillons",state,
                      f"{shared} clés communes" + (f", dont {repeated} à la même date ou période" if stamp else ""),
                      "Empreintes","Vérifier la séparation des dossiers et justifier tout suivi longitudinal.")
        audit_features(r,self,samples,variables)
        audit_dependence(r,self,dev if dev is not None else d)
        audit_population(r,self,dev,pop if pop is not None else d)
        if pop is None and dev is not None and d is not None:
            r.add("scope","Population de référence","watch","Validation utilisée par défaut",
                  "Représentativité","Confirmer la représentativité de la validation ou fournir la population cible.")
        audit_fit(r,self,dev,d)
        audit_explanations(r,self,d if b else None,dev,model,contributions)
        if b:
            validator = IndependentValidation(parameter=self.parameter,observed=self.observed,
                predicted=self.predicted,features=self.features,period=self.period,segment=self.segment,
                cluster=self.cluster,exposure=self.exposure,confidence=self.confidence,random_state=self.random_state,
                thresholds={k:self.policy[k] for k in ("max_psi","min_n","max_missing")})
            kwargs = dict(validation_options or {})
            if set(kwargs)&{"model","trusted","reference","design","n_resamples"}:
                raise ValueError("Pass protected audit inputs directly to ModelAudit.run.")
            # Keep the submitted scores authoritative when their reproduction fails.
            checked_model = model if mismatch==0 or np.isnan(mismatch) else None
            if checked_model is None and kwargs.get("scenarios"):
                raise ValueError("Stress tests require a reconciled model.")
            r.validation = validator.run(d,reference=dev if a else None,model=checked_model,
                    design=design,n_resamples=n_resamples,**kwargs)
            flags = r.validation.issues
            state = r.worst([{"ok":"pass","review":"watch","unavailable":"unavailable"}[s] for s in flags.status])
            r.add("metrics","Validation statistique",state,int((flags.status!="ok").sum()),
                  "Validation · Synthèse","Consulter les contrôles statistiques et le plan de remédiation.")
        else:
            r.add("metrics","Validation statistique","unavailable",None,"Validation · Synthèse",
                  "Soumettre les prédictions et les réalisations pour un recalcul indépendant.")
        if isinstance(rules,(list,tuple)) and not rules:
            if submitted is not None:
                raise ValueError("Declare the policy used to judge supplied exercises.")
            r.add("backtest","Exercices","unavailable",None,"Seuils","Renseigner les indicateurs, cibles et seuils.")
        else:
            frozen = policies(rules)
            r.tables["Seuils"] = pd.DataFrame([vars(v) for v in frozen])
            if submitted is not None or d is not None and {self.observed,self.predicted}<=set(d):
                runner = BacktestEngine(frozen,parameter=self.parameter,observed=self.observed,predicted=self.predicted,
                    period=self.period,segment=self.segment,exposure=self.exposure,tolerance=self.tolerance,
                    expected_periods=self.expected_periods)
                bt = runner.run(d if d is not None and {self.observed,self.predicted}<=set(d) else None,
                                reference=dev if a else None,submitted=submitted)
                r.backtests = r.tables["Exercices"] = bt
                discrepancies = int(bt.reconciliation.eq("écart").sum())
                r.add("backtest","Exercices",r.worst(bt.status.tolist()),int(bt.status.ne("pass").sum()),
                      "Exercices","Examiner les franchissements, périodes manquantes et volumes insuffisants.")
                if submitted is not None:
                    supplied = bt.loc[bt.reconciliation.ne("non fourni"),"policy_match"]
                    gaps = int(supplied.eq("écart").sum())
                    incomplete = supplied.empty or supplied.isin(["non fourni","partiel"]).any()
                    r.add("thresholds","Seuils déclarés","fail" if gaps else "unavailable" if incomplete else "pass",
                          gaps,"Exercices","Renseigner le sens, la cible et la limite. Justifier chaque variation.")
                    unverified = bt.reconciliation.eq("non vérifiable").any()
                    r.add("reconcile","Résultats déclarés","fail" if discrepancies else
                          "unavailable" if unverified else "pass",discrepancies,
                          "Exercices","Réconcilier la population, la définition et les arrondis des indicateurs.")
            else:
                r.add("backtest","Exercices","unavailable",None,"Seuils","Soumettre les résultats des exercices.")
        audit_regulations(r,regulations,as_of)
        policy = dict(**self.policy,parameter=self.parameter,observed=self.observed,predicted=self.predicted,
                      maturity_col=self.maturity_col,decision_col=self.decision_col,
                      period=self.period,segment=self.segment,exposure=self.exposure,cluster=self.cluster,id_col=self.id_col,
                      features=", ".join(self.features),confidence=self.confidence,seed=self.random_state,
                      tolerance=self.tolerance,draws=n_resamples,as_of=str(as_of or ""))
        policy["design_sha256"] = hashlib.sha256(json.dumps([design,variables,regulations],sort_keys=True,
                                                            default=str).encode()).hexdigest()
        r.tables["Politique de revue"] = pd.DataFrame({"setting":list(policy),"value":list(map(str,policy.values()))})
        bind_evidence(r,src,{"Validation":validation,"Développement":development,"Population":population,
                             "rules":rules,"exercises":submitted,"contributions":contributions})
        plan = r.findings().query("status!='pass'")[["id","axis","status","action","proof_refs"]].copy()
        plan = plan.assign(owner="",due_date="",disposition="ouvert",evidence="")
        for key,entry in (actions or {}).items():
            if key not in set(plan.id) or set(entry)-{"owner","due_date","disposition","evidence"}:
                raise ValueError("Unknown action identifier or field.")
            if entry.get("disposition")=="clos" and not (entry.get("evidence") and entry.get("owner")):
                raise ValueError("Closure requires an owner and evidence.")
            for field,value in entry.items():
                plan.loc[plan.id.eq(key),field] = value
        r.tables["Actions"] = plan
        return r
