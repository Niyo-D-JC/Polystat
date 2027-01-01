"""One source of truth for offline HTML, Excel, Word, PDF and PowerPoint."""
from .execution import lazy_option
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .dashboard import Dashboard
from .visuals import _style


def _number(value):
    """Format one scalar report metric, keeping missing and nonfinite values identifiable.

    Parameters
    ----------
    value : scalar
        Report statistic to format.
    """
    if value is None or value is pd.NA:
        return "—"
    if isinstance(value, (float, np.floating, int, np.integer)):
        if not np.isfinite(value):
            return "—"
        return (f"{value:,.0f}" if float(value).is_integer() else f"{value:,.4f}").replace(",", " ").replace(".", ",")
    return str(value)


def _flat(df):
    """Flatten a report table's labels into a rectangular export-friendly frame.

    Parameters
    ----------
    df : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    """
    return df.reset_index() if not isinstance(df.index, pd.RangeIndex) or df.index.name else df.copy()


def _bars(frame, field, title):
    """Build a labeled Plotly bar chart for one numeric field of a diagnostic table.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    field : str
        Quantity to compare across categories.
    title : str
        Heading shown above the result.
    """
    fig = go.Figure(go.Bar(x=frame.index.astype(str), y=frame[field],
        marker_color=np.where(frame[field] >= 0, "#087e72", "#ba3e59"),
        hovertemplate="%{x} · %{y:,.5g}<extra></extra>"))
    return _style(fig, title, 390)


@dataclass
class ReportPage:
    """Group the narrative, summary facts, diagnostic tables and figures used by one report section.

    Attributes
    ----------
    title : str
        Heading shown above the result.
    narrative : str
        Interpretation displayed alongside the quantitative evidence.
    facts : dict
        Short labeled values to emphasize in the report.
    tables : dict
        Named result tables, keyed by diagnostic or report section.
    charts : dict
        Named figures to embed in the report.
    display : pandas.DataFrame
        Presentation settings for the section’s tabular content.
    """
    title: str
    narrative: str
    facts: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    charts: dict = field(default_factory=dict)
    display: pd.DataFrame = field(default_factory=pd.DataFrame)


class RiskReport:
    """Compose validation, attribution and stress results into a consistent interactive or
    office-document risk review.

    Parameters
    ----------
    title : str, default='Polystat | Revue des risques'
        Heading shown above the result.
    subtitle : str, default='Validation indépendante'
        Context displayed below the main heading.
    """
    def __init__(self, title="Polystat | Revue des risques", subtitle="Validation indépendante"):
        """Initialize an empty risk report with a common heading and subtitle.

        Parameters
        ----------
        title : str, default='Polystat | Revue des risques'
            Heading shown above the result.
        subtitle : str, default='Validation indépendante'
            Context displayed below the main heading.
        """
        self.title, self.subtitle, self.pages = title, subtitle, []

    def add(self, title, narrative, *, facts=None, tables=None, charts=None, display=None):
        """display is an explicit executive extract. Full tables remain in HTML/Excel.

        Parameters
        ----------
        title : str
            Heading shown above the result.
        narrative : str
            Interpretation displayed alongside the quantitative evidence.
        facts : dict, optional
            Short labeled values to emphasize in the report.
        tables : dict, optional
            Named result tables, keyed by diagnostic or report section.
        charts : dict, optional
            Named figures to embed in the report.
        display : object, optional
            Presentation settings for the section’s tabular content.

        Returns
        -------
        RiskReport
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        tables = tables or {}
        if display is None:
            display = _flat(next(iter(tables.values()))) if tables else pd.DataFrame()
        if any(page.title == title for page in self.pages):
            raise ValueError("Section titles must be unique.")
        self.pages.append(ReportPage(title, narrative, facts or {}, tables, charts or {}, display))
        return self

    @classmethod
    def from_validation(cls, result, **kwargs):
        """Construct the report pages from a ValidationResult including its metrics, findings and
        action plan.

        Parameters
        ----------
        result : ValidationResult
            Independent validation findings and supporting diagnostics.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.

        Returns
        -------
        RiskReport
            Report with the requested evidence section, ready for further additions or export.
        """
        out = cls(**kwargs)
        totals, checks, tables = result.metrics, result.issues, result.tables
        alerts = checks[checks.status != "ok"]
        facts = {"Observations": totals.n, "D de Somers": totals.somers_d, "Biais": totals.bias,
                 "À examiner": len(alerts)}
        display = checks[["control", "value", "threshold", "status"]].copy()
        display["threshold"] = checks.criterion.replace({"≥": ">=", "≤": "<="})+" "+checks.threshold.map(_number)
        display["status"] = display.status.map({"ok": "Dans la limite", "review": "À revoir",
                                                "unavailable": "Indéterminé"})
        display.columns = ["Contrôle", "Valeur", "Seuil", "Conclusion"]
        display = display.loc[alerts.index.union(display.index, sort=False)]
        narrative = ("Les contrôles à examiner en priorité concernent " + ", ".join(alerts.control.head(3)) + "."
                     if len(alerts) else "Les contrôles calculables respectent les limites retenues.")
        narrative += " " + " ".join(result.notes)
        charts = {}
        cal = tables["Calibration"]
        sub = cal[cal.axis != "Ensemble"].copy()
        if len(sub):
            sub["label"] = sub.axis.astype(str)+" · "+sub.level
            fig = go.Figure()
            for field_name, label in [("observed", "Réalisé"), ("predicted", "Prévu")]:
                fig.add_bar(name=label, x=sub.label, y=sub[field_name])
            charts["Calibration par groupe"] = _style(fig, "Prévision et réalisation", 405, True)
        if "Incertitude" in tables:
            ci = tables["Incertitude"]
            per = go.Figure()
            for name, row in ci.iterrows():
                per.add_scatter(x=[row.lower, row.upper], y=[name, name], mode="lines",
                                line=dict(width=5, color="#8fb5cd"), showlegend=False)
            per.add_scatter(x=ci.estimate, y=ci.index, mode="markers", marker=dict(color="#087e72", size=11))
            charts["Estimations et intervalles marginaux"] = _style(per, "Incertitude par rééchantillonnage", 405)
        out.add("Synthèse", narrative, facts=facts, charts=charts, display=display,
                tables={"Contrôles": checks, "Mesures": totals.rename("value").rename_axis("metric").to_frame(),
                        "Actions à examiner": result.recommendations()})
        view = cal[["axis", "level", "n", "observed", "predicted", "bias"]].copy()
        view.columns = ["Axe", "Groupe", "N", "Réalisé", "Prévu", "Biais"]
        diagnostics = {}
        if "Courbe de calibration" in tables:
            curve = tables["Courbe de calibration"]
            figure = go.Figure()
            figure.add_scatter(x=[0,1],y=[0,1],name="Identité",mode="lines",line=dict(dash="dot"))
            figure.add_scatter(x=curve.predicted,y=curve.observed,mode="markers+lines",
                name="Taux observé",customdata=curve.n,
                hovertemplate="Prévu %{x:.2%}<br>Réalisé %{y:.2%}<br>N %{customdata}<extra></extra>")
            figure.update_xaxes(title="Probabilité moyenne",tickformat=".0%")
            figure.update_yaxes(title="Fréquence observée",tickformat=".0%")
            diagnostics["Calibration"] = _style(figure,"Calibration par tranche de probabilité",405,True)
        if "Sensibilité et références" in tables:
            changes = tables["Sensibilité et références"]
            labels = changes.kind+" · "+changes.name
            diagnostics["Sensibilité"] = _bars(changes.set_index(labels),"delta_mse",
                                                  "Variation de l’erreur quadratique moyenne")
        out.add("Calibration", "Comparer les moyennes sur des observations matures. Les valeurs q corrigent les tests multiples.",
                charts=diagnostics,
                tables={k: v for k, v in tables.items() if k not in ("Qualité", "Méthodes", "Population",
                        "Dérive conditionnelle", "Règles", "Fiche de validation", "Plan de remédiation")}, display=view)
        if "Population" in tables:
            drift = tables["Population"]
            out.add("Population", "Le PSI mesure un changement de distribution. La dérive des erreurs à score comparable exige des résultats observés.",
                    charts={"Variables triées par PSI": _bars(drift.set_index("feature"), "psi", "Stabilité des variables")},
                    tables={k: tables[k] for k in ("Population", "Dérive conditionnelle") if k in tables},
                    display=drift[["feature", "psi", "reference_missing", "target_missing"]].rename(columns={
                        "feature": "Variable", "reference_missing": "Absence initiale", "target_missing": "Absence finale"}))
        methods = tables.get("Méthodes", pd.DataFrame()).rename(columns={
            "trigger": "Déclencheur", "value": "Mesure", "recommendation": "Recommandation", "verification": "Contrôle"})
        out.add("Méthodes", "Les recommandations locales reposent sur des règles explicites et requièrent une revue métier.",
                tables={k: tables[k] for k in ("Méthodes", "Qualité", "Règles", "Fiche de validation",
                                              "Plan de remédiation") if k in tables},
                display=methods if len(methods) else None)
        return out

    def add_competition(self, study, evaluation=None):
        """Include a fitted competition's candidate and scenario results with optional independent
        performance estimates.

        Parameters
        ----------
        study : AutoCompetition
            Fitted comparison study including scores and selection diagnostics.
        evaluation : object, optional
            Additional evaluation on data outside the competition folds.

        Returns
        -------
        RiskReport
            Report with the requested evidence section, ready for further additions or export.
        """
        ranking = study.leaderboard_
        tests = study.scores_.groupby(["model", "scenario"]).score.mean().unstack()
        fig = go.Figure(go.Heatmap(x=tests.columns, y=tests.index, z=tests.to_numpy(),
            colorscale="Teal", hovertemplate="%{y} · %{x}<br>Score %{z:.5f}<extra></extra>"))
        tables = {"Comparaison": ranking, "Scénarios": tests, "Résultats par pli": study.scores_,
                  "Dates et tailles": study.fold_info_, "Sélection des variables": study.feature_plan_,
                  "Pistes méthodologiques": study.recommendations_}
        if len(study.gates_):
            tables["Adaptation des domaines"] = study.gates_
        tables["Structure du développement"] = study.diagnostics_.to_frame()
        tables["Frontière de Pareto"] = study.strategies_
        tables["Proxys de cible"] = study.leakage_
        if not study.fold_selection_.empty:
            tables["Sélection par pli"] = study.fold_selection_
            tables["Décision finale"] = study.selector_.decision_table_
        if evaluation is not None:
            tables["Validation finale"] = study.evaluate(evaluation).to_frame("value")
            tables["Importance par permutation"] = study.explain(evaluation)
        view = _flat(ranking)[["model", "clean", "worst", "dispersion", "objective"]]
        view.columns = ["Modèle", "Initial", "Pire stress", "Dispersion", "Objectif"]
        return self.add("Compétition", study.decision(),
                        facts={"Modèle retenu": study.champion_, "Critère": study.metric_, "Plis": len(study.splits_)},
                        tables=tables, display=view, charts={"Comparaison des scénarios": _style(fig, "Résistance des modèles"),
                                                           "Frontière de Pareto":study.plot_frontier()})

    def add_attribution(self, bridge, *, include_positions=False):
        """Add the reconciliation by driver and optionally include position-level values in the
        export.

        Parameters
        ----------
        bridge : Attribution
            Reconciled valuation changes by driver.
        include_positions : bool, default=False
            Include identifiable position-level details in addition to aggregate contributions.

        Returns
        -------
        RiskReport
            Report with the requested evidence section, ready for further additions or export.
        """
        totals = bridge.totals
        summary = totals.reindex(["opening", "entries", "exits", *bridge.drivers, "residual", "closing"]).rename(
            index={"opening":"Ouverture", "entries":"Entrées", "exits":"Sorties", "residual":"Résiduel",
                   "closing":"Clôture"}).rename("Montant").rename_axis("Facteur").to_frame()
        tables = {"Réconciliation": summary}
        if include_positions:
            tables["Détail des positions"] = bridge.detail
            tables["Erreur de simulation"] = bridge.standard_errors
        return self.add("Attribution", "Les entrées et sorties sont isolées des variations à périmètre commun. "
                        f"Méthode retenue · {bridge.method}.",
                        facts={"Ouverture": totals.opening, "Clôture": totals.closing,
                               "Écart résiduel": totals.residual}, tables=tables,
                        charts={"Pont de variation": bridge.plot()})

    def add_stress(self, result):
        """Add the supplied stress outcomes and diagnostics to the review.

        Parameters
        ----------
        result : StressResult
            Scenario summaries and supporting detail from stress_book.

        Returns
        -------
        RiskReport
            Report with the requested evidence section, ready for further additions or export.
        """
        z = result.summary.copy()
        z["label"] = z.scenario.astype(str)+" · "+z.year.astype(str)
        view = z[["label", "combined_loss"]].rename(columns={"label": "Scénario", "combined_loss": "Perte cumulée"})
        return self.add("Scénarios", "Les pertes positives indiquent une dégradation. Vérifier les doubles comptes entre métiers. "
                        "Les RWA restent séparés de la somme des pertes.",
                        charts={"Effet financier par horizon": _bars(z.set_index("label"), "combined_loss", "Pertes sous stress")},
                        tables={"Résultats par scénario": result.summary}, display=view)

    @lazy_option
    def export(self, path):
        """Write a report in the format selected by the destination suffix, importing optional
        document libraries as needed.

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
            Location of the rendered file in the format indicated by its suffix.
        """
        if not self.pages:
            raise ValueError("Add at least one section.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()
        if suffix == ".html":
            board = Dashboard(self.title, self.subtitle)
            for page in self.pages:
                board.add(page.title, page.narrative, {k: _number(v) for k, v in page.facts.items()},
                          charts=page.charts, tables=page.tables)
            html = board.to_html().replace('lang="en"', 'lang="fr"', 1)
            path.write_text(html, encoding="utf-8")
        else:
            from .documents import writers
            if suffix not in writers:
                raise ValueError("Use html, xlsx, docx, pdf or pptx.")
            writers[suffix](self, path)
        return path

    @lazy_option
    def bundle(self, directory, stem="Polystat"):
        """Generate the supported report editions under one output directory and common file stem.

        Parameters
        ----------
        directory : str or Path
            Output folder receiving the report files.
        stem : str, default='Polystat'
            Common filename prefix without an extension.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.

        Returns
        -------
        dict
            Generated paths keyed by file extension.
        """
        return {ext: self.export(Path(directory)/f"{stem}.{ext}") for ext in
                ("html", "xlsx", "docx", "pdf", "pptx")}
