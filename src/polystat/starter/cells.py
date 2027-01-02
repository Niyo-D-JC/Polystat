"""Editable French notebook sections. Generated source never evaluates data as code."""
from textwrap import dedent
from pprint import pformat
from dataclasses import asdict
from ..tasks.catalog import TASKS
from .task_reviews import REVIEWS


class Cells:
    """Collect ordered notebook cells, assign deterministic identifiers and validate Python syntax at
    generation.
    """
    def __init__(self):
        """Start an empty cell sequence with independent section numbering."""
        self.items = []
        self.number = 0

    def add(self, kind, text):
        """Normalize indentation, validate code and append an unexecuted notebook cell with stable
        identity.

        Parameters
        ----------
        kind : str
            Notebook cell type, either markdown or code.
        text : str
            Cell content to insert without executing it.
        """
        source = dedent(text).strip()+"\n"
        item = dict(cell_type=kind, id=f"step-{len(self.items):02}", metadata={},
                    source=source.splitlines(keepends=True))
        if kind == "code":
            compile(source, item["id"], "exec")
            item.update(outputs=[], execution_count=None)
        self.items.append(item)

    def md(self, text):
        """Append Markdown and automatically number second-level section headings.

        Parameters
        ----------
        text : str
            Cell content to insert without executing it.
        """
        if text.startswith("## "):
            self.number += 1
            text = f"## {self.number:02d}   /   "+text[3:]
        self.add("markdown", text)

    def code(self, text):
        """Compile and append an editable Python code cell with empty execution state.

        Parameters
        ----------
        text : str
            Cell content to insert without executing it.
        """
        self.add("code", text)

    def section(self, title, explanation, code):
        """Append a titled methodology note followed by the corresponding executable Python cell.

        Parameters
        ----------
        title : str
            Heading shown above the result.
        explanation : str
            Instructions shown before the corresponding code cell.
        code : str
            Python source included in the generated notebook.
        """
        self.md(f"## {title}\n\n{explanation}")
        self.code(code)


def introduction(cells, plan, sources, output_dir, nb_name, shape, submission, progress):
    """Create editable path, role, progress and export settings and provide the schema review for
    every notebook.

    Parameters
    ----------
    cells : Cells
        Notebook builder receiving the generated cells in order.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    sources : mapping
        Local input locations and reader settings by partition.
    output_dir : str or Path
        Directory used for outputs when the notebook is run.
    nb_name : str
        Filename used to locate the notebook from the working directory.
    shape : pair
        Numbers of source rows and fields respectively.
    submission : mapping
        Expected identifiers, prediction fields and optional template.
    progress : bool
        Show progress for supported loops when the optional progress backend is available.
    """
    labels = {"binary":"Probabilité binaire", "multiclass":"Classification multiclasse",
              "regression":"Régression", "exploration":"Exploration et cadrage",
              "survival":"Survie et censure", "market":"Marché et horizons de prévision"}
    labels.update({name: spec.title for name, spec in TASKS.items()})
    title = ("Crédit · "+plan.parameter.upper()+"  /  " if plan.parameter else "")+labels[plan.task]
    cells.md(f"# {title}\n\n**POLYSTAT   /   ÉTUDE DE DÉPART**\n\n"
             f"À la génération, le jeu principal contient **{shape[0]:,} lignes** et **{shape[1]} colonnes**. "
             "Les résultats se calculent sur votre machine. Exécuter les cellules dans l’ordre. "
             "Vérifier les rôles, la provenance, les unités et la disponibilité des variables avant toute décision.\n\n"
             + ("**Points à vérifier**\n\n"+"\n".join("- "+n for n in plan.notes) if plan.notes else ""))
    cells.md("## Paramètres de l’étude\n\n"
             "Les chemins sont relatifs au dossier du notebook. Modifier la configuration ci-dessous pour "
             "ajuster les paramètres de l’étude. Régénérer le carnet en cas de changement de tâche ou de domaine.")
    cells.code("""from pathlib import Path
import numpy as np
import pandas as pd
import plotly.io as pio
import plotly.graph_objects as go
from IPython.display import display
import polystat as ps

pio.renderers.default = "plotly_mimetype"
pd.set_option("display.max_columns", 28)
"""+f"""NOTEBOOK = {nb_name!r}
ROOT = Path.cwd()
if not (ROOT / NOTEBOOK).is_file() and (ROOT / 'notebooks' / NOTEBOOK).is_file():
    ROOT = ROOT / 'notebooks'
SOURCES = {pformat(sources, sort_dicts=False)}
OUTPUT = ROOT / {output_dir!r}
PROGRESS = {progress!r}
PLAN = ps.StarterPlan(**{pformat(asdict(plan), width=94, sort_dicts=False)})
SUBMISSION = {pformat(submission, width=92, sort_dicts=False)}
print("Polystat", ps.__version__, "· Graine", PLAN.random_state)
""")
    cells.section("Charger et contrôler le schéma",
        "Examiner la couverture, les types et les rôles. Les tables de diagnostics privilégient les agrégats. "
        "Les archives et les exports peuvent contenir des informations sensibles.",
        """
        def load_source(role):
            spec = SOURCES[role]
            return ps.read_starter_data(ROOT / spec["path"], id_col=spec["id_col"], sep=spec["sep"])

        raw = load_source("train")
        # Autres sources pour raw. Choisir un bloc et remplacer la ligne précédente.
        # Conserver les colonnes du plan et adapter aussi le jeu de test le cas échéant.
        # CSV français avec identifiant texte et décimales à virgule.
        # raw = pd.read_csv(ROOT / "donnees.csv", sep=";", decimal=",", encoding="utf-8-sig",
        #                   dtype={PLAN.id_col: "string"} if PLAN.id_col else None)
        # Excel avec feuille nommée. Utiliser xlrd pour un ancien fichier .xls.
        # raw = pd.read_excel(ROOT / "donnees.xlsx", sheet_name="Donnees", engine="openpyxl",
        #                     dtype={PLAN.id_col: "string"} if PLAN.id_col else None)
        # Parquet local ou JSON Pandas au format table.
        # raw = ps.scan(ROOT / "donnees.parquet").collect()
        # raw = ps.read_starter_data(ROOT / "donnees.json", id_col=PLAN.id_col)
        # Chargement différé depuis le chemin configuré, sans changer les options de lecture.
        # raw = ps.defer(load_source, "train").collect()
        display(PLAN.schema(raw))
        display(ps.transpositions(PLAN.task))
        print("Doublons de lignes à examiner", int(raw.duplicated().sum()))
        """)


def exploratory(cells, plan):
    """Emit quality, association and problem-definition cells for an undetermined supervised
    objective.

    Parameters
    ----------
    cells : Cells
        Notebook builder receiving the generated cells in order.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    """
    cells.section("Qualité et disponibilité", "Identifier les colonnes constantes et les champs rarement renseignés.",
        """
        quality = ps.profile(raw)
        # Variante de repérage des anomalies sur les prédicteurs uniquement.
        # atypiques = ps.run_task(raw, "anomaly", features=PLAN.features)
        # display(atypiques.plot())
        display(ps.task_catalog()[["title", "roles", "method"]])
        display(quality.sort_values("missing_fraction", ascending=False))
        display(ps.missingness(quality))
        """)
    if plan.imputation is not None:
        cells.section("Reconstituer les valeurs absentes",
            "Les erreurs sur les cellules masquées mesurent la reconstruction. Conserver les données brutes pour "
            "toute évaluation ultérieure et réapprendre l’imputation dans chaque pli.",
            """
            comparison = ps.compare_imputations(raw, PLAN.imputation, columns=PLAN.features,
                time_col=PLAN.time_col, group_col=PLAN.group_col, folds=PLAN.folds,
                gap=PLAN.gap, random_state=PLAN.random_state, history_col=PLAN.history_col)
            display(comparison.leaderboard)
            display(comparison.imputer.audit_)
            completed = comparison.imputer.transform(raw)
            display(completed.describe(include="all").T)
            """)
    cells.section("Relations exploratoires",
        "Les corrélations sont descriptives. Identifier les clés, les dépendances temporelles et la cible avant toute sélection.",
        """
        numeric = raw[PLAN.features].select_dtypes(include=np.number).columns[:30]
        if len(numeric) > 1:
            pairs = ps.correlations(raw, columns=list(numeric), method="spearman")
            display(ps.interpret_tests(pairs, test="spearman", effect_col="correlation").head(20))
        display(raw.describe(include="all").T)
        """)
    cells.md("## Formaliser la question\n\n"
             "Définir l’unité d’observation, la cible, l’horizon, le coût des erreurs et le jeu à prédire. "
             "Exemple à adapter pour produire un second notebook sans modifier celui-ci.")
    cells.code("""
        # ps.starter_notebook(raw, ROOT / "modele.ipynb", target="nom_cible",
        #                     features=["variable_1", "variable_2"], id_col="cle")
        """)


def tabular(cells, plan, has_test):
    """Build development, calibration, independent evaluation and submission sections for a
    supervised study.

    Parameters
    ----------
    cells : Cells
        Notebook builder receiving the generated cells in order.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    has_test : bool
        Include a separate scoring path for the external test table.
    """
    cohort = (" Pour la LGD, vérifier la clôture des dossiers. Pour l’EAD et le CCF, examiner "
              "les défauts éligibles, les limites et le disponible. Les taux atypiques restent observables."
              if plan.domain == "credit" else "")
    if plan.domain == "credit":
        cells.md("## Périmètre du risque de crédit\n\n"+{
            "pd": "Définir l’événement de défaut, la fenêtre d’observation et l’horizon de performance. "
                  "Écarter les contrats déjà en défaut à l’origine et vérifier la maturité des non-défauts.",
            "lgd": "Rapprocher les flux de recouvrement, les coûts et les dates d’actualisation. Comparer les "
                   "dossiers ouverts et clos avant de généraliser une estimation sur les dossiers résolus.",
            "ccf": "Rapprocher le tiré et le disponible à la date de référence. Examiner les limites nulles, les "
                   "dépassements et les changements de ligne avant d’interpréter un facteur de conversion.",
            "ead": "Contrôler les unités monétaires, le taux de change, l’encours de référence et les tirages "
                   "intervenus avant le défaut. Comparer à une estimation indirecte fondée sur le CCF.",
        }[plan.parameter]+" Les seuils de cette étude sont des hypothèses de travail à valider par portefeuille.")
        cells.code("""
            if PLAN.default_col:
                print("Effectif des défauts déclarés", int(raw[PLAN.default_col].eq(1).sum()))
            if PLAN.closed_col:
                pool = raw if not PLAN.default_col else raw[raw[PLAN.default_col].eq(1)]
                display(pool[PLAN.closed_col].value_counts(dropna=False).rename("dossiers"))
                if pool[PLAN.closed_col].nunique() == 2:
                    closed = pool[PLAN.closed_col].eq(1)
                    display(ps.covariate_shift(pool[closed], pool[~closed], columns=PLAN.features))
                    print("La sélection des dossiers clos peut biaiser la LGD. Étudier les dossiers incomplets.")
            if PLAN.exposure_col:
                print("Pondération de la validation économique", PLAN.exposure_col)
            print("Paramètre", PLAN.parameter.upper(), "· Cible", PLAN.target)
            """)
    cells.section("Population et séparation des périodes",
        "L’imputation et les transformations seront apprises dans chaque pli. Les lignes réservées à la "
        "calibration et à la validation finale restent hors de la sélection. Vérifier les exclusions "
        "liées aux groupes, à l’embargo et à la disponibilité des résultats."+cohort,
        """
        eligible = ps.prepare_starter(raw, PLAN)
        split = ps.starter_split(eligible, PLAN)
        dev, calibration, validation = split.development, split.calibration, split.validation
        display(split.audit)
        print("Hors population", len(raw)-len(eligible))
        print("Écartés lors de la séparation", len(eligible)-int(split.audit.n.sum()))
        print("Plis de sélection", len(split.cv))
        if PLAN.time_col:
            assert dev[PLAN.time_col].max() < calibration[PLAN.time_col].min()
            assert calibration[PLAN.time_col].max() < validation[PLAN.time_col].min()
        if PLAN.available_col:
            assert dev[PLAN.available_col].max() < calibration[PLAN.time_col].min()
            assert calibration[PLAN.available_col].max() < validation[PLAN.time_col].min()
        """)
    cells.section("Qualité et choix méthodologiques",
        "Les tableaux suivants utilisent uniquement le développement. Écarter les variables postérieures à la décision. "
        "Aucune règle de nommage ne remplace la revue métier des dates de disponibilité.",
        """
        quality = ps.profile(dev[PLAN.features])
        display(quality.sort_values("missing_fraction", ascending=False))
        display(ps.missingness(quality))
        display(ps.recommend_methods(dev, target=PLAN.target, features=PLAN.features,
            time_col=PLAN.time_col, group_col=PLAN.group_col, domain_col=PLAN.domain_col,
            parameter=PLAN.parameter))
        display(dev[PLAN.outcomes].describe(include="all").T)
        """)
    if plan.stability:
        cells.section("Stabilité des variables avant sélection",
            "Les bornes de PSI sont apprises sur chaque référence. Les permutations de signe des associations de rang "
            "sont descriptives. Les seuils de revue sont éditables et ne déclenchent aucune suppression automatique.",
            """
            stability, by_fold = ps.stability_audit(split, PLAN)
            display(stability)
            display(by_fold.loc[by_fold.review].head(25))
            chart = go.Figure(go.Bar(x=stability.index.astype(str), y=stability.worst_psi,
                                     marker_color="#0a7872"))
            chart.add_hline(y=PLAN.max_psi, line_dash="dot", annotation_text="Seuil de revue")
            chart.update_layout(title="PSI maximal par variable", template="plotly_white", height=370)
            display(chart)
            """)
    if plan.rigorous:
        if plan.task == "binary":
            cells.section("Tests et fréquence de l’événement",
                "Les valeurs q corrigent les tests multiples. Vérifier aussi la taille des effets. "
                "La loi bêta-binomiale suppose des unités indépendantes.",
                """
                y = dev[PLAN.target]
                display(ps.bayesian_rate(int(y.sum()), len(y), confidence=PLAN.confidence))
                numeric = list(dev[PLAN.features].select_dtypes(include=np.number))
                if numeric:
                    screening = ps.kruskal_screen(dev[numeric], y)
                    display(ps.interpret_tests(screening, test="kruskal", effect_col="epsilon_squared",
                                               alpha=1-PLAN.confidence))
                """)
        elif plan.task == "survival":
            cells.section("Durées et censure",
                "Vérifier le mécanisme de censure, les durées nulles et la disponibilité du suivi. "
                "Les modèles apprennent un classement de risque, pas une date individuelle d’événement.",
                """
                duration, event = PLAN.outcomes
                display(dev.groupby(event, observed=True)[duration].describe())
                print("Part censurée", 1-dev[event].mean())
                """)
        elif plan.task == "regression":
            cells.section("Distribution et associations",
                "Les effets de rang décrivent une association monotone. Les extrêmes doivent être justifiés avant tout traitement.",
                """
                numeric = list(dev[PLAN.features].select_dtypes(include=np.number))[:30]
                display(dev[PLAN.target].quantile([0, .01, .05, .5, .95, .99, 1]))
                if numeric:
                    pairs = ps.correlations(dev, columns=numeric+[PLAN.target], method="spearman")
                    effects = pairs[pairs.feature_2 == PLAN.target].copy()
                    display(ps.interpret_tests(effects, test="spearman", effect_col="correlation",
                                               alpha=1-PLAN.confidence))
                """)
        else:
            cells.section("Représentation des classes",
                "Une classe absente d’un pli d’apprentissage empêche d’évaluer correctement le classifieur.",
                """
                display(pd.concat([dev[PLAN.target].value_counts().rename("n"),
                                   dev[PLAN.target].value_counts(normalize=True).rename("part")], axis=1))
                """)
    cells.section("Prétraitement et compétition",
        "Le moteur apprend dans les plis le filtre de support, l’imputation, le traitement des extrêmes "
        "et le codage des catégories. Il compare les candidats sur les mêmes perturbations. "
        "Lire les scores par scénario et les modèles écartés avant de figer les choix.",
        """
        with ps.progress(PROGRESS):
            study = ps.AutoCompetition(
                target=PLAN.target, task=PLAN.task, features=PLAN.features,
                time_col=PLAN.time_col, group_col=PLAN.group_col, domain_col=PLAN.domain_col,
                available_col=PLAN.available_col, folds=split.folds, gap=PLAN.gap,
                imputation=PLAN.imputation, history_col=PLAN.history_col,
                discretization=PLAN.discretization,
                repeats=2 if PLAN.rigorous else 1, random_state=PLAN.random_state,
            ).fit(dev)
        display(study.fold_info_)
        # Variante pour comparer la moyenne et la dispersion entre plis, par scénario.
        # display(study.scores_.groupby(["model", "scenario"]).score.agg(["mean", "std", "count"]))
        display(study.feature_plan_)
        display(study.diagnostics_.to_frame())
        display(study.leakage_)
        display(study.leaderboard_)
        display(study.frontier_)
        display(study.plot_frontier())
        if PLAN.imputation is not None:
            display(study.imputation_results_)
            print("Imputation retenue", study.best_imputation_)
            if study.imputer_ is not None:
                display(study.imputer_.audit_)
        print(study.decision())
        performance = study.scores_.groupby(["model", "scenario"]).score.mean().unstack()
        display(go.Figure(go.Heatmap(z=performance.to_numpy(), x=performance.columns, y=performance.index,
                                    colorscale="Teal")).update_layout(title="Scores par scénario"))
        """)
    if plan.task in ("binary", "multiclass", "regression"):
        cells.section("Variante facultative · combiner les modèles hors pli",
            "Chaque modèle de base prédit des lignes exclues de son apprentissage. "
            "Le second niveau apprend uniquement sur ces prédictions. Les premières périodes "
            "sans prédiction restent exclues. Figer les choix avant de mesurer la performance "
            "de l’ensemble sur une population indépendante. Cette variante utilise son propre "
            "prétraitement. Reprendre les contraintes métier de l’étude avant toute comparaison.",
            """
            # from sklearn.linear_model import LogisticRegression, Ridge
            # meta = Ridge() if PLAN.task == "regression" else LogisticRegression(max_iter=1000)
            # ensemble = ps.CompetitionPipeline(
            #     PLAN.target, task=PLAN.task, features=PLAN.features,
            #     folds=split.folds, time_col=PLAN.time_col, group_col=PLAN.group_col,
            #     domain_col=PLAN.domain_col, available_col=PLAN.available_col, gap=PLAN.gap,
            #     meta_models={"linear": meta}, random_state=PLAN.random_state,
            # ).fit(dev, progress=PROGRESS)
            # display(ensemble.scores_, ensemble.plot_scores())
            # print("Couverture hors pli", ensemble.covered_.mean())
            # display(ensemble.evaluate(validation))
            """)
    if plan.discretization is not False:
        cells.section("Classes des covariables et modalités de référence",
            "Les seuils et les références sont appris par pli, puis réestimés sur le développement. "
            "Chaque indicatrice s’interprète par rapport à la classe omise pour la même variable. "
            "Les écarts bruts de cible peuvent différer des effets conditionnels du modèle. "
            "Ne pas modifier les classes à partir des résultats de validation.",
            """
            disc = study.discretizer_
            display(disc.reference_table_)
            display(study.fold_bins_.head(15))
            profiles = pd.concat(disc.tables_, names=["variable", "bin"])
            display(profiles)
            focus = disc.columns_[0]
            display(disc.plot(focus))
            if hasattr(study.model_.steps[-1][1], "coef_"):
                display(study.contrasts())
            """)
        cells.section("Homogénéité, séparation et dérive hors apprentissage",
            "Examiner les différences entre classes adjacentes et les écarts internes. Un test non significatif "
            "ne démontre pas l’homogénéité. Les valeurs q corrigent les comparaisons multiples par famille. "
            "Adapter le regroupement mensuel à la maturité des cibles et aux effectifs observés.",
            """
            frozen = study.binning_inputs(validation)
            outcome = validation[PLAN.target]
            segment = validation[PLAN.segment_col] if PLAN.segment_col else None
            checks = disc.validate(frozen, outcome, subgroup=segment if segment is not None and segment.notna().all() else None)
            display(checks.between)
            display(checks.adjacent)
            display(checks.within)
            period = validation[PLAN.time_col] if PLAN.time_col else None
            if period is not None and pd.api.types.is_datetime64_any_dtype(period):
                period = period.dt.strftime("%Y-%m")
            drift_bins = disc.stability(frozen, outcome, period=period)
            display(drift_bins.summary)
            display(disc.plot(focus, drift_bins))
            """)
    cells.section("Geler le modèle et préparer les prévisions",
        "Le modèle retenu reste entraîné sur le développement. La calibration sert aux diagnostics et aux intervalles. "
        "Les contraintes de sortie sont appliquées de la même façon à chaque population. "
        "Pour les intervalles, choisir l’unité de rééchantillonnage selon les dépendances. Les groupes priment "
        "sur les dates. À défaut de groupes, les dates répétées sont traitées par cohortes et les séries "
        "ordonnées par blocs mobiles de longueur initiale n^(1/3). Ajuster ce réglage à la dépendance observée.",
        """
        def predict(frame):
            scores = study.predict(frame)
            if PLAN.parameter in ("lgd", "ead"):
                scores = np.maximum(scores, 0.)
            return scores

        cal_scores = predict(calibration)
        final_scores = predict(validation)
        cluster = PLAN.group_col
        block_size = None
        if PLAN.time_col and not cluster:
            if validation[PLAN.time_col].is_unique and len(validation) >= 4:
                block_size = round(len(validation)**(1/3))
            else:
                cluster = PLAN.time_col
        enough_units = len(validation) >= 2 and (not cluster or validation[cluster].nunique() >= 2)
        if not enough_units:
            print("Une seule unité indépendante. Bootstrap indisponible sur cette validation.")
        print("Critère de sélection", study.metric_)
        display(study.evaluate(validation).rename("modèle brut"))
        """)
    if plan.task in ("binary", "regression"):
        _validation(cells, plan)
    elif plan.task == "multiclass":
        cells.section("Erreurs par classe", "Les colonnes de probabilités suivent l’ordre des étiquettes du modèle.",
            """
            from sklearn.metrics import classification_report
            labels = study.labels_
            predicted_labels = labels[final_scores.argmax(axis=1)]
            display(pd.DataFrame(classification_report(validation[PLAN.target], predicted_labels,
                                 output_dict=True, zero_division=0)).T)
            print("Ordre des classes", list(labels))
            """)
    else:
        cells.section("Concordance indépendante",
            "L’intervalle est conditionnel aux scores figés. Examiner le nombre de tirages avec paires comparables.",
            """
            y_final = validation[PLAN.outcomes].to_numpy(float)
            if enough_units:
                uncertainty = ps.bootstrap_interval(
                    lambda t, e, r: ps.concordance(np.column_stack([t, e]), r),
                    y_final[:, 0], y_final[:, 1], final_scores, n_resamples=PLAN.n_resamples,
                    confidence=PLAN.confidence,
                    clusters=validation[cluster] if cluster else None, block_size=block_size,
                    random_state=PLAN.random_state)
                display(uncertainty.summary)
            if PLAN.domain_col:
                display(ps.stratified_concordance(y_final, final_scores, validation[PLAN.domain_col], True))
            """)
    if plan.rigorous:
        cells.section("Interprétation et changements de population",
            "La permutation mesure la sensibilité du modèle, sans établir de causalité. "
            "La validation adversariale compare les caractéristiques seules. Une AUC de domaine élevée "
            "doit conduire à examiner la couverture avant toute adaptation.",
            """
            display(study.explain(validation, repeats=4))
            if min(len(dev), len(validation)) >= 8:
                try:
                    audit = ps.adversarial_validation(dev, validation, columns=PLAN.features,
                                                     group_col=PLAN.group_col, random_state=PLAN.random_state)
                except ValueError as exc:
                    if not PLAN.group_col:
                        raise
                    print("Diagnostic par groupe indisponible", exc)
                else:
                    reasons = {"weak_shift": "faible séparation des populations",
                               "poor_overlap": "recouvrement insuffisant",
                               "low_ess": "effectif pondéré insuffisant",
                               "accepted": "pondération à évaluer sur une autre validation"}
                    print(f"AUC de domaine {audit.auc:.3f} · Taille effective {audit.effective_n:.1f}")
                    print(reasons.get(audit.reason, audit.reason))
                    display(audit.shifts)
            """)
    text = ("Les observations à noter sont distinctes de la validation. Leurs éventuelles cibles ne sont jamais lues par le modèle."
            if has_test else "Aucun jeu externe fourni. Le CSV contient les prédictions de la validation réservée. "
            "Pour une compétition réelle, régénérer ce carnet avec test et éventuellement sample_submission.")
    source = ('ps.prepare_starter(load_source("test"), PLAN, scoring=True)' if has_test else 'validation')
    cells.section("Prédire et vérifier les identifiants", text,
        f"""to_score = {source}
scores = predict(to_score)
if "test" in SOURCES:
    if PLAN.id_col:
        overlap = to_score[PLAN.id_col].astype(str).isin(eligible[PLAN.id_col].astype(str))
        if overlap.any():
            print("Clés communes avec les données étiquetées", int(overlap.sum()),
                  "· Vérifier le périmètre et l’indépendance des observations.")
    scoring_shift = ps.covariate_shift(dev, to_score, columns=PLAN.features)
    display(scoring_shift.sort_values("psi", ascending=False))
ids = to_score[PLAN.id_col] if PLAN.id_col else to_score.index
template = load_source("template") if "template" in SOURCES else None
submission = ps.submission_frame(ids, scores, template=template, labels=study.labels_, **SUBMISSION)
assert len(submission) == len(to_score)
print("Nombre de prévisions", len(submission))
display(submission.describe(include="all").T)
""")


def _validation(cells, plan):
    """Add frozen-score uncertainty, calibration and optional credit-grade diagnostics to a
    supervised notebook.

    Parameters
    ----------
    cells : Cells
        Notebook builder receiving the generated cells in order.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    """
    cells.section("Validation indépendante et incertitude",
        "Comparer le biais, la discrimination et les intervalles sur des données non utilisées pour la sélection. "
        "Le bootstrap garde les prédictions fixes. Une variation temporelle des résidus peut refléter un changement de clientèle.",
        """
        score_col = "score_polystat"
        while score_col in raw:
            score_col += "_"
        reference = calibration.assign(**{score_col: cal_scores})
        final = validation.assign(**{score_col: final_scores})
        scale = None
        if PLAN.parameter and len(reference) >= 30:
            scale = ps.HomogeneousClasses(PLAN.parameter, min_size=30,
                min_events=3 if PLAN.parameter == "pd" else 0)
            if PLAN.parameter != "pd" or reference[PLAN.target].sum() >= 3:
                scale.fit(reference[score_col], reference[PLAN.target])
            else:
                scale = None

        period = PLAN.time_col
        if period and final[period].nunique() > 24:
            period = "cohorte_polystat"
            while period in final:
                period += "_"
            dates = pd.Index(final[PLAN.time_col].unique()).sort_values()
            n_blocks = min(8, max(1, len(final)//30))
            starts = dates.take(np.arange(n_blocks)*len(dates)//n_blocks)
            final[period] = starts.take(starts.searchsorted(final[PLAN.time_col], side="right")-1)
            reference[period] = reference[PLAN.time_col]
            print("Cohortes de validation par dates successives, repérées par leur première date", n_blocks)
        review = ps.ModelValidation(parameter=PLAN.parameter or PLAN.task,
            observed=PLAN.target, predicted=score_col, period=period, segment=PLAN.segment_col,
            thresholds={"max_psi": PLAN.max_psi}, confidence=PLAN.confidence,
            exposure=PLAN.exposure_col, cluster=cluster, features=PLAN.features, random_state=PLAN.random_state)
        result = review.run(final, reference=reference, scale=scale, block_size=block_size,
                            n_resamples=PLAN.n_resamples if PLAN.rigorous and enough_units else 0)
        display(result.summary())
        display(result.findings())
        # Variante d’archivage des résultats de validation dans un classeur local.
        # OUTPUT.mkdir(parents=True, exist_ok=True)
        # result.export(OUTPUT / "validation.xlsx")
        display(result.recommendations())
        if "Incertitude" in result.tables:
            display(result.tables["Incertitude"])
        display(result.tables["Dérive conditionnelle"])
        display(result.tables["Calibration"])
        """)
    if plan.domain == "credit":
        cells.section("Classes homogènes et discrimination du crédit",
            "Apprendre les seuils sur la calibration seule. Les inversions, écarts internes et concentrations "
            "doivent être analysés sur plusieurs cohortes. Le D de Somers exclut les paires à réalisation égale.",
            """
            if scale is None:
                print("Support insuffisant pour figer une échelle. Élargir la cohorte de calibration.")
            else:
                grades = scale.validate(final[score_col], final[PLAN.target], confidence=PLAN.confidence,
                    subgroups=final[PLAN.segment_col] if PLAN.segment_col else None)
                display(grades.summary)
                display(grades.classes)
                display(grades.adjacent)
                display(grades.within)
                display(ps.class_validation_plot(grades))
            """)
    elif plan.rigorous:
        cells.section("Couverture empirique",
            "La validité marginale de l’approche conforme suppose l’échangeabilité. Sous dérive ou dépendance, "
            "lire la couverture mesurée comme un diagnostic.",
            """
            if len(calibration) >= 10:
                conformal = ps.SplitConformal(PLAN.task, coverage=.9).fit(calibration[PLAN.target], cal_scores)
                display(conformal.evaluate(validation[PLAN.target], final_scores))
            """)


def market(cells):
    """Build chronological market inspection, rolling backtests, error comparisons and projection
    cells.

    Parameters
    ----------
    cells : Cells
        Notebook builder receiving the generated cells in order.
    """
    cells.section("Fréquence, cotations et qualité",
        "Utiliser un actif par étude et des séances terminées. Vérifier les jours fériés, les opérations sur titres, "
        "le fuseau des clôtures et la cohérence des cours ajustés. Aucune séance fictive n’est ajoutée.",
        """
        print(ps.DISCLAIMER)
        bars = ps.prepare_market(raw, PLAN)
        display(bars.describe().T)
        display(bars.index.to_series().diff().value_counts().rename("écarts entre dates"))
        if "open" in bars:
            display(ps.market_plot(bars, title=PLAN.symbol))
        else:
            display(go.Figure(go.Scatter(x=bars.index, y=bars.close, name="Clôture")))
        """)
    cells.section("Régimes et indicateurs",
        "Comparer les 70 % les plus anciens aux 30 % les plus récents après initialisation des fenêtres mobiles. "
        "Les séries sont dépendantes. Lire les tests de dérive et les motifs de bougies à titre exploratoire.",
        """
        with ps.progress(PROGRESS):
            study = ps.review_market(bars, PLAN)
        display(study.indicators.tail())
        # Variante pour examiner les seules bougies des 90 dernières séances.
        # if {"open", "high", "low", "close"} <= set(bars):
        #     display(ps.market_plot(bars.tail(90)))
        display(study.stability)
        if not study.patterns.empty:
            display(study.patterns)
        for observation in study.observations:
            print(observation)
        """)
    cells.section("Validation à origine glissante",
        "Chaque origine utilise uniquement les cibles arrivées à échéance. Comparer le dernier cours, la dérive, "
        "le retour à la moyenne, Ridge et leur médiane sur les mêmes dates. La couverture à 80 % est mesurée "
        "après accumulation d’au moins vingt erreurs arrivées à maturité.",
        """
        history = study.errors
        assert (history.last_training_maturity <= history.origin).all()
        assert (history.origin < history.maturity).all() and history.maturity.max() <= bars.index.max()
        display(study.backtest)
        fig = go.Figure()
        for horizon, sample in history.groupby("horizon", sort=False):
            excess = sample.ensemble_error.abs() - sample.baseline_error.abs()
            fig.add_scatter(x=sample.maturity, y=excess.rolling(20).mean(), name=horizon)
        fig.add_hline(y=0, line_dash="dot")
        fig.update_layout(title="Écart moyen d’erreur absolue relative sur vingt échéances",
                          yaxis_tickformat=".1%", template="plotly_white")
        display(fig)
        """)
    cells.section("Incertitude et chevauchement des horizons",
        "Un écart négatif favorise la médiane des modèles. L’erreur type HAC utilise des poids de Bartlett "
        "jusqu’à h − 1 retards. Les valeurs q corrigent les comparaisons entre horizons. "
        "Comparer aussi les fenêtres disjointes. L’inférence reste approximative sous changement de régime.",
        """
        display(study.comparison)
        print("Écarts exprimés en fractions. Multiplier par 100 pour obtenir des points de pourcentage.")
        """)
    cells.section("Projection et préparation du fichier",
        "Les bandes utilisent le quantile empirique des erreurs logarithmiques absolues. La couverture future "
        "reste incertaine. Ces orientations statistiques ne sont pas des conseils en investissement.",
        """
        display(study.forecasts)
        display(ps.forecast_plot(study))
        template = load_source("template") if "template" in SOURCES else None
        submission = ps.submission_frame(study.forecasts.Horizon, study.forecasts.Ensemble,
                                         template=template, **SUBMISSION)
        display(submission)
        """)


def temporal_review(cells):
    """Display uncertainty, dependence, residual checks and variance forecasts in the time-series notebook.

    Parameters
    ----------
    cells : Cells
        Notebook builder receiving the generated cells in order.
    """
    cells.section("Prévisions et incertitude",
        "Survoler les points pour lire les valeurs et utiliser la légende pour isoler un modèle. "
        "La sélection économétrique utilise les erreurs arrivées à maturité au début de la validation. "
        "Contrôler le nombre d’origines et la couverture. Les bandes finales réutilisent les erreurs disponibles.",
        """
        out = study.output
        low, high = ("lower", "upper") if "lower" in out else ("lower90", "upper90")
        fig = go.Figure()
        fig.add_scatter(x=out.index, y=out[low], mode="lines", line_width=0, showlegend=False)
        fig.add_scatter(x=out.index, y=out[high], mode="lines", line_width=0, fill="tonexty",
                        fillcolor="rgba(13,148,136,0.18)", name="Bande empirique")
        fig.add_scatter(x=out.index, y=out.prediction, mode="lines+markers", name="Prévision", line_color="#0F766E")
        if "forecasts" in study.tables:
            for name, group in study.tables["forecasts"].groupby("model"):
                fig.add_scatter(x=group.horizon, y=group.prediction, name=name, visible="legendonly")
        display(fig.update_layout(template="plotly_white", xaxis_title="Horizon en pas", yaxis_title=PLAN.target))
        """)
    cells.section("Dépendance et équilibre de long terme",
        "ADF et Phillips–Perron testent une racine unitaire. KPSS teste la stationnarité. "
        "Examiner les niveaux et les différences, la tendance déterministe et les ruptures. "
        "Justifier l’ordre d’intégration avant d’interpréter Engle–Granger, le rang de Johansen et la correction. "
        "Le pouvoir prédictif au sens de Granger ne suffit pas à démontrer une causalité.",
        """
        if "correlogram" in study.tables:
            corr = study.tables["correlogram"].iloc[1:]
            fig = go.Figure()
            for column in ["acf", "pacf"]:
                fig.add_bar(x=corr.lag, y=corr[column], name=column.upper())
            display(fig.update_layout(template="plotly_white", xaxis_title="Retard", yaxis_title="Corrélation"))
            display(study.tables["stationarity"])
            for name in ("engle_granger", "johansen", "ecm_cointegration", "vecm_alpha", "vecm_beta"):
                if name in study.tables:
                    print(name)
                    display(study.tables[name])
        else:
            print("Ajouter models dans PLAN.task_options pour lancer les diagnostics économétriques.")
        """)
    cells.section("Résidus et volatilité conditionnelle",
        "Examiner Ljung–Box sur les résidus et leurs carrés, puis ARCH LM. La volatilité concerne chaque pas "
        "futur séparément. En mode residuals, elle porte sur l’erreur de prévision à l’horizon considéré. "
        "Comparer les pertes QLIKE sur les mêmes échéances, à unité identique.",
        """
        if "volatility_backtest" in study.tables:
            display(study.tables["volatility_backtest"])
            fig = go.Figure()
            for name, group in study.tables["volatility_forecasts"].groupby("model"):
                fig.add_scatter(x=group.horizon, y=group.volatility, mode="lines+markers", name=name)
            display(fig.update_layout(template="plotly_white", xaxis_title="Horizon en pas", yaxis_title="Volatilité"))
        diagnostics = {k:v for k,v in study.tables.items() if k.endswith("_residuals")}
        if diagnostics:
            display(pd.concat(diagnostics, names=["diagnostic", "ligne"]))
        """)


def specialized(cells, plan, rename):
    """Write editable inputs, task-specific diagnostics, native exports and optional row submission.

    Parameters
    ----------
    cells : Cells
        Notebook builder receiving the generated cells in order.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    rename : mapping
        Output field names required by the submission layout.
    """
    spec = TASKS[plan.task]
    cells.section("Prétraitement et unité d’analyse",
        spec.method+" Les champs de rôle sont exclus des prédicteurs. Vérifier les unités et les doublons. "
        "Les transformations apprises pour les modèles supervisés utilisent uniquement les blocs d’apprentissage.",
        """
        display(ps.task_catalog().loc[[PLAN.task]].T)
        print("Paramètres modifiables", PLAN.task_options)
        print("Imputation des prédicteurs", PLAN.imputation)
        if PLAN.features:
            display(ps.profile(raw[PLAN.features]))
        if PLAN.outcomes:
            display(raw[PLAN.outcomes].describe(include="all").T)
        external = load_source("test") if "test" in SOURCES else None
        """)
    note = {"generation":"Les résultats peuvent reproduire des données d’origine. Contrôler les copies avant diffusion.",
            "causal":"N’utiliser que des variables antérieures au traitement. Vérifier les hypothèses d’identification.",
            "time_series":"Les horizons sont en observations. Vérifier la régularité des dates et les ruptures rétrospectives.",
            "reinforcement":"Évaluer la politique hors ligne sur des trajectoires indépendantes avant toute utilisation.",
            "uncertainty":"Vérifier l’échangeabilité et comparer couverture marginale et couverture par segment.",
            "graph":"Les similarités de voisinage demandent une validation temporelle avant toute interprétation prédictive."}
    cells.section(spec.title, note.get(plan.task, spec.alternative),
        """
        study = ps.run_task(raw, PLAN, test=external, progress=PROGRESS)
        # Variante différée à utiliser à la place de l’appel précédent.
        # calcul = ps.run_task(raw, PLAN, test=external, progress=PROGRESS, lazy=True)
        # print(calcul.explain())
        # study = calcul.collect()
        display(pd.Series(study.metrics, name="mesure").to_frame())
        display(study.plot())
        """)
    cells.section(*REVIEWS[plan.task])
    if plan.task == "time_series":
        temporal_review(cells)
    cells.section("Diagnostics et résultats", "Examiner la couverture des observations et les limites de chaque mesure.",
        """
        for name, table in study.tables.items():
            print(name, table.shape)
            display(table.iloc[:20, :15])
        display(study.output.iloc[:10, :15])
        """)
    if spec.row:
        cells.section("Préparer la soumission",
            "Le jeu test est prioritaire. Sans jeu test, vérifier la population utilisée. Les tâches descriptives "
            "exposent la référence et les modèles supervisés exposent leur validation ou leurs scores hors pli.",
            """template = load_source("template") if "template" in SOURCES else None
submission = study.submission(id_col=SUBMISSION["id_col"], template=template,
                              prediction_col="""+('SUBMISSION["prediction_col"]' if rename else 'None')+""")
display(submission.head())
""")
    code = """OUTPUT.mkdir(parents=True, exist_ok=True)
study.output.to_csv(OUTPUT / "results.csv")
pd.Series(study.metrics, name="value").to_csv(OUTPUT / "metrics.csv")
for name, table in study.tables.items():
    table.to_csv(OUTPUT / (name + ".csv"))
"""
    if spec.row:
        code += 'ps.write_submission(submission, OUTPUT / "submission.csv")\n'
    cells.section("Exporter les résultats", "Les fichiers restent locaux. Vérifier leur contenu avant partage.",
                  code+'print(OUTPUT.name)')


def export(cells, plan):
    """Emit the final local export cell with task-specific audits and validated submission output.

    Parameters
    ----------
    cells : Cells
        Notebook builder receiving the generated cells in order.
    plan : StarterPlan
        Declared column roles, task settings and validation rules inferred or supplied before
        execution.
    """
    if plan.task == "market":
        extra = '''study.backtest.to_csv(OUTPUT / "backtest.csv", index=False)
study.comparison.to_csv(OUTPUT / "comparison.csv", index=False)
study.stability.to_csv(OUTPUT / "stability.csv", index=False)
study.forecasts.to_csv(OUTPUT / "forecasts.csv", index=False)'''
    else:
        extra = '''split.audit.to_csv(OUTPUT / "split.csv", index=False)
study.leaderboard_.to_csv(OUTPUT / "leaderboard.csv")
study.diagnostics_.to_csv(OUTPUT / "structure.csv")
study.leakage_.to_csv(OUTPUT / "leakage.csv")
study.strategies_.to_csv(OUTPUT / "strategies.csv")
study.frontier_.to_csv(OUTPUT / "pareto.csv")
study.imputation_results_.to_csv(OUTPUT / "imputations.csv")
study.scores_.to_csv(OUTPUT / "scenarios.csv", index=False)'''
        if plan.discretization is not False:
            extra += '''
disc.to_json(OUTPUT / "bins.json")
disc.reference_table_.to_csv(OUTPUT / "references.csv")
profiles.to_csv(OUTPUT / "bin_profiles.csv")
study.fold_bins_.to_csv(OUTPUT / "fold_bins.csv", index=False)
drift_bins.detail.to_csv(OUTPUT / "bin_stability.csv", index=False)
drift_bins.summary.to_csv(OUTPUT / "bin_psi.csv", index=False)
checks.between.to_csv(OUTPUT / "between_bins.csv", index=False)
checks.within.to_csv(OUTPUT / "within_bins.csv", index=False)
checks.adjacent.to_csv(OUTPUT / "adjacent_bins.csv", index=False)
if hasattr(study.model_.steps[-1][1], "coef_"):
    study.contrasts().to_csv(OUTPUT / "contrasts.csv")'''
        if plan.stability:
            extra += '\nstability.to_csv(OUTPUT / "stability.csv")\nby_fold.to_csv(OUTPUT / "folds.csv", index=False)'
        extra += '\nif "test" in SOURCES:\n    scoring_shift.to_csv(OUTPUT / "scoring_shift.csv", index=False)'
        if plan.task in ("binary", "regression"):
            extra += '\nresult.summary().to_csv(OUTPUT / "metrics.csv")\nresult.findings().to_csv(OUTPUT / "controls.csv", index=False)'
    cells.section("Export",
        "Les fichiers sont locaux. Relire le format demandé avant tout envoi. Réexécuter cette cellule remplace "
        "les résultats de cette étude. Consigner les limites, le périmètre et les décisions de validation.",
        'OUTPUT.mkdir(parents=True, exist_ok=True)\n'+extra+
        '\npath = ps.write_submission(submission, OUTPUT / "submission.csv")\nprint(path.relative_to(ROOT))')
