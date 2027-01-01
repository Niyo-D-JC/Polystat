"""Local deterministic interpretation. No remote model or network dependency."""
from .progress import track
import numpy as np
import pandas as pd

from .common import bh, DEFAULT_RANDOM_STATE
from .data import as_frame

_HYPOTHESES = {
    "pearson": ("corrélation linéaire nulle", "Examiner les valeurs influentes et le nuage de points."),
    "spearman": ("corrélation de rang nulle", "Examiner la monotonie et les ex æquo."),
    "kendall": ("association ordinale nulle", "Examiner les paires discordantes et les ex æquo."),
    "welch": ("égalité des moyennes", "Contrôler l’indépendance et les observations extrêmes."),
    "paired_t": ("moyenne des différences nulle", "Contrôler l’appariement et les différences extrêmes."),
    "anova": ("égalité des moyennes des groupes", "Vérifier les variances et ajuster les comparaisons multiples."),
    "mannwhitney": ("égalité des distributions", "Comparer aussi les formes avant de conclure sur les médianes."),
    "wilcoxon": ("différences appariées symétriques autour de zéro", "Examiner les différences nulles et la symétrie."),
    "kruskal": ("mêmes distributions entre groupes", "Localiser les écarts par des comparaisons ajustées."),
    "chi2": ("indépendance des variables", "Vérifier les effectifs attendus et les résidus par cellule."),
    "fisher": ("indépendance dans le tableau de contingence", "Examiner le rapport des chances et les cellules rares."),
    "ks": ("même distribution continue", "Comparer les quantiles et contrôler les changements de collecte."),
    "shapiro": ("normalité de la distribution", "Examiner le graphique quantile-quantile et les queues."),
    "levene": ("égalité des variances", "Évaluer une inférence robuste aux variances inégales."),
    "adf": ("présence d’une racine unitaire", "Vérifier tendance, retards et ruptures de régime."),
    "kpss": ("stationnarité selon la spécification retenue", "Comparer avec un test de racine unitaire."),
    "ljung_box": ("autocorrélations nulles aux retards examinés", "Contrôler la saisonnalité et les retards."),
    "breusch_pagan": ("variance conditionnelle constante", "Tester des erreurs-types robustes."),
    "binomial": ("fréquence égale au taux de référence", "Vérifier la maturation et la dépendance des événements."),
    "calibration": ("écart moyen nul", "Vérifier les niveaux prédits par période et par segment."),
    "wald": ("coefficient égal à sa valeur de référence", "Examiner son intervalle et les variables corrélées."),
}


def interpret_test(test, p_value, *, q_value=None, alpha=.05, effect=None, materiality=None,
                   interval=None, null_value=0., n=None, min_expected=None, hypothesis=None):
    """Distinguish statistical, practical and inconclusive evidence. Use adjusted p if supplied.

    Parameters
    ----------
    test : str
        Name of the statistical test whose null hypothesis and effect are being assessed.
    p_value : float
        Raw and multiplicity-adjusted significance probabilities respectively. Use the adjusted
        value when available.
    q_value : float, optional
        Raw and multiplicity-adjusted significance probabilities respectively. Use the adjusted
        value when available.
    alpha : float, default=0.05
        Test size as a fraction. Smaller values require stronger evidence against the null.
    effect : float, optional
        Signed effect on the scale of the estimand.
    materiality : float, optional
        Minimum effect magnitude considered relevant in the application.
    interval : pair, optional
        Lower and upper confidence limits for the effect.
    null_value : float, default=0.0
        Effect specified by the null hypothesis, often zero for a difference or one for a ratio.
    n : int, optional
        Number of observations.
    min_expected : float, optional
        Smallest expected contingency-cell count used to assess the asymptotic approximation.
    hypothesis : str, optional
        Statement of the null hypothesis being assessed.

    Returns
    -------
    str
        Local narrative covering the statistical decision, effect magnitude when supplied and limits
        on interpretation.
    """
    if not 0 < alpha < 1 or materiality is not None and (not np.isfinite(materiality) or materiality < 0):
        raise ValueError("Invalid threshold.")
    key = str(test).strip().lower().replace("-", "_")
    default, action = _HYPOTHESES.get(key, (None, "Vérifier les hypothèses du test et la taille de l’effet."))
    null = hypothesis or default
    if not null:
        raise ValueError("Specify the null hypothesis for an unknown test.")
    chosen = p_value if q_value is None else q_value
    if pd.isna(chosen) or (n is not None and n < 2):
        return "Conclusion indisponible. Vérifier les effectifs, la variabilité et les données manquantes."
    if not np.isfinite(chosen) or not 0 <= chosen <= 1:
        raise ValueError("Expected probability in [0,1].")
    if min_expected is not None and min_expected < 5 and key == "chi2":
        return "Effectifs attendus faibles. Vérifier par un test exact ou une simulation avant de conclure."
    decision = ("Les observations conduisent à rejeter" if chosen < alpha else
                "Les observations ne suffisent pas à rejeter")
    label = "p" if q_value is None else "q"
    text = [f"{decision} l’hypothèse « {null} » au seuil de {alpha:.1%} ({label} = {chosen:.4g})."]
    if chosen >= alpha:
        text.append("Cela ne démontre pas l’équivalence.")
    if effect is not None and np.isfinite(effect):
        text.append(f"Effet estimé de {effect:.4g}.")
        if materiality is not None:
            text.append("Le seuil pratique est dépassé." if abs(effect-null_value) > materiality else
                        "L’estimation reste dans la tolérance fixée.")
    if interval is not None:
        lo, hi = interval
        if not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("Invalid interval.")
        text.append(f"Intervalle fourni [{lo:.4g}, {hi:.4g}].")
        if materiality is not None:
            if lo >= null_value-materiality and hi <= null_value+materiality:
                text.append("L’intervalle est entièrement contenu dans la zone de tolérance.")
            elif lo > null_value+materiality or hi < null_value-materiality:
                text.append("L’intervalle est entièrement au-delà de la zone de tolérance.")
            else:
                text.append("L’incertitude ne permet pas de trancher la matérialité.")
    if key in ("pearson", "spearman", "kendall", "chi2", "wald"):
        text.append("Une association ne démontre aucune causalité.")
    return " ".join(text+[action])


def interpret_tests(table, *, test=None, p_col="p_value", effect_col=None, q_col=None,
                    alpha=.05, materiality=None, hypothesis=None):
    """Interpret a family of tests with supplied q-values or BH adjustment.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    test : str, optional
        Name of the statistical test whose null hypothesis and effect are being assessed.
    p_col : str, default='p_value'
        Field containing the raw p-value, effect estimate or adjusted p-value respectively.
    effect_col : str, optional
        Field containing the raw p-value, effect estimate or adjusted p-value respectively.
    q_col : str, optional
        Field containing the raw p-value, effect estimate or adjusted p-value respectively.
    alpha : float, default=0.05
        Test size as a fraction. Smaller values require stronger evidence against the null.
    materiality : float, optional
        Minimum effect magnitude considered relevant in the application.
    hypothesis : str, optional
        Statement of the null hypothesis being assessed.

    Returns
    -------
    pandas.DataFrame
        Original test results with a separate interpretation for each row.
    """
    out = as_frame(table)
    p = pd.to_numeric(out[p_col], errors="raise").to_numpy(float)
    if np.isinf(p).any() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values.")
    out["q_value"] = bh(p) if q_col is None else out[q_col]
    out["interpretation"] = [
        interpret_test(test if test is not None else row["test"], row[p_col], q_value=row["q_value"],
                       alpha=alpha, effect=row.get(effect_col), materiality=materiality,
                       n=row.get("n"), min_expected=row.get("min_expected"), hypothesis=hypothesis)
        for _, row in out.iterrows()]
    return out


def recommend_methods(data, *, target, features, time_col=None, group_col=None, domain_col=None,
                      parameter=None):
    """Transparent rules on the development sample, with measured triggers.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    target : str
        Name of the response column to be explained or predicted.
    features : sequence of str
        Names of the variables to use, in design order.
    time_col : str, optional
        Observation timestamp used for chronological ordering.
    group_col : str, optional
        Entity identifier linking repeated observations that belong together.
    domain_col : str, optional
        Population label identifying the source, site or deployment domain.
    parameter : str, optional
        Risk measure under review, such as pd for default probability or lgd for loss severity.

    Returns
    -------
    pandas.DataFrame
        Diagnostic triggers, modeling options and checks to perform before implementation.
    """
    frame = as_frame(data)
    predictors = frame[list(features)]
    items = []
    def add(trigger, value, method, check):
        """Append one data-driven recommendation with its observed trigger and required verification.

        Parameters
        ----------
        trigger : str
            Diagnostic condition motivating the recommendation.
        value : object
            Observed diagnostic supporting the recommendation.
        method : str
            Candidate analysis suggested by the evidence.
        check : str
            Follow-up condition to verify before adopting the method.
        """
        items.append(dict(trigger=trigger, value=value, recommendation=method, verification=check))

    if isinstance(target, (tuple, list)):
        event = frame[target[1]]
        add("Censure", 1-event.mean(), "Comparer Cox, classement par paires et forêt de survie.",
            "Vérifier la censure informative, les risques proportionnels et les paires comparables.")
    else:
        y = frame[target]
        if y.isna().any():
            add("Cibles manquantes", y.isna().mean(), "Séparer les dossiers immatures.",
                "Comparer les taux de résolution avant toute exclusion.")
        if set(y.dropna().unique()) <= {0, 1}:
            share = y.mean()
            add("Taux d’événement", share, "Comparer régression pénalisée et arbres.",
                "Suivre discrimination, précision-rappel et calibration hors période.")
            if min(share, 1-share) < .1 or y.value_counts().min() < 30:
                add("Classe minoritaire", y.value_counts().min(), "Comparer régularisation et estimation bayésienne.",
                    "Vérifier la stabilité des intervalles et recalibrer après pondération.")
        elif pd.api.types.is_numeric_dtype(y):
            tails = y.isin([0, 1]).mean()
            if parameter == "lgd" or y.between(0, 1).all():
                add("Masse en zéro ou un", tails, "Comparer modèle fractionnel et modèle en plusieurs parties.",
                    "Comparer le D de Somers et le biais pondéré par l’exposition.")
            if parameter == "ccf" and (~y.between(0, 1)).any():
                add("CCF hors bornes", (~y.between(0, 1)).mean(), "Comparer une EAD directe.",
                    "Contrôler le disponible et les dépassements avant tout écrêtage.")
            if abs(y.skew()) > 1:
                add("Asymétrie", y.skew(), "Comparer régression robuste et quantile.",
                    "Mesurer les erreurs par décile et en queue.")
        else:
            add("Modalités de cible", y.nunique(), "Comparer des classifieurs probabilistes multiclasse.",
                "Contrôler la couverture de chaque classe dans chaque pli.")
    if len(predictors.columns) >= .25*len(frame):
        add("Variables par ligne", predictors.shape[1]/len(frame), "Régulariser et sélectionner dans les plis.",
            "Mesurer la fréquence de sélection en rééchantillonnage.")
    for c in predictors:
        x = predictors[c]
        if x.isna().any():
            add(f"Manquants · {c}", x.isna().mean(), "Comparer indicatrice et imputation apprise par pli.",
                "Tester une panne complète et des absences sélectives.")
        if not isinstance(target, (tuple, list)) and x.equals(frame[target]):
            add(f"Copie de la cible · {c}", 1., "Écarter la variable.", "Auditer la date de disponibilité.")
    num = predictors.select_dtypes(include=np.number)
    if 1 < num.shape[1] <= 150:
        corr = num.corr(method="spearman").abs()
        for i, j in zip(*np.where(np.triu(corr.to_numpy(), 1) > .9)):
            add(f"Association · {num.columns[i]} et {num.columns[j]}", corr.iloc[i, j],
                "Comparer Ridge et sélection par famille.", "Tester les permutations conjointes.")
    for col, method in [(time_col, "Validation chronologique avec embargo"),
                        (domain_col, "Validation sur domaines exclus"), (group_col, "Séparer les entités")]:
        if col is not None:
            add(col, frame[col].nunique(), method, "Contrôler la séparation des plis et les effectifs.")
    if not items:
        add("Observations", len(frame), "Comparer un modèle linéaire et des arbres.",
            "Estimer la performance sur un jeu indépendant.")
    return pd.DataFrame(items)


def local_explanation(predict, observation, reference, *, groups=None, permutations=128,
                      random_state=DEFAULT_RANDOM_STATE, batch_size=2048):
    """Monte Carlo Shapley differences to a named reference row, grouped by feature family.

    The callable returns one score per row. Only use row-local prediction functions.
    Groups must cover all predictors to keep the additive reconciliation exact.

    Parameters
    ----------
    predict : callable
        Function mapping a predictor table to one prediction per row.
    observation : pandas.DataFrame
        Single case being explained and single baseline case respectively, with matching fields.
    reference : pandas.DataFrame
        Single case being explained and single baseline case respectively, with matching fields.
    groups : mapping, optional
        Feature families mapped to columns that must be perturbed together.
    permutations : int, default=128
        Number of random permutations used to approximate the statistic.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    batch_size : int, default=2048
        Maximum number of observations processed together in one batch.

    Returns
    -------
    object
        Signed contributions reconciling the prediction difference between this case and the
        selected reference.
    """
    a, b = as_frame(reference), as_frame(observation)
    if (len(a) != 1 or len(b) != 1 or set(a) != set(b) or a.empty
            or not isinstance(permutations, int) or permutations < 2):
        raise ValueError("Provide two single rows with identical fields and at least two permutations.")
    if groups is None:
        groups = {c: [c] for c in a}
    fields = [[c] if isinstance(c, str) else list(c) for c in groups.values()]
    cols = sum(fields, [])
    if not all(fields) or len(cols) != len(a.columns) or set(cols) != set(a) or batch_size < len(fields)+1:
        raise ValueError("Provide a disjoint cover and a sufficient batch size.")
    d = len(fields)
    base, dest = a.iloc[0].to_dict(), b[a.columns].iloc[0].to_dict()
    rng = np.random.default_rng(random_state)
    samples = np.zeros((permutations, d))
    stride = batch_size//(d+1)
    start = end = None
    for k in track(range(0, permutations, stride), "Explications locales"):
        n = min(stride, permutations-k)
        paths = np.array([rng.permutation(d) for _ in range(n)])
        cases = []
        for order in paths:
            row = base.copy()
            cases.append(row.copy())
            for j in order:
                for field in fields[j]:
                    row[field] = dest[field]
                cases.append(row.copy())
        z = pd.DataFrame(cases, columns=a.columns)
        scores = np.asarray(predict(z), float)
        if scores.shape != (len(z),) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite scalar score per row.")
        values = scores.reshape(n, d+1)
        if start is None:
            start, end = values[0, 0], values[0, -1]
        if not np.allclose(values[:, 0], start) or not np.allclose(values[:, -1], end):
            raise ValueError("Predictions depend on the batch or are not reproducible.")
        samples[k+np.arange(n)[:, None], paths] = np.diff(values, axis=1)
    effects = samples.mean(axis=0)
    result = pd.DataFrame(dict(group=list(groups), contribution=effects,
        simulation_se=samples.std(axis=0, ddof=1)/np.sqrt(permutations),
        direction=np.select([effects > 0, effects < 0], ["hausse", "baisse"], "stable")))
    result = result.sort_values("contribution", key=abs, ascending=False, ignore_index=True)
    result.attrs.update(reference=float(start), prediction=float(end),
                        residual=float(end-start-effects.sum()),
                        interpretation="Comparaison à une référence choisie. Les effets ne sont pas causaux.")
    return result
