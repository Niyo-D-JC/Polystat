"""Task contracts and analyst guidance shared by Python and notebook generation."""
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Spec:
    """Describe the required roles, adjustable parameters, method and alternative estimand.

    'target', 'time_col' and 'group_col' are standard plan fields. Other role
    names map to source columns. Row tasks accept an independent score table.
    Time series can receive a separate scenario table for future regressors.

    Attributes
    ----------
    title : str
        Heading shown above the result.
    roles : str
        Fields with required semantic roles such as response, group or treatment.
    options : str
        Supported algorithm settings and their defaults.
    method : str
        Primary modeling or inference approach.
    alternative : str
        Alternative formulation and its assumptions.
    row : bool, default=True
        True when the output preserves one prediction per input observation.
    predictors : bool, default=True
        Whether the procedure requires a predictor matrix.
    """
    title: str
    roles: str
    options: str
    method: str
    alternative: str
    row: bool = True
    predictors: bool = True


TASKS = {
    "clustering": Spec("Segmentation sans cible", "", "k max_k",
        "Comparer les partitions K-means par silhouette et stabilité sur sous-échantillon.",
        "Prédire les groupes par classification permet de reproduire une partition figée. Les groupes restent construits."),
    "reduction": Spec("Réduction de dimension", "", "method components",
        "Projeter les lignes par ACP, UMAP ou autoencodeur et contrôler la conservation de l’information.",
        "Utiliser les coordonnées en régression en ajustant la projection dans chaque pli."),
    "anomaly": Spec("Détection des anomalies", "", "method contamination",
        "Classer les observations par atypicité et calibrer le seuil sur la référence.",
        "Avec des anomalies confirmées, comparer à une classification déséquilibrée sur des incidents futurs."),
    "association": Spec("Règles de panier", "transaction_col item_col", "min_support min_confidence max_size",
        "Compter les paniers distincts et examiner support, confiance et lift des règles.",
        "La recommandation prédit le prochain achat. Une cooccurrence seule ne démontre ni chronologie ni causalité.", False, False),
    "density": Spec("Estimation de densité", "", "bandwidth",
        "Comparer les largeurs de noyau par log-vraisemblance hors pli sur des variables continues.",
        "Utiliser la log-densité négative comme score d’anomalie avec un seuil validé indépendamment."),
    "time_series": Spec("Prévision, ruptures et volatilité", "target time_col",
        "horizons season decay window models volatility origins step train_window order seasonal_order order_grid lags driver_lags rank trend distribution volatility_options volatility_input mean_model exog_mode target_fill",
        "Comparer des modèles à origine glissante. Examiner la saisonnalité, les résidus, la cointégration et la variance conditionnelle.",
        "Construire une régression retardée avec lagged_supervised. Respecter les dates de maturité des cibles.", False, False),
    "ranking": Spec("Classement par requête", "target group_col", "top_k max_pairs",
        "Comparer les éléments d’une même requête par paires puis mesurer le NDCG sur des requêtes inédites.",
        "La préférence par paire devient une classification binaire. Les deux éléments doivent rester dans le même pli."),
    "recommendation": Spec("Recommandation implicite", "user_col item_col", "top_k",
        "Mesurer la similarité entre articles et réserver les interactions finales pour évaluer le rappel.",
        "Un couple utilisateur–article devient un lien de graphe. Un achat absent représente une préférence inconnue.", False, False),
    "count": Spec("Fréquence et exposition", "target", "method",
        "Comparer Poisson et binomiale négative NB2 avec le logarithme de l’exposition comme offset.",
        "Une fréquence peut devenir une régression pondérée par exposition. Conserver les zéros et comparer les durées à risque."),
    "ordinal": Spec("Régression ordinale", "target", "order",
        "Ajuster des logits cumulatifs à seuils croissants et mesurer les écarts en nombre de niveaux.",
        "ordinal_thresholds donne des cibles binaires emboîtées. Vérifier la monotonie des probabilités cumulées."),
    "multilabel": Spec("Étiquettes multiples", "target", "threshold",
        "Ajuster un classifieur par étiquette et mesurer les erreurs marginales et conjointes.",
        "Une classification par étiquette ignore les dépendances restantes. Les probabilités peuvent sommer à plus de un."),
    "sequence": Spec("Étiquetage de séquences", "target group_col time_col", "transition_weight",
        "Isoler des séquences entières et décoder les émissions avec les transitions apprises par Viterbi.",
        "Pour une décision en ligne, utiliser des préfixes et un filtrage causal. Le décodage global observe la séquence complète."),
    "segmentation": Spec("Segmentation d’images", "group_col x_col y_col", "k spatial_weight",
        "Regrouper des pixels par couleur et proximité spatiale. Vérifier les masques par image.",
        "Avec des masques annotés, passer à la classification de pixels en réservant des images entières.", False),
    "graph": Spec("Communautés et liens", "source_col destination_col", "top_k",
        "Propager les étiquettes du réseau et classer les non-liens partageant des voisins.",
        "La prédiction de lien devient un ranking par sommet. Retirer les arêtes de validation avant de calculer les voisins.", False, False),
    "causal": Spec("Effet causal et uplift", "target treatment_col", "clip",
        "Estimer des effets conditionnels et un effet moyen doublement robuste par validation croisée.",
        "Un classement uplift vise un contraste entre traitements. Il exige recouvrement, cohérence et absence de confusion non mesurée."),
    "reinforcement": Spec("Décision séquentielle hors ligne", "state_col action_col reward_col next_col terminal_col", "discount iterations tolerance",
        "Itérer les équations de Bellman sur un modèle empirique des transitions observées.",
        "À horizon unique, envisager un bandit contextuel. Les actions absentes des historiques restent hors support.", False, False),
    "optimization": Spec("Décision sous contraintes", "target cost_col", "budget integer capacity_col",
        "Maximiser une valeur totale sous budget et limites individuelles avec un solveur linéaire.",
        "Prédire les gains avant optimisation. Tester la décision sous erreurs de prévision et de coûts.", False, False),
    "generation": Spec("Génération locale", "", "method samples length image_shape components",
        "Simuler une table par copule, un texte par transitions ou des images par facteurs latents.",
        "Comparer données artificielles et réelles par validation adversariale. La synthèse ne garantit pas la confidentialité.", False),
    "uncertainty": Spec("Quantiles et prédiction conforme", "target", "coverage",
        "Estimer deux quantiles, corriger la bande sur une calibration indépendante puis mesurer sa couverture.",
        "Un seuil sur la distribution prédite donne un risque de dépassement. La couverture marginale ne garantit pas une couverture par segment."),
}

ALIASES = {"dimensionality_reduction":"reduction", "anomaly_detection":"anomaly",
           "association_rules":"association", "density_estimation":"density", "forecasting":"time_series",
           "timeseries":"time_series", "count_regression":"count", "ordinal_regression":"ordinal",
           "sequence_labeling":"sequence", "image_segmentation":"segmentation", "graph_learning":"graph",
           "uplift":"causal", "causal_inference":"causal", "reinforcement_learning":"reinforcement",
           "generative":"generation", "quantile":"uncertainty", "conformal":"uncertainty"}

ALTERNATIVES = {
    "survival": "survival_to_ordinal crée des classes de temps. La censure précoce reste inconnue. person_period conserve le suivi complet avant censure.",
    "binary": "Une classification binaire à horizon fixe exige des négatifs observés au moins jusqu’à cet horizon.",
    "multiclass": "Si les étiquettes suivent un ordre justifié, comparer à une régression ordinale.",
    "regression": "Prédire des quantiles pour rendre visible la dispersion conditionnelle ou discrétiser selon des seuils métier fixes.",
    "market": "Prévoir les rendements puis les reconvertir en niveaux avec le cours connu à l’origine.",
    "exploration": "Sans cible, examiner une partition, une projection, une densité ou des anomalies.",
}


def task_catalog():
    """Return canonical task names, roles, settings and interpretation cautions as a table.

    Returns
    -------
    pandas.DataFrame
        Task identifiers, data roles, supported options and associated methods.
    """
    return pd.DataFrame([dict(task=name, **vars(spec)) for name, spec in TASKS.items()]).set_index("task")


def transpositions(task=None):
    """List alternative formulations and their statistical costs, optionally for one task.

    Parameters
    ----------
    task : str, optional
        Statistical problem determining the response format, fitting procedure and metrics.

    Returns
    -------
    pandas.DataFrame
        Alternative formulations and assumptions for the requested task or the complete catalog.
    """
    items = {**ALTERNATIVES, **{k: v.alternative for k, v in TASKS.items()}}
    frame = pd.Series(items, name="transposition").rename_axis("task").to_frame()
    return frame if task is None else frame.loc[[ALIASES.get(task, task)]]
