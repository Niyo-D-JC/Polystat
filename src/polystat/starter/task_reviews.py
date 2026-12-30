"""Editable post-estimation checks selected by the statistical question."""

REVIEWS = {
    "clustering": ("Stabilité de la partition", "Une silhouette élevée peut masquer de petites classes. Comparer les effectifs et l’accord après sous-échantillonnage.", """
        choices = study.tables["partitions"].sort_values("k")
        fig = go.Figure()
        for metric in ("silhouette", "agreement"):
            fig.add_scatter(x=choices.k, y=choices[metric], name=metric)
        display(fig.update_layout(xaxis_title="Nombre de groupes"))
        display(study.output.groupby("cluster").distance.describe())
        """),
    "reduction": ("Lire la projection", "Sur l’ACP, examiner les poids les plus forts. Les distances globales d’une carte UMAP demandent une vérification sur les variables initiales.", """
        assert np.isfinite(study.output.to_numpy()).all()
        display(study.output.describe().T)
        if "loadings" in study.tables:
            vectors = study.tables["loadings"]
            display(vectors.loc[vectors.iloc[:, 0].abs().nlargest(12).index])
        """),
    "anomaly": ("Choisir une capacité de revue", "La proportion demandée fixe un seuil de travail. Une anomalie nécessite une vérification indépendante.", """
        queue = study.output.sort_values("anomaly_score", ascending=False)
        display(queue.head(15))
        display(queue.anomaly_score.quantile([.50, .90, .95, .99]))
        print("Dossiers à revoir", int(queue.flagged.sum()))
        """),
    "association": ("Filtrer les règles", "Le lift compare la fréquence conjointe à celle attendue sous indépendance. Vérifier la récurrence sur de nouveaux paniers.", """
        rules = study.output
        assert rules.support.between(0, 1).all() and rules.confidence.between(0, 1).all()
        display(rules.loc[(rules.lift > 1) & (rules.baskets >= 5)].nlargest(20, "leverage"))
        """),
    "density": ("Sensibilité au lissage", "La densité dépend des unités. Comparer les largeurs sur la même échelle puis examiner les zones les moins couvertes.", """
        curve = study.tables["bandwidths"].sort_values("bandwidth")
        display(go.Figure(go.Scatter(x=curve.bandwidth, y=curve.mean_log_density)).update_layout(
            xaxis_title="Largeur du noyau", yaxis_title="Log-densité moyenne hors pli"))
        display(study.output.nsmallest(10, "log_density"))
        """),
    "time_series": ("Comparer les erreurs par horizon", "Les bandes empiriques utilisent les erreurs historiques de prévision. Les échéances peuvent se chevaucher et la couverture future reste incertaine.", """
        errors = study.tables["errors"]
        assert (errors.maturity > errors.origin).all()
        comparison = study.tables["backtest"].pivot(index="horizon", columns="model", values="mae")
        if "ensemble" in comparison:
            comparison["gain"] = comparison.persistence-comparison.ensemble
        display(comparison)
        if "validation_mae" in study.tables["backtest"]:
            display(study.tables["backtest"])
            display(study.output)
        if "failures" in study.tables:
            display(study.tables["failures"])
        history = study.tables["history"]
        display(history.loc[history.break_signal].tail(12))
        """),
    "ranking": ("Requêtes difficiles", "Le NDCG donne davantage de poids aux premiers résultats. Examiner les requêtes à faible score et les tailles de liste.", """
        queries = study.tables["queries"]
        display(queries.ndcg.describe())
        display(queries.nsmallest(10, "ndcg"))
        assert (study.output["rank"] >= 1).all()
        """),
    "recommendation": ("Nouveauté et couverture", "Les utilisateurs sans historique demandent une règle de démarrage. Surveiller la concentration des recommandations.", """
        users, items = PLAN.task_options["user_col"], PLAN.task_options["item_col"]
        seen = set(zip(raw[users], raw[items]))
        assert not seen.intersection(zip(study.output.user, study.output["item"]))
        print("Part du catalogue recommandé", study.output["item"].nunique()/raw[items].nunique())
        display(study.output["item"].value_counts().head(15))
        """),
    "count": ("Fréquence et surdispersion", "La moyenne prévue vaut le taux multiplié par l’exposition. Lire le critère AIC sur l’apprentissage puis les écarts sur la validation.", """
        display(study.tables["comparison"].sort_values("aic"))
        assert (study.output.expected >= 0).all()
        print("Écart agrégé en validation", study.metrics["expected_events"]-study.metrics["validation_events"])
        display(study.output[["expected", "rate"]].describe())
        """),
    "ordinal": ("Cohérence de l’ordre", "Vérifier les seuils et les probabilités cumulées. Des erreurs éloignées de plusieurs niveaux ont un coût particulier.", """
        assert (np.diff(study.fitted["cuts"]) > 0).all()
        mass = study.output.filter(regex="^prob_")
        np.testing.assert_allclose(mass.sum(axis=1), 1., atol=1e-8)
        display(mass.cumsum(axis=1).head())
        display(ps.ordinal_thresholds(raw[PLAN.target], PLAN.task_options["order"]).mean())
        """),
    "multilabel": ("Scores par étiquette", "Le F1 global peut masquer une étiquette peu fréquente. Ajuster les seuils uniquement sur une calibration indépendante.", """
        assert study.output.ge(0).all().all() and study.output.le(1).all().all()
        display(study.tables["labels"].sort_values("f1"))
        display(study.output.ge(PLAN.task_options.get("threshold", .5)).sum(axis=1).value_counts())
        """),
    "sequence": ("Effet des transitions", "Comparer la décision indépendante et le chemin décodé sur des séquences réservées.", """
        transition = study.tables["transitions"]
        np.testing.assert_allclose(transition.sum(axis=1), 1.)
        print("Variation de précision", study.metrics["accuracy"]-study.metrics["independent_accuracy"])
        display(go.Figure(go.Heatmap(z=transition.to_numpy(), x=transition.columns, y=transition.index)))
        """),
    "segmentation": ("Taille des régions", "Les indices des régions sont propres à chaque image. Contrôler les petites régions avant toute agrégation.", """
        assert len(study.output) == len(raw)
        distribution = pd.crosstab(raw[PLAN.group_col].to_numpy(), study.output.region.to_numpy(), normalize="index")
        display(distribution.head(12))
        """),
    "graph": ("Liens à vérifier", "Le score de Jaccard rapporte les voisins communs à leur union. Vérifier les liens candidats sur une période ultérieure.", """
        links = study.tables["links"]
        assert links.jaccard.between(0, 1).all()
        display(study.output.groupby("community").degree.agg(["size", "mean", "max"]))
        display(links.head(15))
        """),
    "causal": ("Recouvrement et incertitude", "Examiner les propensions extrêmes. Des différences observées peuvent résulter de facteurs de confusion non mesurés.", """
        display(study.tables["overlap"])
        display(study.tables["uplift"])
        print("Effet moyen et bornes", *(study.metrics[k] for k in ("ate", "lower", "upper")))
        print("Fraction de propensions écrêtées", study.metrics["clipped_share"])
        """),
    "reinforcement": ("Support des décisions", "Une convergence numérique ne garantit pas la qualité de la politique sur de nouvelles trajectoires.", """
        actions = study.tables["actions"]
        assert (study.output.observations > 0).all()
        display(actions.sort_values("observations").head(15))
        print("États à une seule action connue", int((actions.groupby("state").size() == 1).sum()))
        """),
    "optimization": ("Vérifier la faisabilité", "Tester la marge disponible et les contributions avant de retenir la solution.", """
        plan = study.output
        assert plan.cost.sum() <= PLAN.task_options["budget"]+1e-6
        if PLAN.task_options.get("integer"):
            np.testing.assert_allclose(plan.quantity, np.round(plan.quantity), atol=1e-6)
        display(plan.loc[plan.quantity > 1e-8].nlargest(15, "value"))
        print("Budget inutilisé", study.metrics["remaining"])
        """),
    "generation": ("Qualité et confidentialité", "Contrôler les doublons, les ressemblances et le risque de réidentification. La synthèse statistique peut recopier des éléments de la source.", """
        print("Fraction de lignes générées en double", study.output.duplicated().mean())
        if "stability" in study.tables:
            display(study.tables["stability"].nlargest(10, "psi"))
        if "text" in study.output:
            display(study.output.text.astype(str).str.len().describe())
        """),
    "uncertainty": ("Couverture et largeur", "Comparer le taux empirique au niveau demandé. Contrôler les intervalles larges et les zones à faible couverture.", """
        intervals = study.tables["validation"]
        assert (intervals.width >= 0).all()
        print("Écart de couverture", intervals.covered.mean()-study.metrics["nominal"])
        widths = pd.qcut(intervals.width, 4, duplicates="drop")
        display(intervals.groupby(widths, observed=True).covered.agg(["size", "mean"]))
        """),
}
