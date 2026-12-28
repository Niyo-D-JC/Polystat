# Correspondance des fichiers fournis et de l'API

| Source | Fonction ou idée | Nouveau composant | Décision |
|---|---|---|---|
| Novartis v1 & v2 | trajectory, visit_features | as_of, longitudinal_features, LandmarkFeatures | Coupure par entité, médiane des doublons, pente de Theil–Sen |
| Novartis v1 & v2 | prior_features | HistoryFeatures | catégories configurables et récences ; pas de dates futures |
| Novartis v1 & v2 | base_features/build_features | LandmarkFeatures, FeatureRecipe | Sources, champs, noms de sortie et interactions configurables |
| Novartis v1 & v2 | prédiction et soumission | predict_by_domain, prediction_frame | Profils par groupe, rangs facultatifs et contrôle des identifiants |
| Novartis v1 & v2 | FoldPreprocessor | RobustPreprocessor | fit dans chaque pli ; numérique et catégoriel |
| Novartis v1 & v2 | Pairs, stratified_cindex, folds | ComparablePairs, stratified_concordance, survival_folds | événement/censure à temps égal inclus, échantillonnage borné |
| Novartis v1 & v2 | LinearRisk, optimize_risk, weighted_cox | WeightedCox, PairwiseRanker | perte stable et gradients analytiques |
| Novartis v1 & v2 | mkl, KernelRisk | KernelRanker | noyau mixte linéaire/polynomial/RBF par familles |
| Novartis v1 & v2 | DiscreteRisk, ExtraRisk | DiscreteHazard, MartingaleForest | censure respecte les intervalles complets |
| Novartis v2 | IPCWPair, StableCox | PairwiseRanker, StableCox | pondération censure limitée, signes alignés par variable |
| Novartis v2 | guarded_weights, guarded_align, DomainBridge | GuardedDomainWeights, quantile_align, DomainBridge, validate_domain_bridge | transductif explicite, seuils et ESS, gate source-proxy |
| Novartis v1 & v2 | perturb, marginal_distortion, case_mix | StressScenario | blocs et fraction paramétrables, recette dérivée facultative |
| Novartis v1 & v2 | inner_select, fit_inner, bag_predict, blend, objective | RobustSurvivalExperiment | profils clean/robust, nested CV, mix simplexe, rank/probit, bagging |
| Novartis v2 | paired_bootstrap | paired_bootstrap | Rééchantillonnage des entités dans chaque pli |
| Novartis v1 & v2 | domain_audit, subgroup, grouped permutation | domain_audit, stratified_concordance, grouped_permutation | diagnostic par domaine, regroupements explicites |
| Notebook score & utils | feature_eng | FeatureRecipe, historical_count | ratios/date/variations paramétrables, pas de date figée ou comptage futur |
| utils | CreditDataFrame.plot_missing_values | DataDiagnostics, visuals.missingness | composition au lieu de sous-classer pandas |
| utils | kruskal_wallish_analysis, fig_elbow_plot | kruskal_screen, elbow_features | p-values BH, taille d'effet, coude sur baisse maximale |
| utils | chi2_cramers_v_significance, correlation_significance | categorical_associations, correlations | V ajusté, tests multiples, effectifs |
| utils | select_features_mda | grouped_permutation, native_importance | véritable MDA indépendante ; impureté séparée |
| chi_merge.py | ChiMerge, preprocess_and_apply_chimerge | ChiMerge, Scorecard | p maximum, bins disjoints, train uniquement, réutilisable |
| chi_merge.py | evaluate_discretized_column, regroup_modalities | bin_performance, grade_calibration, regroup_modalities | taux/fréquence/IC Wilson, temps paramétrable |
| Notebook score | logit / modèle, valeurs nominales | Scorecard, InferenceRegression | WOE + pénalité ; inference logit séparée, sans p-values invalides |
| Notebook score | AUC/Gini/KS/PR, score / 1000, score periods | binary_metrics, score_1000, score_points, bin_performance | échelle PDO additive et échelle affichage séparées |
| Notebook score | CHR et MoC | grade_calibration, margin_of_conservatism | Intervalles de Wilson par grade et marges A, B et C par segment |
| Notebook score | tuning RF/XGB/SVM/Optuna | bibliothèque initiale Experiment et extension survival | les détails spécifiques de l'optimisation test ne sont pas repris ; ne pas optimiser sur test |

Les règles bancaires peuvent être exprimées via `FeatureRecipe` et `regroup_modalities`.
Les codes, dates, noms de fichiers et choix de modèles de la compétition sont dans
[l’exemple local](../examples/novartis.py). Seuls les algorithmes réutilisables font
partie de `polystat`.
