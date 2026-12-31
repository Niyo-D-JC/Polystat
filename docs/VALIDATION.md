# Compétition, validation indépendante et interprétation locale

Pour contrôler un dossier soumis, rapprocher les indicateurs des seuils de référence et suivre les réserves, consulter le [guide d’audit et de backtesting](AUDIT.md).

Voir le [guide de revue scientifique](REVUE_SCIENTIFIQUE.md) pour le diagnostic structurel, les proxys de cible, la sélection par pli, la frontière de Pareto et la revue des modèles externes.

[Notebook 19](../notebooks/19_validation_et_competition.ipynb) · [Étude reproductible](../examples/risk_study.py) · [Rapport interactif](../reports/Polystat_Risques.html) · [Sources et versions](DONNEES_VERSIONS.md)

## 1. Définir la question avant de choisir le modèle

`AutoCompetition` accepte des données tabulaires avec noms de champs libres. Il ne contient
aucun nom de variable de compétition. Pour des historiques à plusieurs tables,
[LandmarkFeatures](METHODS.md#tables-longitudinales) construit les variables à la date d’observation.
Joindre une cible mature par ligne et conserver une clé stable. Fixer les dates de disponibilité
des prédicteurs, l’horizon, le domaine de déploiement et le coût d’une erreur.

| Cible | Argument | Candidats par défaut | Score à maximiser |
|---|---|---|---|
| Binaire 0/1 | `task="binary"` | Taux du pli, logistique, forêt, arbres extrêmement aléatoires, logistique équilibrée si classe rare | Opposé du Brier |
| Plusieurs classes | `task="multiclass"` | Classifieurs probabilistes analogues | Opposé de la perte logarithmique |
| Continue | `task="regression"` | Moyenne du pli, Ridge, forêt, arbres extrêmement aléatoires et Huber en présence d’extrêmes | Opposé de la RMSE |
| Durée, événement | `target=("duree", "evenement")` | Cox pénalisé, classement par paires IPCW, forêt de martingales | Concordance sur les paires comparables |

Le mode `auto` traite les codes numériques hors 0/1 comme des quantités continues. Pour
des classes codées 1/2/3, imposer `multiclass`. Les probabilités multiclasse suivent
`labels_`. En survie, un score plus grand désigne un événement plus précoce. Une durée
positive et un événement binaire sont obligatoires. Pour une sélection imbriquée et des
ensembles par profils en survie, utiliser aussi `RobustSurvivalExperiment`.

```python
import polystat as ps
from sklearn.linear_model import LogisticRegression

d = ps.credit_risk_demo(5400)
development = d[d.year < 2022]
calibration = d[d.year == 2022].copy()
final = d[d.year == 2023].copy()
variables = ["usage", "overdue", "segment", "coverage"]
study = ps.AutoCompetition(
    "default", features=variables, time_col="year", folds=3,
    repeats=2, adapt=True,
)
study.fit(development, deployment=calibration[variables])
print(study.decision())
print(study.feature_plan_)
print(study.fold_info_)
print(study.leaderboard_)
print(study.scores_.groupby(["model", "scenario"]).score.mean().unstack())
print(study.evaluate(final))
```

La liste des variables admissibles doit être auditée. En son absence, le moteur écarte
les clés désignées, les dates, les colonnes constantes, les champs peu renseignés et
les identifiants probables. Les règles utilisent le premier échantillon d’apprentissage.
`features` permet de lever une exclusion heuristique. Une copie exacte de cible provoque
un arrêt. Aucun contrôle automatique ne peut démontrer qu’un encours, un diagnostic
ou un statut était véritablement disponible à la date considérée.

### Séparer période, domaine et individu

- Sans clé particulière, stratification des classes ou de l’événement. Pour les quantités
  continues, plis aléatoires reproductibles.
- `group_col` exclut les individus de validation de l’échantillon d’ajustement, y compris si
  un individu apparaît dans plusieurs périodes ou plusieurs domaines.
- `time_col` attend un nombre ou un horodatage. Chaque date distincte appartient à un
  bloc chronologique. Les premières dates servent uniquement à l’apprentissage.
  `gap` s’exprime en nombre de dates distinctes. Si `available_col` est fourni,
  le résultat d’entraînement doit être connu strictement avant le début du bloc évalué.
- `domain_col` exclut successivement chaque domaine. Avec une période, les combinaisons
  période × domaine sont évaluées en gardant uniquement les domaines différents dans le passé.
  Le nombre de plis effectifs peut donc dépasser `folds`.
- Un pli vide, une classe absente de l’apprentissage ou une comparaison de survie impossible
  déclenche une erreur. Inspecter `validation_folds` avant les ajustements coûteux.

Les découpages protègent la validation interne. Pour l’ajustement final, l’appelant est responsable
de fournir uniquement des cibles déjà arrivées à maturité et d’exclure les individus réservés.
Pour conserver un jeu externe réellement indépendant, ne pas utiliser ses résultats pour
modifier les hyperparamètres ni pour choisir les scénarios.

### Reproduire les perturbations

```python
scenarios = [
    ps.StressScenario("Collecte", "missing", columns=("coverage",), fraction=.25),
    ps.StressScenario("Panne", "outage", columns=("segment",)),
    ps.StressScenario("Sélection", "selective_missing", columns=("coverage",),
                      case_mix_column="usage", fraction=.35),
    ps.StressScenario("Rupture", "marginal", columns=("usage",), scale=.35),
    ps.StressScenario("Population", "case_mix", case_mix_column="usage", fraction=.3)
]
custom = ps.AutoCompetition("default", features=variables, scenarios=scenarios,
    time_col="year", folds=3, models={"logit": LogisticRegression(max_iter=1000)})
custom.fit(development)
print(custom.explain(final))
```

Les transformations, filtres de support et imputations sont appris dans les plis. `missing`
masque conjointement les colonnes d’une fraction de lignes. `outage` supprime une source
sur tout le lot. `selective_missing` module la probabilité autour de la médiane de référence.
`marginal` perturbe les mesures numériques. `case_mix` sous-échantillonne des profils
avec des probabilités différentes. Les variables dérivées doivent être recalculées avec
`recipe`. Les chocs proposés automatiquement utilisent la première variable quantitative
pour le changement de composition. Remplacer ce choix par un mécanisme plausible.

Tous les candidats reçoivent les mêmes lots. Dans chaque pli, les répétitions d’un même choc
sont moyennées. L’objectif vaut 45 % du score propre + 35 % de la moyenne des chocs +
20 % du pire choc par pli, puis soustraction de `stability_penalty` fois l’écart-type
des scores propres. La moyenne donne le même poids à chaque pli. `scores_` fournit les
tailles nécessaires pour calculer une autre pondération. `compare` donne un bootstrap
apparié descriptif des différences entre plis. Les entraînements se chevauchent.
La mesure indépendante est celle de `evaluate` sur une population réservée.

## 2. Détecter et traiter les changements de population

```python
audit = ps.adversarial_validation(development, calibration, columns=variables)
print(audit.auc, audit.used, audit.reason, audit.effective_n)
print(audit.shifts)
print(audit.probabilities.groupby("fold").size())
print(ps.population_stability_index(development.usage, calibration.usage, details=True))
```

La validation adversariale apprend à distinguer les deux populations avec des prédictions
hors pli. Utiliser uniquement des variables connues dans les deux domaines. Fournir
`group_col` pour des observations répétées lors d’un audit autonome. Une AUC élevée
signale une séparation sur les variables fournies. Une AUC proche de 0,5 peut aussi
indiquer un classifieur de domaine trop simple. Un estimateur probabiliste non linéaire
peut être fourni avec `estimator`.

Le rapport de densité estimé sur la source vaut `p / (1 − p) × n_source / n_cible`.
Le moteur borne ce rapport, le normalise, le rapproche de 1 et mesure l’effectif efficace
`(Σw)² / Σw²`. Un faible signal, un recouvrement insuffisant ou un effectif pondéré trop
faible rétablissent les poids unitaires. Les seuils ont une fonction exploratoire. Les
valider sur le suivi métier et tester plusieurs réglages. La correction suppose le
transport de la relation conditionnelle entre les variables et la cible.

Avec `adapt=True`, les challengers `+iw` sont limités aux estimateurs acceptant
`sample_weight`. Chaque lot de validation fournit uniquement ses caractéristiques pour
l’adaptation. L’ajustement final utilise `deployment` sans lire sa cible. Il s’agit
d’une évaluation transductive. Réserver un autre lot si la disponibilité à l’avance des
caractéristiques n’est pas réaliste. Le module historique `DomainBridge` conserve aussi
l’alignement partiel de quantiles sur des variables de mesure explicitement autorisées.

`covariate_shift` compare l’absence, les modalités nouvelles, le PSI, les écarts
standardisés et les distributions. Les bornes de PSI sont déterminées sur la référence
seule. Valeurs manquantes et dépassements sont visibles. Par défaut, le pseudo-effectif
est 0,5. Les tests de Kolmogorov–Smirnov sont indicatifs en présence de nombreux ex æquo.
Le khi-deux est laissé non interprétable si les effectifs attendus sont insuffisants.

**Dérive conditionnelle.** `concept_drift` exige des réalisations matures et les scores
d’un même modèle figé. Il compare le résidu signé et l’erreur absolue par bandes de
score de référence avec Welch et correction de Benjamini–Hochberg. Les petits groupes
et les variances dégénérées sont signalés. Une évolution de la composition à score
identique peut encore expliquer l’écart. Le test ne démontre ni l’invariance ni un
changement de toute la loi conditionnelle. Sans cible, limiter les conclusions aux covariables.

## 3. Valider des scores externes

```python
for frame in (calibration, final):
    frame["risk"] = study.predict(frame)
scale = ps.HomogeneousClasses("pd", min_events=5).fit(calibration.risk, calibration.default)
review = ps.ModelValidation(parameter="pd", observed="default", predicted="risk",
    period="year", segment="segment", features=variables,
    thresholds={"max_bias": .02, "min_d": .2, "max_psi": .20})
result = review.run(final, reference=calibration, scale=scale)
print(result.summary())
print(result.findings())
print(result.recommendations())
print(result.tables["Plan de remédiation"])
```

`ModelValidation` accepte les prévisions d’autres outils pour PD, LGD, CCF, EAD,
classification binaire et régression. Sélectionner la population admissible avant l’appel,
en particulier les défauts clôturés pour la LGD et le disponible suffisant pour le CCF.
`exposure` donne des poids non négatifs. Le biais économique est la somme des produits
poids × erreur. Son unité dépend du poids choisi. Par exemple, une erreur de PD multipliée
par l’EAD seule n’est pas encore une variation de perte attendue.

Les taux binaires sont comparés aux probabilités individuelles sous une approximation
normale de Bernoulli indépendantes lorsque les effectifs attendus le permettent. Le test
de biais continu utilise Student avec poids constants. En cas de grappes ou de blocs,
les tests naïfs de calibration restent indisponibles. L’intervalle bootstrap tient alors
compte du schéma de rééchantillonnage demandé. Les tests par segment et les indicateurs
de [classes homogènes](CLASSES.md) restent à examiner selon les hypothèses de chaque test.

## 4. Interpréter sans réseau

```python
print(ps.interpret_test("welch", .03, effect=.012, materiality=.02, interval=(-.003, .027)))
screen = ps.kruskal_screen(development[["usage", "overdue"]], development.default)
print(ps.interpret_tests(screen, test="kruskal", effect_col="epsilon_squared"))
effects = ps.local_explanation(study.predict, final[variables].iloc[[0]],
    development[variables].iloc[[0]], groups={"Tirage": ["usage", "overdue"],
    "Garantie": ["coverage"], "Produit": ["segment"]})
print(effects)
print(effects.attrs)
```

Les commentaires sont produits par des règles locales versionnables. `interpret_tests`
réutilise une colonne q explicite ou effectue la correction sur la famille fournie.
Les tests reconnus incluent Pearson, Spearman, Kendall, Welch, Student apparié, ANOVA,
Mann–Whitney, Wilcoxon, Kruskal, khi-deux, Fisher, KS, Shapiro, Levene, ADF, KPSS,
Ljung–Box, Breusch–Pagan, binomial, calibration et Wald. L’outil interprète les résultats
fournis. Pour un autre test, préciser `hypothesis`. Fournir des valeurs p et intervalles
issus de la même hypothèse et préciser `null_value` pour une référence différente de zéro.
La matérialité concerne l’unité de l’effet, indépendamment de la significativité.

`explain` mesure la perte de score par permutation individuelle hors échantillon.
`local_explanation` moyenne les contributions marginales sur des ordres aléatoires entre
deux dossiers. Le total reconstitue la variation de prédiction. `simulation_se` décrit
uniquement l’erreur de simulation. Une référence aberrante et les combinaisons impossibles
de variables réduisent l’interprétabilité. Grouper les champs dépendants. Pour plusieurs
classes, fournir une fonction retournant la probabilité de la classe étudiée.
Aucune conclusion causale n’est déduite des contributions.

## 5. Incertitude

- `bootstrap_interval` rééchantillonne ensemble les vecteurs fournis. Spécifier les grappes
  ou une longueur de blocs mobiles sur des données déjà triées. Examiner les tirages valides.
- `refit_uncertainty` réentraîne un estimateur clonable à chaque tirage pour une population
  fixe. Inclure le prétraitement dans l’estimateur. Ces bandes de prédiction du modèle
  ne couvrent pas le bruit résiduel d’une nouvelle réalisation.
- `bayesian_rate` produit un intervalle crédible bêta-binomial, avec une loi a priori
  Beta(0,5, 0,5) par défaut. Examiner la sensibilité à cet a priori en cas de petits nombres.
- `SplitConformal` calibre des intervalles de régression ou des ensembles de classes 0/1.
  La garantie marginale dépend de l’échangeabilité et de la séparation des données de
  calibration. Mesurer la couverture sur la période externe, notamment en cas de dérive.

```python
conformal = ps.SplitConformal("binary", coverage=.9).fit(calibration.default, calibration.risk)
print(conformal.evaluate(final.default, final.risk))
print(ps.bayesian_rate(int(final.default.sum()), len(final)))
```
