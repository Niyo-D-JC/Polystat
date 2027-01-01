# Polystat

Librairie Python de statistique, scoring, survie, finance et analyse des risques climatiques et ESG.
Toutes les fonctions publiques principales se trouvent dans `polystat`. La graine par défaut est 102.

[Guide des exemples commentés](examples/README.md) · [Charger un CSV, un classeur Excel ou une autre source locale](examples/chargement_donnees.py)

## Consulter l’aide hors ligne

L’aide Python décrit les entrées, les unités et le sens des résultats. Dans Jupyter, sélectionner une fonction et utiliser `Maj + Tab`, ou exécuter `ps.somers_d?` dans une cellule.

```python
import polystat as ps

help(ps.somers_d)                 # Rang, pondération et traitement des ex æquo
help(ps.Discretizer)              # Paramètres, classes de référence et attributs appris
help(ps.Discretizer.set_cutpoints)  # Révision des seuils sur les données initiales
help(ps.ifrs9_ecl)                # Horizons, flux actualisés et pondération des scénarios
```

| Rubrique de la docstring | Comment la lire |
| --- | --- |
| `Parameters` | Rôle des arguments et valeurs par défaut. Un nom de colonne désigne un champ de la table, un vecteur contient une valeur par observation. |
| `Attributes` | Données portées par le résultat ou apprises par le modèle. Les noms terminés par `_` correspondent généralement à des valeurs disponibles après ajustement. |
| `Returns` ou `Yields` | Type, ordre, unité et interprétation du résultat ou de chaque élément produit par un itérateur. |
| `Raises`, `Notes` et `Examples` | Selon la méthode, erreurs attendues, hypothèses de calcul et exemples reproductibles. |

## Calcul différé

[Guide du mode lazy](docs/LAZY.md) · [Notebook exécuté](notebooks/29_calcul_differe.ipynb)

Les appels existants restent immédiats par défaut. `ps.lazy` diffère les fonctions et la construction des modèles. `ps.scan` prépare les traitements tabulaires. `ps.collect` exécute les sorties demandées en partageant les étapes communes.

```python
import polystat as ps

plan = ps.PRIIPSAudit().run("examples/priips_autocall", lazy=True)
print(plan.comparison.explain())
ecarts, prix = ps.collect(plan.comparison, plan.model("Black-Scholes"))
```

Cette collecte calcule les écarts du DIC et une seule valorisation indépendante. Le rapport complet se prépare avec `plan.export("revue.html")` et se génère à l’appel de `.collect()`.

## Audit des DIC PRIIPs

[Guide et limites](docs/PRIIPS.md) · [Dossier type fictif](examples/priips_autocall/) · [Notebook exécuté](notebooks/28_audit_dic_autocall.ipynb) · [Rapport hors ligne](reports/Polystat_DIC.html) · [Classeur](reports/Polystat_DIC.xlsx)

`ps.PRIIPSAudit().run("examples/priips_autocall")` traite un premier autocall à un an sur indice. Le rapport sépare le rapprochement du DIC sous conventions à confirmer, la valorisation indépendante par sept variantes et le challenge des contrôles sur pièces. La vérification juridique du référentiel requiert les annexes applicables.

## Audit de modèles et backtesting

[Guide d’audit](docs/AUDIT.md) · [Notebook exécuté](notebooks/27_audit_modeles.ipynb) · [Rapport interactif](reports/Polystat_Audit.html) · [Classeur](reports/Polystat_Audit.xlsx) · [Recette Dataiku](examples/dataiku_audit_recipe.py)

`ModelAudit` rapproche les données, le modèle figé, les scores, les pièces de conception et les exercices de backtesting. Il distingue le respect de la cible, la reproduction du résultat annoncé et la conformité du seuil à la politique fournie.

Depuis la racine du dépôt, essayer la revue sur des dossiers fictifs avec une politique indépendante des résultats soumis.

```python
import polystat as ps
from examples.audit_model import sample

model, dev, validation, population = sample()
audit = ps.ModelAudit(
    parameter="pd", observed="default", predicted="score",
    features=["usage", "overdue", "coverage"], id_col="id",
    period="year", segment="segment", decision_col="decision", maturity_col="mature",
    rules="examples/audit_policy.csv", expected_periods=[2021, 2022, 2023],
)
result = audit.run(
    validation, development=dev, population=population, model=model,
    sources=["examples/audit_model.py", "examples/audit_exercises.ipynb"],
    as_of="2024-12-31", n_resamples=20,
)
print(result.findings())
print(result.backtests.query("segment == 'ALL'"))
```

`inspect_sources` examine les scripts et notebooks sans les exécuter. `BacktestEngine` s’utilise aussi séparément pour les cibles binaires ou continues. `audit_dataiku` lit les datasets et les dossiers gérés de DSS. L’appréciation de fond des exigences réglementaires reste à la charge du validateur.

## Sélection, compétition, validation indépendante et incertitude

[Notebook exécuté](notebooks/26_revue_scientifique.ipynb) · [Rapport interactif autonome](reports/Polystat_Revue_Scientifique.html) · [Guide des méthodes et des limites](docs/REVUE_SCIENTIFIQUE.md)

```python
import polystat as ps

d = ps.credit_risk_demo(3600)
dev = d[d.year < 2022]
selector = ps.StableFeatureSelector(objective="pd", time_col="year", bootstrap=30)
selector.fit(dev[["year", "usage", "overdue", "coverage", "segment"]], dev.default)
print(selector.summary())
selector.plot().show()
```

`AutoCompetition(selector=..., selection="pareto")` réestime la sélection dans chaque pli.
`IndependentValidation` accepte des modèles figés ou des prédictions externes.
Les intervalles peuvent intégrer le réentraînement de la sélection, des coupures et
des composantes du risque de crédit. Le notebook illustre les quatre parcours sur 3 600 contrats simulés.

## Créer un notebook à partir de ses données

```python
import polystat as ps

carnet = ps.starter_notebook(
    "data/credit_train.csv", "etude.ipynb", parameter="pd", target="default",
    time_col="date", id_col="id", test="data/starter_credit_test.csv",
    sample_submission="data/starter_format.csv",
)
```

Ouvrir `etude.ipynb` dans Jupyter et exécuter les cellules. La dernière écrit
`etude_outputs/submission.csv` dans l’ordre du modèle fourni. Les données, l’apprentissage
et l’interprétation restent locaux. Pour une table en mémoire, le générateur crée une copie
des entrées dans `etude_inputs/`. Si la cible reste ambiguë, le parcours d’exploration aide à la définir.

[Guide du générateur](docs/STARTER.md) · [Crédit](notebooks/20_starter_credit.ipynb) · [Marché](notebooks/21_starter_marche.ipynb) · [Survie](notebooks/22_starter_survie.ipynb)

## Discrétiser les variables d’un modèle de crédit

Par défaut, les modèles PD, LGD, CCF et EAD discrétisent toutes les covariables.
L’option `columns` limite cette étape aux champs choisis et `discretization=False`
conserve le prétraitement continu des régressions et forêts.

```python
import polystat as ps

data = ps.credit_risk_demo()
train = data.loc[data.year < 2022]
X = train[["usage", "coverage", "overdue", "segment"]]
model = ps.PDModel(discretization={
    "columns": ["usage", "coverage", "segment"],
    "method": "quantile", "reference": "lowest",
    "per_column": {
        "usage": {"method": "tree", "fixed_splits": [.5]},
        "coverage": {"method": "merge", "reference": "highest"},
    },
}).fit(X, train["default"])
print(model.discretizer_.reference_table_)
print(model.contrasts())
```

[Guide des coupures et références](docs/DISCRETISATION.md) · [Notebook de crédit exécuté](notebooks/25_discretisation_credit.ipynb)

## Prévoir une série et sa volatilité

Installer les dépendances facultatives avec `python -m pip install -e ".[timeseries]"`.
Le [notebook 23](notebooks/23_series_temporelles.ipynb) compare les prévisions à plusieurs horizons,
teste la cointégration et estime la volatilité des erreurs de prévision.

```python
import polystat as ps

etude = ps.time_series_study(
    "data/starter_dynamics.csv", target="mesure", time_col="date", features=["facteur"],
    models=["arima", "sarima", "ecm", "ardl", "vecm"], season=5, order=(1, 1, 0),
    volatility=["arch", "garch", "egarch"], volatility_input="residuals", mean_model="arima",
    horizons=[1, 5, 10], origins=10, step=5, imputation="ffill", target_fill="ffill",
)
print(etude.output)
print(etude.tables["volatility_backtest"])
```

[Guide des séries temporelles](docs/SERIES_TEMPORELLES.md) · [Exemples reproductibles](examples/econometrics.py)

## Choisir une imputation

```python
import polystat as ps

ps.starter_notebook(
    "data/credit_train.csv", "comparaison.ipynb", target="default", time_col="date",
    id_col="id", imputation=["median", "predictive", "ffill"],
)
```

`DataImputer` applique les règles apprises à un nouveau jeu de données. `compare_imputations`
compare la reconstruction sur des observations masquées. `AutoCompetition` évalue chaque
couple modèle et imputation sur les mêmes plis et scénarios.

[Guide de l’imputation](docs/IMPUTATION.md) · [Notebook crédit exécuté](notebooks/24_imputation_credit.ipynb)

## Explorer les 19 tâches spécialisées

```python
import polystat as ps

print(ps.task_catalog()[["title", "roles"]])
segmentation = ps.run_task("data/credit_train.csv", "clustering",
                           features=["balance", "debt_ratio", "tenure_years"], max_k=5)
print(segmentation.tables["partitions"])
segmentation.plot().show()

ps.starter_notebook("data/credit_train.csv", "segments.ipynb", task="clustering",
                    features=["balance", "debt_ratio", "tenure_years"], max_k=5)
print(ps.transpositions("survival"))
```

[Guide des tâches et transpositions](docs/TACHES.md) · [19 notebooks exécutés, données synthétiques et exports](reports/Polystat_Starter_Tasks.zip) · [Exemples Python](examples/task_starters.py)

Les options `.[progress]` et `.[umap]` activent respectivement tqdm et la projection UMAP.
Les barres sont désactivées par défaut. Utiliser `with ps.progress():` autour d’un calcul
itératif, ou `progress=True` dans `run_task` et `starter_notebook`.

## Revue de portefeuille et compétition

Le [notebook 19](notebooks/19_validation_et_competition.ipynb) part de cohortes de crédit
simulées. Il compare les modèles sous plusieurs perturbations et réserve une période à la
validation indépendante. Il explique les résultats localement, rapproche les variations
de pertes et recharge un modèle archivé.

[Rapport interactif](reports/Polystat_Risques.html) · [Aperçu](reports/preview/risk_review.png) · [Classeur Excel](reports/Polystat_Risques.xlsx) · [Note Word](reports/Polystat_Risques.docx) · [Synthèse PDF](reports/Polystat_Risques.pdf) · [Présentation PowerPoint](reports/Polystat_Risques.pptx)

| Besoin | API principale | Guide |
|---|---|---|
| Valider des scores externes, comparer et expliquer les modèles | `ModelValidation`, `AutoCompetition`, `local_explanation`, `interpret_tests` | [Compétition et validation](docs/VALIDATION.md) |
| Suivre la dérive et l’incertitude | `adversarial_validation`, `concept_drift`, `bootstrap_interval`, `SplitConformal` | [Population et incertitude](docs/VALIDATION.md) |
| Réconcilier deux arrêtés, simuler un choc climatique et financier | `financial_attribution`, `ifrs9_attribution`, `hazard_portfolio`, `stress_book` | [Attribution et scénarios](docs/STRESS_ATTRIBUTION.md) |
| Travailler avec pandas, Polars, SQL, DuckDB ou Spark | `as_frame`, `aggregate`, `score_batches`, `streaming_metrics` | [Moteurs de données](docs/DONNEES_VERSIONS.md) |
| Conserver les versions et produire les cinq éditions | `WorkRegistry`, `RiskReport` | [Registre et livrables](docs/DONNEES_VERSIONS.md) |

## Autres domaines

- [Ouvrir Model Studio](reports/Polystat_Model_Studio.html) pour explorer les quatre domaines.
- [Rapport Crédit](reports/Polystat_Credit.html) et [guide de modélisation](docs/CREDIT.md) pour la PD, la LGD, le CCF, l’EAD et les marges de conservatisme.
- [Crédit à maturité](docs/CREDIT_LIFETIME.md) pour les stages IFRS 9, les projections macroéconomiques, les recouvrements et les RWA.
- [Rapport Crédit, climat et ESG](reports/Polystat_ESG.html) et [aperçu](reports/preview/esg.png) pour examiner les classes, les données carbone et les effets financiers d’un choc.
- [Validation des classes et D de Somers](docs/CLASSES.md) et [guide climat et ESG](docs/CLIMAT_ESG.md) pour les méthodes, les exemples et leurs limites.
- [Ouvrir le rapport Finance](reports/Polystat_Finance.html) pour le pricing et la gestion de portefeuille.
- [Guide Finance](docs/FINANCE.md) avec les conventions et la correspondance des cinq scripts.
- [Ouvrir le rapport Marchés](reports/Polystat_Marches.html) pour la démonstration hors ligne.
- [Guide des marchés](docs/MARCHES.md) pour les flux, l’interprétation et les limites.
- [Améliorations prioritaires](docs/AMELIORATIONS.md) pour la suite du projet.

Les fichiers HTML sont autonomes. Téléchargez-les et ouvrez-les dans un navigateur.
Les exemples livrés utilisent uniquement des données artificielles.

## Installation

Avec Python 3.10 ou plus récent, activer un environnement virtuel et exécuter
`python -m pip install -e .` à la racine du dépôt pour utiliser les sources locales.
Les options disponibles sont `.[yahoo]`, `.[boosting]`, `.[shap]`, `.[notebooks]`, `.[qa]`,
`.[data]`, `.[spark]`, `.[timeseries]`, `.[binning]`, `.[progress]`, `.[umap]` et `.[reports]`. Pour les cinq éditions du rapport, installer
`python -m pip install -e ".[reports]"`. Le moteur de recommandations et les interprétations
fonctionnent sans serveur ni clé. Les sources externes de cours restent facultatives.

Pour migrer un ancien projet, utiliser un environnement neuf et remplacer les imports par
`import polystat as ps` ou `from polystat import Scorecard, WeightedCox`.
Les exemples et données ont été renommés. Cette version réunit tout le code présent dans le dépôt.
Les objets joblib provenant d’anciens chemins de modules peuvent nécessiter un réentraînement.
Ne charger que des fichiers joblib de confiance. Ils peuvent aussi contenir des données d’entraînement.

## Pricing et gestion de portefeuille

```python
import polystat as ps

print(ps.greeks(S=100, K=100, T=1, r=.03, sigma=.20))
print(ps.monte_carlo(100, 100, 1, .03, .20, product="asian", control_variate=True))
curve = ps.ZeroCurve([.5, 1, 2, 5], [.02, .025, .027, .03])
print(curve.bond_metrics(5, coupon_rate=.04, interval=.5))

prices, benchmark = ps.portfolio_demo()
portfolio = ps.Portfolio.from_prices(prices, covariance="ledoit_wolf")
print(portfolio.optimize("risk_parity").weights)
test = ps.backtest_replication(prices, benchmark, max_assets=3, cost_bps=5)
print(test.summary)
```

Les [options et produits de taux](notebooks/14_pricing.ipynb) et
la [gestion de portefeuille](notebooks/15_asset_management.ipynb) fonctionnent hors ligne.
Les taux et volatilités sont annualisés en décimales. Voir le [guide](docs/FINANCE.md)
pour importer vos propres données ou activer Yahoo Finance.

## Marchés en direct

**Orientations purement statistiques. Ces résultats ne constituent pas des conseils en investissement.**
Les prévisions restent incertaines. Aucun ordre n’est passé.

```bash
python -m polystat.market BTC/USD --interval 15
```

Ouvrir [le tableau local](http://127.0.0.1:8765) et laisser la commande active.
Kraken fournit l’historique puis les mises à jour WebSocket de la paire choisie.
L’intervalle contrôle les bougies du graphique. Les prévisions à un jour, une semaine et
un mois partent toujours de la dernière clôture journalière retenue.

Avec une clé dans `TWELVE_DATA_API_KEY`, utiliser
`python -m polystat.market AAPL --provider twelve --interval 60`. L’accès aux actions,
ETF et devises, les délais de cotation et les quotas dépendent du fournisseur.

```python
import polystat as ps

analyse = ps.analyze_market(ps.market_demo(), "Démo synthétique")
print(analyse)
print(analyse.backtest)
ps.market_dashboard(analyse, "marche.html")
# Avec accès réseau
# suivi = ps.fetch_market("BTC/EUR", interval=5)
# print(suivi.analysis)
```

Le [notebook Marchés](notebooks/13_marches.ipynb) détaille les bougies, les indicateurs,
les scénarios, les plages d’incertitude et l’évaluation chronologique.

## 1. Construire des variables à partir de plusieurs tables

Cet exemple prépare des données de maintenance. Chaque machine a sa date de coupure.
La mesure de 95 °C observée après la coupure de M2 est exclue.

```python
import pandas as pd
import polystat as ps

machines = pd.DataFrame({
    "serie": ["M2", "M1"], "bilan": [5, 10], "heures": [300, 740],
    "fin_suivi": [13, 30], "panne": [1, 0],
})
releves = pd.DataFrame({
    "numero": ["M1", "M2", "M2"], "jour": [9, 4, 6], "degres": [31, 26, 95],
})
actions = pd.DataFrame({
    "serie": ["M1", "M2"], "debut": [3, 1], "type": ["revision", "controle"],
})

variables = ps.LandmarkFeatures(
    id_col="serie", anchor="bilan", time_col="fin_suivi", event_col="panne",
    baseline={"usage": "heures"},
    measurements={"capteur": dict(table="mesures", id_col="numero", time_col="jour",
                                  values={"temperature": "degres"})},
    histories={"atelier": dict(start_col="debut", category_col="type")},
)
X = variables.fit_transform(machines, {"mesures": releves, "atelier": actions})
y = variables.target(machines)
assert X.loc["M2", "capteur__temperature__last"] == 26
assert y.loc["M2", "duration"] == 8
print(X[["usage", "capteur__temperature__last", "atelier__n"]].join(y))
```

Dans chaque dictionnaire de variables, la clé donne le nom de sortie et la valeur indique
la colonne source. Une liste conserve les noms d’origine. Pour d’autres machines, appeler
`variables.transform(nouvelles_machines, nouvelles_tables, require_new_ids=True)`.
Les colonnes de cible peuvent être absentes. Voir [les règles de calcul](docs/METHODS.md#tables-longitudinales).

Le [notebook Novartis](notebooks/12_novartis_short.ipynb) teste ces fonctions sur une
compétition avec des données synthétiques. Le [script local](examples/novartis.py)
contient les règles propres à ce jeu et reste en dehors du paquet.

## 2. Survie générique et robuste

```python
from polystat import (
    RobustSurvivalExperiment, SurvivalConfig, StressScenario,
    WeightedCox, PairwiseRanker, DiscreteHazard
)
models = {
    "cox": WeightedCox(alpha=.65),
    "pair": PairwiseRanker(ipcw=True),
    "discrete": DiscreteHazard()
}
scenarios = [
    StressScenario("missing", "missing", ("biomarker",), fraction=.25),
    StressScenario("shift", "marginal", ("biomarker",), scale=.4),
    StressScenario("mix", "case_mix", case_mix_column="age")
]
exp = RobustSurvivalExperiment(
    SurvivalConfig(outer_folds=4, inner_folds=3),
    models=models, scenarios=scenarios
).fit(X_train, y_train)  # y_train=[duration,event]
print(exp.summary())
print(exp.bootstrap(n_resamples=200))
risk = exp.predict(X_test, profile="robust")
```

Les modèles supplémentaires sont KernelRanker (noyaux multimodaux), StableCox
(sous-échantillons et stabilité de signe), MartingaleForest (Nelson–Aalen et
ExtraTrees), et BoostedSurvival en option. Le catalogue peut être entièrement
fourni par l'utilisateur via des estimateurs clonables fit(X,y)/predict(X).
Les préfixes des features définissent les familles multimodales.

L’ensemble combine des rangs ou des scores probit calculés sur la distribution
d’entraînement. Pour choisir un profil par groupe, utiliser par exemple
`exp.predict_by_domain(X_test, groupes, {"site_A": "clean", "site_B": "robust"})`.
L’option `rank_within=True` recalcule les rangs dans chaque groupe du lot de prédiction.
Le résultat dépend alors des autres observations du lot.

## 3. Risque de crédit

Le module `polystat.credit` permet d’estimer les paramètres séparément ou de les combiner.
Le [notebook Crédit](notebooks/16_credit_risk.ipynb) compare l’exposition directe et
la conversion du disponible, puis étudie l’effet des marges sur les pertes.

```python
import polystat as ps

data = ps.credit_risk_demo()
model = ps.CreditRiskModel(
    features=["segment", "usage", "overdue", "coverage"],
    default_col="default", lgd_col="lgd", ead_col="ead",
    drawn_col="drawn", limit_col="limit",
).fit(data[data.year < 2022]).calibrate_pd(data[data.year == 2022])
test = data[data.year == 2023]
print(model.evaluate(test))
print(model.predict(test).el.sum())
```

Le [guide Crédit](docs/CREDIT.md) précise les conventions des modèles à douze mois.
Le [notebook à maturité](notebooks/17_credit_lifetime.ipynb) traite les stages 1 à 3,
les PD PIT et TTC, les migrations, les recouvrements incomplets, la LGD dégradée
et la comparaison des RWA standard et IRB. Les hypothèses des simulations
sont documentées dans le [guide à maturité](docs/CREDIT_LIFETIME.md).

### Classes de risque, de perte et d’exposition

`fit_classes` construit des échelles distinctes de PD, LGD, EAD et, si applicable, CCF.
`predict_classes` affecte de nouveaux dossiers sans connaître leur résultat.
`validate_classes` mesure la séparation, les écarts internes, la concentration et la dérive sur
une autre période. [Le guide des classes](docs/CLASSES.md) détaille les populations éligibles,
la définition du D de Somers, la pondération et le bootstrap par emprunteur.

### Climat et ESG

Le [notebook 18](notebooks/18_classes_climat_esg.ipynb) relie les classes à un scénario
de crues et de transition. Il couvre les trois stages IFRS 9, l’allocation sous contraintes,
le choc de marché, les options et les obligations. Les données et coefficients sont simulés.
Le [guide climat et ESG](docs/CLIMAT_ESG.md) explique comment renseigner ses propres colonnes,
vérifier la couverture des encours et définir les hypothèses par émetteur.

### Scorecard réutilisable

```python
from polystat import Scorecard, DataPartitions
split = DataPartitions(train=train, test=test, oot=oot,
    target="default", id_cols=("client_id",), time_col="date",
    exclude=("protected_or_future_feature",))
card = Scorecard(max_intervals=5, base_score=600, base_odds=50, pdo=20).fit_split(split)
print(card.summary())
print(card.evaluate_split("oot"))
X, y = split.xy("oot")
print(card.grade_report(X, y))
print(card.stability(X))
print(card.explain(X).head())
```

Scorecard : ChiMerge train-only, WOE/IV lissés, regroupement des catégories
rares, logit pénalisé, score PDO (somme exacte des contributions), grades
quantiles train, score de présentation 0–1000 borné sur l'échelle train,
discrimination AUC/Gini/KS/AP et calibration Brier/log loss. Les bornes
extérieures de ChiMerge sont infinies ; valeurs manquantes/+inf/-inf et
modalités inédites traitées explicitement. Les intervalles par grade sont
des Wilson binomiaux, pas un calcul réglementaire de MoC.

DataPartitions expose la méthode xy() pour chaque partition.

## 4. Inférence statistique à la R

```python
from polystat import InferenceRegression, CoxInference
ols = InferenceRegression(covariance="hc3").fit(X, y)
print(ols.summary())
print(ols.coefficients_)
logit = InferenceRegression(family="binomial").fit(X, binary_y)
print(logit.summary())
cox = CoxInference().fit(X, survival_y)
print(cox.summary())
```

Les résultats incluent coefficients nommés, erreurs standards, statistiques
t/z, p-values, intervalles, symboles de significativité, AIC/BIC lorsque
pertinent, log-vraisemblances, degrés de liberté, R², déviances, odds ratios
ou hazard ratios. Cox dispose de résidus de Schoenfeld. Les modèles pénalisés
ne prétendent pas fournir des p-values naïves. InferenceRegression accepte
des matrices numériques complètes et de plein rang.

## 5. Data engineering, explicabilité et visualisation

- `FeatureRecipe` calcule ratios, différences, variations relatives, dates, produits,
  sommes, effectifs renseignés, zéros structurels et récences.
- historical_count : nombre d'observations antérieures sans compter le futur.
- longitudinal_features : fenêtres as-of, médiane des doublons, delta,
  variation, pente Theil–Sen et couverture.
- HistoryFeatures : dates tronquées à la date d'observation, récences, durées,
  modalités, switches.
- DataDiagnostics : qualité de données, Kruskal–Wallis, taille d'effet,
  Cramer V corrigé, corrélations, q-values BH, VIF.
- grouped_permutation, partial_dependence, ALE, native_importance (distinction
  explicite de la MDA), SHAP en option. Ne jamais interpréter ces associations
  comme effets causaux.
- Les figures Plotly couvrent ROC/PR, grades, suivi temporel,
  intervalles, matrice de stress, forêt de coefficients, KM et ALE.

## 6. Graphiques et rapports interactifs

Les fonctions comme `ps.bin_plot` et `ps.roc_pr_plot` renvoient des figures Plotly.
Le survol affiche les valeurs. Sélectionnez une région pour zoomer, double-cliquez pour
réinitialiser et cliquez sur la légende pour masquer une série. La barre d’outils permet
de télécharger une image. Le rapport intègre le moteur Plotly une seule fois.
Les tableaux restent filtrables, triables et exportables en CSV.

```python
import polystat as ps

X, y, dates = ps.credit_demo()
card = ps.Scorecard().fit(X.iloc[:720], y.iloc[:720])
grade = card.grade_report(X.iloc[720:], y.iloc[720:])
fig = ps.bin_plot(grade, "grade")
studio = ps.Dashboard("Polystat | Étude")
studio.add("Crédit", charts={"Grades": fig}, tables={"Grades": grade},
           interactive=grade.set_index("grade")[["event_rate", "frequency"]])
ps.add_market_section(studio, ps.analyze_market(ps.market_demo(), "Démo synthétique"))
studio.export("etude.html")
```

Pour une figure seule, utiliser `fig.show()` ou `fig.write_html("figure.html")`.
Les versions Matplotlib restent accessibles par `from polystat import static`.
Elles conservent la méthode `savefig`. Un rapport exporté embarque toutes les données fournies,
y compris celles des figures. Vérifiez la confidentialité avant toute diffusion.

Deux raccourcis génèrent des rapports sur les partitions d’évaluation.

```python
from polystat import credit_dashboard, survival_dashboard
credit_dashboard(card, split, "credit_report.html", role="oot")
survival_dashboard(exp, X_test, y_test, "survival_report.html")
```

## 7. Reproduction et contrôle

```bash
python -m unittest discover -s tests -v
python scripts/notebooks.py
python scripts/check_starters.py
python scripts/check_task_starters.py
python examples/model_studio.py
python examples/finance.py
python examples/credit_risk.py
python examples/climate_esg.py
python examples/risk_study.py
python -m polystat.market --demo --export reports/Polystat_Marches.html
python scripts/check_dashboard.py
```

La dernière commande requiert Playwright (`.[qa]`) et Chrome ou Chromium.
Les onze notebooks thématiques et les six exemples générés enregistrent les figures au format Plotly
pour un lecteur compatible. `scripts/check_starters.py` utilise `.[notebooks]` et réexécute les
trois premières démonstrations artificielles dans des noyaux indépendants.
`python scripts/check_econometrics.py` vérifie les notebooks 23 et 24 avec `.[timeseries,notebooks]`.
`python scripts/check_discretization.py` exécute le notebook 25, contrôle la soumission et recharge les partitions JSON.
Le test d’intégration Spark utilise une session Java locale. Pour l’activer dans PowerShell,
définir `$env:POLYSTAT_SPARK_TEST="1"` avant les tests. Les agrégations peuvent être
exécutées sur le moteur de données. L’ajustement des modèles est local et borné en nombre de lignes.
Les tests de flux utilisent des réponses simulées et ne nécessitent aucune clé.
Voir les [méthodes](docs/METHODS.md) et la [correspondance des sources](docs/MAPPING.md).
