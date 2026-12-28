# Polystat 0.3.0

Librairie Python de statistique, scoring, survie et analyse de marchés.
Toutes les fonctions publiques principales se trouvent dans `polystat`. La graine par défaut est 102.

- [Ouvrir Model Studio](reports/Polystat_Model_Studio.html) pour explorer les quatre domaines.
- [Ouvrir le rapport Marchés](reports/Polystat_Marches.html) pour la démonstration hors ligne.
- [Guide des marchés](docs/MARCHES.md) pour les flux, l’interprétation et les limites.
- [Améliorations prioritaires](docs/AMELIORATIONS.md) pour la suite du projet.

Les fichiers HTML sont autonomes. Téléchargez-les et ouvrez-les dans un navigateur.
Les exemples livrés utilisent uniquement des données artificielles.

## Installation

Python 3.10 ou plus récent, dans un environnement virtuel. À la racine du dépôt, exécuter au choix
`python -m pip install -e .` pour développer ou
`python -m pip install dist/polystat-0.3.0-py3-none-any.whl` pour installer la distribution.
Les options disponibles sont `.[boosting]`, `.[shap]`, `.[notebooks]` et `.[qa]`.

Pour migrer un ancien projet, utiliser un environnement neuf et remplacer les imports par
`import polystat as ps` ou `from polystat import Scorecard, WeightedCox`.
Les exemples et données ont été renommés. Cette version réunit tout le code présent dans le dépôt.
Les objets joblib provenant d’anciens chemins de modules peuvent nécessiter un réentraînement.
Ne charger que des fichiers joblib de confiance. Ils peuvent aussi contenir des données d’entraînement.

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

## 1. Le notebook Kaggle devient quelques appels

```python
from polystat import NovartisCompetition

model = NovartisCompetition(include_kernel=False, include_boost=False)
model.fit_directory("/kaggle/input/chemin-du-dataset")
print(model.summary())
model.submit(path="/kaggle/working/submission.csv")
```

Le répertoire doit contenir train.csv, test.csv, sample_submission.csv et les
sous-répertoires train/ et test/ avec les tables auxiliaires du notebook fourni.
Le preset vérifie IDs, domaines, cibles post-J99, et calcule les trajectoires
exclusivement jusqu'au landmark. Les modèles et le choix des ensembles
n'utilisent pas les labels test. Les deux domaines reçoivent des profils
distincts : registre = clean ; trial = robust, avec exclusion du modèle wide.
La sélection est imbriquée et se fait uniquement dans les folds internes.
Le classement final est fait par domaine, suivant la convention du notebook.

Le preset adapte les idées et non chaque ligne à l'identique. Les variables de
recouvrement, les interactions spécifiques, les transitions détaillées et
les interprétations de codes masqués ont été volontairement simplifiées.
L'adaptation transductive par covariables est explicite et séparée du preset
par défaut. Aucune soumission réelle n'a été exécutée.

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

Les scores de risque sont ramenés sur une échelle empirique de référence
apprise sur train (prédiction indépendante de la taille du batch), fusionnés
par rang ou probit. Le preset compétition termine par une normalisation au
sein de chaque domaine, opération transductive justifiée uniquement pour une
métrique de ranking conditionnelle au domaine.

## 3. Scorecard crédit réutilisable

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

- FeatureRecipe : ratios, différences, variations relatives, dates, trimestre,
  indicateurs non nuls, préfixes catégoriels, produits.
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
python examples/model_studio.py
python -m polystat.market --demo --export reports/Polystat_Marches.html
python scripts/check_dashboard.py
```

La dernière commande requiert Playwright (`.[qa]`) et Chrome ou Chromium.
Les cinq notebooks enregistrent les figures au format Plotly pour un lecteur compatible.
Les tests de flux utilisent des réponses simulées et ne nécessitent aucune clé.
Voir les [méthodes](docs/METHODS.md) et la [correspondance des sources](docs/MAPPING.md).
