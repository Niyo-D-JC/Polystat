# Polystat Advanced — 0.2.0

Extension fonctionnelle de Polystat, à partir des 5 fichiers fournis par
l'auteur : les notebooks Novartis (domain robust et integrated v2), le notebook
de scoring, utils.py et chi_merge.py. Les algorithmes sont génériques ; les
noms de colonnes Novartis sont isolés dans un préréglage.

La graine par défaut est **102**, y compris les démos, l'échantillonnage de
paires, les modèles aléatoires, les folds et les stress tests.

## Installation

Deux modes. L'extension peut fonctionner seule, y compris sans la version 0.1.0 :

```bash
python -m pip install .
# ou : python -m pip install dist/polystat_advanced-0.2.0-py3-none-any.whl
```

Le nom de distribution est polystat-advanced, mais le namespace Python est
`polystat.advanced`. Si la version 0.1.0 est installée en mode éditable, la
fusion ci-dessous est préférable (évite les différences de chemins d'import).

### Fusion avec Polystat v0.1.0 (recommandé)

L'archive 0.1.0 précédente n'a pas été jointe au tour de développement : cette
livraison est une extension, pas une réédition complète du dépôt initial.
Le script de fusion préserve les anciens modules et crée un nouveau dossier
sans modifier l'original.

```bash
python apply_upgrade.py --base /chemin/Polystat_v0.1.0.zip --output ../Polystat_v0.2.0
cd ../Polystat_v0.2.0
python -m pip install -e ".[advanced]"
python -m unittest discover -s tests -v
```

La commande de fusion a été testée sur un dépôt de structure compatible ;
la validation complète avec toutes les sources exactes 0.1.0 nécessite
l'archive originale. Le fichier zip de l'ancienne version, une fois téléchargé,
peut être passé directement à `--base`, ou un dossier déjà extrait.

Extras facultatifs : `.[boosting]` (XGBoost Cox, CatBoost AFT), `.[shap]`,
`.[notebooks]`. Les bibliothèques boosting et SHAP n'étaient pas disponibles
pour les tests locaux.

## 1. Le notebook Kaggle devient quelques appels

```python
from polystat.advanced.presets import NovartisCompetition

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
from polystat.advanced import (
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
from polystat.advanced import Scorecard, DataPartitions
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

DataPartitions fonctionne aussi sans Polystat v0.1.0 et est compatible
avec l'interface DataSplit.xy() de la version initiale.

## 4. Inférence statistique à la R

```python
from polystat.advanced import InferenceRegression, CoxInference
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
- visuals : thème Matplotlib publication, ROC/PR, grades, monitoring,
  intervalles, matrice de stress, forêt de coefficients, KM et ALE.

## 6. Model Studio

Ouvrir le fichier `reports/Polystat_Model_Studio.html` dans un navigateur.
Il est autonome : HTML/CSS/JavaScript, graphiques intégrés, aucune requête
réseau, aucun serveur ni CDN. Les 3 onglets, les tableaux triables/filtrables,
les métriques sélectionnables et les exports CSV s'adaptent aux données
fournies par l'utilisateur.

```python
from polystat.advanced import Dashboard
from polystat.advanced import visuals as viz

Dashboard().add(
    "Mes résultats",
    facts={"AUC": round(auc,3)},
    charts={"Importance": viz.importance_plot(importance)},
    tables={"Importance": importance},
    interactive=importance.set_index("feature")[["mean_drop"]]
).export("model_studio.html")
```

Le HTML contient les tables analytiques fournies : ne pas diffuser un rapport
qui comporte des identifiants, données confidentielles ou valeurs individuelles.
Les données livrées sont entièrement artificielles.

## 7. Démonstrations et vérification

Quatre nouveaux notebooks (09–12), courts et exécutables. Les fichiers CSV
synthétiques correspondants sont livrés. Les méthodes génériques, le preset
et le studio sont dans le code source, pas copiés dans chaque notebook.

```bash
python -m unittest discover -s tests -v
python scripts/advanced_notebooks.py
python examples/model_studio.py
```

La suite teste notamment les frontières temporelles, l'absence de fuite de
mesures futures, l'égalité Cox pondéré/unitaire, C-index avec ex aequo,
ChiMerge, WOE, additivité des points, inférence, FDR, validation imbriquée,
stabilité et génération de dashboard. Le JavaScript a été vérifié avec Node.
Le navigateur Chromium local était incomplet ; l'interface interactive n'a donc
pas été testée par un navigateur lancé localement. Les graphiques PNG ont été
inspectés visuellement.

Voir docs/ADVANCED_MAPPING.md et docs/ADVANCED_METHODS.md.

### Rapports en un seul appel

```python
from polystat.advanced import credit_dashboard, survival_dashboard
credit_dashboard(card, split, "credit_report.html", role="oot")
survival_dashboard(exp, X_test, y_test, "survival_report.html")
```

La persistance est disponible via save_model / load_model. Ne charger que
des fichiers joblib de confiance ; un objet sauvegardé peut contenir des
données d'entraînement et doit être conservé de façon appropriée.
