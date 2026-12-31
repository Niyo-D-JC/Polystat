# Imputation des prédicteurs

Le [notebook 24](../notebooks/24_imputation_credit.ipynb) compare sur des données de crédit simulées la médiane, la prédiction conditionnelle et la médiane glissante. Les résultats restent locaux. L'API sépare trois usages.

| Question | Entrée |
| --- | --- |
| Comment appliquer une règle à un échantillon puis la réutiliser ? | `ps.DataImputer` avec `fit` puis `transform`. `ps.impute` convient à une seule table de référence. |
| Quelle méthode reconstitue le mieux les valeurs observées que l'on masque ? | `ps.compare_imputations` avec masques communs et plis indépendants. |
| Quelle combinaison prédit le mieux une cible sous perturbations ? | `ps.AutoCompetition(..., imputation=[...])` ou `GridSearchCV` sur un pipeline. |

## Règles par variable

```python
import pandas as pd
import polystat as ps

train = pd.read_csv("data/credit_train.csv", parse_dates=["date"])
test = pd.read_csv("data/starter_credit_test.csv", parse_dates=["date"])
features = ["income", "balance", "debt_ratio", "delinquencies", "tenure_years", "sector"]
config = {
    "strategy": "median",
    "per_column": {"income": "forest", "balance": "iterative", "sector": "predictive"},
    "covariates": {
        "income": ["tenure_years", "sector", "debt_ratio"],
        "balance": ["income", "tenure_years", "sector"],
        "sector": ["income", "tenure_years"],
    },
    "order": ["sector", "income", "balance"],
    "max_iter": 3,
    "add_indicator": True,
}
imputer = ps.DataImputer(columns=features, **config).fit(train)
development = imputer.transform(train)
scoring = imputer.transform(test)
print(imputer.audit_)
```

Le transformateur retourne un DataFrame Pandas des seuls prédicteurs demandés et des indicateurs optionnels, dans l'ordre des lignes d'entrée. Garder les identifiants, dates et résultats réels à part. La sélection explicite `columns` est préférable à une sélection par exclusion. Une date ou une catégorie connue après le résultat ne doit jamais servir de prédicteur. Le transformateur ignore `y` fourni à `fit`. Les noms de colonnes doivent être des chaînes distinctes. Les tables Pandas, Polars, DuckDB, Spark et `SQLSource` suivent les limites de [matérialisation locale](DONNEES_VERSIONS.md).

| Règle | Fonctionnement |
| --- | --- |
| `mean`, `median`, `mode` | Moyenne, médiane ou mode des mesures d'entraînement. Le mode est utilisé pour les catégories. |
| `constant` | `fill_value` pour les mesures, `category_value` pour les catégories. Les valeurs initiales sont 0 et `<missing>`. |
| `group_median`, `group_mode` | Statistique du groupe apprise sur l'entraînement. Repli sur la statistique globale pour un groupe inconnu ou sans observation. |
| `ffill` | Dernière mesure antérieure disponible au sein de l'entité. |
| `rolling_mean`, `rolling_median` | Moyenne ou médiane des `window` instants précédents. Repli sur la dernière observation antérieure. |
| `ewm` | Moyenne exponentielle décalée, à poids `alpha`. |
| `seasonal` | Valeur au retard `period` en instants observés, puis dernière mesure antérieure si nécessaire. |
| `knn` | Prédiction par voisins pondérés par la distance sur les autres champs précomplétés, standardisés ou encodés. |
| `predictive` | Une passe de régressions Ridge ou logistiques suivant le type de la variable imputée. |
| `forest` | ExtraTrees en régression ou classification, 60 arbres par défaut. |
| `iterative` | Mises à jour conditionnelles chaînées Ridge ou logistiques, sur `max_iter` passes. |

Comme pour les [transformateurs d'imputation scikit-learn](https://scikit-learn.org/stable/modules/impute.html), ajuster uniquement sur l'apprentissage puis transformer séparément les autres blocs. Ici les méthodes prédictives apprennent un modèle par champ, même si ce champ est complet dans l'apprentissage. Elles peuvent ainsi traiter une panne nouvelle en production.

- Les mesures sont initialisées à la médiane et les catégories au mode avant la première passe prédictive. Les valeurs observées sont préservées. Les infinis numériques sont traités comme absents.
- `covariates` limite les variables autorisées pour chaque équation. Par défaut toutes les autres variables sélectionnées sont admises. `order` doit énumérer exactement les champs prédits. Sans liste explicite, le moteur commence par les champs les plus complets. Seuls les champs `iterative` sont réestimés après la première passe.
- Une colonne sans donnée, une seule modalité, moins de trois observations ou aucune covariable peut empêcher un ajustement. Consulter `all_missing`, `fallback_only` et `predictive_fit` dans `audit_`. Un champ entièrement absent utilise une constante de départ. Spécifier les types numériques à la lecture quand aucun exemple ne permet de les déduire.
- `add_indicator=True` ajoute un indicateur `__missing` aux champs incomplets pendant l'apprentissage. Contrôler sa stabilité en production. Les objets appris peuvent conserver des historiques ou des voisins. Restreindre les droits d'accès aux sauvegardes.

## Ordre temporel et entités

```python
panel = pd.DataFrame({
    "t": [1, 1, 2, 2, 3, 3],
    "client": ["A", "B"] * 3,
    "mesure": [12., 50., None, 55., 14., None],
})
print(ps.impute(panel, "ffill", time_col="t", group_col="client"))
```

Pour une méthode séquentielle, seuls les instants strictement antérieurs du même groupe sont utilisables. Les observations simultanées sont agrégées pour les instants suivants par moyenne ou mode. Les catégories utilisent le dernier état connu pour les fenêtres et la moyenne exponentielle. Une entité sans historique reçoit la constante de départ. Adapter cette convention à l'unité de mesure. Le remplissage ne crée aucune observation artificielle dans les fenêtres suivantes.

Dans `DataImputer`, `group_col` désigne l'entité. Dans `AutoCompetition`, `compare_imputations` et le générateur, distinguer deux objectifs.

- Prédire pour des entités déjà suivies avec `time_col="date", history_col="client"`. Les dates antérieures des mêmes entités restent utilisables.
- Mesurer la généralisation à des entités inédites avec `group_col="client"`. Le moteur retire de l'entraînement les groupes présents dans le bloc de validation. Si toutes les entités reviennent à chaque date, cette validation peut devenir vide. Sans `history_col` distinct, l'imputation utilise également `group_col` pour ses regroupements.

`transform` intègre les observations antérieures du lot reçu sans modifier l'état appris. Pour une succession de lots, fournir l'historique nécessaire à chaque appel ou réajuster à la date voulue. Les méthodes globales et prédictives s'appuient sur tout le pli d'apprentissage. Pour reconstruire strictement le passé à chaque ligne, employer les méthodes temporelles ou réestimer sur des préfixes.

Si chaque séquence possède sa propre horloge, `split_by_group=True` dans `compare_imputations` réserve des séquences entières. `time_col` sert alors à ordonner les observations au sein de chaque séquence. Le parcours d'étiquetage active ce réglage automatiquement. En segmentation, avec une seule image disponible, la comparaison masque des pixels dans cette image. Elle ne mesure pas la généralisation à une nouvelle image.

## Comparer sur des valeurs masquées

```python
report = ps.compare_imputations(
    train, ["median", "predictive", "ffill", {"strategy":"knn", "n_neighbors":7}],
    columns=features, time_col="date", folds=3, repeats=2, mask_rate=.15, mask="block",
)
print(report.leaderboard)
print(report.details.groupby(["strategy","feature"]).error.mean())
completed = report.imputer.transform(test)
```

Les plis respectent les dates, les groupes et un éventuel embargo `gap`. Le mode `random` masque des cellules dispersées. `block` masque une suite d'observations disponibles triées par date, par colonne. Les cellules masquées sont identiques d'un candidat à l'autre. Pour le numérique, la perte correspond à la MAE divisée par l'écart type d'entraînement, ou à la MAE brute si l'échelle est nulle ou indisponible. Pour les catégories, c'est le taux d'erreur. Le classement minimise la moyenne à poids égaux entre champs puis plis. Lire aussi les erreurs en unités d'origine dans `details`.

Ces simulations ne révèlent pas les vraies valeurs absentes. Une absence liée à une valeur extrême, une panne complète ou un changement de collecte nécessitent des tests de sensibilité supplémentaires. Les stratégies chaînées produisent une imputation unique. Pour une inférence intégrant l'incertitude d'imputation, prévoir des imputations multiples et une combinaison appropriée des estimations.

## Sélection supervisée par validation croisée

```python
candidates = [
    "median", "predictive",
    {"name": "voisins_3", "strategy": "knn", "n_neighbors": 3},
    {"name": "voisins_9", "strategy": "knn", "n_neighbors": 9},
    {"name": "historique", "strategy": "rolling_median", "window": 20},
]
study = ps.AutoCompetition(
    "default", task="binary", features=features, time_col="date",
    imputation=candidates, folds=3, repeats=1,
).fit(train)
print(study.imputation_results_)
print(study.best_imputation_)
predictions = study.predict(test)
```

Chaque couple modèle et configuration est réentraîné à l'intérieur de chaque pli. Les perturbations sont appliquées aux entrées brutes avant l'imputation. Les clés et les cibles restent protégées. Les mêmes scénarios sont utilisés pour tous les candidats. L'objectif tient compte de la performance nominale, de la performance sous stress, du pire scénario et de la dispersion entre plis. Un candidat `None` ajoute le prétraitement natif. Donner un `name` unique aux variantes d'une même stratégie. Conserver une validation finale indépendante de la sélection, comme dans le notebook crédit.

Un seul nom ou dictionnaire fixe la méthode. Pour les tâches spécialisées qui consomment des prédicteurs, une grille utilise la comparaison par masquage dans les blocs d'apprentissage. Les tâches à rôles seuls, par exemple les liens d'un graphe, ne créent aucune clé ou réponse absente. La [prévision temporelle](SERIES_TEMPORELLES.md) distingue les facteurs de la cible historique. Les cotations du parcours marché ne sont jamais fabriquées automatiquement.

Pour une recherche personnalisée avec scikit-learn, les options sont aussi accessibles comme hyperparamètres.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(ps.RobustPreprocessor(columns=features, time_col="date"),
                         LogisticRegression(max_iter=500))
splits = ps.validation_folds(train, time_col="date", folds=3)
search = GridSearchCV(
    pipeline, {"robustpreprocessor__imputation": ["median", "predictive", "ffill"]},
    cv=[(s.train,s.test) for s in splits], scoring="neg_brier_score", error_score="raise",
)
search.fit(train[features + ["date"]], train["default"])
print(search.best_params_)
```

Pour le même parcours dans Jupyter, fournir `imputation=candidates` à `ps.starter_notebook`. En ligne de commande, utiliser `polystat-starter data/credit_train.csv etude.ipynb --target default --time-col date --id-col id --imputation median predictive ffill`.

Pour estimer l’incertitude due aux données manquantes, voir [MultipleImputer et pool_imputations](REVUE_SCIENTIFIQUE.md). Chaque table complète donne une estimation et une variance à combiner selon les règles de Rubin.
