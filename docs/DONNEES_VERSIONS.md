# Données, rendus et reprise des travaux

[Étude complète](../examples/risk_study.py) · [Validation et compétition](VALIDATION.md) · [Scénarios et attribution](STRESS_ATTRIBUTION.md)

## Choisir une source

Le [mode lazy](LAZY.md) permet de préparer une lecture, une sélection, un filtrage, une agrégation ou une prédiction par lots avant de lancer les calculs.

Les fonctions du nouveau parcours acceptent un DataFrame pandas, un DataFrame ou
LazyFrame Polars, une relation DuckDB, une requête `SQLSource` ou un DataFrame Spark.
Le noyau statistique existant reste compatible avec pandas. Utiliser `as_frame` pour les
fonctions historiques qui attendent ce format.

Les dépendances sont optionnelles et installables séparément dans l’environnement de travail.

```bash
python -m pip install -e ".[data,reports]"
python -m pip install -e ".[spark]"
```

| Source | Entrée | Calcul côté moteur | Retour |
|---|---|---|---|
| pandas | `DataFrame` | `groupby` | `to_backend(d, "pandas")` |
| Polars | `DataFrame` ou `LazyFrame` | `group_by` et expressions | `to_backend(d, "polars")` |
| SQL | `SQLSource(connexion, requete, parametres)` | Sous-requête et `GROUP BY` | `to_backend(d, "sql", connection=con, table="nouvelle_table")` |
| DuckDB | Relation ou requête paramétrée | `aggregate` sur la relation ou requête | `to_backend(d, "duckdb", connection=con)` |
| Spark | `DataFrame` d’une session existante | `groupBy` et agrégations Spark SQL | `to_backend(d, "spark", connection=spark)` |

Les modèles et rapports s’exécutent localement. `as_frame` contrôle la collecte avant
l’ajustement, avec un budget par défaut de 250 000 lignes. Le dépassement interrompt
l’opération. Le module n’échantillonne jamais silencieusement le portefeuille.
Une agrégation retourne un tableau pandas borné par `max_groups`. Les opérations prises
en charge sont `count` des valeurs non nulles, `sum`, `mean`, `min` et `max`.
Ordre de restitution, précision décimale et distinction entre null et NaN peuvent varier
par moteur. Convertir les montants à la précision validée et imposer des clés stables.

```python
from contextlib import closing
import sqlite3
import pandas as pd
import polystat as ps

d = pd.DataFrame({"id": range(4), "g": ["A", "A", "B", "B"],
                  "obs": [0., 1., 1., 0.], "pred": [.1, .9, .7, .4]})
with closing(sqlite3.connect(":memory:")) as con:
    ps.to_backend(d, "sql", connection=con, table="dossiers")
    source = ps.SQLSource(con, "SELECT * FROM dossiers WHERE pred >= ?", (0.,))
    print(ps.aggregate(source, "g", {"taux": ("obs", "mean"), "n": ("obs", "count")}))
    print(ps.streaming_metrics(source, observed="obs", predicted="pred", batch_size=2))
```

Pour une base distante, utiliser un compte en lecture seule et des requêtes de confiance.
Le contrôle du préfixe SELECT ou WITH n’isole pas une requête non fiable. Passer les
valeurs par paramètres liés, avec la convention du pilote. Pour SQLAlchemy, fournir un
moteur ou une connexion et des paramètres nommés. Le dialecte doit prendre en charge les
identifiants entre guillemets doubles pour les agrégations générées. L’écriture SQL crée
uniquement une nouvelle table. Le remplacement d’une table existante est refusé.

```python
import duckdb
import polystat as ps

source = duckdb.sql("""
    SELECT i % 8 AS cohorte, (i % 2)::DOUBLE AS defaut, 0.4::DOUBLE AS score
    FROM range(1000000) t(i)
""")
print(ps.aggregate(source, "cohorte", {"n": ("score", "count")}))
print(ps.streaming_metrics(source, observed="defaut", predicted="score", batch_size=20000))
```

Ce contrôle reproductible traite un million de lignes. La moyenne observée vaut 0,5,
la moyenne prévue 0,4 et la RMSE vaut √0,26. `streaming_metrics` calcule des sommes
pondérées en une passe. Les métriques qui comparent les rangs de toutes les paires ne
sont pas additives entre lots. Ne pas moyenner les AUC ou les D de Somers de lots.

```python
import polystat as ps
from sklearn.linear_model import LinearRegression

frame = ps.credit_risk_demo(1000)
frame["key"] = frame.index
model = LinearRegression().fit(frame[["usage", "limit"]], frame.drawn)
lazy = ps.to_backend(frame, "polars").lazy()
for batch in ps.score_batches(model, lazy, features=["usage", "limit"], id_col="key", batch_size=250):
    print(len(batch), batch.prediction.mean())
```

Pour Spark, configurer Java et fournir une session active. Le test reproductible se trouve
dans [test_data_backends.py](../tests/test_data_backends.py). La conversion vers le pilote
utilise `toLocalIterator`. Dimensionner aussi les partitions Spark, car la plus grosse
partition et la mémoire du pilote limitent le traitement. Les fonctions de scoring par lots
exigent des prédicteurs dont le résultat ne dépend pas de la composition du lot.

Le contrôle local a utilisé Java 21 et PySpark 4.3. La session émet un avertissement de
compatibilité partielle avec pandas 3. Les chemins vérifiés couvrent conversion, agrégation,
budget et calcul des erreurs. Un cluster, un pilote SQL propre à l’établissement et un
entraînement distribué restent à qualifier séparément.

## Conserver, comparer et revoir les versions

`WorkRegistry` utilise `.polystat` par défaut, exclu du suivi Git. La structure est organisée
par projet, puis par version immuable créée par `save`. Chaque version comprend un manifeste
JSON, un modèle joblib, éventuellement des pièces jointes et les événements de revue.
Une date UTC et un suffixe aléatoire identifient les versions sans nom explicite.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import polystat as ps
from sklearn.linear_model import Ridge

d = pd.DataFrame({"x": [1., 2., 3., 4.], "y": [2., 4., 5., 8.]})
first = Ridge(alpha=1).fit(d[["x"]], d.y)
second = Ridge(alpha=.1).fit(d[["x"]], d.y)
with TemporaryDirectory() as folder:
    registry = ps.WorkRegistry(Path(folder)/"recherche")
    old_file = ps.save_model(first, Path(folder)/"modele_anterior.joblib")
    v1 = registry.import_model("ead", old_file, trusted=True, expected_type=Ridge,
        author="Modélisation", description="Reprise de l’archive", parameters={"alpha":1.})
    v2 = registry.save("ead", second, author="Modélisation", description="Régularisation réduite",
        parameters={"alpha":.1}, parent=v1, data=d, code_version="exemple-2")
    registry.review("ead", v2, reviewer="Validation", decision="approved",
                    rationale="Contrôle technique sur données simulées.")
    previous = registry.load("ead", v1, trusted=True)
    current = registry.load("ead", v2, trusted=True, require_approved=True)
    print(registry.history("ead"))
    print(registry.compare("ead", v1, v2))
    print(registry.reassess("ead", [v1, v2], d, trusted=True,
          evaluator=lambda model, frame: ps.credit_metrics(frame.y, model.predict(frame[["x"]]))))
```

Pour un historique durable, utiliser un répertoire persistant avec contrôle des accès et
sauvegarde. Le dossier temporaire ci-dessus sert uniquement à l’exemple. Dans
`examples/risk_study.py`, le registre reste dans `.polystat/credit-demo` et chaque exécution
crée une version distincte. La commande suivante consulte les métadonnées sans charger
de modèle.

```python
import polystat as ps
store = ps.WorkRegistry(".polystat")
print(store.history("credit-demo"))
```

- `inspect` lit le manifeste et contrôle les empreintes des fichiers. Les informations sur
  les données comprennent schéma, empreinte et nombre de lignes. Conserver séparément le
  jeu source autorisé, la requête, sa date, la graine et la version du code.
- `compare` rapproche paramètres, métriques, environnements et informations de données.
  Les statistiques indéfinies sont stockées comme valeurs absentes. Une table de métriques
  par composante devient par exemple `pd.auc` et `lgd.rmse`.
- `reassess` exécute les anciennes versions sur des copies de la même population. Le résultat
  doit être lu en tenant compte des éventuelles différences de définition de la cible.
- `review` conserve la décision, son auteur et le motif. Les statuts sont `review`,
  `approved`, `rejected` et `retired`. Une approbation par le même nom d’auteur est refusée.
  Ce contrôle déclaratif ne vérifie pas l’identité de l’utilisateur. Le registre local ne
  remplace ni les habilitations d’entreprise, ni un journal inviolable.
- `trusted=True` est une décision explicite sur la provenance. Un objet joblib malveillant
  peut exécuter du code. Les empreintes détectent une modification par rapport au manifeste
  mais ne prouvent pas l’origine. `strict_environment=True` vérifie les versions enregistrées.
  Relire les [précautions de scikit-learn](https://scikit-learn.org/stable/model_persistence)
  avant de réutiliser un modèle ancien. Les objets peuvent inclure des données individuelles.

## Générer les cinq supports

Le [rapport HTML](../reports/Polystat_Risques.html) permet d’explorer les tableaux et
graphiques hors connexion. Le [classeur Excel](../reports/Polystat_Risques.xlsx) contient
les tables détaillées, des filtres, une fiche de validation, les limites et le plan de remédiation.
Le [document Word](../reports/Polystat_Risques.docx), le [PDF](../reports/Polystat_Risques.pdf)
et les [diapositives](../reports/Polystat_Risques.pptx) reprennent des extraits de synthèse.
Le nombre de lignes affichées y est indiqué. Utiliser `display` dans `RiskReport.add` pour
définir le tableau de comité, avec six colonnes maximum. Les informations complètes restent
dans les deux formats détaillés. Le dossier agrégé peut être sensible. Contrôler notamment
les identifiants avant d’activer `include_positions=True`.

```python
from tempfile import TemporaryDirectory
import polystat as ps
import pandas as pd

data = pd.DataFrame({"y": [0., 1.]*40, "p": [.2, .8]*40})
result = ps.ModelValidation(parameter="pd", observed="y", predicted="p").run(data, n_resamples=30)
with TemporaryDirectory() as folder:
    paths = ps.RiskReport.from_validation(result).bundle(folder, "Comite")
    print(list(paths))
```
