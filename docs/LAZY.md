# Calcul différé dans Polystat

[Notebook exécuté](../notebooks/29_calcul_differe.ipynb) · [Données et versions](DONNEES_VERSIONS.md) · [Audit](AUDIT.md) · [DIC PRIIPs](PRIIPS.md)

Le mode lazy sert à préparer un traitement, inspecter ses dépendances et lancer uniquement les résultats utiles. Les appels ordinaires gardent leur fonctionnement immédiat. Le chargement du paquet lui-même est différé par composant. `import polystat as ps` et `dir(ps)` suffisent pour découvrir l’API sans importer les bibliothèques numériques. Accéder à une fonction charge le module qui la définit. `from polystat import *` demande au contraire tous les composants.

## Choisir une entrée

| Besoin | API |
|---|---|
| Différer une fonction ou un constructeur Polystat | `ps.lazy.black_scholes(...)`, `ps.lazy.credit.PDModel().fit(X, y)` |
| Différer un appel existant, une méthode ou un chargeur personnel | `ps.defer(fonction, *args, **kwargs)` |
| Raccorder une valeur déjà détenue | `ps.lazy(valeur)` |
| Consulter une table à la demande | `ps.scan(source)` |
| Examiner les calculs prévus | `plan.explain()`, `ps.explain_plan(plan1, plan2)` |
| Lancer le calcul | `plan.collect()`, `plan.compute()` ou `ps.collect(plan1, plan2)` |
| Réutiliser un résultat entre plusieurs appels | `cache = plan.persist()`, puis `cache.clear_cache()` |

La forme générale `ps.lazy` fonctionne pour les fonctions, classes et sous-modules publics. Elle s’applique au crédit, au marché, au pricing, aux portefeuilles, à l’ESG, à la survie, aux séries temporelles et aux autres tâches. Les propriétés, accès aux éléments, masques, opérations arithmétiques et méthodes peuvent être enchaînés avant la collecte.

Le raccourci `lazy=True` est également disponible sur les principales entrées de données, l’audit de modèle, le backtesting, les contrôles DIC, Dataiku, les validations, la compétition, les méthodes `fit` et `transform` de sélection, de discrétisation et d’imputation, `impute`, `compare_imputations`, `run_task`, `read_starter_data`, `inspect_dataset`, `starter_notebook` et les exports de rapports. Sa présence est visible par `inspect.signature`. Pour les autres fonctions, passer par `ps.lazy` ou `ps.defer`. Choisir une seule de ces formes par appel.

## Un apprentissage partagé

```python
import polystat as ps

source = ps.lazy.credit_risk_demo(1800)
developpement = source[source.year < 2022]
validation = source[source.year >= 2022]
champs = ["usage", "overdue", "coverage"]
modele = ps.lazy.PDModel().fit(developpement[champs], developpement.default)
score = modele.predict(validation[champs])
moyenne, maximum = ps.collect(score.mean(), score.max())
print(moyenne, maximum)
```

Le graphe contient un seul appel de création des données, un ajustement et une prédiction. Le découpage précède l’ajustement des transformations. Le mode différé ne change pas les règles de validation ni les graines. Utiliser une nouvelle instance de modèle par branche si les ajustements diffèrent.

Le partage repose sur l’identité des étapes. Réutiliser la même variable pour les dépendances communes. Écrire deux fois le même appel construit deux étapes. La collecte accepte aussi les listes, tuples et valeurs de dictionnaires. Les conteneurs Python ordinaires sont reconstruits. Les objets comme un DataFrame, une connexion, un estimateur déjà construit ou un fichier restent sous la responsabilité de l’appelant jusqu’à l’exécution.

## Réduction à la source

```python
from pathlib import Path

dossier = Path("examples/priips_autocall")
options = ps.scan(dossier / "options.csv", max_rows=4)
synthese = (
    options.filter((ps.col("iv") > 0) & ps.col("strike").is_not_null())
    .select("t", "iv")
    .aggregate("t", {"n": ("iv", "count"), "moyenne": ("iv", "mean")}, max_groups=4)
)
print(synthese.explain())
print(synthese.collect())
```

La table d’origine a 28 lignes. La collecte après agrégation en retourne quatre. `max_rows` fixe le budget de la collecte d’une table et `max_groups` celui du résultat agrégé. Une limite dépassée produit une erreur. La seule troncature volontaire est `limit(n)`, appliquée à sa position dans le plan. L’ordre dépend du moteur et de la requête d’entrée.

| Entrée de `scan` | Traitement |
|---|---|
| DataFrame Pandas | Opérations sur la table déjà en mémoire, à la collecte. |
| CSV ou TSV local | Lecteur Pandas par lots. Possibilité de préciser `dtype`, `usecols`, `sep` et `encoding`. Pour les identifiants avec des zéros initiaux, imposer un type texte. |
| Parquet local | Lecteur PyArrow par lots, projection physique possible avec `columns`. |
| Fichier avec `engine="polars"` ou source Polars | Requête LazyFrame. La sélection, le filtre et les agrégations sont transmis à Polars. |
| Relation DuckDB | Expressions natives sur la relation, puis lecture par lots Arrow. |
| Source SQL | Requête de sélection fournie par l’analyste. Identifiants cités et valeurs de filtre liées. Utiliser une connexion de lecture, des marqueurs `?` avec SQLite ou des paramètres nommés avec SQLAlchemy. La syntaxe de limite suppose un dialecte compatible avec `LIMIT`. |
| DataFrame Spark | Sélection, filtre et regroupement exécutés dans Spark, puis lecture locale du résultat. |

Les comparaisons utilisent un nom de colonne et une valeur scalaire. Composer avec `&`, `|`, `~`, `.isin(...)`, `.is_null()` et `.is_not_null()`. Les moteurs peuvent traiter différemment NaN, NULL, dates, types décimaux et chaînes. Harmoniser le schéma avant une comparaison inter-environnements. Les opérations prises en charge pour les groupes sont `mean`, `sum`, `min`, `max` et `count`. La moyenne en flux combine sommes et nombres d’observations présentes. La mémoire dépend de la taille des lots et du nombre de groupes.

### Vérifier la réduction côté SQL

Cet exemple génère un million de lignes dans SQLite en mémoire. La préparation du plan ne touche pas à la connexion. La somme et la table de sortie partagent une seule requête, qui ramène deux groupes. Le moteur SQL traite les lignes du filtre et de l’agrégation.

```python
import sqlite3
from contextlib import closing

with closing(sqlite3.connect(":memory:")) as con:
    requetes = []
    con.set_trace_callback(requetes.append)
    base = ps.SQLSource(con, """
        WITH RECURSIVE n(i) AS (
            SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < ?
        )
        SELECT i, i%2 AS groupe FROM n
    """, (1_000_000,))
    plan_sql = (
        ps.scan(base, max_rows=2)
        .filter(ps.col("i") > 500_000)
        .aggregate("groupe", {"n": ("i", "count"), "m": ("i", "mean")}, max_groups=2)
    )
    assert not requetes
    groupes, effectif = ps.collect(plan_sql, plan_sql["n"].sum())
    assert len(requetes) == 1 and len(groupes) == 2 and effectif == 500_000
```

### Flux et collecte

```python
flux = options.select("strike", "iv").batches(8)
for lot in flux.collect():
    print(len(lot))
```

- `batches` et `score_batches` produisent un itérateur à lecture unique. La collecte crée l’itérateur et la consommation déclenche la lecture des lots. Ne pas le partager entre consommateurs ou le mettre en cache. Prévoir deux flux si deux passages sont nécessaires.
- `streaming_metrics` agrège les erreurs sur un passage. `native().collect()` fournit la relation, la requête ou le lecteur local intermédiaire.
- Les plans de lecture partagent la construction de la requête. Deux demandes terminales différentes adressées à la même relation peuvent entraîner deux lectures dans le moteur. Pour partager un unique résultat matérialisé, placer `persist()` après la dernière réduction commune.
- Les algorithmes qui exigent un tableau complet, dont certains ajustements et tests, collectent les données à leur entrée. Le mode lazy ne transforme pas ces algorithmes en entraînement incrémental. Pour les gros volumes, réduire d’abord à la source, ou utiliser la prédiction par lots.

## DIC par composant

```python
plan = ps.PRIIPSAudit(mc_paths=3000, steps=24).run(dossier, lazy=True)
classement, ecarts, prix = ps.collect(
    plan.tables["Classement"], plan.comparison, plan.model("Black-Scholes")
)
print(ecarts[["metric", "status"]])
print(prix.attrs["trace"])
```

| Sortie demandée | Travail déclenché |
|---|---|
| `plan.tables["Classement"]` | Questionnaire contractuel seul. |
| `plan.tables["Paramètres"]` | Termes, politique et paramètres du producteur. |
| `plan.tables["Inventaire"]` | Lecture et empreintes des fichiers, sans simulation. |
| `plan.scenarios`, `plan.tables["Calcul du risque"]` | Termes, courbes, historique et conventions de calcul. |
| `plan.comparison` | Recalcul et rapprochement avec le DIC et les paramètres du producteur. |
| `plan.controls` | Rapprochement, extraits de code et pièces d’exécution des contrôles. |
| `plan.model("Heston")` | Seul modèle demandé, hors scénarios du DIC. Seule la variante Hull-White ajoute les options de taux. |
| `plan.models`, `plan.tables["Dispersion"]`, `plan.tables["Rappels"]`, `plan.tables["Revalorisation"]` | Modèles sélectionnés dans la configuration. |
| `plan`, `plan.findings`, journal complet, rapport ou export | Revue intégrale du périmètre configuré. |

Une projection numérique possède son propre `run_id` et un dictionnaire `attrs["trace"]` limité à son périmètre. La revue complète conserve l’identifiant global lié à l’ensemble des pièces. Comparer les résultats métier entre deux périmètres, pas leurs empreintes. L’export des attributs Pandas n’est pas garanti par tous les formats. Archiver le rapport complet pour la piste d’audit. Les [réserves méthodologiques du cas PRIIPs](PRIIPS.md) restent valables.

## Exécution, cache et sécurité

```python
cout = ps.lazy.black_scholes(100, 100, 1, 0.03, 0.20).persist()
with ps.progress(False):
    prix, double = ps.collect(cout, 2 * cout)
print(cout.explain())
cout.clear_cache()
```

Le moteur local évalue les dépendances dans l’ordre requis et libère ses références intermédiaires après leur dernier usage. Les appels de collecte séparés rejouent les étapes par défaut. `persist()` crée une nouvelle frontière de cache, remplie au premier succès. Le cache reste en mémoire du processus. Son contenu peut devenir périmé après modification des fichiers, paramètres ou données. Conserver les entrées stables et invalider les résultats concernés avec `clear_cache()`. Aucun échec n’est mis en cache. L’activation de la progression se fait autour de la collecte.

Un export, une écriture en base ou la soumission Dataiku préparés en mode différé se produisent à l’exécution. Répéter une collecte peut répéter ces effets. Il n’existe pas de transaction globale entre sorties et une erreur tardive n’annule pas une écriture déjà terminée. Les accès réseau de fonctions explicitement connectées restent ceux de ces fonctions. La préparation ne les autorise pas et ne les déclenche pas. Les parcours fournis dans ce guide utilisent des données locales fictives.

Écrire `ps.defer(chargeur, chemin)` pour reporter l’ouverture d’un fichier. Écrire `ps.lazy(chargeur(chemin))` ouvre le fichier dès l’évaluation de l’argument Python. Une condition Python, une itération, un déballage ou une conversion NumPy implicite ne déclenchent pas une collecte cachée. Placer l’opération dans `.pipe(fonction)` ou `ps.defer(...)`, ou collecter explicitement la valeur. Les méthodes réservées du plan comme `collect`, `persist` ou `explain` ont priorité sur les méthodes homonymes de l’objet sous-jacent.
