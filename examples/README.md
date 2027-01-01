# Adapter les exemples Polystat

Depuis la racine du projet, exécuter `python examples/chargement_donnees.py` dans l’environnement de Polystat.
Le [script de lecture](chargement_donnees.py) utilise le [CSV de démonstration](../data/credit_train.csv) et affiche son profil. Il ne crée aucun fichier par défaut.

## Changer de source

1. Dans une copie du script, commenter la ligne `contrats = ps.read_starter_data(...)` de la fonction `charger`.
2. Choisir **une seule variante de lecture**. Retirer le premier `# ` des lignes de code de ce bloc en conservant l’indentation. Laisser le titre en commentaire.
3. Adapter le dossier, le nom du fichier et, pour Excel, le nom de la feuille. Le dossier par défaut est `data/`.
4. Si nécessaire, activer le bloc `rename` avant les contrôles. Le cas crédit attend `id`, `date`, `income` et `default`. La clé contrat-date doit être unique et la cible renseignée avec 0 ou 1. Ces conventions appartiennent à cette démonstration.

| Source dans le script | Points à adapter |
| --- | --- |
| CSV français ou TSV | Séparateur, décimales, encodage, ordre jour/mois et type de l’identifiant. |
| Excel `.xlsx` ou `.xls` | `openpyxl` pour le format récent, `xlrd` pour l’ancien. Si les zéros initiaux sont significatifs, stocker la clé comme texte dans le fichier source. |
| Plusieurs feuilles Excel | La jointure sur `sector` impose une ligne par secteur dans la feuille `Secteurs`. |
| Parquet, JSON tabulaire ou JSON Lines | Choisir le lecteur correspondant à l’organisation du fichier. Le bloc Parquet sélectionne quatre colonnes. |
| Polars, DuckDB ou SQLite | Garder la connexion ouverte jusqu’à `collect()`. Le bloc SQLite utilise une requête paramétrée en lecture seule. |
| Spark | Fournir une session `spark` et un chemin accessible aux exécutants. La collecte finale doit tenir en mémoire locale. |
| Excel en mode différé | Différer `pd.read_excel` avec `ps.defer`. La lecture s’effectue à la collecte, avec une limite de lignes explicite. |

Les dépendances facultatives sont indiquées dans [pyproject.toml](../pyproject.toml) sous `reports`, `data` et `spark`. Pour les anciens classeurs, prévoir aussi `xlrd`.

## Choisir un cas d’usage

Les commentaires se trouvent près de l’étape concernée. Les variantes de source remplacent la lecture initiale. Les diagnostics complémentaires s’exécutent après la préparation ou l’ajustement qu’ils utilisent.

| Objectif | Point de départ | Variante à essayer |
| --- | --- | --- |
| Scoring et risques de crédit | [PD, LGD et CCF](credit_risk.py) · [Discrétisation](discretization.py) | Renommer des colonnes métier, comparer une PD logistique, figer les références et recharger les coupures hors période. |
| Pertes à maturité et climat | [Cycle de crédit](credit_lifetime.py) · [Climat et ESG](climate_esg.py) | Modifier les poids des scénarios, examiner la couverture ESG et calculer un D de Somers pondéré. |
| Marché, valorisation et portefeuille | [Marchés](../notebooks/13_marches.ipynb) · [Finance](finance.py) · [Séries](econometrics.py) | Lire des bougies locales, évaluer une option à barrière et comparer les frais de réplication. |
| Compétition et survie | [Étude de risques](risk_study.py) · [Exemple de compétition](novartis.py) | Examiner la dérive des variables, comparer des versions et charger des historiques sur plusieurs feuilles. |
| Exploration et modèles | [Tâches](task_starters.py) · [Génération](starter_notebooks.py) · [Studio](model_studio.py) | Segmenter, détecter des anomalies et examiner les contributions sur quelques observations. |
| Audit et justificatifs | [Script](audit_model.py) · [Recette Dataiku](dataiku_audit_recipe.py) · [Notebook](../notebooks/27_audit_modeles.ipynb) | Charger une politique Excel ou des exercices en CSV. Une recette Dataiku suppose un environnement DSS configuré. |
| DIC et calcul différé | [Autocall](../notebooks/28_audit_dic_autocall.ipynb) · [Mode lazy](../notebooks/29_calcul_differe.ipynb) | Collecter les écarts du DIC ou le résultat d’un seul modèle et changer le moteur de lecture des cotations. |

## Adapter un notebook généré

Dans la cellule **Charger et contrôler le schéma**, remplacer `raw = load_source("train")` par la lecture choisie. Adapter aussi le jeu de test. Si les rôles, la cible ou les variables changent, régénérer le carnet avec `ps.starter_notebook` pour actualiser le plan.

Après un changement de source, vérifier les unités, les dates de séparation, les seuils et les légendes des graphiques. Effacer les anciennes sorties et réexécuter le carnet depuis la première cellule pour éviter de présenter les résultats de démonstration avec les nouvelles données.

Travailler sur une copie pour conserver les sorties de démonstration. Certains scripts de génération utilisent `overwrite=True`. Avec un DataFrame en entrée, le générateur écrit une copie en clair dans `<nom_du_carnet>_inputs/`. Choisir un dossier autorisé et contrôler les fichiers et sorties avant tout partage.
