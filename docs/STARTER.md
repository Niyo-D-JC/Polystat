# Du jeu de données au notebook d’analyse

Le [catalogue des tâches spécialisées](TACHES.md) complète ces parcours par 19 analyses,
dont le clustering, les comptages, le classement, les graphes, l’uplift et la décision sous contraintes.
Consulter `ps.transpositions()` pour les changements de cible et d’unité possibles.

`ps.starter_notebook` inspecte les données et écrit un fichier Jupyter modifiable. L’apprentissage,
les figures, les interprétations et l’export s’exécutent ensuite dans le noyau Python de l’analyste.
Les six exemples sont exécutés sur des données artificielles.

Le [notebook temporel](../notebooks/23_series_temporelles.ipynb) illustre la sélection à origines
glissantes, les modèles à correction d'erreur et les projections ARIMA–GARCH. Renseigner
`task="time_series"` et `models` en suivant le [guide des séries](SERIES_TEMPORELLES.md).
Le [notebook de crédit](../notebooks/24_imputation_credit.ipynb) montre comment fixer ou
comparer des [stratégies d'imputation](IMPUTATION.md) avec `imputation`.

| Exemple | Question traitée | Sortie |
|---|---|---|
| [Crédit](../notebooks/20_starter_credit.ipynb) | Le classement et la calibration tiennent-ils sur les dates suivantes ? | 240 probabilités dans l’ordre du gabarit |
| [Marché](../notebooks/21_starter_marche.ipynb) | La médiane des modèles progresse-t-elle face au cours inchangé ? | 3 prix projetés et un tableau des erreurs |
| [Survie](../notebooks/22_starter_survie.ipynb) | Quel modèle classe le mieux les risques en présence de censure ? | 80 scores de risque relatif |
| [Séries](../notebooks/23_series_temporelles.ipynb) | Quel modèle retenir par horizon ? | Prévisions et volatilité à 1, 5 et 10 pas |
| [Imputation](../notebooks/24_imputation_credit.ipynb) | Quelle méthode améliore le modèle final ? | Comparaison par pli et soumission |
| [Discrétisation](../notebooks/25_discretisation_credit.ipynb) | Comment choisir les seuils et lire les contrastes ? | Classes, références, tests, PSI et JSON |

Les parcours de crédit activent la [discrétisation](DISCRETISATION.md) sur tous les prédicteurs
par défaut. `discretization={"columns":["usage"],"reference":"highest"}` limite les classes
à l’utilisation du crédit et choisit la moyenne de cible la plus élevée pour référence.
Pour une étude supervisée générale binaire ou continue, activer explicitement ce paramètre.

## Démarrer en deux étapes

Installer les sources et Jupyter avec `python -m pip install -e ".[notebooks]"`. Depuis la racine
du projet, examiner le plan puis produire une étude.

```python
import polystat as ps

source = "data/credit_train.csv"
plan = ps.inspect_dataset(source)
print(plan.task, plan.parameter, plan.features, plan.notes)
print(plan.schema(ps.read_starter_data(source)))

path = ps.starter_notebook(
    source, "travaux/defaut.ipynb", target="default", parameter="pd",
    id_col="id", time_col="date", test="data/starter_credit_test.csv",
    sample_submission="data/starter_format.csv",
    rigorous=True, stability=True, confidence=.95, n_resamples=500,
    max_psi=.20, max_missing_change=.10,
)
print(path)
```

Ouvrir `travaux/defaut.ipynb` dans le même environnement, avec le dossier du carnet comme
répertoire de travail. Lire la configuration initiale, puis exécuter toutes les cellules.
Le fichier `travaux/defaut_outputs/submission.csv` suit l’ordre des lignes et colonnes du gabarit.
Une nouvelle exécution remplace les exports de cette étude. `overwrite=True` autorise la
régénération du notebook et des copies d’entrée. Utiliser un nouveau nom pour conserver ses modifications.

L’interface de commande accepte aussi un fichier et un chemin de destination.

```bash
python -m polystat.starter data/credit_train.csv defaut.ipynb --parameter pd --test data/starter_credit_test.csv --sample-submission data/starter_format.csv
python -m polystat.starter data/survival_train.csv survie.ipynb --target duration event --test data/survival_test.csv
python -m polystat.starter data/starter_market.csv marche.ipynb --domain market
```

## Choix de la tâche

| Données | Option explicite | Signification de la soumission |
|---|---|---|
| Sans objectif établi | `task="exploration"` | Profil, qualité et relations. Aucun score |
| Cible en 0 et 1 | `task="binary"` | Probabilité de 1 |
| Étiquettes textuelles ou classes numériques | `task="multiclass"` | Une probabilité par classe |
| Grandeur continue | `task="regression"` | Prédiction dans les unités de la cible |
| Durée positive et événement en 0 et 1 | `target=("suivi", "incident")` | Risque relatif croissant |
| Défaut, perte, exposition ou conversion | `parameter="pd"`, `"lgd"`, `"ead"` ou `"ccf"` | Probabilité ou estimation conditionnelle |
| Clôtures journalières | `domain="market"` | Estimation par horizon |

Les noms habituels servent d’indices. `target`, `features`, `exclude` et les rôles explicites
permettent de travailler avec un schéma propre au métier. Une cible numérique avec plus de deux
valeurs est en principe traitée en régression. Pour des catégories codées par des entiers, demander
explicitement le multiclasse. Pour deux libellés textuels, ce parcours donne deux probabilités.
Recoder en 0 et 1 pour ne sortir que la probabilité de l’événement.

En compétition, si la cible est inconnue et que la seule différence entre les schémas est
l’absence d’une variable candidate dans `test`, le moteur propose cette variable. Confirmer
son sens avant apprentissage. Une ambiguïté persistante produit un carnet exploratoire si aucun
jeu de soumission n’est demandé. Avec un jeu test ou un gabarit, préciser alors la cible.
Les incohérences de clés, les cibles incomplètes, les copies exactes repérées et les séparations
impossibles déclenchent une erreur explicite.

## Validation et stabilité

1. Vérifier la disponibilité de chaque variable au moment de la décision. Les noms suspects
   sont filtrés dans la sélection automatique. Les métadonnées et les règles métier restent nécessaires.
2. `starter_split` réserve le développement, la calibration et la validation finale. Pour des lignes
   indépendantes, les proportions visées sont de 60 %, 20 % et 20 %. Avec `time_col`, la séparation
   porte sur des dates distinctes. `gap` compte les dates retirées entre les blocs. `available_col`
   indique la première date de disponibilité effective du résultat. Le moteur exige une date strictement
   antérieure à la fenêtre suivante. Il faut vérifier soi-même la maturité de la dernière fenêtre.
3. `group_col` isole les entités des blocs ultérieurs et des plis de test. Examiner les lignes purgées.
   Avec `domain_col` et sans date, deux domaines entiers sont réservés si au moins quatre existent.
   Dans les autres cas, l’exclusion du domaine s’applique aux plis internes. Des dates irrégulières
   peuvent donner des durées de validation différentes. Voir [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).
4. `stability_audit` calcule sur le développement le PSI, les variations de taux manquant, les
   classes ou tranches nouvelles et les changements de signe des associations de rang numériques
   pour la régression et la classification binaire. Les bornes proviennent du pli d’apprentissage.
   Les valeurs q appliquent Benjamini–Hochberg aux tests calculables. Les seuils de revue sont éditables.
   Une inversion de signe proche de zéro appelle un examen de la taille de l’effet.
5. [AutoCompetition](VALIDATION.md) apprend les transformations par pli et confronte les candidats
   à la disparition de variables, aux données manquantes et, si possible, aux changements de population
   et de mesure. Le modèle sélectionné reste ajusté au développement. Les résultats réservés ne servent
   pas au choix du candidat. Toute modification guidée par la validation finale nécessite un nouveau test.
6. Pour les scores binaires et continus, la validation examine biais, D de Somers, dérive et calibration.
   Le bootstrap garde le modèle fixe. Les groupes priment sur les dates, les dates répétées forment des
   cohortes et les séries à dates uniques utilisent des blocs mobiles. Ajuster la longueur des blocs.
   Si une seule unité indépendante subsiste, l’intervalle est omis. Les tests exploratoires ordinaires
   supposent l’indépendance. Sous dépendance, interpréter leurs valeurs p avec prudence.

Les paramètres `stability` et `rigorous` sont actifs par défaut. Ils restent actifs en crédit et en marché.
Les seuils, les tailles minimales et les 200 réplications par défaut constituent des réglages de départ.

## Crédit

```python
portefeuille = ps.credit_risk_demo(4800)
ps.starter_notebook(
    portefeuille, "perte.ipynb", target="lgd", parameter="lgd",
    time_col="year", default_col="default", segment_col="segment",
    exposure_col="limit", features=["usage", "overdue", "coverage", "drawn"],
)
```

L’exemple suppose des dossiers résolus. Sur données réelles, `closed_col` sert à distinguer
les dossiers clos des recouvrements incomplets. La LGD sur les dossiers clos peut être biaisée.
Le carnet compare leurs caractéristiques à celles des dossiers ouverts lorsque les deux existent.
Voir les [méthodes de projection des recouvrements](CREDIT_LIFETIME.md) pour compléter cette étude.
Le filtre de défaut est réservé à la LGD, à l’EAD et au CCF sur les données étiquetées. Vérifier
l’éligibilité des dossiers à noter. `exposure_col` pondère les métriques économiques de validation,
sans modifier l’ajustement. Les prévisions de LGD et d’EAD sont planchées à zéro. Le CCF reste libre.
Justifier ces conventions sur le portefeuille étudié.

Les [classes homogènes](CLASSES.md) sont apprises sur la calibration puis évaluées sur le bloc final.
Le carnet signale les effectifs insuffisants. Ces contrôles constituent un point de départ pour la revue
méthodologique et demandent une validation indépendante adaptée à l’établissement.

## Marché

```python
cours = ps.market_demo(320).reset_index().rename(columns={"date": "jour", "close": "prix"})
ps.starter_notebook(cours, "actif.ipynb", domain="market", time_col="jour",
                    bars={"close": "prix"}, calendar="sessions", symbol="Série fictive")
```

Utiliser au moins 150 observations journalières complètes d’un seul actif. Pour les bougies,
fournir aussi `open`, `high`, `low` et, éventuellement, `volume` dans `bars`. Utiliser des dates
locales non ambiguës et des clôtures définitives. Le calendrier `sessions` vise 1, 5 et 21 séances,
`24/7` vise 1, 7 et 30 jours consécutifs. Vérifier les jours de cotation réels et les ajustements.

Chaque estimation historique exploite les résultats déjà échus à son origine. L’écart compare
les erreurs absolues relatives de l’ensemble et du dernier cours. Une valeur négative favorise
l’ensemble. L’erreur type utilise une [covariance HAC à poids de Bartlett](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html)
avec h − 1 retards. Polystat n’affiche une valeur p que pour au moins max(30, 3h) observations et
une variance exploitable. Comparer également les fenêtres disjointes. Le choix du retard, les
changements de régime et le faible nombre d’échéances limitent l’inférence. Les bandes à 80 %
sont empiriques. Ces orientations statistiques ne constituent pas un conseil en investissement.

## Fichiers et confidentialité

- Les chemins CSV, TSV, Parquet et JSON au format table de pandas sont référencés relativement au
  notebook. Vérifier ces fichiers à chaque exécution. Le CSV est lu en UTF-8. `sep` force le séparateur.
- Les objets pandas, Polars, SQLSource, DuckDB et Spark sont [collectés localement](DONNEES_VERSIONS.md),
  dans la limite de 250 000 lignes par entrée. Des copies JSON en clair sont écrites dans
  `<nom>_inputs/`. Les informations de connexion restent hors du carnet. Préférer un fichier Parquet
  déjà préparé pour conserver les types spécialisés et la précision d’origine.
- `id_col` identifie une ligne. `submission_id` et `prediction_col` nomment les colonnes exportées.
  En multiclasse, `class_columns={"chat": "p_chat", "chien": "p_chien"}` mappe les étiquettes.
  Sans ID, les positions de ligne commencent à zéro. Sans `test`, le CSV supervisé décrit uniquement
  la validation finale. En marché, la clé est l’horizon.
- `<nom>_outputs/` contient `submission.csv` et les tableaux d’audit propres au parcours.
  Aucune soumission externe n’est effectuée. Contrôler les copies, les résultats et les sorties
  enregistrées dans le notebook avant partage. Pour archiver un modèle et ses métriques, consulter
  le [registre des travaux](DONNEES_VERSIONS.md).
