# Choisir une tâche et générer un notebook

Les [19 exemples exécutés](../reports/Polystat_Starter_Tasks.zip) incluent des entrées
artificielles et les fichiers produits. Décompresser l’archive en conservant les sous-dossiers.
Utiliser un noyau Python ayant accès à cette version de Polystat. Pour régénérer les carnets
vides dans `artifacts/starters/`, lancer `python examples/task_starters.py` depuis le dépôt.

## Un même contrat pour le code et Jupyter

Le [guide des séries temporelles](SERIES_TEMPORELLES.md) détaille les modèles disponibles
avec `task="time_series"`. Le [guide de l'imputation](IMPUTATION.md) explique comment
ajuster les variables prédictives dans chaque bloc d'apprentissage et contrôler les masques.

```python
import polystat as ps

print(ps.task_catalog()[["title", "roles", "options"]])
print(ps.transpositions())

options = dict(task="count", target="delinquencies",
               features=["income", "balance", "debt_ratio", "sector"],
               id_col="id", time_col="date", method="auto")

plan = ps.inspect_dataset("data/credit_train.csv", **options)
study = ps.run_task("data/credit_train.csv", plan, progress=True)
print(study.metrics)
print(study.tables["comparison"])
print(study.output.head())
study.plot().show()

ps.starter_notebook("data/credit_train.csv", "incidents.ipynb", **options)
```

Le nombre d’incidents est ici une cible illustrative. Les variables doivent être disponibles
avant la période de comptage. Le même contrat accepte les entrées décrites dans le
[guide des notebooks](STARTER.md), avec collecte locale limitée à 250 000 lignes par entrée.
Pour les grands graphes, les paniers volumineux, les images ou les matrices très larges, réduire
le périmètre avant la collecte. La limite de lignes ne garantit pas que le calcul tiendra en mémoire.

Le moteur reconnaît les tâches classiques automatiquement. Pour les parcours spécialisés,
indiquer `task`. Des lignes identiques peuvent décrire un problème de densité, de segmentation
ou de sélection d’anomalies. Le choix dépend de la question métier.

- `study.output` porte les résultats dans leur unité naturelle. Les lignes de score conservent
  la clé `id_col`, ou la position d’origine en son absence.
- `study.metrics` contient les indicateurs globaux. `study.tables` contient les diagnostics.
  `study.fitted` expose les objets appris quand le parcours en conserve.
- `test` permet de noter des lignes externes sur les parcours indiqués dans le catalogue
  par `row=True`. Sans `test`, les tâches descriptives décrivent la référence, les modèles
  supervisés notent la validation et l’uplift produit des estimations hors pli.
- Le carnet exporte `results.csv`, `metrics.csv` et les tables de diagnostic. Les sorties par
  ligne donnent aussi `submission.csv`. Un gabarit impose les mêmes identifiants et colonnes.
  `prediction_col` choisit le premier champ de résultat et le renomme. Pour plusieurs champs,
  utiliser `study.submission(columns=[...], template=...)` puis `ps.write_submission`.
- `group_col` isole les entités lorsque la tâche le permet. En comptage, ordinal, multi-étiquette
  et incertitude, `time_col` réserve la période la plus récente, `gap` sépare les fenêtres
  et `available_col` filtre les résultats connus trop tard. Surveiller les périodes courtes.
- Les options propres au parcours se passent directement ou dans le dictionnaire `task_options`.
  La ligne de commande accepte un objet JSON avec `--task-options`.

## Sans variable cible

| Tâche | Paramètres et résultats | Contrôle important |
|---|---|---|
| `clustering` | K-means avec `k` fixe ou recherche de 2 à `max_k`, 6 par défaut. Groupe et distance au centre | Silhouette et indice de Rand ajusté après réajustement sur 80 % des lignes |
| `reduction` | `method="pca"`, `"umap"` ou `"autoencoder"`. `components` donne le nombre d’axes | Variance expliquée en ACP, reconstruction pour l’ACP et l’autoencodeur. UMAP est une projection de voisinage |
| `anomaly` | `method="isolation"` ou `"lof"`. `contamination=.05` fixe le quantile de revue | Un dépassement indique une observation à vérifier. Les ex æquo modifient la proportion retenue |
| `association` | `transaction_col`, `item_col`, `min_support`, `min_confidence`, `max_size` de 2 à 5 | Les répétitions d’un article dans un panier comptent une seule fois. La recherche se limite à deux millions de combinaisons |
| `density` | Noyau gaussien sur variables numériques complètes. `bandwidth` en unités standardisées ou sélection en validation croisée | Comparer les log-densités sur les mêmes variables et unités. La densité peut dépasser un |

Les projections et distances dépendent du codage des catégories, du traitement des valeurs
manquantes et de l’échelle. Une ACP ou un clustering utilisé en amont d’une prédiction doit être
réajusté dans chaque pli de cette prédiction. Les diagnostics de sous-échantillonnage sont descriptifs.

## Structures particulières

| Tâche | Unité d’observation et options | Résultat et interprétation |
|---|---|---|
| `time_series` | `time_col` unique et `target` numérique. `horizons=[1,5,20]`, `season=7`, `decay=.94`, `window=10` | Médiane des prévisions de persistance, saisonnière et Ridge. MAE et RMSE à origine glissante. Volatilité EWMA des différences et ruptures rétrospectives |
| `ranking` | Une ligne par candidat, `group_col` par requête et `target` de pertinence non négative | Régression logistique sur différences par paires. Validation sur requêtes réservées avec NDCG à `top_k` |
| `recommendation` | `user_col` et `item_col`, éventuellement `time_col` | Cosinus entre articles, départage par popularité. Rappel à `top_k` sur interactions futures ou masquées. Les listes finales utilisent tout l’historique fourni |
| `count` | `target` entier non négatif, `exposure_col` strictement positif si fourni | Poisson ou binomiale négative NB2. `method="auto"` choisit par AIC d’apprentissage. Consulter la déviance indépendante |
| `ordinal` | `target` et `order` du plus faible au plus élevé | Logits cumulatifs, pente commune et seuils ordonnés. Probabilités par classe, erreur de niveau et score de probabilité ordonné |
| `multilabel` | `target=["incident", "retard", ...]` en 0 et 1 | Un logit par étiquette, constante si nécessaire. F1 par étiquette et micro-F1 au `threshold` choisi |
| `sequence` | `group_col` par séquence, `time_col` par position, `target` par ligne | Classifieur d’émissions et transitions lissées. Viterbi utilise la séquence complète avec `transition_weight` |
| `segmentation` | Pixels en lignes, identifiant d’image `group_col`, coordonnées `x_col` et `y_col`, canaux dans `features` | Partition par couleur et proximité, `k` régions et `spatial_weight`. Les numéros de région sont propres à chaque image |
| `graph` | Arêtes non orientées avec `source_col` et `destination_col` | Communautés par propagation d’étiquettes et liens potentiels par Jaccard dans `tables["links"]`. Limite de deux millions de paires de voisins |

Les horizons temporels comptent des observations et supposent un calendrier cohérent. Les
ruptures comparent deux fenêtres adjacentes et utilisent des observations ultérieures. Éviter
de réutiliser ces signaux rétrospectifs comme prédicteurs disponibles dans le passé. Pour les
cours financiers, le parcours [marché](MARCHES.md) traite les bougies et les calendriers dédiés.

Le comptage modélise une moyenne égale à l’exposition multipliée par le taux prédit.
Pour NB2, la variance conditionnelle suit la forme μ + αμ². Une exposition omise vaut un.
Une observation de durée nulle exige une revue métier. Un ordre de rating inversé change
le sens des coefficients et des erreurs en régression ordinale.

## Effet, décision, génération et incertitude

**`causal` et `uplift`**. Fournir `treatment_col` binaire, `target` numérique et des prédicteurs
antérieurs au traitement. Le moteur estime séparément les deux réponses potentielles et une
propension hors pli. L’effet moyen utilise la pondération inverse augmentée, avec écrêtage
`clip=.025`. Les intervalles utilisent les contributions individuelles ou regroupées et
`confidence`. Inspecter le recouvrement, les facteurs de confusion et la sensibilité à
l’écrêtage avant d’interpréter un effet. Une estimation statistique requiert des hypothèses
d’identification explicites. Voir le [guide sur l’estimation causale](https://www.pywhy.org/dowhy/v0.13/user_guide/causal_tasks/estimating_causal_effects/index.html).

**`reinforcement`**. Chaque transition comporte `state_col`, `action_col`, `reward_col`,
`next_col` et `terminal_col` en 0 ou 1. La mise à jour de Bellman moyenne les récompenses
et les valeurs futures observées pour chaque couple état–action. Les états terminaux
arrêtent l’accumulation. `discount` doit être inférieur à un. Examiner les visites et le
résidu de convergence. Une politique apprise sur un historique nécessite une évaluation
hors ligne séparée avant utilisation.

**`optimization`**. Fournir la valeur unitaire comme `target`, `cost_col`, `budget` et
éventuellement `capacity_col`. Chaque capacité vaut un par défaut. `integer=True` impose
des quantités entières. Pour les contraintes de risque et la covariance des actifs, utiliser
aussi [Portfolio et les fonctions d’allocation](FINANCE.md).

**`generation`**. `method="tabular"` utilise une copule gaussienne de rangs et des marges
empiriques. Les codes des catégories induisent un ordre conventionnel. `method="text"`
apprend des successions de mots dans une colonne de textes fournis. `method="image"` génère
des images en niveaux de gris à partir de lignes de pixels aplatis, avec `image_shape=[h,w]`
et `components` facteurs d’ACP. `samples` fixe le nombre de tirages. Les données générées
peuvent reproduire des valeurs d’origine. Aucune confidentialité différentielle n’est assurée.

**`uncertainty`**. Un modèle de [régression quantile](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html)
par niveau estime deux bornes et une médiane. Le moteur réordonne les quantiles croisés.
Une calibration indépendante élargit la bande avec le quantile corrigé des dépassements
positifs. La validation mesure largeur et couverture réalisées. La garantie marginale de
la [régression quantile conforme](https://arxiv.org/abs/1905.03222) suppose l’échangeabilité.
La stabilité par groupe ou dans le temps doit être étudiée séparément.

## Transposer une tâche

```python
import polystat as ps

duree = [2, 4, 7, 9, 15]
evenement = [1, 0, 1, 1, 0]
bornes = [3, 6, 12]

classes = ps.survival_to_ordinal(duree, evenement, bornes)
print(classes.tolist())  # [0, <NA>, 2, 2, 3]
print(ps.ordinal_thresholds(classes, order=[0, 1, 2, 3]))
print(ps.person_period(duree, evenement, bornes))
print(ps.lagged_supervised(range(20), lags=(1, 2, 7), horizon=3))
```

Les classes de durée sont fermées à droite. Une observation censurée à quatre mois
pourrait appartenir à plusieurs classes. Elle reste inconnue. Une observation suivie
sans événement jusqu’à douze mois appartient à la classe au-delà de douze mois.
Supprimer toutes les classes inconnues risque de sélectionner les dossiers selon leur
durée de suivi. `person_period` conserve les périodes complètement observées et la période
de l’événement. Toujours séparer les sujets avant de répartir les périodes entre échantillons.

Ces transformations changent la grandeur estimée. Un classement de risque, une durée et
une probabilité de survie à horizon fixé répondent à des questions distinctes. Voir le
[guide des sorties des modèles de survie](https://scikit-survival.readthedocs.io/en/stable/user_guide/understanding_predictions.html).

## Progression, documentation et reproduction

```python
with ps.progress():
    intervalle = ps.bootstrap_interval(lambda x: x.mean(), [1., 2., 4., 5.], n_resamples=500)
print(intervalle.summary)
help(ps.run_task)
help(ps.starter_notebook)
```

Installer les options souhaitées avec `python -m pip install -e ".[progress,umap,notebooks]"`.
Sans tqdm, les calculs continuent silencieusement. La progression se limite aux boucles
instrumentées par Polystat. Chaque bibliothèque tierce conserve ses propres réglages.
Le premier appel à UMAP peut prendre du temps pendant la compilation locale.

`python scripts/check_task_starters.py` génère et exécute les 19 parcours dans des noyaux
indépendants, contrôle les exports et reconstitue l’archive. `python -m unittest discover -s tests`
vérifie notamment les conventions numériques et la présence des docstrings de `src/polystat`.
