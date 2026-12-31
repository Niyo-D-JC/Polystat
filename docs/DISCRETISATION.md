# Discrétiser les variables d’un modèle de crédit

Le [notebook 25](../notebooks/25_discretisation_credit.ipynb) montre comment ajuster les classes de covariables, vérifier leurs références et suivre leur stabilité sur des données synthétiques de PD, LGD, CCF et EAD. Les [classes homogènes de risque](CLASSES.md) interviennent ensuite, sur les scores produits par le modèle.

## Démarrer avec les réglages par défaut

```python
import polystat as ps

data = ps.credit_risk_demo(6000)
train = data.loc[data.year < 2022]
oot = data.loc[data.year >= 2022]
features = ["usage", "coverage", "overdue", "segment"]
X, y = train[features], train["default"]

model = ps.PDModel().fit(X, y)
predictions = model.predict(oot[features])
disc = model.discretizer_
print(disc.reference_table_)
print(disc.tables_["usage"])
print(model.contrasts().loc["usage"])
disc.plot("usage").show()
```

Les modèles `PDModel`, `LGDModel`, `CCFModel` et `EADModel` discrétisent toutes les covariables du modèle par défaut. Cela concerne aussi les composantes par défaut de `CreditRiskModel` et les nouveaux Starter Notebooks de crédit. Le réglage initial cherche jusqu’à cinq classes par quantiles et exige au moins 5 % des observations d’apprentissage par classe ordinaire. Les classes de référence sont choisies par cible moyenne minimale. Une scorecard utilise ChiMerge et des contrastes de WoE par défaut.

Ces choix changent les prédictions lors du réentraînement d’un modèle existant. Utiliser `discretization=False` pour retrouver le prétraitement continu des régressions et forêts. Une scorecard WoE nécessite une partition. Dans le moteur généraliste `AutoCompetition`, activer explicitement `discretization=True` ou passer un dictionnaire de réglages.

## Définir les méthodes par variable

```python
policy = dict(
    method="quantile", columns=["usage", "coverage", "segment"],
    max_bins=5, min_size=.05, min_events=3, min_non_events=10,
    reference="lowest",
    per_column={
        "usage": {"method":"tree", "criterion":"entropy", "fixed_splits":[.50],
                  "monotonic":"increasing", "min_gap":.005},
        "coverage": {"method":"chimerge", "reference":"highest",
                     "special_values":[-999, -888]},
        "segment": {"method":"expert", "groups":[
            ["Particuliers"], ["Professionnels", "Entreprises"]
        ]},
    },
)
pd_model = ps.PDModel("logit", discretization=policy).fit(X, y)
print(pd_model.discretizer_.reference_table_)
print(pd_model.contrasts())
```

`columns` restreint la discrétisation et laisse les autres prédicteurs dans le modèle. Dans cet exemple `overdue` bénéficie du prétraitement usuel. Pour l’écarter entièrement, retirer la variable de `features`. Dans le transformateur seul, les variables non sélectionnées ressortent sans modification. Ne fournir à `fit` que les prédicteurs disponibles à la date de décision. Les identifiants, dates de découpage et résultats futurs restent à part.

| Méthode | Construction des classes |
| --- | --- |
| `uniform` | Intervalles d’amplitude égale entre les extrêmes ordinaires. |
| `quantile` | Quantiles empiriques, les valeurs égales restent ensemble. |
| `kmeans` | K-means unidimensionnel à graine fixée, seuils au milieu de deux centres successifs. |
| `expert` | Seuils numériques `cuts` ou listes de modalités `groups` spécifiées intégralement par l’analyste. |
| `tree` | Arbre CART. `criterion="gini"` ou `"entropy"` pour la PD, `"variance"` pour les cibles continues. |
| `ctree` | Arbre univarié à test conditionnel par permutation. Chaque nœud compare le contraste maximal standardisé à sa distribution sous permutations. |
| `chimerge` | PD uniquement. Fusion de la paire adjacente au plus faible khi-deux de Pearson. |
| `mdlp` | PD uniquement. Gain d’information en bits avec règle d’arrêt par longueur de description. |
| `optimal` | Solveur OptBinning sur les observations ordinaires, avec contraintes et coupures fixes. |
| `merge` | Fusion par la plus grande valeur p adjacente, avec khi-deux en PD, `test="mannwhitney"` ou `test="ks"` pour une réponse continue. |

Les quatre premières méthodes proposent les coupures sans la cible. Une contrainte de monotonie, de séparation des moyennes ou de nombre d’événements, ainsi que le choix de référence par niveau de risque, introduisent ensuite une dépendance à la cible. Sans `y`, utiliser une méthode non supervisée et `reference="auto"` ou `"first"`. La première classe ordinaire observée sert alors de référence.

`ctree` adapte le [principe d’inférence conditionnelle de Hothorn, Hornik et Zeileis](https://research.wu.ac.at/en/publications/unbiased-recursive-partitioning-a-conditional-inference-framework-14/) à une variable à la fois. Il réordonne les modalités selon la cible permutée à chaque tirage. `permutations=199` et `alpha=.05` sont les valeurs initiales. L'approche ne réalise pas de sélection multivariée entre prédicteurs. `mdlp` suit le critère de [Fayyad et Irani](https://ntrs.nasa.gov/citations/20060038863). `prebins=30` fixe le budget initial de préclasses des fusions et limite le nombre de feuilles candidates de MDLP et de l’arbre à permutations.

Pour `optimal`, installer `python -m pip install -e ".[binning]"` dans un environnement compatible. L’intégration utilise [OptimalBinning](https://gnpalencia.org/optbinning/binning_binary.html) pour la PD et [ContinuousOptimalBinning](https://gnpalencia.org/optbinning/binning_continuous.html) pour les montants et taux. Le solveur a été testé sous Python 3.13. En son absence, Polystat signale la dépendance manquante. Les autres méthodes fonctionnent avec les dépendances principales. Le statut `FEASIBLE` atteste une solution admissible, `OPTIMAL` concerne le problème posé au solveur sur ses préclasses. Vérifier les contraintes et la partition finale après regroupement.

## Contraintes, cas particuliers et seuils hybrides

- `max_bins` plafonne les classes ordinaires. `min_size=.05` impose au minimum 5 % des lignes du pli d’entraînement, arrondi à l’entier supérieur. Un entier tel que `min_size=40` exige quarante observations. `min_events` et `min_non_events` fixent en PD les minima de défauts et de non-défauts. Ils valent zéro par défaut.
- `monotonic` accepte `"increasing"`, `"decreasing"`, `"auto"` ou `None`. `min_gap` est exprimé dans l’unité de la cible. Pour une LGD en décimales, `.02` signifie deux points de pourcentage. Pour l’EAD, utiliser des montants dans la même devise. Sans direction imposée, le seuil s’applique à l’écart absolu.
- `fixed_splits` protège les seuils imposés. Les méthodes natives cherchent les autres coupures entre ces bornes. Le solveur reçoit les seuils protégés parmi ses préclasses. Une programmation dynamique conserve une partition admissible des intervalles candidats, sans traverser de seuil obligatoire. Elle privilégie le nombre de classes puis la séparation des moyennes pour les méthodes supervisées, ou l’équilibre des effectifs pour les méthodes non supervisées. Une contrainte incompatible déclenche une erreur qui nomme la variable.
- Les intervalles numériques sont de la forme `[a, b)`. Une valeur égale à la coupure appartient au groupe supérieur. Les extrémités s’étendent à moins et plus l’infini. Un seuil expert ne peut pas créer une classe ordinaire vide à l’apprentissage.
- Chaque code de `special_values` reçoit son propre groupe `SPECIAL_01`, `SPECIAL_02`, etc. `MISSING` reste distinct. `UNKNOWN` reçoit les modalités inédites. Les contraintes de taille et de monotonie ne couvrent pas ces groupes. Une classe sans observation n’a pas d’effet estimable. Les contrastes y restent manquants.
- Pour les catégories, `rare_fraction=.01` préregroupe les modalités sous 1 % des observations ordinaires. Les méthodes supervisées ordonnent les groupes par moyenne de cible d’apprentissage. Les méthodes non supervisées utilisent les fréquences. Les groupes experts couvrent chaque modalité ordinaire observée exactement une fois. Forcer le traitement d’un code numérique comme catégorie avec `per_column={"code": {"categorical": True}}`.

Les seuils numériques utilisés dans les exemples sont des hypothèses pédagogiques. Aucun seuil réglementaire n’est déduit automatiquement.

## Choisir une référence interprétable

```python
manual = ps.Discretizer(
    "pd", columns=["usage","segment"], encoding="onehot",
    method="expert", cuts={"usage":[.25,.50,.75]},
    groups={"segment":[["Particuliers"],["Professionnels"],["Entreprises"]]},
    reference="manual",
    references={"usage":{"value":.35}, "segment":"B01"},
).fit(X, y)
print(manual.reference_table_)
print(manual.get_feature_names_out())
print(manual.transform(oot[features]).head())
```

`lowest` et `highest` désignent la cible moyenne observée la plus basse ou la plus haute parmi les groupes ordinaires. Cela signifie le taux de défaut en PD, la perte moyenne en LGD, le taux de conversion en CCF et le montant moyen en EAD. En cas d’égalité, l’effectif le plus élevé prime, puis le premier groupe. Le sens économique dépend de la cible et de ses unités.

En mode `manual`, chaque variable sélectionnée doit recevoir une référence observée. Le code `B01` désigne le premier groupe de la partition ajustée. Un ancrage `{"value": .35}` désigne le groupe contenant cette valeur, même si les coupures varient entre plis. Un groupe vide ou inconnu est refusé. Un groupe manquant ou spécial observé peut être choisi explicitement. Les groupes ordinaires restent prioritaires en mode automatique.

| Sortie | Lecture |
| --- | --- |
| `reference_table_` | Référence, bornes ou modalités, nombre de lignes, cible moyenne et méthode par variable. |
| `tables_[variable]` | Effectifs, proportions, moyenne, différence brute à la référence et indicateur de borne protégée. La PD ajoute défauts, non-défauts, WoE et contribution à l’IV. |
| `model.contrasts()` | Effet conditionnel par rapport à la référence. En logit, `effect` est un écart de log-cotes et `odds_ratio` son exponentielle, avant recalibration. La référence a un effet nul et un rapport de cotes de 1. |
| `LGDModel("ridge")`, `CCFModel("ridge")`, `EADModel("ridge")` | Écart conditionnel en unité de la cible, avant plancher éventuel. Le logit fractionnaire utilise les cotes de la moyenne conditionnelle. |
| `Scorecard.contrasts()` | Écart de log-cotes et effet en points après centrage du WoE sur la référence. |

La convention WoE est le logarithme du rapport de la part des non-défauts à celle des défauts, par classe. Le lissage additif `smoothing=.5` s’applique aux classes observées. La somme de `iv` donne l’IV de la variable. Une classe absente reçoit un WoE brut neutre de zéro. Un modèle à indicatrices utilise `encoding="onehot"` et omet uniquement la référence. Le codage brut `bins` ne fixe pas à lui seul la référence d’un encodeur tiers. `woe` et `mean` retournent les statistiques d’apprentissage.

Un écart brut de moyenne peut avoir un signe différent du coefficient ajusté. Par exemple, dans le [notebook 25](../notebooks/25_discretisation_credit.ipynb), les deux premières tranches d’endettement ont des taux de défaut très proches. Le modèle conditionne aussi sur le revenu, le solde et les autres variables. Un coefficient ne mesure pas un effet causal. Une forêt ne possède pas de coefficient unique par groupe. Le changement de référence peut également modifier les résultats d’une régression pénalisée.

## Réviser et conserver une partition

```python
working = ps.Discretizer("pd", columns=["usage"], method="tree",
                         fixed_splits=[.50]).fit(X, y)
working.set_cutpoints("usage", [.25,.50,.75], X, y, reference={"value":.35})
working.set_reference("usage", "B02")
payload = working.to_json()
restored = ps.Discretizer.from_json(payload)
print(restored.transform_bins(oot[features]).head())
```

La révision vérifie l’empreinte des couples variable–cible du développement initial. Elle recalcule les effectifs et les statistiques, conserve toutes les bornes imposées et refuse la substitution d’un échantillon de test. Confirmer la référence manuelle lorsque les intervalles changent. Réajuster le modèle en passant le transformateur révisé à `discretization`. Polystat bloque l’utilisation des anciens coefficients après modification de la partition intégrée.

`working.to_json("coupures.json")` écrit les règles, les références et les agrégats d’apprentissage sans lignes individuelles. `ps.Discretizer.from_json("coupures.json")` recharge le transformateur pour le scoring. Les catégories et statistiques peuvent rester sensibles. Pour conserver également le modèle, utiliser le [registre des travaux](DONNEES_VERSIONS.md).

## Contrôler les classes hors période

Sur le développement, [`binning_uncertainty`](REVUE_SCIENTIFIQUE.md) réestime les coupures, les WoE et l’IV par tirage. Lorsque le nombre de valeurs distinctes respecte le plafond, les quantiles proposent d’abord une classe par valeur. Les contraintes d’effectif et de séparation restent applicables aux indicateurs binaires.

```python
future = oot[features]
checks = disc.validate(future, oot["default"], subgroup=oot["segment"])
print(checks.between)
print(checks.adjacent)
print(checks.within)

monitor = disc.stability(future, oot["default"], period=oot["year"])
print(monitor.summary)
print(monitor.detail)
disc.plot("usage", monitor).show()
```

Les tests entre groupes ordinaires utilisent le khi-deux de Pearson ou Kruskal–Wallis. Les paires adjacentes utilisent le khi-deux, Mann–Whitney ou Kolmogorov–Smirnov. Les tests internes comparent les segments fournis. En leur absence, ils utilisent les modalités initiales ou deux blocs de valeurs numériques distinctes. Les valeurs q appliquent Benjamini–Hochberg séparément aux trois familles. Les petits effectifs attendus sont signalés. Une absence de rejet ne prouve pas l’équivalence. Les tests de rang ou de distribution peuvent réagir à des différences autres que la moyenne.

Le PSI compare les proportions de chaque période aux fréquences d’apprentissage sur le même support, y compris les groupes exceptionnels. `detail` donne les contributions et l’évolution des moyennes par classe. Sans résultats arrivés à maturité, omettre `y` pour suivre uniquement la population.

## Validation croisée et prévention des fuites

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(
    ps.Discretizer("pd", method="tree", encoding="onehot", reference="lowest"),
    LogisticRegression(max_iter=1000),
)
folds = ps.validation_folds(train, time_col="year", folds=3)
evaluation = cross_validate(
    pipeline, X, y, cv=[(s.train,s.test) for s in folds],
    scoring="neg_brier_score", return_estimator=True, error_score="raise",
)
print(-evaluation["test_score"])
```

Chaque pli possède ses seuils, ses regroupements de modalités, ses références et ses statistiques de cible. Laisser le transformateur dans le pipeline. Une discrétisation supervisée calculée une fois sur toute la base avant validation contaminerait les résultats. Le codage par moyenne ou WoE mérite une vigilance supplémentaire sur les petites classes.

`ps.AutoCompetition(..., discretization=policy)` expose `fold_bins_` pour l’audit par pli, puis `discretizer_` pour le modèle retenu. Lorsqu’une imputation explicite est demandée, elle intervient avant la discrétisation. Utiliser `study.binning_inputs(validation)` pour reproduire exactement cette étape. Omettre l’imputation des champs dont les valeurs manquantes doivent garder leur propre classe.

`ps.starter_notebook(..., parameter="pd", discretization=policy)` ajoute les tableaux de référence, les graphiques, les contrôles hors développement, la contribution au PSI et l’export JSON. Pour les pertes et expositions, restreindre le développement aux défauts éligibles, aux dossiers clôturés selon la définition de LGD et aux engagements disposant d’une marge de tirage suffisante pour le CCF. Une période consultée pour réviser les classes devient une période de développement. Réserver une autre période pour la validation finale.
