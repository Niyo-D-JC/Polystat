# Sélection, compétition, revue indépendante et incertitude

[Notebook exécuté](../notebooks/26_revue_scientifique.ipynb) · [Rapport interactif autonome](../reports/Polystat_Revue_Scientifique.html) · [Script de reproduction](../scripts/check_scientific_workflow.py)

Le cas d’étude utilise 3 600 contrats simulés. Les années 2018 à 2021 servent à l’estimation, 2022 à la calibration et 2023 à l’évaluation indépendante. Les sous-périodes sont artificielles. Les nombres de répétitions réduits rendent la démonstration rapide. Pour reproduire le dossier depuis la racine du dépôt avec les dépendances de notebook, exécuter `python scripts/check_scientific_workflow.py`.

## 1. Préparer l’étude

```python
import numpy as np
import pandas as pd
import polystat as ps

d = ps.credit_risk_demo(3600)
d["period"] = 4*(d.year-2018) + np.arange(len(d)) % 4
d = d.sort_values("period", kind="stable").reset_index(drop=True)
train, cal, test = d[d.year<2022], d[d.year==2022], d[d.year==2023]
features = ["usage", "overdue", "coverage", "segment"]
X = train[features+["period"]]
y = train.default
```

Fixer les critères d’acceptation, la population, l’horizon, la date de décision et la date de disponibilité de la cible avant la comparaison. Écarter du développement les résultats encore inconnus à sa date de fin. Une validation utilisée pour modifier une règle rejoint le développement.

Les fonctions qui utilisent `as_frame` peuvent lire les [moteurs de données du projet](DONNEES_VERSIONS.md). La modélisation reste locale, avec un plafond de 250 000 lignes par matérialisation par défaut. Pour éviter un désalignement entre des requêtes, collecter une seule table ordonnée puis séparer prédicteurs, dates et cibles. Les groupes, dates et identifiants sont des rôles structurels. Une date de disponibilité de résultat se déclare avec `available_col`. La disponibilité des prédicteurs se décrit séparément.

## 2. Sélection multicritère

```python
selector = ps.StableFeatureSelector(
    objective="pd", time_col="period", discrimination=True,
    temporal_stability=True, domain_stability=True, multicollinearity=True,
    missing_robustness=True, economic_consistency=True,
    expected_signs={"usage":1, "overdue":1},
    availability={"usage":.99}, costs={"usage":1.5}, max_cost=5,
    feature_groups={"usage":"comportement","overdue":"comportement"},
    scenarios=[ps.StressScenario("mesure","marginal",columns=("usage",))],
    strength=.01, max_psi=.5, min_relative_gain=.01, bootstrap=500, block_size=2,
)
with ps.progress():
    selector.fit(X, y)
print(selector.summary())
print(selector.audit_)
print(selector.pairs_)
print(selector.fold_details_)
selector.plot().show()
X_test = selector.transform(test[features])
```

Les objectifs sont `pd` et `binary` pour une cible 0/1, puis `lgd`, `ccf`, `ead`, `continuous` et `regression` pour les quantités. Pour les pertes et expositions, constituer d’abord la population éligible. Écarter les facteurs interdits et les variables sensibles destinées aux contrôles. Le sélecteur conserve les champs bruts et leur ordre pour la prochaine étape.

| Élément | Définition et interprétation |
|---|---|
| `leakage_audit` | Détecte une copie, un recodage bijectif à faible cardinalité, une relation affine exacte ou un masque de valeurs absentes reproduisant une cible binaire. Les contrôles sont indépendants des noms. Ils ne détectent pas toutes les informations futures. |
| Disponibilité et coût | `availability` accepte une fraction opérationnelle ou le nom d’une colonne de date dans le sélecteur. Avec les dates, toute réception après décision exclut la variable. Une date absente réduit la disponibilité. Le coût maximal s’applique à chaque prédicteur. |
| IV et information mutuelle | Calcul empirique sur dix quantiles au plus, modalités fréquentes et valeurs absentes. L’IV binaire ajoute 0,5 par cellule. L’information mutuelle est exprimée en nats. Pour une cible continue, elle dépend de la discrétisation marginale de la cible. |
| Dépendances | Pearson et Spearman sur les mesures numériques. L’information mutuelle ajustée étudie les dépendances non linéaires entre prédicteurs regroupés. Le VIF numérique utilise les autres variables numériques après remplacement par la médiane. Une dépendance linéaire exacte donne un VIF infini. |
| Régularisation | Descente proximale accélérée sur log-vraisemblance négative moyenne ou demi-erreur quadratique. Variables standardisées, cible continue centrée et réduite. Les colonnes Lasso, Elastic Net à 70 % de pénalité L1 et Group Lasso donnent la norme des coefficients associés à chaque variable. Le Group Lasso pénalise chaque bloc par sa norme multipliée par la racine de sa taille. Le solveur effectue au plus 180 itérations. |
| Boruta | Variante groupée de [Boruta](https://www.jstatsoft.org/article/view/v036i11). Des permutations séparées du train et du pli tenu à part fournissent au moins cinq variables artificielles. Une forêt réestimée par tour compare les variations de perte par permutation au meilleur témoin. Tests binomiaux bilatéraux par deux queues séparées, correction de Benjamini–Hochberg par queue et seuil 0,05 divisé par le nombre de tours. Les plis se chevauchent. Ces votes sont exploratoires. |
| `conditional_gain` | Variation de Brier ou de MSE après retrait de tout le bloc d’une variable et réestimation logistique ou Ridge. Un gain positif indique une dégradation après retrait. Le diagnostic reste lié à ce modèle auxiliaire. |
| `permutation`, `outage`, `stress_*` | Variation de perte sur les plis selon la permutation, la panne complète et les scénarios. Le choc est appliqué isolément à chaque champ. Un changement de composition modifie également les lignes évaluées. Les effets ne sont pas additifs. |
| Stabilité | PSI maximal des périodes par rapport à la première et de chaque domaine par rapport aux autres. Une seule population donne un diagnostic indisponible. `domain_col` impose aussi une validation hors domaine. |
| Signes et effets | Réestimation des coefficients et des effets marginaux sur chaque tirage. En logit, l’effet numérique est la pente en unité initiale multipliée par la moyenne de p(1−p). Pour un indicateur numérique, cette dérivée reste une approximation locale. Les signes nominaux restent vides. |
| Fréquence | `bootstrap_` mesure les sélections Elastic Net. `selection_uncertainty` réestime toutes les règles du sélecteur, y compris les validations et le bootstrap interne si activé. |

La conception numérique sépare une mesure et son indicateur d’absence. Les catégories ont jusqu’à 30 indicatrices de modalités fréquentes et un indicateur d’absence. Une modalité inconnue a toutes les indicatrices de modalités à zéro. Les comparaisons par paire et les réestimations par retrait deviennent coûteuses sur les grandes dimensions.

**Comment lire la décision.** Les variables bloquées, constantes ou trop coûteuses sont exclues avant les modèles auxiliaires. Les autres sont examinées par gain conditionnel décroissant, puis par permutation et coût. Une variable redondante avec une variable déjà retenue rejoint la revue. Les seuils de départ sont 0,90 de redondance, 0,25 de PSI, 50 % de fréquence et 90 % de disponibilité renseignée. Un signe économique demandé doit correspondre à la moyenne et être stable dans au moins 80 % des tirages. Les tests de gain et de fréquence tiennent compte de la confirmation Boruta. Le seuil facultatif `max_stress_increase` s’exprime en différence absolue de perte quadratique. Les autres mesures restent visibles pour l’analyste. Le résumé qualifie le gain relatif de modéré dès 1 % et de fort dès 10 %. Ces valeurs sont des conventions d’analyse.

Dans l’exemple, `min_relative_gain=.01` envoie en revue toute variable dont le retrait dégrade la perte de moins de 1 %. Cette exigence est facultative. Un champ absent du dictionnaire des signes ou une date non fournie ne constitue aucune preuve de cohérence ou de disponibilité. Si aucune variable ne satisfait la politique, inspecter les motifs de revue. Les sorties ne réintroduisent jamais automatiquement les variables rejetées.

## 3. Compétition et validation imbriquée

```python
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

rule = ps.StableFeatureSelector(folds=2, bootstrap=8, boruta_rounds=0,
                                max_psi=1., strength=.01)
study = ps.AutoCompetition(
    "default", features=features, time_col="period", folds=3,
    selector=rule, selection="pareto", repeats=1,
    pareto_weights={"clean":1,"worst":.65,"dispersion":.25,"complexity":.15},
    models={"Taux":DummyClassifier(strategy="prior"),"Logit":LogisticRegression()},
).fit(train, deployment=cal[features])
print(study.decision())
print(study.diagnostics_)
print(study.frontier_)
print(study.fold_selection_)
study.plot_frontier().show()
```

Le diagnostic porte sur le premier bloc d’apprentissage. Il mesure notamment les dimensions, extrêmes hors de trois écarts interquartiles, répétitions, conflits d’étiquettes sur lignes identiques, déséquilibre, censure, répétitions par individu, emboîtement des groupes dans les domaines et autocorrélation des moyennes temporelles. Des étiquettes divergentes peuvent être légitimes. `deployment_shift_` compare les variables d’une population fournie au développement. Seule l’option `adapt=True` utilise cette population pour la pondération.

La sélection du schéma examine les proxys sur le premier bloc. Une copie directe bloque la compétition. Les proxys automatiques sont exclus. Un champ affine explicitement désigné émet un avertissement. Les nouvelles études générées contrôlent aussi les proxys dans chaque pli de développement. Vérifier les dates réelles en complément.

Le sélecteur optionnel est cloné dans chaque pli, avant l’imputation du modèle candidat. Le jeu final est réestimé sur le développement entier. Utiliser des rôles identiques et suffisamment de dates, groupes et événements pour les plis internes. Éviter les configurations d’imputation ou de discrétisation qui exigent un champ susceptible de disparaître. Les scénarios perturbent les données brutes. Les critères de sélection utilisent les prédictions hors pli.

`selection="objective"` préserve le [classement habituel](VALIDATION.md). En mode Pareto, une stratégie en domine une autre si elle est au moins aussi bonne partout et meilleure sur au moins un critère actif. Les scores propres, stressés, défavorables et l’interprétabilité sont maximisés. Les autres critères sont minimisés.

- `uncertainty` approxime l’erreur standard conditionnelle aux prédictions hors pli. Les influences de perte sont centrées par pli et pondérées pour donner le même poids aux plis. Elles sont regroupées par individu ou, à défaut, par date si disponible. La RMSE est linéarisée. En survie ou si un pli comporte une seule unité de regroupement, la mesure utilise l’erreur standard descriptive entre plis. Des plis partageant l’apprentissage, la dépendance temporelle et les effets de réestimation limitent cette approximation.
- `complexity` compte les coefficients actifs ou les nœuds, avec le nombre d’entrées comme approximation pour les modèles inconnus. L’interprétabilité est un indice heuristique par famille, de 0,25 pour les ensembles d’arbres à 1 pour les modèles linéaires et les références constantes.
- `seconds` mesure le temps moyen d’ajustement du candidat, hors sélection commune et prédiction. Pour une décision reproductible, omettre ce critère du dictionnaire explicite.
- Le regret est l’écart au meilleur, divisé par l’étendue observée et multiplié par le poids. Une étendue nulle produit un regret nul. Le compromis minimise le regret maximal puis le regret moyen parmi les solutions non dominées. `leaderboard_` reste trié par l’objectif historique. Lire `champion_` pour connaître le choix effectif.

`nested_evaluate` répète tout le choix dans chaque échantillon externe. Prévoir suffisamment de périodes pour chaque niveau et suffisamment de domaines pour les exclusions successives. Les 16 périodes de développement de l’exemple sont trop courtes pour imbriquer trois niveaux de découpage avec les réglages ci-dessus. L’exemple suivant mesure la sélection de modèles sur les variables fixées à l’avance. En adaptation transductive, les prédicteurs du lot externe servent à la pondération. Réserver une population finale indépendante pour toute conclusion.

```python
comparison = ps.AutoCompetition("default", features=features, time_col="period", folds=2,
    selection="pareto", pareto_weights={"clean":1,"worst":.5},
    models={"Taux":DummyClassifier(strategy="prior"),"Logit":LogisticRegression()})
print(comparison.nested_evaluate(train, outer_folds=3))
```

## 4. Revue indépendante d’un modèle existant

```python
cols = ["usage","overdue","coverage"]
external = LogisticRegression().fit(train[cols],train.default)
review = ps.IndependentValidation(parameter="pd", observed="default", predicted="score",
    period="period", segment="segment", features=cols)
result = review.run(test, model=external, reference=cal, n_resamples=100,
    design={"purpose":"PD annuelle simulée","method":"Logit",
            "assumptions":"Effets linéaires sur les log-cotes","limitations":"Données simulées"},
    protected=["segment"], decision_threshold=.12, max_break=.04,
    benchmarks={"Compétition":pd.Series(study.predict(test),index=test.index)},
    scenarios=[ps.StressScenario("Choc","marginal",columns=("usage",))])
print(result.findings())
print(result.tables["Plan de remédiation"])
```

Une colonne de scores existants suffit pour la revue statistique. Un modèle figé ou une fonction des seules covariables permet de reproduire les prédictions sous perturbation. Les estimateurs binaires doivent identifier la classe 1 dans `classes_`. Pour un autre format, fournir une fonction qui retourne un vecteur de probabilités dans l’ordre des lignes. Un chemin joblib local nécessite `trusted=True` après vérification de la provenance. Consulter les [précautions de persistance de scikit-learn](https://scikit-learn.org/stable/model_persistence.html).

- **Données et conception.** Les profils, doublons, limites `ranges`, dates, recouvrements d’identifiants et champs de justification alimentent le contrôle. La revue vérifie la présence des éléments de conception. La pertinence méthodologique requiert une lecture humaine.
- **Discrimination et calibration.** AUC, Gini, KS absolu, D de Somers et Brier pondérés. L’intercept et la pente sont estimés conjointement sur les log-cotes bornées numériquement. Leurs valeurs idéales sont 0 et 1. Les scores constants ou séparant parfaitement les classes donnent des coefficients indéterminés. Inspecter le nombre de tirages valides.
- **Stabilité.** Utiliser une référence chronologiquement antérieure pour le PSI et la dérive conditionnelle. Les ruptures comparent le biais moyen avant et après chaque fin de période. L’écart maximal est un signal exploratoire.
- **Équité.** Les écarts de biais et d’erreur absolue, ainsi que les taux de vrais et faux positifs en classification, sont calculés par groupe. Les écarts comparent maximum et minimum parmi les groupes mesurables. Vérifier les dénominateurs avant de conclure.
- **Sensibilité.** `variants` accepte des modèles déjà ajustés avec d’autres hypothèses ou hyperparamètres. `benchmarks` accepte les mêmes entrées ou des colonnes de scores. La moyenne de la référence est ajoutée quand sa cible est connue. La variation de MSE est calculée sur les mêmes observations. Le modèle examiné reste figé.
- **Implémentation.** `implementations={"SQL": scores_sql}` avec `id_col` aligne une table contenant les clés et le champ prévu. Les clés doivent être uniques et exhaustives. `tolerance` contrôle l’écart absolu.
- **Suivi.** `actions` associe à chaque contrôle en anomalie un responsable, une échéance, une preuve et un état. La clôture `clos` exige une preuve et un responsable. Conserver les rapports successifs avec le [registre des travaux](DONNEES_VERSIONS.md).

## 5. Quantifier l’incertitude

| Fonction | Ce qui varie | Ce qui reste fixe |
|---|---|---|
| `bootstrap_interval` | Lignes, individus ou blocs de dates | Prédictions fournies |
| `refit_uncertainty` | Toutes les étapes d’un estimateur clonable | Population à prédire |
| `selection_uncertainty` | Décision complète sur chaque nouvel apprentissage | Règles et seuils du sélecteur |
| `binning_uncertainty` | Partitions réestimées, WoE et IV | Rangs comparables et valeurs d’ancrage |
| `scenario_uncertainty` | Lignes conjointes de paramètres équiprobables | Fonction d’évaluation |
| `credit_uncertainty` | PD, LGD et EAD directe ou via CCF, avec choc facultatif | Portefeuille évalué |

Utiliser `clusters` pour garder tous les contrats d’une personne, ou `periods` et `block_size` pour des blocs mobiles de dates distinctes. Sans `periods`, la longueur de bloc s’exprime en lignes déjà ordonnées. Les deux plans sont exclusifs. Les intervalles percentiles sont marginaux. Une fréquence proche de 1 sur des tirages très dépendants mérite une validation indépendante.

```python
bins = ps.binning_uncertainty(ps.Discretizer(max_bins=4), train[["usage","overdue"]], y,
                              n_resamples=100, periods=train.period, block_size=2)
print(bins.summary)
print(bins.failures)
```

Comparer une coupure uniquement lorsque le nombre de seuils correspond. Pour le WoE, retrouver à chaque tirage la classe contenant un représentant observé du groupe initial. L’IV est recalculé sur toute la partition. Le nombre de tirages valides et les motifs d’échec permettent de repérer des contraintes irréalisables.

Le bootstrap conjoint de crédit réestime les composantes sur les mêmes contrats puis additionne les produits PD × LGD × EAD par contrat. Le scénario peut modifier ces trois colonnes. La colonne `estimate` décrit l’estimation centrale sans choc. La distribution résultante mesure l’incertitude de la perte attendue sous les hypothèses choisies. Elle ne simule pas les défauts réalisés, les dépendances de défaut ou les pertes extrêmes du portefeuille.

### Imputation et modèles probabilistes

- `MultipleImputer` crée des tables numériques par régressions bayésiennes en chaîne avec tirage postérieur. Le résultat est une liste à analyser séparément. Prévoir un modèle de valeurs manquantes adapté et définir les bornes. Les imputations issues du même appel sont distinctes et reproductibles.
- `pool_imputations` combine des estimations et leurs **variances** intra-imputation selon les [règles de Rubin](https://amices.org/mice/reference/pool.scalar.html). Le total vaut la moyenne des variances internes plus (1 + 1/m) fois la variance entre imputations. L’intervalle utilise les degrés de liberté de grand échantillon. La fonction combine chaque colonne séparément.
- `QuantileRegression` ajuste des régressions linéaires quantiles pénalisées. `predict_quantiles` ordonne les quantiles croisés ligne par ligne et conserve leur nombre dans `attrs["crossings"]`. Utiliser `rearrange=False` pour examiner les valeurs brutes.
- `BayesianRegression` estime une régression gaussienne de type Bayes empirique. `covariance_` décrit la covariance postérieure des pentes. `interval(predictive=False)` exclut la variance résiduelle. Les hyperparamètres et la moyenne d’apprentissage sont traités comme fixes.

### Intervalles conformes

`ConditionalConformal` estime un quantile corrigé pour chaque segment fixé avant calibration. La [prédiction conforme](https://arxiv.org/abs/2107.07511) par groupe suppose des observations échangeables dans chaque groupe. Par défaut, une population inconnue ou insuffisante provoque une erreur. `fallback="global"` indique chaque repli et abandonne la garantie spécifique à ce groupe. Mesurer la couverture et la largeur sur une période indépendante avec `evaluate`.

`AdaptiveConformal` utilise une fenêtre glissante avec une mise à jour inspirée de [Gibbs et Candès](https://arxiv.org/abs/2106.00170). Enregistrer le rayon émis avec chaque prévision puis appeler `update(y, p, radius=rayon_initial)` une seule fois après maturation. Une erreur élargit les prochains intervalles. Aux limites, les ensembles possibles peuvent devenir vides ou couvrir toutes les valeurs. Surveiller la couverture observée, la largeur et la fréquence de ces cas. Aucune couverture conditionnelle ponctuelle n’est garantie sous rupture arbitraire.
