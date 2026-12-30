# Risque de crédit

[Notebook complet](../notebooks/16_credit_risk.ipynb) · [Rapport interactif](../reports/Polystat_Credit.html) · [Script de reproduction](../examples/credit_risk.py)

Le module `polystat.credit` estime le risque de contrats sains à un horizon commun.
On peut aussi importer les fonctions directement depuis `polystat`. Les colonnes
d’entrée sont configurables. Utiliser des taux en décimales et une monnaie commune.

## Discrétisation et références

Les nouveaux ajustements PD, LGD, CCF et EAD discrétisent par défaut les prédicteurs de chaque composante.
Le [guide de discrétisation](DISCRETISATION.md) décrit les seuils protégés, le codage, les références
manuelles et l’évaluation hors période. Le [notebook 25](../notebooks/25_discretisation_credit.ipynb)
illustre les quatre paramètres. Dans un portefeuille ajusté, consulter par exemple
`model.models_["lgd"].discretizer_.reference_table_`.

## Première analyse

```python
import polystat as ps

data = ps.credit_risk_demo()
train = data[data.year < 2022]
cal = data[data.year == 2022]
test = data[data.year == 2023]
features = {"pd": ["segment", "usage", "overdue"],
            "lgd": ["coverage", "overdue"], "ccf": ["usage", "overdue"]}
model = ps.CreditRiskModel(
    features, default_col="default", lgd_col="lgd", ead_col="ead",
    drawn_col="drawn", limit_col="limit",
    lgd_model=ps.LGDModel("fractional"), ccf_model=ps.CCFModel("fractional"),
).fit(train).calibrate_pd(cal)
pred = model.predict(test)
errors = model.evaluate(test)
print(model.counts_)
print(errors)
print(pred.head())
print(pred.el.sum())
```

La sortie conserve l’index des contrats. Elle contient `pd`, `lgd`, `ccf`, `ead` et
`el`. Une liste unique de variables peut remplacer le dictionnaire par composante.
Les colonnes de résultat ne sont pas nécessaires pour prédire. Vérifier que les
variables explicatives étaient disponibles au jour de référence. Ne pas utiliser
les montants recouvrés, les soldes futurs ou la date de défaut comme prédicteurs.

### Construire les cohortes

`default_target` produit 1 si le défaut est observé après la date de référence
et au plus tard à l’horizon, 0 si le contrat a traversé tout l’horizon sans défaut.
Un dossier déjà en défaut à l’origine ou sans recul suffisant reste manquant.

```python
import pandas as pd
import polystat as ps

suivi = pd.DataFrame({
    "origine": ["2022-01-01"] * 3,
    "incident": ["2022-06-02", None, None],
    "dernier_suivi": ["2022-06-02", "2023-01-01", "2022-07-01"],
})
suivi["defaut_12m"] = ps.default_target(
    suivi, reference_col="origine", default_date_col="incident",
    observed_until_col="dernier_suivi", months=12,
)
print(suivi)  # 1, 0, <NA>
```

Choisir une population dont les cohortes sont arrivées à maturité. Garder les
seuls défauts précoces de cohortes récentes introduirait un biais.
Avec `id_col`, `default_rates` refuse les doublons par cohorte. Il distingue la
moyenne simple des taux par période de la fréquence sur toutes les observations.
Pour comparer des années, contrôler la couverture du cycle, les changements
de définition du défaut et les différences de composition.

### Modèles disponibles

| Paramètre | Méthodes | Population de développement |
|---|---|---|
| Probabilité de défaut (PD) | `PDModel("logit")`, `"scorecard"`, `"forest"` | Contrats sains à l’origine, avec cible binaire connue |
| Perte en cas de défaut (LGD) | `LGDModel("forest")`, `"ridge"`, `"fractional"` | Défauts dont la perte finale est mesurée |
| Facteur de conversion (CCF) | `CCFModel("forest")`, `"ridge"`, `"fractional"` | Défauts avec montant disponible suffisant |
| Exposition au défaut (EAD) directe | `EADModel("forest")`, `"ridge"` | Défauts avec exposition mesurée |

Chaque classe accepte `fit(X, y)`, `predict(X)` et `evaluate(X, y)`. Le scorecard
conserve ses points, ses grades et ses diagnostics. `PDModel.calibrate` propose un
décalage de l’ordonnée à l’origine sur les log-odds (`intercept`) ou une
régression isotone (`isotonic`). Réserver une cohorte distincte pour ce recalage
et une autre pour l’évaluation finale. Le code laisse à l’utilisateur le choix des
périodes, des groupes d’emprunteurs et des délais de disponibilité des cibles.

La régression logistique fractionnelle utilise des poids y et 1 − y pour les deux
issues binaires. Elle accepte les bornes 0 et 1 et refuse les cibles hors intervalle.
Les forêts et la régression ridge acceptent des LGD et CCF bruts hors intervalle.
Les prédictions de LGD et d’EAD sont ramenées à zéro si elles sont négatives.
Une cible conditionnelle constante donne une prévision constante.

### Recouvrements et LGD

La LGD brute correspond à la perte économique rapportée à l’exposition au défaut.
Pour des montants déjà actualisés, utiliser `realized_lgd(ead, recoveries, costs)`.
Pour des flux datés, fournir un identifiant unique **par épisode de défaut**.

```python
import pandas as pd
import polystat as ps

dossiers = pd.DataFrame({"ref": [1], "jour": ["2021-01-01"], "encours": [1000.]})
flux = pd.DataFrame({"ref": [1, 1], "date": ["2021-01-01", "2022-01-01"],
                     "recu": [100., 550.], "frais": [10., 0.]})
pertes = ps.workout_lgd(
    dossiers, flux, id_col="ref", default_date_col="jour", ead_col="encours",
    date_col="date", recovery_col="recu", cost_col="frais", discount_rate=.10,
)
assert abs(pertes.loc[1, "lgd"] - .41) < 1e-10
```

Ici, les encaissements actualisés valent 600 et les coûts 10. Les flux sont
positifs dans deux colonnes distinctes. Le taux effectif annuel, commun ou fourni
par une colonne, est une hypothèse explicite. La convention est ACT/365 fixe.
Les gains et pertes au-delà de 100 % restent visibles. Le calcul simplifié ne
traite pas automatiquement les tirages après défaut, les cures, les redéfauts ni
l’affectation des frais indirects. Voir les [orientations de l’ABE, section 6.3.1](https://eba.europa.eu/sites/default/files/documents/10180/2033363/6b062012-45d6-4655-af04-801d26493ed0/Guidelines%20on%20PD%20and%20LGD%20estimation%20%28EBA-GL-2017-16%29.pdf).

Avec `as_of`, le calcul ignore les flux postérieurs à l’arrêté. Une absence de flux
signifie zéro recouvrement observé à cette date. Elle ne suffit pas à déclarer la
perte définitive. Avec `closed_col`, le modèle écarte les dossiers ouverts de
l’apprentissage LGD et suspend l’évaluation de la perte globale si des défauts
restent ouverts. Ce filtrage peut favoriser les résolutions rapides. Mesurer ce
biais avant toute utilisation réelle.

### Conversion, exposition et perte

- `realized_ccf` calcule (EAD observée − tiré) / (limite − tiré). Si le disponible
  est inférieur ou égal à `min_undrawn`, le résultat est manquant et la ligne est
  exclue de l’estimation du CCF. Ce seuil est exprimé en montant.
- `ead_from_ccf` calcule tiré + CCF × max(limite − tiré, 0). Une ligne entièrement
  tirée ou dépassée conserve son solde. Une exposition négative déclenche une erreur.
- Pour modéliser directement le montant, fournir `ead_model=ps.EADModel("ridge")`
  et remplacer la clé `ccf` par `ead` dans les variables du modèle. La sortie
  omet alors le CCF. Voir les [principes d’exposition du Comité de Bâle, CRE32](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/32/inforce/2023-01-01/published/2020-03-27).
- `expected_loss` calcule PD × LGD × EAD par contrat. Le montant du portefeuille
  est la somme de ces produits, conformément à la structure de calcul pour les
  encours sains décrite dans [CRE35, paragraphes 35.2 et 35.3](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/35/inforce/2022-01-01/published/2019-12-15).
  En modélisation statistique, le produit des moyennes conditionnelles peut
  manquer une dépendance résiduelle entre LGD et EAD. Comparer aux pertes réalisées.

## Marges de conservatisme

Le découpage s’inspire des [orientations ABE sur la PD et la LGD, paragraphes 42 à 49](https://eba.europa.eu/sites/default/files/documents/10180/2033363/6b062012-45d6-4655-af04-801d26493ed0/Guidelines%20on%20PD%20and%20LGD%20estimation%20%28EBA-GL-2017-16%29.pdf#page=59).
Les méthodes de calcul ci-dessous sont des choix statistiques de Polystat.
Leur extension au CCF et à l’EAD sert à l’analyse de sensibilité.

| Composante | Traitement dans Polystat |
|---|---|
| Ajustement | Correction signée de biais, présentée séparément de la marge |
| A | Incertitude résiduelle liée aux données et méthodes, fournie par l’utilisateur |
| B | Incertitude liée aux changements de pratiques ou d’environnement, fournie par l’utilisateur |
| C | Incertitude statistique de la moyenne observée, calculée par segment |

```python
# Reprendre cal, test et model du premier exemple. A et B sont fictives.
margins = ps.margin_of_conservatism(
    cal.default, parameter="pd", segments=cal.segment,
    category_a=.001, category_b=.002, confidence=.95,
)
assert margins.status.eq("ok").all()
adjusted = model.predict(test, margins={"pd": test.segment.map(margins.moc_total)})
print(margins[["mean", "moc_a", "moc_b", "moc_c", "moc_total", "estimate"]])
print(adjusted.el.sum())
```

Les valeurs A et B acceptent aussi des dictionnaires indexés par segment.
0,001 représente 10 points de base sur un taux. Pour une EAD directe, les marges
sont des montants. Documenter les anomalies, corrections, justifications, dates de
revue et risques de double comptage. Le défaut de saisie de A ou B vaut zéro
dans le calcul et ne démontre pas l’absence d’incertitude.

Pour une PD avec observations indépendantes, C est l’écart entre la borne
supérieure binomiale exacte unilatérale de Clopper–Pearson et la fréquence.
Cette méthode donne une marge positive même sans défaut observé. Pour les autres
paramètres, ou avec `clusters`, C repose sur le quantile supérieur des moyennes
bootstrap. Les groupes entiers sont tirés avec remise à l’intérieur de chaque
segment. La moyenne reste pondérée par observation. Un bootstrap dégénéré ou
une marge C nulle déclenche `review_zero_c` et laisse `estimate` manquante.

`moc_total` additionne A, B et C. `before_cap` ajoute cette somme à la moyenne
corrigée. La PD finale est plafonnée à 1. Le transfert de la marge à chaque PD
individuelle, comme dans l’exemple, constitue un scénario. L’incertitude de la
moyenne ne couvre pas le réentraînement du modèle, la sélection des variables ni
le risque de changement de régime.

## Contrôles et périmètre

`CreditRiskModel.evaluate` rapporte le biais moyen (prévision moins observation), la MAE,
la RMSE, le R², le D de Somers et la concordance. Le [guide des classes](CLASSES.md)
présente la construction des échelles PD, LGD, CCF et EAD sur une cohorte dédiée,
la séparation entre classes et la comparaison des segments dans chaque classe.
Les métriques de discrimination de la PD demandent les deux classes. Pour la
stabilité, suivre les grades, les cohortes et le PSI avec les outils du scorecard.
Les intervalles de Wilson du graphique de calibration décrivent les fréquences par grade.

`CreditRiskModel` traite un seul horizon. Le [guide à maturité](CREDIT_LIFETIME.md)
présente le calcul mensuel des pertes IFRS 9, les migrations, les scénarios,
la projection des recouvrements incomplets et les calculs prudentiels.
Les hypothèses sont illustratives et nécessitent une validation avant usage réel.
Le [guide climat et ESG](CLIMAT_ESG.md) décrit les chocs appliqués aux paramètres
individuels et aux trajectoires de pertes et de recouvrements.
