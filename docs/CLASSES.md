# Définir et valider les classes de crédit

Ce guide traite des classes de scores après modélisation. Pour construire les intervalles
des variables explicatives et fixer les modalités de référence avant estimation, consulter
le [guide de discrétisation](DISCRETISATION.md).

Le [rapport interactif](../reports/Polystat_ESG.html) et le [notebook 18](../notebooks/18_classes_climat_esg.ipynb)
illustrent la démarche sur six cohortes simulées. Les bornes et seuils de l’exemple ne constituent
aucun minimum prudentiel. L’établissement doit justifier les segments, l’unité d’observation,
la définition du défaut, le délai de maturation et les critères de revue.

## 1. Construire les populations

| Échelle | Critère de classement | Observation de validation | Unité |
|---|---|---|---|
| PD | probabilité individuelle | défaut binaire à horizon commun sur tous les dossiers matures | fraction |
| LGD | sévérité conditionnelle estimée | perte économique rapportée à l’EAD sur défauts clôturés | fraction |
| CCF | facteur de conversion | tirage supplémentaire rapporté au disponible sur défauts éligibles | fraction |
| EAD | exposition directe estimée ou reconstituée par le CCF | exposition effectivement constatée au défaut | devise commune |

Les expositions de petite taille peuvent avoir un CCF extrême. `min_undrawn` agit sur
l’éligibilité des observations de conversion. Un CCF indéfini faute de disponible reste
sans classe. Une ligne entièrement utilisée reste dans le contrôle de l’EAD. Les pertes
ou CCF observés hors de [0, 1] restent visibles. Vérifier les coûts, les cures, le calendrier
des flux et les dépassements avant toute restriction. Étudier l’EAD aussi par produit et
tranche de limite pour distinguer l’effet de taille du comportement de tirage.

Les dossiers ouverts sont signalés par `closed_col`. Comparer les taux de clôture par cohorte
et par profil, puis étudier séparément la sensibilité aux [recouvrements projetés](CREDIT_LIFETIME.md).
Une projection n’est pas une réalisation. Les classes de PD peuvent se définir au niveau
débiteur et les classes de LGD au niveau facilité. Si les unités diffèrent, ajuster les échelles
séparément avec `HomogeneousClasses` après déduplication et rapprochement des clés.

## 2. Séparer les dates

```python
import polystat as ps

data = ps.credit_risk_demo(12000)
m = ps.CreditRiskModel(
    ["overdue", "usage", "coverage", "segment"], default_col="default",
    lgd_col="lgd", ead_col="ead", drawn_col="drawn", limit_col="limit",
    lgd_model=ps.LGDModel("fractional"), ccf_model=ps.CCFModel("fractional"),
)
m.fit(data[data.year < 2021]).calibrate_pd(data[data.year == 2021])
m.fit_classes(data[data.year == 2022], settings={"pd": {"min_events": 8}})
test = data[data.year == 2023]
print(m.predict_classes(test.drop(columns=["default", "lgd", "ead"])).head())
print(m.classes_["lgd"].reference_)
print(m.classes_["lgd"].merges_)
checks = m.validate_classes(test, subgroup_cols=["segment"],
    tolerances={"pd": .05, "lgd": .10, "ead": 5000., "ccf": .10})
print(checks["lgd"].within)
print(checks["lgd"].subgroups)
ps.class_validation_plot(checks["lgd"]).show()
```

En production, chaque échantillon de calibration doit être intégralement observable au moment
de son utilisation. Insérer le délai de maturation nécessaire entre les cohortes. Conserver une
dernière période indépendante si la première validation sert à modifier les classes. Chaque
nouvel entraînement ou recalage de la PD invalide les échelles du modèle combiné.

## 3. Comprendre les bornes

1. Partir de quantiles de la prédiction, avec au plus `prebins=40` intervalles. Les valeurs
   égales restent ensemble. La borne inférieure d’une classe est incluse, la supérieure exclue.
2. Fusionner d’abord les voisins qui permettent de corriger un manque d’observations
   (`min_size=30`) ou de défauts PD (`min_events=0` par défaut). Puis traiter les moyennes
   décroissantes ou égales, les écarts inférieurs à `min_gap` et le dépassement de `max_classes=7`.
3. Parmi les couples admissibles, minimiser à chaque étape la hausse de la somme des carrés
   des écarts internes, égale à `n1 × n2 / (n1 + n2) × (m1 − m2)²`. Cette recherche locale
   est explicable et ne garantit aucun optimum global. `merges_` garde la raison de chaque fusion.
4. Figer les bornes et les moyennes empiriques de calibration. `transform` renvoie les classes,
   `predict` de l’échelle renvoie leurs moyennes. `CreditRiskModel.predict` conserve les
   estimations individuelles. Les classes ne remplacent ni les marges ni la calibration TTC.

Une classe unique peut résulter de données peu informatives. Elle ne fournit aucune
séparation. Un support insuffisant même pour une classe provoque une erreur. Les échelles
acceptent aussi les prédictions d’un modèle extérieur.

```python
resolved = test[test.default == 1]
pred = m.predict(resolved)
scale = m.classes_["lgd"]
print(scale.transform(pred.lgd).value_counts())
print(ps.credit_metrics(resolved.lgd, pred.lgd, weights=resolved.ead))
print(ps.somers_interval(resolved.lgd, pred.lgd, n_resamples=500))
```

## 4. Lire les résultats indépendants

| Sortie | Lecture et décision |
|---|---|
| `classes` | Effectifs, proportions, défauts, dispersion, niveau prévu, moyenne de calibration et moyenne réalisée. Le biais de classe vaut calibration moins réalisation. Examiner les classes vides et `low_support`. |
| `adjacent` | Écart réalisé entre la classe supérieure et la précédente. Un signe négatif signale une inversion. Fisher bilatéral pour la PD, Mann–Whitney bilatéral pour les autres paramètres. |
| `within` | Kruskal–Wallis sur les réalisations par facteur dans chaque classe. Au moins deux modalités et `min_group=5` observations par modalité. Les valeurs de facteur manquantes forment une modalité. |
| `subgroups` | Effectif par modalité et écart de sa moyenne à celle de la classe. Examiner en priorité les facteurs préspécifiés comme le secteur, la garantie, la géographie et le produit. |
| `summary` | PSI avec pseudo-effectif 0,5 de chaque côté, HHI des parts, part maximale, classes vides, inversions, part de variance expliquée η² et D de Somers avant et après regroupement. |

Les valeurs `q_value` appliquent Benjamini–Hochberg aux tests calculables, séparément par
paramètre et famille (`adjacent` ou `within`). Les tests de rang portent sur les distributions.
Une petite valeur p ne quantifie pas le coût économique d’un écart. Vérifier aussi les effectifs,
les écarts de moyennes, les pertes en devise et la répétition du phénomène sur d’autres périodes.

**Équivalence pratique.** Spécifier avant la validation une tolérance par paramètre, en
fraction pour les taux et en monnaie pour l’EAD. Les intervalles sont ceux de Wilson pour
la PD et de Student pour les moyennes continues. Pour k modalités d’un facteur dans une
classe, chaque intervalle utilise le niveau `1 − (1 − confiance) / k`. L’écart entre la plus
haute borne supérieure et la plus basse borne inférieure donne une borne conservatrice
`range_upper` de l’étendue des moyennes, sous les hypothèses des intervalles.

- `within_tolerance` indique une borne au plus égale au seuil.
- `observed_excess` indique un écart empirique supérieur au seuil, sans conclure sur sa persistance.
- `inconclusive` signale une précision insuffisante ou une variance continue dégénérée.
- `not_assessed` indique une tolérance absente ou un échantillon inexploitable.

Les intervalles supposent des observations indépendantes. Les approximations sont fragiles sur
des distributions très asymétriques, de petits groupes et des événements rares. Les corrections
ne couvrent pas la sélection des variables ni tous les tests de toutes les périodes. Éviter les
identifiants à forte cardinalité comme facteurs. Un segment sans réalisation admissible pour
un paramètre n’apparaît pas dans le dictionnaire de validation. Contrôler cette absence.

## 5. D de Somers et performance économique

Par défaut, `somers_d(y, p)` mesure D(prédiction | observation). Sur les paires dont les
observations diffèrent, diviser le nombre de concordances moins les discordances par
le nombre de paires comparables. Deux prévisions identiques apportent zéro au numérateur.
Une cible constante rend D indéfini. Le sens inverse se demande avec `condition_on="predicted"`.
Le sens compte particulièrement pour des classes et pour la LGD avec de nombreux zéros.

Les poids des paires valent `w_i × w_j`. Comparer la vue par dossier et la vue pondérée par
l’EAD. Avec une cible binaire, le sens par défaut retrouve `2 × AUC − 1`. La concordance
`(1 + D) / 2` accorde un demi-point aux ex æquo de prédiction. Examiner conjointement
biais, MAE, RMSE et R² hors échantillon. Un classement parfait peut rester mal calibré.

Le bootstrap percentile conserve les prédictions fixes. `clusters=identifiants_debiteurs`
tire des emprunteurs entiers quand plusieurs lignes partagent le même risque. Contrôler
`valid_draws` et `units`. Dans la simulation, 221 défauts donnent D ≈ 0,586 et un intervalle
à 95 % proche de [0,535, 0,639] pour 500 tirages. Ce résultat ne mesure aucune performance
sur un portefeuille réel.

La distinction entre discrimination, homogénéité au sein d’une classe et séparation
entre classes est précisée dans le [manuel de validation IRB de l’EBA](https://www.eba.europa.eu/sites/default/files/document_library/Publications/Reports/2023/1061495/Supervisory%20handbook%20on%20the%20validation%20of%20IRB%20rating%20systems%20revised.pdf#page=28).
La [documentation SciPy de Somers D](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.somersd.html)
précise l’orientation utilisée pour les tests de référence. Les méthodes, limites et seuils
implémentés ici restent des choix de modélisation à valider.
