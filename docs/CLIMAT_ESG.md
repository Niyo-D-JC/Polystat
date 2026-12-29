# Climat et ESG dans Polystat

[Rapport autonome](../reports/Polystat_ESG.html) · [Exemple reproductible](../examples/climate_esg.py) · [Notebook 18](../notebooks/18_classes_climat_esg.ipynb)

Le module `polystat.esg` traite les publications, les indicateurs, l’empreinte des entreprises,
les dommages physiques et les coûts de transition. Il produit un scénario `ClimateStress`
par horizon. Les quatre métiers consomment les mêmes effets, avec des clés d’émetteur
explicites. Toutes les fonctions sont également accessibles par `import polystat as ps`.

**Périmètre.** Les données, sensibilités et seuils de la démonstration sont fictifs. L’exercice
étudie des risques financiers sous hypothèses. Il ne valide ni une provision IFRS 9, ni une
exigence de capital, ni un alignement taxonomique. Il ne classe aucun produit au titre de
la SFDR et ne délivre aucun conseil d’investissement. Aucun flux ESG propriétaire, géocodage
ou modèle climatique externe n’est embarqué.

## 1. Partir d’un inventaire daté

Conserver la contrepartie juridique, le groupe consolidé, l’instrument, la facilité et le site
dans des référentiels reliés et datés. Rapprocher les instruments de l’émetteur avant les
calculs par entreprise. Distinguer une facilité tirée de la valeur de marché d’une action
et choisir le montant pertinent pour chaque usage. Une jointure sur le nom commercial
peut créer des doublons ou perdre des filiales.

```python
import pandas as pd
import polystat as ps

book = pd.Series({"A": 1_000_000, "B": 500_000, "C": 250_000}, name="exposure")
raw = pd.DataFrame({
    "lei": ["A", "B", "A"], "period": ["2024-12-31"] * 3,
    "released": ["2025-03-10", "2025-04-15", "2025-11-30"],
    "source": ["rapport v1", "estimation v1", "révision v2"],
    "sales": [50e6, 20e6, 51e6], "evic": [90e6, 35e6, 92e6],
    "s1": [5000., 250., 5200.], "s2": [1000., 100., 1100.],
    "s3": [9000., None, 9200.], "injury": [2., 4., 2.],
    "independent": [.7, .8, .7], "severity": [0., 3., 0.],
})
point = ps.esg_snapshot(raw, id_col="lei", period_col="period", published_col="released",
                        as_of="2025-06-30", max_age_days=365)
print(ps.esg_coverage(book, point, ["s1", "s2", "s3"]))
positions = book.rename_axis("lei").to_frame().join(point.loc[~point.stale])
fp = ps.carbon_footprint(positions.reset_index(), id_col="lei", exposure_col="exposure",
    revenue_col="sales", value_col="evic", scope1_col="s1", scope2_col="s2", scope3_col="s3")
print(fp.summary)
```

Le filtre utilise un instant UTC inclusif. Une date sans heure vaut minuit. Il sélectionne la
dernière période publiée, puis sa dernière révision disponible à cette date. Une publication
postérieure reste inconnue. `age_days` se mesure depuis la fin de période et `stale` signale
le dépassement du seuil configuré. L’utilisateur choisit comment traiter ces lignes.

La réconciliation `esg_coverage` distingue quatre montants exclusifs par indicateur. Dans
l’exemple, C est absent des publications et B ne renseigne pas le scope 3. La couverture du
scope 3 vaut 1 000 000 / 1 750 000, soit 57,14 %. En partant uniquement des publications,
on perdrait l’exposition de C au dénominateur. Produire le rapprochement aussi par secteur,
zone et famille d’actifs. Conserver les sources, dates de change, unités, périmètres et proxies.

## 2. Séparer émissions, intensité, qualité et controverses

- `emissions_12` additionne les scopes 1 et 2 en tCO₂e. Documenter la convention du scope 2.
  `emissions_3` est isolé en raison du périmètre et des doubles comptes possibles entre entreprises.
- `intensity_12` et `intensity_3` divisent les émissions par le chiffre d’affaires en millions
  d’unités monétaires. La WACI pondère les intensités par les encours couverts, renormalisés.
  Lire ensemble `waci_12` et `waci_coverage_12`. Ne jamais présenter la moyenne couverte
  comme représentative du portefeuille entier sans analyser les absences.
- Le facteur d’attribution est le montant détenu ou financé divisé par la valeur d’entreprise
  pertinente. `financed_12` et `financed_3` multiplient ce facteur par les émissions. Le
  dénominateur dépend de l’actif, par exemple EVIC pour une entreprise cotée ou somme des
  dettes et capitaux propres selon le cas non coté. Vérifier la méthodologie applicable dans
  [PCAF Part A, troisième édition](https://carbonaccountingfinancials.com/files/standard-launch-2025/PCAF-PartA-2025-V3-15012026.pdf#page=58).
  Pour l’intensité carbone, consulter aussi la [synthèse sectorielle du TPT](https://www.ifrs.org/content/dam/ifrs/knowledge-hub/resources/tpt/sector-summary-apr-2024.pdf#page=35).
- Les montants des positions longues sont consolidés par entreprise dans une même devise.
  Le calcul refuse une attribution supérieure à 100 %. Un dénominateur nul laisse le
  résultat manquant. Les couvertures de l’intensité et de l’attribution sont indépendantes.
  `group_col` fournit la ventilation et `quality_col` accepte une qualité fournie de 1 à 5
  avec sa couverture. Aucune qualité n’est déduite automatiquement du montant.
- Pour les souverains, l’immobilier, le financement de projet, les fonds, les dérivés ou les
  positions courtes, définir et valider d’autres règles d’attribution avant agrégation.

```python
positions["intensity"] = fp.detail.intensity_12
scores = ps.esg_scores(positions, [
    ps.ESGIndicator("intensity", "E", bad=300, good=0),
    ps.ESGIndicator("injury", "S", bad=10, good=0),
    ps.ESGIndicator("independent", "G", bad=0, good=1),
], pillar_weights={"E": 4, "S": 3, "G": 3},
   controversy_col="severity", exclusion_at=3)
print(scores)
```

Chaque indicateur est interpolé de 0 à 100 entre ses repères défavorable et favorable,
avec saturation aux bornes. Le sens peut être décroissant. Les poids sont normalisés
au sein du pilier, puis entre piliers. `min_coverage=1` exige par défaut tous les indicateurs.
Si le seuil est abaissé, les indicateurs présents sont repondérés et la couverture initiale
reste consultable. Un pilier indisponible rend le total indisponible. Une gravité manquante
laisse `excluded` indéterminé. La règle d’exclusion est indépendante de la moyenne ESG.

Pour une utilisation réelle, fixer les rubriques par secteur, vérifier leurs dénominateurs et
comparer des données de même périmètre. Exemples possibles, stress hydrique et énergie pour E,
fréquence des accidents par heures travaillées et droits sociaux pour S, indépendance du
conseil et incidents de contrôle pour G. Séparer performance de durabilité et vulnérabilité
financière. Un faible score ne détermine directement aucune PD.

## 3. Estimer les pertes physiques

`damage_curve` interpole une courbe de vulnérabilité monotone à partir d’intensités
calibrées pour le péril, la construction et le lieu. Une hauteur d’eau en mètres et un taux
de dommage sont deux grandeurs distinctes. Les intensités hors domaine sont refusées.

```python
sites = pd.DataFrame({"owner": ["A", "B"], "site": ["L1", "L2"], "peril": ["crue"]*2,
                      "value": [10e6, 6e6], "prob": [.05, .02], "depth": [1., .5],
                      "adaptation": [.1, .2], "insured": [.8, .5], "deductible": 50000,
                      "cap": 800000})
def annual_loss(depth_multiplier):
    damage = ps.damage_curve(sites.depth*depth_multiplier, [0, .5, 1, 2], [0, .05, .2, .5])
    result = ps.physical_risk(sites.assign(damage=damage), id_col="owner", site_col="site",
        hazard_col="peril", value_col="value", probability_col="prob", damage_col="damage",
        adaptation_col="adaptation", insured_col="insured", deductible_col="deductible",
        limit_col="cap")
    return result.groupby("issuer").net_aal.sum()

baseline = annual_loss(1.)
adverse = annual_loss(1.5)
print(ps.exceedance_aal([0, .01, .1, 1], [1e6, 500000, 0, 0]))
```

`physical_risk` suppose un événement annuel de probabilité p et un dommage conditionnel
fixe par site et péril. La perte brute égale valeur de remplacement × fraction de dommage.
L’adaptation réduit le dommage avant application de la franchise, de la quote-part assurée
puis du plafond par sinistre. Multiplier chaque composante par p pour réconcilier
`gross_aal = avoided_aal + insured_aal + net_aal`. Additionner uniquement des pertes
économiques distinctes. Les franchises agrégées, la dépendance spatiale, les sinistres
multiples et la défaillance de l’assureur exigent un modèle de portefeuille supplémentaire.

**Plusieurs périodes de retour pour un même péril.** Un événement centennal est inclus
dans le dépassement décennal. Ne pas additionner leurs probabilités. `exceedance_aal`
intègre par trapèzes la perte annuelle agrégée en fonction de sa probabilité de dépassement.
Fournir les deux extrémités, y compris les hypothèses de queue, et des pertes non croissantes.
L’exemple donne 30 000 unités monétaires par an. Présenter des variantes de la perte extrême.
Pour un effet chronique, comme la perte de productivité liée à la chaleur, fournir le coût
annuel supplémentaire séparément.

## 4. Construire un scénario commun

```python
# Périmètre volontairement limité aux deux entreprises documentées.
scenario_data = point.assign(aal=adverse, ref=baseline, reduction=[.2, .1],
                             passed=[.3, .5], annual_cost=[60000., 15000.],
                             workforce=[20000., 0.], controls=[0., 10000.])
sens = ps.ClimateSensitivity(pd_log_odds=6., lgd=1., ccf=.8, log_ead=.4,
    log_recovery=1.5, log_spot=3., spread_bps=1200., volatility=.4)
shock = ps.climate_stress(scenario_data.reset_index(), name="Transition et crues",
    horizon_year=2030, source="Hypothèses illustratives v1", sensitivity=sens,
    id_col="lei", revenue_col="sales", emissions_col="s1", base_price=50., carbon_price=130.,
    abatement_col="reduction", pass_through_col="passed", transition_cost_col="annual_cost",
    physical_col="aal", base_physical_col="ref", social_cost_col="workforce",
    governance_cost_col="controls")
print(shock.effects)
```

`emissions_col` désigne les tonnes de l’entreprise exposées au prix du carbone après prise
en compte du périmètre couvert. Exclure les émissions déjà imputées à un fournisseur ou à
un coût d’électricité modélisé séparément. Les deux prix sont en devise par tonne. Le calcul
retient un même taux de répercussion sur la variation du coût.

- Surcoût carbone = tonnes × [(1 − réduction) × prix du scénario − prix de référence] × (1 − répercussion).
- Transition = surcoût carbone + autres coûts annuels nets de transition, dont investissement annualisé.
- Physique = perte annuelle nette du scénario − perte annuelle nette de référence + coût chronique incrémental.
- `net_cost` = transition + physique + coûts sociaux + coûts de gouvernance. `carbon` est une composante de `transition`.
- `cost_ratio` = coût net annuel / chiffre d’affaires positif de référence. Une économie a un signe négatif.

Les prix et coefficients peuvent être des scalaires ou des noms de colonnes par émetteur.
Un canal omis vaut zéro. Une valeur manquante dans un canal activé ou un émetteur sans
scénario provoque une erreur. Versionner ensemble les données brutes, hypothèses de transmission,
courbes et sensibilités. Les coûts sociaux et de gouvernance sont des hypothèses monétisées
distinctes, par exemple baisse de production et mise en conformité. Déduire les coûts déjà
intégrés au scénario macroéconomique ou aux projections centrales.

### Sensibilités financières

Pour `x = cost_ratio`, les coefficients portent sur une unité entière de x. Une hausse
d’un point de pourcentage de x représente 0,01. Les valeurs par défaut désactivent la
transmission. Avec une sensibilité de spread de 1 200, x = 0,01 donne 12 points de base.

| Paramètre | Traitement |
|---|---|
| `pd_log_odds` | Ajouter βx au logit de la PD. Les probabilités structurelles 0 et 1 restent inchangées. |
| `lgd` et `ccf` | Ajouter βx au taux. Plancher de LGD à zéro, aucun plafond automatique. Contrôler les dépassements selon le modèle. |
| `log_ead` | Multiplier l’EAD directe par exp(βx). La branche CCF reconstitue le tirage sur le disponible et n’applique pas ce multiplicateur. |
| `log_recovery` | Multiplier les recettes nettes positives du stage 3 par exp(−βx). Les flux négatifs restent inchangés. |
| `log_spot` | Multiplier le cours par exp(−βx). |
| `spread_bps` et `volatility` | Ajouter βx au spread en points de base ou à la volatilité annuelle en décimal. |

Calibrer les sensibilités sur des données historiques ou des études sectorielles documentées,
avec scénarios alternatifs et validation indépendante. Une transformation linéaire en coût sur
chiffre d’affaires ne décrit pas la dynamique des marges, les covenants, les effets de second
tour ou les ruptures technologiques. Éprouver les paramètres à différents niveaux de levier,
de marge opérationnelle et de capacité de répercussion.

## 5. Consommer le même choc dans les quatre métiers

```python
credit = pd.DataFrame({"pd": [.03, .02], "lgd": [.4, .3], "ead": [1e6, 5e5]}, index=["A", "B"])
print(ps.stress_credit(credit, shock))
print(ps.stress_market(pd.Series({"B": 55., "A": 100.}), shock))
print(ps.stress_option(shock, "A", S=100, K=100, T=1, r=.03, sigma=.2))
curve = ps.ZeroCurve([1, 3, 5], [.02, .025, .03])
print(ps.stress_bond(shock, "A", curve, maturity=5, coupon_rate=.04, base_spread_bps=80))

assets = ps.Portfolio.from_parameters({"A": .06, "B": .04}, [[.04, .01], [.01, .02]])
allocation = ps.optimize_esg(assets, positions.intensity.loc[["A", "B"]], carbon_budget=125.,
    scores=scores.esg.loc[["A", "B"]], min_esg=60., excluded=scores.excluded.loc[["A", "B"]])
impact = ps.stress_portfolio(allocation.weights, shock)
print(impact, impact.contribution.sum())
```

**Crédit.** Avec plusieurs prêts par émetteur, fournir `issuer_col`. Pour la conversion,
joindre les colonnes de tirage et de limite aux prévisions et préciser `ccf_col`, `drawn_col`
et `limit_col`. Comparer les résultats sur les [classes figées](CLASSES.md) en appliquant
`scale.transform` aux deux vecteurs. Ne pas réapprendre les classes sous le choc.

**IFRS 9.** Le notebook montre une trajectoire par année civile avec `stress_credit_paths`,
puis `ifrs9_ecl`. Joindre le stage de chaque contrat, la clé émetteur et l’année aux lignes
mensuelles. Appliquer le scénario une seule fois à chaque trajectoire de base. Le calcul
attend des PD annuelles conditionnelles. Un dictionnaire année → choc exige chaque année,
sans extrapolation silencieuse. Les poids doivent être définis séparément. Aucune migration
automatique de stage et aucune conversion d’une PD PIT stressée en PD TTC prudentielle.
Réévaluer séparément le risque de crédit depuis l’octroi et les critères de dépréciation.

**Marché et pricing.** `stress_market` accepte aussi une analyse `analyze_market` dont le
symbole correspond à l’émetteur. Les effets sont instantanés au dernier cours disponible.
Les maturités sont constantes, le taux sans risque et les dividendes restent inchangés.
L’option européenne est entièrement revalorisée par Black–Scholes. L’obligation conserve
les flux contractuels et subit un déplacement parallèle du spread continu. Éviter de compter
deux fois le spread initial si la courbe fournie l’incorpore déjà.

**Allocation.** La minimisation porte sur la variance du portefeuille ou celle de l’écart
à une référence `benchmark`. Les contraintes portent sur les poids positifs, le budget
d’intensité, le score plancher, les exclusions, la limite par titre et éventuellement le
rendement minimal. L’univers retenu doit être documenté et intégralement couvert. La faisabilité
est contrôlée par programmation linéaire avant optimisation quadratique. Comparer la référence,
la concentration, les coûts de rotation et les contributions au rendement sous chaque choc.
Une optimisation statique ne démontre aucune réduction des émissions dans l’économie réelle.

## 6. Dossier de validation et limites réglementaires

Pour chaque version, conserver le périmètre et les exclusions, la date d’arrêté, le propriétaire
de la donnée, le taux de rapprochement, la part estimée, les écarts de change et les contrôles
de consolidation. Documenter les hypothèses par zone, secteur, horizon et scénario, ainsi
que la décomposition entre référence et choc. Définir les seuils de matérialité avant analyse.
Comparer scénarios ordonnés, retardés et physiques sévères. Tester les queues, la stabilité
des classements, la dépendance aux proxies et le risque de modèle. Faire revoir les écarts,
les limites et les actions de gestion par une fonction indépendante.

Les [orientations de l’EBA sur la gestion des risques ESG](https://eba.europa.eu/sites/default/files/2025-01/fb22982a-d69d-42cc-9d62-1023497ad58a/Final%20Guidelines%20on%20the%20management%20of%20ESG%20risks.pdf)
servent de référence pour relier les expositions, les concentrations et les facteurs de risque
aux décisions. Les [orientations sur les analyses de scénarios environnementaux](https://www.eba.europa.eu/publications-and-media/press-releases/eba-publishes-its-final-guidelines-environmental-scenario-analysis)
prévoient une application à partir du 1er janvier 2027. Vérifier le périmètre applicable à
l’entité et à la juridiction. Les calculs de cette bibliothèque couvrent une partie quantitative
de l’analyse. Ils ne constituent pas une attestation de conformité.

Pour toute trajectoire externe, conserver la version, les variables sélectionnées, les unités,
le scénario de référence et les limites publiées. Vérifier notamment les réserves du
[NGFS sur les projections de dommages physiques de phase V](https://www.ngfs.net/en/publications-and-statistics/publications/ngfs-climate-scenarios-central-banks-and-supervisors-phase-v).
Les hypothèses du rapport livré ne proviennent d’aucune trajectoire officielle.
