# Attribution financière, chocs et climat

[Étude reproductible](../examples/risk_study.py) · [Guide climat](CLIMAT_ESG.md) · [Pertes IFRS 9](CREDIT_LIFETIME.md)

## 1. Réconcilier deux arrêtés

`financial_attribution` sépare les entrées, les sorties et les variations des positions
communes. L’identifiant doit être unique par arrêté. La fonction de valorisation doit être
déterministe et renvoyer une valeur par ligne, sans modifier l’ordre ni dépendre des autres
positions. Chaque facteur regroupe un ou plusieurs champs. Il faut nommer toutes les
colonnes susceptibles de varier et retirer les champs descriptifs sans effet.

```python
import pandas as pd
import polystat as ps

opening = pd.DataFrame({"id":["A","B"], "p":[.02,.04], "l":[.4,.6], "e":[1e6,5e5]})
closing = pd.DataFrame({"id":["A","C"], "p":[.03,.01], "l":[.5,.4], "e":[9e5,8e5]})
bridge = ps.financial_attribution(opening, closing, id_col="id",
    factors={"PD":"p", "LGD":"l", "EAD":"e"}, value=lambda d: d.p*d.l*d.e)
print(bridge.totals)
print(bridge.by_group(pd.Series({"A":"Nord", "B":"Sud", "C":"Sud"})))
bridge.plot().show()
```

| Méthode | Gestion des interactions | Coût |
|---|---|---|
| `sequential` | Remplacement dans l’ordre déclaré. La contribution change selon l’ordre. | Un chemin de d facteurs |
| `shapley` | Contribution marginale moyenne sur les ordres, par énumération des coalitions. | 2 puissance d, limité à 12 facteurs |
| `sampled` | Moyenne sur des permutations reproductibles. `standard_errors` estime l’erreur de simulation. | d valorisations par permutation |

L’identité vérifiée est ouverture + entrées + sorties signées + contributions = clôture.
Le résiduel doit être négligeable. Les contributions expliquent une variation arithmétique
conditionnelle à la valorisation. Elles ne démontrent aucune causalité. Pour des RWA,
appeler `ps.irb_rwa(...).rwa` avec des paramètres admissibles et les bonnes classes
d’actifs. Les effets de diversification et les planchers globaux nécessitent une valorisation
au niveau consolidé.

### Pont IFRS 9 mensuel

`ifrs9_attribution` recalcule les pertes avec `ifrs9_ecl`. Les sept facteurs sont le stage,
le taux effectif, la PD annuelle conditionnelle, la LGD, l’EAD, les recouvrements avec
l’encours brut et les poids de scénarios. Le moteur isole les contrats entrants et sortants.

```python
import numpy as np
loans = pd.DataFrame({"id":["A"], "stage":[1], "months":[24], "eir":[.03]})
paths = pd.DataFrame({"id":"A", "scenario":"central", "month":np.arange(1,25),
                      "pd":.03, "lgd":.4, "ead":100000.})
before = loans, paths, {"central":1.}
after = loans.assign(stage=2), paths.assign(pd=.05), {"central":1.}
change = ps.ifrs9_attribution(before, after)
print(change.totals)
assert abs(change.totals.residual) < 1e-7
```

Les noms des champs suivent ici le schéma canonique de `ifrs9_ecl`. Renommer les colonnes
à l’entrée. Pour les contrats communs, fournir une grille alignée de mois et de scénarios.
Un mois écoulé modifie la durée résiduelle. Isoler cet effet de calendrier avant la comparaison.
Une migration vers ou depuis le stage 3 exige des hypothèses contrefactuelles documentées
pour les deux états. Le moteur refuse une comparaison incomplète. Les nouveaux scénarios
et les modifications de règles d’octroi nécessitent également un rapprochement explicite.

## 2. Explorer les distributions et les ruptures

```python
factors = ps.factor_scenarios({"rates":0., "equity":0.}, [[.0001,-.0002],[-.0002,.0064]],
                              draws=20000, df=6)
tail = ps.stress_losses(factors, lambda f: pd.DataFrame({
    "taux": 500000*4*f.rates, "actions": -300000*f.equity}))
print(tail["var"], tail["expected_shortfall"], tail["contributions"])
print(ps.reverse_stress(lambda x: 100000*x+25000*x*x, 50000))
```

`factor_scenarios` simule une loi normale ou une loi de Student multivariée avec
covariance cible. La seconde utilise un facteur d’échelle commun et exige plus de deux
degrés de liberté. Vérifier la période d’estimation, l’échelle des chocs et les dépendances
en crise. `stress_losses` accepte aussi une table historique déjà alignée. Une perte
positive correspond à une dégradation. La VaR est le quantile empirique. L’espérance
de perte en queue répartit la masse frontière entre les ex æquo et réconcilie les
contributions. Le calcul utilise des observations équiprobables. Ne pas confondre
scénarios exploratoires et probabilités estimées.

`reverse_stress` recherche le premier franchissement observé sur une grille, puis le précise
par dichotomie. Une excursion entre deux points peut échapper à la recherche. Étudier
plusieurs combinaisons de facteurs et plusieurs résolutions avant toute décision.

## 3. Quantifier les impacts physiques sur les sites et les garanties

```python
sites = pd.DataFrame(dict(owner=["A","A"], site=["X","Y"], region=["west","west"],
                          amount=[1000.,2000.], asset="shop", share=.5))
hazards = pd.DataFrame(dict(region="west", hazard="water", year=2030, case="wet",
                            source="simulation v1", p=[.1, 0., 1.], water=[.5, 1., 0.]))
curves = {("water","shop"): ([0.,.5,1.],[0.,.2,.6])}
physical = ps.hazard_portfolio(sites, hazards, curves, issuer_col="owner", site_col="site",
    region_col="region", value_col="amount", asset_col="asset", hazard_col="hazard",
    scenario_col="case", year_col="year", probability_col="p", intensity_col="water",
    source_col="source", insured_col="share")
print(physical.issuers)
loans = sites.assign(credit=1000, damage=200, recovery=.7, insurance=40)
print(ps.collateral_stress(loans, ead_col="credit", value_col="amount", damage_col="damage",
                          recovery_rate_col="recovery", insurance_col="insurance"))
```

Les sites doivent être reliés préalablement à des régions ou à des cellules cartographiques.
Une courbe d’intensité est requise par péril, scénario, année et région exposée. Fournir
les bornes 0 et 1 de la probabilité annuelle de dépassement ainsi que les fonctions de
vulnérabilité par type d’actif. Le moteur applique adaptation et assurance à chaque nœud
avant intégration par trapèzes. Il renvoie le détail des courbes et les pertes annuelles
attendues par site et contrepartie. Ajouter les espérances uniquement pour des composantes
économiques distinctes. Un modèle conjoint des sinistres reste nécessaire pour estimer
la distribution de queue d’un portefeuille de sites dépendants.

`collateral_stress` traite un dommage conditionnel au scénario sur une valeur de garantie
déjà allouée au prêt. La récupération après événement vaut valeur résiduelle × taux net
de réalisation + autres recouvrements + indemnité. Ne pas utiliser une perte moyenne
annuelle à la place du dommage de l’événement. Les flux sont ramenés à la date du défaut.

## 4. Relier climat, comptes et instruments

Le script [risk_study.py](../examples/risk_study.py) contient un exemple complet avec
deux entreprises, deux scénarios et deux horizons.

1. `climate_paths` rapproche une trajectoire externe datée et versionnée des hypothèses
   de chaque entreprise par pays ou secteur. Chaque horizon doit couvrir toutes les clés
   incluses. Les prix et coûts locaux doivent être convertis dans une devise cohérente.
2. `climate_accounts` soustrait de l’EBITDA les coûts supplémentaires et, sur option, les
   coûts énergétiques additionnels et les effets indirects. `contagion` applique le système
   linéaire `total = direct + matrice × total`. Les lignes sont les entreprises réceptrices
   et les colonnes les entreprises sources. Le rayon spectral doit être inférieur à 1.
3. La couverture des intérêts vaut EBITDA / intérêts. Le levier vaut dette / EBITDA avec
   un dénominateur plancher choisi en monnaie. Le nouveau décalage de logit de PD est
   β₁ × baisse de couverture + β₂ × hausse de levier. Il remplace la sensibilité directe
   de PD. La dépréciation exceptionnelle affecte la variation de fonds propres avant impôts.
   Examiner toutes les lignes `floor_used`. Les autres sensibilités de marché et de LGD
   restent celles du scénario fourni.
4. `stress_book` applique les scénarios au crédit, aux positions actions longues et aux
   fonctions de valorisation fournies. Retourner pour chaque instrument une valeur de base
   et une valeur après stress incluant les quantités. Le total additionne la variation de
   perte attendue de crédit et les pertes de valorisation pour des positions distinctes.
   La sensibilité de RWA avec `capital` reste séparée. Éviter les doubles comptes entre
   exposition de crédit et valeur de marché du même instrument. Les probabilités, lorsqu’elles
   sont fournies, doivent totaliser 1 par horizon. Ne pas additionner des horizons successifs
   comme des flux de pertes indépendants.

Les coefficients, les trajectoires et le portefeuille fournis sont artificiels. La validation
doit porter sur la provenance des données, les ordres de grandeur, l’horizon, les effets de
second tour et l’absence de doubles comptes. Les [orientations de l’EBA sur les scénarios environnementaux](https://eba.europa.eu/sites/default/files/2025-11/170da4c8-9b56-4fb0-ad60-94d433b7e866/Guidelines%20on%20environmental%20scenario%20analysis.pdf)
et la [synthèse du FSI sur les tests de résistance](https://www.bis.org/publications/fsi-summary-stress-testing-executive-summary)
donnent un cadre de lecture. Le code fournit des outils quantitatifs à éprouver sur les
données propres à l’établissement.
