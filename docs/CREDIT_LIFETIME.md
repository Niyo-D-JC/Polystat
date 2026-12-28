# Crédit à maturité, scénarios et capital

[Notebook exécutable](../notebooks/17_credit_lifetime.ipynb) · [Rapport interactif](../reports/Polystat_Credit.html) · [Jeux synthétiques et calculs](../examples/credit_lifetime.py)

Ce guide couvre trois usages de `polystat.credit`. Le premier estime la correction
de valeur pour pertes sur des prêts ordinaires. Le deuxième estime la sévérité en
période dégradée. Le troisième simule les actifs pondérés par les risques de crédit.
Les fonctions sont aussi disponibles via `import polystat as ps`.

**Périmètre.** Les taux sont en décimales. Utiliser une même monnaie et un même
arrêté par calcul. Séparer les scénarios prospectifs comptables des paramètres
prudentiels de long terme. Les exemples n’attribuent aucune autorisation IRB et ne
déterminent ni les règles d’éligibilité ni les planchers nationaux.

## 1. Classement et correction de valeur IFRS 9

Le cadre illustré est l’approche générale sur actifs sains à l’origine, hors actifs
acquis ou créés déjà dépréciés (POCI). Voir la [synthèse du FSI sur IFRS 9](https://www.bis.org/publications/fsi-summary-ifrs-9-and-expected-loss-provisioning-executive-summary)
et les paragraphes 5.5.9, 5.5.11, 5.5.17, B5.5.33, B5.5.37 et B5.5.43–44 du
[texte publié par l’AASB](https://standards.aasb.gov.au/sites/default/files/2026-03/AASB9_12-14_COMPfeb25_01-26.pdf).

### Règles de transfert

`ifrs9_stage` retourne le stage, le motif prioritaire et les déclencheurs quantitatifs.
Le classement s’effectue à chaque arrêté à partir des informations alors disponibles.

| Priorité | Hypothèse de la fonction | Effet |
|---|---|---|
| 1 | Indice de dépréciation, défaut déclaré ou retard ≥ 90 jours sans réfutation | Stage 3 |
| 2 | Signal qualitatif de hausse significative du risque (SICR), retard > 30 jours sans réfutation ou seuil de PD franchi | Stage 2 |
| 3 | Aucun déclencheur | Stage 1 |

La correspondance entre défaut et dépréciation est une convention de cette
implémentation. Les présomptions de retard sont réfutables sur justification
documentée. `rebut_30` et `rebut_90` neutralisent chacun uniquement la présomption
concernée. Comparer les PD sur des horizons **résiduels comparables**. Par exemple,
pour une durée restante de trois ans, comparer la PD sur ces trois ans avec la
PD prévue à l’origine pour la même fenêtre. Le seuil relatif correspond à un ratio,
le seuil absolu à une différence de probabilités. Chacun suffit si les deux sont
fournis. Un doublement dans l’exemple est une hypothèse interne. Aucune durée
de probation, période de cure ou politique de restructuration n’est déduite des seules PD.

### Exemple minimal sur trois contrats

```python
import numpy as np
import pandas as pd
import polystat as ps

loans = pd.DataFrame({
    "id": ["A", "B", "C"], "months": 24, "eir": 0.,
    "gross": [100., 100., 100.], "retard": [0, 40, 100],
})
loans = loans.join(ps.ifrs9_stage(loans.retard))
schedule = pd.MultiIndex.from_product(
    [loans.id, ["central"], range(1, 25)], names=["id", "scenario", "month"]
).to_frame(index=False)
schedule["pd"] = .10
schedule["lgd"] = .40
schedule["ead"] = 100.
schedule["cashflow"] = 2.
result = ps.ifrs9_ecl(loans, schedule, {"central": 1.})
print(result.contracts)
np.testing.assert_allclose(result.contracts.ecl, [4., 7.60, 52.])
```

Le taux d’intérêt effectif (TIE) nul facilite le contrôle manuel. Pour A, la perte
est 10 % × 40 % × 100 = 4. Pour B, la PD cumulée vaut 1 − 0,9² = 19 %, d’où 7,60.
Pour C, les encaissements nets totalisent 48 sur 24 mois et la perte vaut 100 − 48 = 52.

### Construire les échéanciers

`ifrs9_ecl` attend une ligne par contrat dans `contracts` et une ligne par contrat,
scénario et mois dans `paths`. Les paramètres terminés par `_col` permettent de
désigner les champs sources. `path_id_col` accepte une clé étrangère différente.
Les mois commencent à 1. Une séquence manquante, dupliquée ou incomplète
entraîne une erreur. Les poids sont non négatifs et leur somme doit être égale à 1.

| Entrée | Convention |
|---|---|
| `months` | Durée de risque résiduelle en stages 1 et 2. Horizon des flux estimés en stage 3, y compris au-delà du terme contractuel si nécessaire |
| `eir` | TIE annuel effectif applicable, déterminé à l’origine pour un prêt à taux fixe. Le passage au mois se fait par capitalisation composée |
| `pd_kind="annual"` | PD annuelle conditionnelle ramenée au mois par 1 − (1 − PD)^(1/12), avec intensité constante sur le mois |
| `pd_kind="monthly"` | Probabilité mensuelle conditionnelle sachant que le prêt n’a pas encore fait défaut |
| `pd_kind="cumulative"` | Probabilité cumulée de premier défaut à chaque fin de mois, croissante au sens large |
| `lgd`, `ead` | Sévérité à la date du défaut et exposition à ce mois, frais et recouvrements ultérieurs déjà pris en compte dans la LGD |
| `gross`, `cashflow` | En stage 3, valeur comptable brute à l’arrêté et encaissements nets attendus par mois. Fournir un zéro explicite pour les mois sans flux |

Avec un risque conditionnel mensuel h(t), la survie commence à 1. La masse de
défaut du mois vaut S(t−1) × h(t), puis S(t) = S(t−1) × (1 − h(t)). Si la
courbe est cumulative, prendre ses différences successives évite de compter
plusieurs fois les mêmes défauts.

- **Stage 1.** Retenir les pertes sur toute la durée de vie causées par les défauts
  possibles pendant les douze premiers mois ou, si elle est plus courte, la durée
  de risque restante. Les recouvrements après douze mois restent inclus dans la LGD.
- **Stage 2.** Additionner sur toute la durée les produits de la masse de défaut,
  de la LGD, de l’EAD et de (1 + TIE)^(−t/12).
- **Stage 3.** Soustraire de la valeur brute les encaissements futurs nets actualisés
  à l’arrêté. Les champs PD, LGD et EAD des échéances sont ignorés pour ces contrats.

Le calcul intervient dans chaque scénario avant pondération. La correction est
bornée à zéro au niveau du contrat après pondération. Le résultat conserve
`schedule` (masses de défaut, survie, facteurs et valeurs actuelles), `scenarios`
(pertes avant plancher et contributions pondérées), `contracts` (résultats par prêt),
`by_stage()` et `total`. `ecl_12m` est sans objet en stage 3.

`amortizing_ead` propose un profil d’encours à mensualités constantes, avec
ballon et remboursement anticipé annuel facultatifs. Il utilise l’encours de début
de mois et suppose les remboursements anticipés indépendants du défaut. Fournir
directement les EAD mensuelles pour des échéanciers irréguliers. Pour des lignes
renouvelables, préciser la durée effective du risque et modéliser les tirages
futurs, par exemple avec `ead_from_ccf`. Ne pas déduire deux fois les mêmes flux.

## 2. PD PIT, TTC et migrations

`default_rates` permet de comparer moyenne des cohortes et taux agrégé. Le choix
d’une cible TTC exige des données représentatives de plusieurs phases du cycle.
`calibrate_ttc` ajoute une constante aux log-odds pour atteindre cette cible,
éventuellement pondérée, en préservant l’ordre des risques. Il faut des scores
strictement entre 0 et 1. Les contrats déjà défaillants restent à part.

```python
import polystat as ps
import numpy as np
import pandas as pd

ttc = ps.calibrate_ttc([.01, .025, .04], target_rate=.03)
pit = ps.ttc_to_pit(ttc, factor=-1., correlation=.12)
np.testing.assert_allclose(ps.pit_to_ttc(pit, -1., .12), ttc)
pairs = pd.DataFrame({"avant": ["A","A","B","B"], "apres": ["A","B","B","D"],
                      "effectif": [9,1,8,2]})
matrix = ps.transition_matrix(pairs, from_col="avant", to_col="apres",
                              weight_col="effectif", default_state="D")
print(ps.transition_pd(matrix, 5, default_state="D"))
```

Le modèle gaussien à un facteur applique Φ((Φ⁻¹(PD TTC) − √ρ × z) / √(1 − ρ)).
Un facteur positif est favorable. Une PD PIT conditionnelle à z = 0 peut donc
différer de la PD TTC. L’inversion exige le facteur et la corrélation utilisés.
Elle ne reconstitue pas le cycle à partir d’une observation isolée.

À partir d’un historique, `rating_pairs` rapproche des notes à intervalle exact
en mois calendaires. Avec `default_state`, il conserve le premier défaut constaté,
même après une cure. Il faut une observation à chaque extrémité. Contrôler les
sorties du portefeuille et les notes manquantes avant d’estimer une matrice.
`transition_matrix` accepte des poids et un pseudo-effectif de lissage par cellule.
Le défaut est absorbant. Une note sans ligne de départ déclenche une erreur sauf
choix explicite `empty="identity"`. `transition_pd` multiplie une matrice constante
ou une série ordonnée de matrices et renvoie la PD cumulée à chaque pas. Pour
l’ECL mensuelle, fournir de véritables pas mensuels ou convertir les horizons
selon une hypothèse d’intensité documentée. Ne jamais traiter les années comme des mois.

## 3. Trajectoires macroéconomiques

`MacroPDModel` ajuste une régression logistique binomiale pénalisée sur les
effectifs de contrats et de défauts par cohorte. Les variables sont centrées et
réduites sur le seul historique d’entraînement. Les coefficients publiés sont
reconvertis dans les unités d’origine. La méthode `predict` renvoie une PD
agrégée ou décale les log-odds d’une PD de référence à partir des variations
macroéconomiques. La référence implicite est la moyenne des covariables sur les
périodes. Elle n’assure pas à elle seule une moyenne de cycle identique à la TTC.

`scenario_paths` croise chaque mois du profil de base avec les scénarios. Choisir
une seule transformation de PD, soit le modèle macro ajusté, soit un facteur
gaussien et sa corrélation. On peut aussi conserver la PD de départ. Le choc de
LGD est additif avec plancher zéro. L’EAD et les encaissements positifs sont
multipliés par leurs coefficients respectifs. Les coûts nets négatifs restent
inchangés. Pour un effet spécifique sur les frais, construire les flux nets
séparément. Toutes ces transformations précèdent le calcul de l’ECL.

Le [notebook 17](../notebooks/17_credit_lifetime.ipynb) utilise les poids fictifs
20 %, 50 % et 30 %. Il suppose un retour progressif à la trajectoire centrale.
Avant application réelle, choisir les décalages temporels, préserver les données
disponibles à chaque arrêté, contrôler les variables macro corrélées, la
représentativité des effectifs et les erreurs hors période.

## 4. Recouvrements incomplets et LGD en période dégradée

`project_workouts` reprend les entrées de `workout_lgd` et ajoute date de clôture,
arrêté, horizon maximal en jours et nombre minimal de références. Les montants
sont actualisés à la date de défaut en ACT/365 fixe. Pour chaque dossier ouvert
avant l’horizon, le calcul se déroule ainsi.

1. Conserver les flux déjà observés et ignorer les clôtures futures.
2. Sélectionner dans le même segment des épisodes assez anciens pour avoir
   atteint l’horizon et encore ouverts à l’âge actuel du dossier étudié.
3. Pour chaque référence, diviser les encaissements et frais ultérieurs actualisés
   par son EAD. Inclure les références sans flux ultérieur avec une contribution nulle.
4. Appliquer les moyennes au montant du dossier ouvert. `recovery_haircut` réduit
   les recouvrements projetés et `cost_uplift` augmente les coûts futurs.
5. Conserver `observed_lgd`, `projected_lgd`, `reference_n` et le statut.
   `insufficient_history` laisse la projection manquante. Les dossiers clos ou
   ayant atteint l’horizon conservent leurs flux réellement observés.

Cette approche suppose des courbes de récupération comparables à ancienneté
égale. Valider les segments et l’horizon sur des arrêtés historiques. Comparer
les projections aux montants finaux et tester l’effet des sûretés, procédures
et pratiques de recouvrement. Voir les [orientations ABE, paragraphes 155 à 159](https://www.eba.europa.eu/documents/10180/2192133/f5a2e068-dc4b-4a0e-a10f-378b517ac19c/Guidelines%20on%20PD%20and%20LGD%20estimation%20%28EBA-GL-2017-16%29_EN.pdf#page=42).

`downturn_lgd` compare des fenêtres défavorables désignées par l’utilisateur à
la moyenne de long terme, avec un poids par défaut. Par segment, la cible
empirique est le maximum entre zéro, la moyenne historique et les moyennes de
ces fenêtres. Le supplément est présenté séparément. Si une période ou le nombre
minimum d’observations manque, la cible reste indisponible. Ce calcul est un
repère empirique. L’identification réglementaire des périodes et la justification
du type de calibration nécessitent un travail distinct selon les [orientations de
l’ABE sur la LGD en période de ralentissement](https://eba.europa.eu/publications-and-media/press-releases/eba-publishes-final-guidelines-estimation-lgd-under-economic).

## 5. RWA et fonds propres

`standardized_rwa` multiplie l’exposition nette fournie par la pondération
standard fournie. L’application détermine en amont la catégorie, les garanties,
les facteurs de conversion, les décotes et la pondération admissible.

`irb_rwa` calcule les corrélations, l’ajustement de maturité, la perte attendue
prudentielle, le coefficient de capital K, la pondération et les RWA selon les
[fonctions du Comité de Bâle, CRE31](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/31/inforce/2023-01-01/published/2020-03-27).

| Classe | Hypothèse à vérifier |
|---|---|
| `corporate` | Maturité effective et éventuelle correction PME via `sales_millions` en millions d’euros |
| `bank`, `sovereign` | Fonction institutionnelle avec maturité. `financial_multiplier` active la majoration de corrélation seulement pour les établissements éligibles |
| `mortgage` | Expositions de détail garanties par immobilier résidentiel |
| `revolving` | Expositions renouvelables de détail qualifiées |
| `retail` | Autres expositions de détail |

Pour les encours sains, le facteur systématique est évalué au quantile 99,9 %.
La perte moyenne est retranchée de la perte conditionnelle avant ajustement de
maturité. Pour un défaut explicite, K = max(LGD − ELBE, 0), où ELBE est la
meilleure estimation de la perte en proportion de l’exposition. Fournir ce taux
séparément. Le calcul ne déduit pas le statut prudentiel du stage comptable.
Les RWA valent 12,5 × K × EAD. Le champ `capital` vaut K × EAD.

```python
import polystat as ps

irb = ps.irb_rwa(.01, .40, 100., asset_class="corporate", maturity=2.5)
assert round(irb.rwa.iloc[0], 2) == 82.06
sa = ps.standardized_rwa(100., 1.)
print(ps.capital_summary(irb.rwa, sa.rwa, floor_ratio=.725))
```

Les tests reproduisent les huit pondérations à PD de 1 % du [tableau 1 de
CRE99](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/99/inforce/2023-01-01/published/2020-03-27).
Les planchers de PD et LGD sont explicites, par défaut nuls, et les maturités
effectives doivent être déterminées avant le calcul. Choisir les règles et dates
applicables à l’établissement. Les financements spécialisés, titrisations et
méthodes locales dérogatoires ne sont pas couverts.

`capital_summary` compare deux **totaux** de même périmètre et applique une seule
fois le plancher fourni. Pour un usage prudentiel, le périmètre doit couvrir
l’ensemble des risques requis. Le [cadre RBC20](https://www.bis.org/committees/bcbs/basel-framework/standard/rbc?allChapters=true)
décrit cette agrégation. Le portefeuille de démonstration est réduit au seul crédit.
Les hypothèses illustratives de 72,5 % et de 8 % ne représentent ni un calendrier
local ni l’ensemble des exigences, coussins et suppléments de fonds propres.
