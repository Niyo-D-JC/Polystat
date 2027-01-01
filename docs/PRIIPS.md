# DIC PRIIPs · revue technique d’un autocall sur indice

[Notebook exécuté](../notebooks/28_audit_dic_autocall.ipynb) · [Dossier de démonstration](../examples/priips_autocall/) · [Rapport interactif](../reports/Polystat_DIC.html) · [Classeur](../reports/Polystat_DIC.xlsx)

## Statut et périmètre

Ce premier cas couvre une note au pair sur un indice unique, dans une seule devise, observée à l’émission pour une durée d’un an. La prime est cumulative et payée une seule fois. La protection est européenne. L’exemple est intégralement fictif, y compris les cotations, la classe de crédit, les seuils et les pièces de contrôle.

**Statut juridique à confirmer sur pièces.** La cible documentaire est le règlement délégué (UE) 2017/653, modifié notamment par le règlement (UE) 2021/2268. Le développement a été effectué hors ligne sans texte consolidé fourni. Le paramétrage pédagogique sert à reproduire un calcul et tester les contrôles. Avant toute utilisation réglementaire, une personne habilitée doit rapprocher la version applicable à la date du DIC, les dispositions transitoires, l’éligibilité du produit, les annexes, les formules et les données. Le moteur ne rend aucun avis juridique. Le seul dépôt d’un PDF ne valide aucune règle.

Le second volet valorise les flux dans plusieurs modèles risque-neutres. Ces prix et probabilités servent à mesurer la sensibilité de la juste valeur. Ils sont exclus du calcul des scénarios du DIC et du calcul des coûts déclarés par le fabricant.

## Démarrage

Le [mode différé](LAZY.md) permet d’obtenir le classement, de rejouer les scénarios, de rapprocher les valeurs ou de calibrer un modèle indépendamment. Utiliser `ps.PRIIPSAudit().run(dossier, lazy=True)`, puis `plan.comparison.collect()` ou `plan.model("Heston").collect()`. Chaque projection possède une empreinte limitée aux entrées effectivement demandées. Le dossier complet conserve sa propre empreinte.

Depuis la racine du dépôt avec Polystat accessible dans l’environnement Python, exécuter le cas fourni.

```python
import polystat as ps

audit = ps.PRIIPSAudit(
    paths=10000, mc_paths=12000, steps=96, seed=102,
    tolerances={"amount": 0.50, "ratio": 0.00005, "class": 0, "total_cost": 0.01},
)
result = audit.run("examples/priips_autocall")
print(result.comparison[["metric", "displayed", "recalculated", "gap", "status"]])
print(result.controls)
print(result.models)
print(result.findings)
result.export("revue_dic.html")
result.export("revue_dic.xlsx")
```

Passer `models=()` pour la seule revue du DIC, ou `models=["Black-Scholes", "Heston"]` pour limiter les sensibilités. Le fichier `scripts/priips_example.py` régénère exclusivement les données fictives de démonstration. La commande `python scripts/check_dic.py` rejoue le notebook et génère les deux rapports avec les extensions Python `reports` et `notebooks`. Le moteur ne fait appel à aucun LLM, service de marché ou service d’extraction.

## Préparer les pièces

Copier la structure du dossier dans un répertoire local distinct et remplacer toutes les valeurs. Utiliser des dates ISO, des nombres avec point décimal et des rendements décimaux. Un taux de 2 % se note 0.02. Les CSV ont un en-tête et une virgule comme séparateur. Les fichiers d’entrée structurés sont limités à 64 Mio chacun et 250 000 lignes par CSV. Les scripts et notebooks de contrôle sont limités à 16 Mio. Les fichiers originaux doivent être conservés séparément des résultats.

| Entrée | Champs et conventions |
|---|---|
| [contract.json](../examples/priips_autocall/contract.json) | `as_of`, `index`, `currency`, `spot`, `nominal`, `issue_price`, `terms_source`, `payoff`, `protection`, `observations`. Chaque observation comprend date, niveau relatif `level` et prime cumulée `premium`. `classification` documente les réponses au questionnaire. |
| Crédit et coûts dans le même fichier | `crm` est une classe de crédit déjà établie, avec `credit_source` et `credit_date`. Le moteur n’attribue pas la notation de l’émetteur. `reference_fair_value`, `fair_value_source` et `redemption_fee` décrivent la juste valeur du fabricant à la référence et les frais à la sortie en devise. Un zéro doit être explicite. |
| [dic.csv](../examples/priips_autocall/dic.csv) | Une ligne par `metric`, avec `value`, `document`, `page`, `location`, `as_of`. Distinguer les quatre sommes de leurs rendements. Vérifier la saisie contre la page citée. Les lignes en double, sans repère ou sans valeur restent indéterminées. |
| [policy.json](../examples/priips_autocall/policy.json) | Convention indépendante datée et versionnée, période historique, effectif, écart maximal en jours, séances par intervalle, dérive, fenêtres, quantiles, bornes du MRM, grille CRM × MRM, arrondis et tolérances. Renseigner la référence documentaire précise dans `source`. |
| [history.csv](../examples/priips_autocall/history.csv) | `date,close` triés, sans doublons, jusqu’au fixing initial inclus. Choisir la bonne série d’indice, le traitement des dividendes et la bonne place. La fenêtre, le nombre de points, le dernier cours et les trous importants sont contrôlés. Le calendrier de marché complet reste à rapprocher. |
| [curves.csv](../examples/priips_autocall/curves.csv) | `as_of,t,r,q`. Échéance en années, taux zéro et rendement de dividende continûment composés. Les intégrales sont interpolées linéairement. Couvrir également les maturités des obligations. |
| [options.csv](../examples/priips_autocall/options.csv) | `as_of,t,strike,iv`. Volatilités implicites annuelles de calls européens sur le même indice, au plus à un an. Pour Dupire, au moins trois échéances, quatre strikes par échéance, une couverture commune autour de la monnaie et le tenor un an. |
| [bonds.csv](../examples/priips_autocall/bonds.csv) | `as_of,expiry,end,strike,premium`. Au moins trois calls sur zéro-coupon, à nominal unitaire. `expiry` est la date d’exercice en années et `end` le terme de l’obligation depuis l’arrêté. |
| [producer.json](../examples/priips_autocall/producer.json) | Paramètres effectivement utilisés par le producteur. Possibilité d’ajouter `history_sha256`, `observations`, `crm` et `redemption_fee` pour isoler davantage de divergences. Une différence fournit une hypothèse causale à tester par rejeu. |
| [controls.csv](../examples/priips_autocall/controls.csv) | Une ligne par contrôle avec identifiant, indicateurs séparés par `|`, objectif, risque, procédure, limites, nom du fichier de preuve et position. |
| Originaux et journal | Déposer `dic.pdf`, `terms.pdf` et `rules.pdf` pour les empreintes des documents d’origine. Les PDF requièrent une transcription contrôlée. Le journal `executions.csv` est décrit ci-dessous. |

## Protocole de challenge des contrôles

Un script Python ordinaire ou un notebook peut être fourni à la racine du dossier. Les fichiers soumis restent inertes. Dans `controls.csv`, mettre le nom dans `evidence` et préciser la ligne, ainsi que la cellule pour un notebook. Les positions commencent à 1. Le numéro de cellule compte aussi les cellules Markdown. En l’absence de ligne, un marqueur unique en fin d’instruction comme `assert category == 3  # DIC:C01` localise automatiquement le contrôle C01. Les chaînes et commentaires sont masqués dans les extraits. Dans les audits de modèles plus généraux, le repérage des opérations et anomalies se fait aussi sans marqueur, comme décrit dans le [guide des pièces probantes](AUDIT.md).

Le journal d’exécution comporte `id,as_of,sha256,result`. L’empreinte porte sur les octets du script ou du notebook exécuté. Une ligne unique à la date de référence, avec la bonne empreinte et `result=pass`, est requise pour un avis technique satisfaisant. Le journal reste une déclaration à authentifier. Le code est inspecté statiquement. Aucune exécution de contrôle remis par un tiers n’est déclenchée.

- **Insuffisant** si une preuve de code manque, si les métriques sont inconnues, indisponibles ou en écart, ou si la fiche est incomplète.
- **À améliorer** si les chiffres concordent et que la preuve datée d’exécution n’est pas rapprochée.
- **Satisfaisant** lorsque les conditions documentaires et numériques sont réunies. Le responsable doit encore juger la pertinence du contrôle, l’indépendance du test et la sincérité des pièces.

## Méthodes du premier cas

### Flux et classement

`ps.classify_priip(facts)` propose une catégorie et son motif à partir des réponses documentées. Le filtre porte sur le risque de perte au-delà de la mise, le statut de dérivé autonome déclaré dans le champ de la catégorie 1, les facteurs inobservables, les historiques ou références admissibles et le profil linéaire ou à levier constant. Ce filtre simplifié ne couvre pas toutes les exceptions des textes. Les produits classés 1, 2 et 4 sont orientés vers une autre méthode et leur recalcul est bloqué.

Pour le produit traité, la première date où le rapport indice sur fixing atteint ou dépasse le seuil donne lieu au remboursement du nominal multiplié par un plus la prime de cette date. En l’absence de rappel, le dernier test attribue la prime finale si le niveau est atteint. À défaut, le porteur reçoit le nominal si la barrière est respectée, sinon le nominal multiplié par le rapport final. Les égalités sont favorables au porteur. Aucun autre coupon, réinvestissement après rappel, remboursement périodique, panier, quanto ou barrière continue n’est modélisé.

### Rapprochement du DIC

| Étape | Convention de calcul à confirmer dans le référentiel applicable |
|---|---|
| Scénarios ordinaires | Rééchantillonnage avec remise des rendements logarithmiques quotidiens centrés, au moins 10 000 trajectoires. La dérive choisie est la moyenne des logarithmes ou le logarithme de la moyenne des facteurs bruts diminué de la demi-variance. Le scénario reprend le rang empirique le plus proche, avec tri stable des égalités, flux, date de paiement et rendement annualisé sur la durée effective. |
| Tensions | Écart-type glissant des rendements quotidiens, quantile de volatilité et quantile de perte fixés dans la politique. Les innovations centrées sont remises à l’échelle puis corrigées du portage et de la demi-variance. Toute inversion tension / défavorable est signalée. |
| MRM | Simulation séparée avec portage issu des deux courbes et correction de demi-variance. Le quantile inférieur porte sur les flux actualisés à la date effective divisés par le nominal. À un an, la VEV est calculée par `max(0, sqrt(max(0, 3.842 - 2 log(ratio))) - 1.96)`. Comparer les six bornes de la politique, avec borne basse incluse. |
| SRI | Lecture de la matrice fournie, ligne CRM et colonne MRM. Contrôle de forme, de monotonie et de la date de crédit. Un CRM absent laisse le SRI indéterminé. |
| Coûts | Au pair, écart initial entre le nominal N et la juste valeur fournie V. Les frais fixes F sont débités une seule fois à la sortie. Coût monétaire égal à N − V + F. Pour ce cas à un an, convention simplifiée de réduction du rendement `((M+F)*N/V-M)/N` avec M égal au montant net intermédiaire. Les frais récurrents, commissions de performance, horizons multiples et ventilations complexes demandent un autre échéancier. |
| Écarts | Écart signé égal au recalcul brut moins la valeur publiée. Le test porte sur le recalcul arrondi au plus proche avec demi-unité à l’écart de zéro, puis sur la tolérance absolue inclusive. Une surcharge par métrique prime sur une surcharge par unité. |

Le rapport indique la convention de simulation et les différences observées avec le dossier du producteur. Pour chiffrer la part d’une cause, conserver la graine et les autres paramètres, modifier uniquement le facteur étudié dans une copie et rapprocher les deux identifiants de calcul. Le moteur ne déduit aucune règle de la valeur affichée.

### Valorisation indépendante

Les valorisations utilisent les trajectoires risque-neutres du même contrat, avec actualisation à la date de sortie. L’écart entre le nominal et la juste valeur est un indicateur de coût implicite du modèle. La calibration s’effectue sur un seul arrêté. La stabilité est testée sous un déplacement parallèle de +1 point de base de volatilité et, pour les options de taux, de +0,1 % relatif sur les primes. Ce test local ne mesure pas la stabilité sur plusieurs dates.

| Modèle | Calibration et simulation |
|---|---|
| Black-Scholes | Volatilité constante ajustée aux volatilités implicites. Incréments logarithmiques gaussiens. |
| Dupire | Interpolation de la variance totale sur une grille commune de log-moneyness forward. Différentiation de la spline et contrôle de positivité. Valeurs de bord au-delà du domaine commun. |
| Heston | Ajustement des primes d’options par inversion de Fourier, résidus divisés par un véga planché. Simulation d’Euler avec troncature complète. Marge de Feller égale à 2κθ − ξ². |
| Bates | Même base avec sauts composés de Poisson et amplitude logarithmique normale compensée. |
| SABR | Approximation de Hagan, β fixé à 1. Volatilité lognormale avec corrélation entre bruits. |
| LSV | Paramètres de variance de Heston et levier local obtenu par estimation particulaire de la variance conditionnelle sur une simulation pilote indépendante. |
| Hull-White | Un facteur de taux ajusté aux calls sur zéro-coupon. Simulation jointe du facteur gaussien et de son intégrale, courbe initiale reproduite par décalage déterministe. La composante actions conserve une volatilité constante ajustée et une corrélation action-taux fixée à zéro. |

`fit_bp` exprime une erreur de volatilité ou son approximation par le véga. Pour Dupire, il mesure l’interpolation sur le domaine commun. Pour LSV, il concerne la composante Heston. `rate_rmse_bp` mesure les écarts de prime en points de base du nominal obligataire. Pour une comparaison homogène, examiner `price_rmse` et la table `Revalorisation` des calls simulés sur la même grille, en points d’indice. `edge_share` quantifie l’utilisation des bords de surface. `relative_shift` désigne la plus forte variation relative des paramètres, avec dénominateur planché à 0,0001. Pour Dupire il s’agit des extrêmes de volatilité de la grille.

Le test de convergence compare le prix final au prix obtenu avec la moitié des trajectoires et des pas, sur une graine indépendante. Il signale les différences qui dépassent 1,96 erreur-type combinée. Il ne garantit pas la disparition du biais de discrétisation. Les intervalles à 95 % n’intègrent ni erreur de calibration, ni incertitude sur le modèle, ni incertitude de la simulation pilote LSV. La dispersion inclut toutes les valeurs calculées, y compris les résultats sous réserve. Les probabilités de rappel et de perte de protection sont risque-neutres. La juste valeur exclut ajustements de financement, défaut de l’émetteur et liquidité.

### Piste d’audit

Les résultats sont rattachés au `run_id`. La table `Exécution` conserve versions, graine et budgets. Le tirage grossier utilise la graine principale augmentée de 1. Les pilotes LSV décalent leurs graines de 2. `Inventaire` donne les empreintes des pièces et les extraits numérotés des fonctions de calcul. Les références `R1` à `R4` concernent le DIC, `PAYOFF` les flux, `Q1` à `Q3` la valorisation, `D1` la comparaison et `C1` le challenge des contrôles. Les empreintes identifient les versions utilisées. L’authenticité des documents et des journaux doit être établie en amont.

### Points à valider avant exploitation

1. Homologuer le classement, le choix des séries, les ajustements de dérive, le traitement des rappels, les quantiles, les conventions de rendement et les coûts sur les textes applicables et des cas de référence indépendants.
2. Rapprocher les versions des PDF, les calendriers et les dates de marché, intégrer les fourchettes acheteur-vendeur et les contrôles d’arbitrage complets.
3. Vérifier la robustesse sur plusieurs dates et grilles, le risque de crédit de l’émetteur et les paramètres en borne. Justifier les modèles exclus de la comparaison finale.
