# Auditer un modèle et rapprocher ses backtests

[Notebook exécuté](../notebooks/27_audit_modeles.ipynb) · [Rapport HTML autonome](../reports/Polystat_Audit.html) · [Classeur détaillé](../reports/Polystat_Audit.xlsx) · [Recette Dataiku](../examples/dataiku_audit_recipe.py)

L’exemple porte sur 5 400 dossiers fictifs, avec 2 700 dossiers de développement et 2 700 de validation. Les données, cibles, seuils et écarts sont pédagogiques. En 2023, le notebook soumis indique une AUC de 0,99 et une cible de 0,65. L’auditeur recalcule une AUC de 0,7428 et retrouve la cible indépendante de 0,70. Le résultat satisfait la cible. La divergence de résultat et le changement de cible restent deux constats distincts.

## Exécuter un audit

Ajouter `lazy=True` à `run` pour différer la lecture et les contrôles. Avec `plan = audit.run(..., lazy=True)`, l’appel `ps.collect(plan.findings(), plan.export("audit.xlsx"))` partage l’audit entre le tableau de constats et l’écriture du classeur. Voir le [guide du mode lazy](LAZY.md).

Depuis la racine du dépôt, l’exemple suivant appelle explicitement le simulateur livré avec Polystat. Le moteur d’audit analyse ensuite le code et le notebook comme des pièces documentaires. Remplacer l’appel au simulateur par les tables du projet pour une revue réelle.

```python
import polystat as ps
from examples.audit_model import sample

model, dev, validation, population = sample()
audit = ps.ModelAudit(
    parameter="pd", observed="default", predicted="score",
    features=["usage", "overdue", "coverage"], id_col="id",
    period="year", segment="segment", decision_col="decision", maturity_col="mature",
    rules="examples/audit_policy.csv", expected_periods=[2021, 2022, 2023],
)
result = audit.run(
    validation, development=dev, population=population, model=model,
    sources=["examples/audit_model.py", "examples/audit_exercises.ipynb"],
    as_of="2024-12-31", n_resamples=100,
)
print(result.verdict)
print(result.findings())
print(result.backtests.query("segment == 'ALL'"))
print(result.tables["Actions"])
result.plot("auc").show()
```

Utiliser `result.export("revue.html")` ou `result.export("revue.xlsx")`. Les autres extensions sont `.docx`, `.pptx` et `.pdf`. La commande `result.report().bundle("livrables", "Revue")` crée les cinq éditions. Installer les options `.[reports,notebooks]` pour reproduire le notebook et le classeur avec `python scripts/check_model_audit.py`. Les éditions destinées à l’impression présentent des extraits, le HTML et Excel conservent les tables complètes.

## Retrouver les pièces probantes

`result.findings()` et la table `Actions` portent une colonne `proof_refs`. Pour retrouver les pièces d’un constat, utiliser `result.proofs("code")`, `result.proofs("thresholds")` ou l’identifiant de tout autre contrôle. Le registre complet est dans `result.tables["Pièces probantes"]` et dans les éditions HTML et Excel. Une preuve absente est marquée à compléter. Il faut conserver les fichiers originaux avec le rapport pour pouvoir vérifier leurs empreintes SHA-256.

La détection statique sur Python et notebooks fonctionne sans gabarit. Chaque signalement localisé reprend le fichier, la cellule et la ligne numérotées à partir de 1, l’extrait et l’empreinte. La cellule 0 désigne un script. La ligne 0 signale un repère de structure, par exemple une sortie de cellule. Les chaînes et commentaires sont masqués dans les extraits. Examiner les noms de variables et données sensibles avant toute diffusion. Les traitements dynamiques et les appels indirects peuvent nécessiter une lecture manuelle.

L’attribut `locations` de `ps.inspect_sources(...)` repère les déclarations, y compris les chemins JSON et la ligne de l’affectation Python. Dans les exercices, `submitted_record` désigne la position dans le tableau déclaré à partir de 1, hors en-tête. Il s’agit du numéro d’enregistrement logique, qui reste utilisable même lorsqu’un champ CSV occupe plusieurs lignes physiques.

Les [exercices CSV](../examples/audit_exercises.csv), le [notebook](../examples/audit_exercises.ipynb) et le [script](../examples/audit_model.py) sont des modèles reproductibles. Les déclarations sont utiles pour rapprocher des montants sans deviner le sens de sorties en texte libre. Pour les contrôles DIC et les modèles de valorisation, voir le [guide PRIIPs](PRIIPS.md).

## Pièces admissibles

| Pièce | Paramètre et contenu |
|---|---|
| Développement | `development` reprend la population d’estimation et, si disponibles, ses réalisations et sorties. |
| Validation | Premier argument de `run`. Réalisations à maturité et scores historiques. Pour un modèle binaire, coder l’événement 1 et fournir une probabilité en décimal. |
| Population cible | `population` contient les prédicteurs et le segment sur le périmètre à couvrir. Les réalisations sont facultatives. En son absence, la validation sert de comparaison exploratoire et un constat de vigilance est ouvert. |
| Modèle | `model` reçoit un estimateur déjà ajusté et de confiance, ou une fonction retournant le score sur les seules covariables. Les fichiers soumis par `sources` ne sont jamais exécutés ou importés. |
| Scripts et notebooks | `sources` accepte des chemins locaux, un dictionnaire nom → texte ou octets, ou une liste de ces pièces. Chaque fichier porte un nom unique et pèse au maximum 16 Mio. |
| Règles | `rules` accepte une liste de `BacktestRule`, un tableau ou un fichier. Le [CSV fourni](../examples/audit_policy.csv) montre une politique complète. Fixer la politique avant de consulter les résultats. |
| Exercices déclarés | `submitted` contient une ligne par période, segment et indicateur. Un dossier incomplet peut être examiné sans accès à la base individuelle. |
| Explications externes | `contributions` contient l’identifiant, `base_value` et une colonne de contribution par variable, à l’échelle de la prédiction finale. Le rapprochement exige exactement les mêmes identifiants. |

Les tables acceptent CSV, Excel, Parquet, JSON tabulaire, listes de lignes et [moteurs habituels](DONNEES_VERSIONS.md). La lecture Excel ou Parquet nécessite le moteur correspondant. Les calculs sont locaux et bornés à 250 000 lignes par table. Les clés des observations doivent être stables et les colonnes déclarées présentes. Les noms `observed` et `predicted` désignent respectivement la réalisation et la sortie finale. Les autres rôles se paramètrent indépendamment des noms utilisés par l’établissement.

Le modèle peut être évalué à partir de scores seuls. L’absence de modèle empêche alors de reproduire les scores ou de perturber directement le prédicteur. Si seuls les fichiers de code sont disponibles, commencer par `ps.inspect_sources(["recette.py", "modele.ipynb"])`. Les trois sorties `inventory`, `operations` et `findings` recensent les empreintes, appels repérés et points à examiner.

### Déclarer les métadonnées sans exécuter le code

Les entrées déclaratives possibles sont un fichier JSON, un dictionnaire littéral de premier niveau nommé `POLYSTAT_AUDIT` dans un script ou une cellule, le champ `metadata.polystat_audit` du notebook ou le champ `polystat_audit` d’une sortie structurée `application/json`. Le moteur n’interprète ni les sorties HTML ni les textes imprimés comme des preuves chiffrées. Il refuse les déclarations contradictoires. Fournir chaque section une seule fois, depuis une pièce ou directement à l’API.

Le [script de démonstration](../examples/audit_model.py) présente les sections `design`, `variables` et `regulations`. Le [notebook reçu](../examples/audit_exercises.ipynb) contient `exercises`. Une déclaration peut aussi fournir une liste `rules`. Dans une revue indépendante, privilégier une politique distincte et vérifiée.

```python
POLYSTAT_AUDIT = {
    "variables": {
        "utilisation": {
            "definition": "Part tirée de la ligne",
            "sources": ["encours", "plafond"],
            "operation": "ratio",
            "available_at": "date_reception",
            "sign": 1
        }
    },
    "exercises": [
        {"period": "2023", "segment": "ALL", "metric": "auc", "result": 0.72,
         "direction": "min", "target": 0.70, "limit": 0.60}
    ]
}
```

Les opérations vérifiables sont `identity`, `ratio`, `difference`, `sum`, `product` et `log1p`. Deux sources sont attendues sauf pour l’identité et le logarithme. Une division par zéro ou un logarithme hors domaine produit une valeur manquante. Les valeurs sont comparées à tolérance absolue, y compris les masques de données manquantes. Une opération inconnue reste à instruire. Fournir `available_at` comme nom de colonne ou décrire la preuve de disponibilité dans `availability_evidence`. Le calcul est effectué sur les deux échantillons. Le code d’une transformation personnalisée nécessite une revue distincte.

## Interpréter la revue de modélisation

| Contrôle | Pièces et méthode |
|---|---|
| Conception | `purpose`, `population`, `outcome`, `horizon`, `method`, `assumptions`, `limitations`, `version`. Le moteur vérifie la présence des rubriques. Le validateur apprécie leur pertinence. |
| Qualité | Types, cardinalités, taux manquants, infinis, constantes, duplications de clés et empreintes des tables reçues. |
| Séparation | Avec `id_col`, une clé commune aux deux échantillons appelle une revue. Une même clé à la même date de décision ou, à défaut, à la même période entraîne un échec. Utiliser des clés stables et justifier le suivi longitudinal. |
| Maturité et antériorité | `maturity_col` donne la date de connaissance du résultat. `as_of` est la date d’arrêté en UTC. `decision_col` donne la date de décision. Les dates doivent être comparables. Une cible connue trop tard, avant décision ou sans date invalide les cohortes concernées. Les autres exercices restent examinables. |
| Représentativité | PSI, tests de changement de distribution, taux de données manquantes et segments de la population absents de l’apprentissage. Les poids de portefeuille ne corrigent pas automatiquement un biais de recrutement. |
| Variables | Reconstruction, recherche de proxys de cible, Pearson et Spearman avec effectifs par paire et tests ajustés, VIF sur les cas numériques complets. Une singularité est signalée. |
| Hypothèses | Le champ `sign` vaut 1 ou −1. Le signe de Spearman vérifie une association marginale dans chaque population. Les coefficients conditionnels, hypothèses causales et mécanismes de sélection doivent être examinés séparément. |
| Généralisation | Le gain vaut 1 − MSE du modèle / MSE d’une prévision constante fixée à la moyenne du développement. Pour les probabilités, la MSE est le score de Brier. L’écart de gain entre développement et validation signale un surapprentissage possible. Un gain faible dans les deux populations signale un sous-apprentissage possible. La dérive peut également produire un écart. |
| Sorties finales | La comparaison indépendante conserve la sortie soumise en cas de divergence. L’option `validation_options` transmet des contrôles supplémentaires au [moteur de validation indépendante](REVUE_SCIENTIFIQUE.md), par exemple des prédictions SQL alignées sur une clé, des variantes et des scénarios. |
| XAI | Contributions externes réconciliées sur toutes les clés, ou effets de Shapley locaux calculés par 32 permutations sur trois profils de score, relativement à la première observation de développement. Les résultats restent sensibles au choix de la référence et aux combinaisons de variables dépendantes. |
| Qualité du code | Analyse syntaxique statique, ordre d’exécution, erreurs enregistrées, appels dynamiques, jointures, transformations avant découpage, échantillons réservés, décalages futurs, graines et exceptions. Chaque alerte indique la pièce, la cellule et la ligne. Les noms des variables et l’ordre apparent du code sont des indices. Aucun contrôle statique ne remplace un test de reproduction en environnement isolé. |

Les seuils internes de revue se règlent dans `policy`. Les valeurs proposées sont `max_corr=.85`, `max_vif=10`, `max_psi=.20`, `max_missing=.20`, `max_skill_gap=.10`, `min_skill=0` et `min_n=30`. Elles doivent être justifiées au regard du portefeuille et du dispositif de validation. La tolérance de rapprochement est `1e-8` par défaut. Ajuster cette tolérance lorsque les chiffres soumis sont arrondis et conserver la justification.

## Backtesting par exercice

```python
rules = [
    ps.BacktestRule("auc", "min", .70, .60, min_n=100, min_events=10),
    ps.BacktestRule("brier", "max", .10, .13),
    ps.BacktestRule("bias", "abs", .015, .035),
    ps.BacktestRule("oe", "range", [.9,1.1], [.8,1.2]),
]
engine = ps.BacktestEngine(rules, parameter="pd", observed="default", predicted="score",
                           period="year", segment="segment", expected_periods=[2021,2022,2023])
table = engine.run(validation, reference=dev, submitted=[
    {"period":2023, "metric":"auc", "result":.72, "target":.70, "limit":.60}
])
print(table[["period","segment","metric","target","limit","measured","reported","status"]])
```

- `min` exige une valeur au moins égale à la cible. `max` exige une valeur au plus égale. `abs` compare la valeur absolue. `range` utilise une bande cible incluse dans une bande de tolérance. Dans un CSV, écrire les bandes comme tableaux JSON dans des champs entre guillemets.
- Les limites sont inclusives. `pass` indique une cible atteinte, `watch` une valeur tolérée au-delà de la cible, `fail` une limite franchie et `unavailable` une preuve absente ou un calcul inexploitable. Quand la limite est omise, elle prend la valeur de la cible.
- La clé réservée `ALL` représente l’ensemble. L’absence de période ou de segment dans le fichier déclaré correspond au total de cet axe. Un doublon de clé est refusé. `expected_periods` rend visibles les exercices manquants. Le moteur produit les résultats globaux, par période, par segment et par croisement.
- Les métriques communes comprennent `n`, `observed`, `predicted`, `bias`, `abs_bias`, `mae`, `mse`, `rmse`, `r2`, `somers_d`, `concordance`, `economic_bias`, `effective_n`, `oe` et `psi`. Le biais est prévision moins réalisation. O/E est le rapport des moyennes observée et prévue. Le PSI compare les scores non pondérés à la référence correspondante.
- Pour les cibles binaires, ajouter `events`, `auc`, `gini`, `ks`, `average_precision`, `brier`, `calibration_intercept` ou `calibration_slope`. Les poids non négatifs sont fournis par `exposure`. Les conditions de volume portent sur les poids strictement positifs. Une AUC à classe unique reste indéterminée.
- `measured` est le résultat recalculé. `reported` est la valeur déclarée. Le champ `gap` vaut recalculé moins déclaré. `reconciliation` et `policy_match` distinguent les écarts de résultats et de règles. `reported_status` qualifie la déclaration selon la politique retenue. Un résultat déclaré seul ne valide jamais le contrôle indépendant.
- Pour chaque résultat soumis, le rapprochement des seuils exige `direction`, `target` et `limit`. Si une partie seulement est fournie, un écart sur les éléments présents reste signalé. Sinon le contrôle incomplet reste indéterminé.
- Le verdict global donne la priorité aux échecs, puis aux éléments indéterminés et aux points de vigilance. Lire le tableau complet pour localiser les réserves. Les intervalles bootstrap et contrôles individuels du modèle figé sont accessibles dans `result.validation` lorsque les réalisations sont valides.

## Traçabilité réglementaire et actions

Chaque ligne de `regulations` déclare `reference`, `jurisdiction`, `version`, `requirement`, `controls`, `owner` et `evidence`. Les bornes `valid_from` et `valid_to` sont facultatives et inclusives. `evidence` désigne exactement une pièce ou une table renseignée. Les identifiants de `controls` correspondent à la colonne `id` de `findings()`. Une référence inconnue ou hors période reste à instruire. L’exemple utilise le [manuel de supervision de l’EBA sur la validation IRB](https://www.eba.europa.eu/sites/default/files/document_library/Publications/Reports/2023/1061495/Supervisory%20handbook%20on%20the%20validation%20of%20IRB%20rating%20systems%20revised.pdf#page=63) comme support documentaire.

Le moteur contrôle la couverture documentaire déclarée. L’établissement détermine les textes applicables, leur version, les exceptions et les critères de décision. Une preuve référencée nécessite une lecture de fond. Le rapport ne délivre aucune certification réglementaire.

Les réserves acceptent un dictionnaire `actions` par identifiant de contrôle avec `owner`, `due_date`, `disposition` et `evidence`. L’état `clos` exige un responsable et une preuve. Clore une action laisse visible le résultat technique initial.

## Utilisation dans Dataiku DSS

1. Installer Polystat dans l’environnement Python de la recette. Le connecteur utilise les interfaces [Dataset](https://developer.dataiku.com/latest/api-reference/python/datasets.html) et [Managed Folder](https://developer.dataiku.com/latest/api-reference/python/managed-folders.html) disponibles dans DSS.
2. Déclarer dans le Flow les entrées développement, validation, population et exercices nécessaires. Une recette peut utiliser les seules tables dont elle dispose. Les exercices utilisent le format long décrit ci-dessus.
3. Déposer les pièces dans un dossier géré d’entrée. Utiliser les chemins exacts renvoyés par `list_paths_in_partition()`. Pour les dossiers distants, le lecteur utilise `get_download_stream` et ne demande aucun chemin de système de fichiers local.
4. Créer deux datasets de sortie dédiés et un dossier géré pour le rapport. Adapter les noms et identifiants dans la [recette Python fournie](../examples/dataiku_audit_recipe.py). Les sorties demandées sont écrites avec `write_with_schema` et le rapport avec `upload_data`. Une exécution peut remplacer ces sorties. Utiliser un chemin versionné pour conserver les éditions précédentes.
5. Les objets API peuvent être transmis directement à `ps.audit_dataiku`. Les noms sont résolus uniquement dans l’environnement DSS. La lecture par lots `iter_dataframes` est suivie d’une matérialisation locale, avec arrêt si `max_rows` est dépassé. Filtrer ou agréger en amont pour les grandes tables.

La recette lit les résultats déclarés dans le dataset `audit_exercises`. Pour utiliser le notebook d’exemple à la place, enlever l’argument `exercises` et ajouter `"audit_exercises.ipynb"` à `paths`. Adapter les règles aux métriques déclarées.

L’adaptateur a été testé avec des interfaces simulées. Valider sur l’instance cible le compte de service, les droits sur les dossiers, les schémas de sortie, les dates, les volumes et le rapprochement des écritures avant mise en exploitation.
