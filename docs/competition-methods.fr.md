# Onze stratégies de compétition et leurs conditions de réemploi

Les références 01 à 11 suivent l’ordre des fichiers transmis. Les numéros de cellule
commencent à 1 et incluent les cellules Markdown et les cellules vides. Les douze
premiers caractères du SHA-256 permettent de retrouver la version analysée. Cette
lecture statique distingue ce qui est programmé, ce qui est importé sous forme de
scores et ce qui reste à vérifier. Les classements annoncés dans les noms de
fichiers n’ont pas été reproduits.

Le [guide du module](competition.md) et le [notebook exécutable](../notebooks/30_competition_pipelines.ipynb)
présentent les méthodes avec des noms de variables indépendants des sources.

## Choisir une unité de validation

| Question | Unité à isoler | Mesure principale à envisager |
| --- | --- | --- |
| Le modèle classe-t-il correctement les événements rares ? | Individu, contrat ou groupe indépendant | AUC ROC, précision moyenne et prévalence |
| Les probabilités sont-elles fiables ? | Population de déploiement indépendante | Brier ou perte logarithmique et calibration |
| Peut-on généraliser à un nouveau territoire ? | Territoire entier | Score par territoire et dispersion |
| Peut-on prévoir une grandeur continue ? | Bloc temporel futur ou groupe indépendant | RMSE, MAE et biais |
| Le bon candidat figure-t-il parmi les k premiers ? | Individu avant création des variantes | Taux de succès à k et rang réciproque moyen |
| Reconstruit-on des observations passées ? | Bloc entier sans chevauchement avec l’apprentissage | Métrique de la tâche et couverture des observations admissibles |

Conserver un échantillon final indépendant avant tout choix de méthode, de variable,
de profondeur d’arbre, de seuil ou de poids. Les prédictions hors pli, aussi appelées
OOF, servent à construire le deuxième niveau. Dès qu’elles ont servi à ajuster ce
niveau, elles ne permettent plus d’en mesurer honnêtement la performance finale.

## 01 · Modèles de proximité par segment

**Référence** `0fd2629662cd`, cellules 7–9, 13–22 et 24–26.

Le code écarte les variables manquantes à au moins 80 %, remplace les absences
d’une grandeur continue par sa moyenne et utilise une sentinelle pour une famille
de réponses. Il ajuste un LightGBM par grande zone. Dans chaque zone, les cinq
plis sont équilibrés sur une subdivision géographique. Il calcule l’AUC locale et
globale sur les scores hors pli, puis moyenne les prévisions des cinq modèles.

**Réemploi.** `CompetitionFeatures(max_missing=.8, fill=...)` puis
`CompetitionPipeline(segment_col=..., stratify_col=..., folds=5)`. La stratification
équilibre les populations. Elle ne mesure pas la capacité à traiter un domaine
jamais vu. Pour cette question, utiliser `domain_col`. Estimer les moyennes dans
les plis. Le score commenté dans le fichier, proche de 0,51, ne démontre aucun
avantage du découpage. Comparer au modèle global sur les mêmes observations.
Les segments rares, constants, inconnus ou incomplets en classes utilisent le
modèle commun. Le module conserve l’ordre initial des lignes.

## 02 · Empilement multiclasse de trois sources

**Référence** `a0bd69f2241f`, cellules 5–6, 10–16 et 19–30.

Le jeu de départ est un ensemble d’indicateurs de possession. On masque
successivement chaque élément détenu. Chaque panier ainsi obtenu devient une
requête indépendante de classement. Pour chaque candidat admissible, le code
joint les trois scores de base provenant de fichiers de pli. Un pivot construit
une ligne par requête et une colonne par couple modèle–élément. La cible devient
le nom de l’élément caché. Quatre classifieurs CatBoost de profondeurs, de tailles
et de graines différentes fournissent une probabilité moyenne par classe.

**Réemploi.** `masked_item_examples` produit les deux représentations.
`align_predictions` assemble les scores et `CandidateStacker(mode="multiclass")`
réalise le pivot. Le masque d’admissibilité distingue une absence structurelle
d’un score réellement nul. Toutes les variantes d’un même individu doivent
partager un pli. La génération d’une clé de requête par ordre de ligne est
fragile après tri. Conserver la correspondance avec l’entité et le pli.

## 03 · Diversifier les sources avant le pivot

**Référence** `db85533c90cb`, cellules 5–6, 10–16 et 19–32.

La même logique utilise sept tables de scores. Les chemins suggèrent des
variantes de boosting, un réseau convolutif et un réseau dense. Le notebook
lit leurs sorties. Il ne contient pas l’apprentissage de ces sept modèles.
L’étage final réutilise quatre classifieurs multiclasses.

**Réemploi.** Le nombre de sources est libre. En présence de m candidats et
de s modèles, le pivot de Polystat possède m × (s + 1) colonnes, en comptant
l’admissibilité. Comparer sur le même jeu indépendant le coût, la qualité,
les corrélations d’erreurs et le gain marginal de chaque famille. Vérifier la
provenance des fichiers OOF. Un nom de fichier ou un tri identique ne garantit
pas que la requête ait été exclue de l’apprentissage.

## 04 · Combinaison pondérée en deux étages

**Référence** `f8dc0980922a`, cellules 2–4.

Le premier mélange accorde 65 %, 10 % et 25 % à trois solutions. Il reçoit
ensuite 85 % du poids final, le solde de 15 % allant à la solution binaire.
Les poids équivalents à plat sont 55,25 %, 8,5 %, 21,25 % et 15 %. Ce calcul
décrit une règle fixée dans le code. Aucune optimisation sur validation
indépendante ne la justifie dans ce fichier.

**Réemploi.** `blend_predictions` accepte des tables ou des CSV et des poids
nommés. Vérifier l’égalité exacte des clés, la classe positive, l’échelle et le
traitement des éléments connus. Comparer à la moyenne simple. Ne pas retenir ces
poids comme valeurs par défaut. Plusieurs solutions partagent les mêmes modèles
de base et peuvent répéter les mêmes erreurs.

## 05 · Prédiction directe de l’élément masqué et vote probabiliste

**Référence** `64d1a2bd4e86`, cellules 7–8, 13–22 et 26–36.

L’élément retiré devient directement la cible. Le modèle reçoit le reste des
indicateurs, des attributs de contexte, le jour de semaine et un écart d’années.
LightGBM et XGBoost sont moyennés sur cinq plis stratifiés. CatBoost et un vote
probabiliste sont ajustés séparément. La dernière combinaison pondère leurs
quatre sorties à 40 %, 20 %, 30 % et 10 %. Les possessions déjà connues sont
ensuite représentées par des scores de 1 selon le contrat de sortie.

**Réemploi.** `MaskedItemRecommender(mode="multiclass")` accepte des estimateurs
nommés. Utiliser une différence signée pour détecter les dates incohérentes et
apprendre le vocabulaire dans chaque pli. Le découpage initial après augmentation
peut placer deux versions du même panier dans des plis distincts. Polystat groupe
les variantes par entité. Les scores des candidats admissibles sont renormalisés.
`known="one"` est réservé à une grille de possessions complète. Une telle grille
ne constitue plus une distribution de choix sommant à 1.

## 06 · Empilement binaire par candidat

**Référence** `259bfed59f08`, cellules 5–6 et 10–18.

Chaque couple requête–candidat forme une ligne. Le candidat caché est positif,
les autres candidats admissibles sont négatifs. Les sept scores externes forment
les variables explicatives. Deux variantes de chacune des familles LightGBM,
XGBoost et CatBoost produisent six probabilités dont le code prend la moyenne.

**Réemploi.** `CandidateStacker(mode="binary")` accepte des scores déjà calculés.
`MaskedItemRecommender(mode="binary", stack_mode="binary", ...)` génère les deux
niveaux localement. Les probabilités binaires n’ont aucune obligation de sommer
à 1. Les entités riches en possessions produisent davantage de requêtes.
Comparer les indicateurs par requête et par entité. Contrôler que chaque
paramètre de profondeur ou de nombre d’arbres est bien reconnu par l’estimateur.

## 07 · Régression avec fréquences, sommes et bornes

**Référence** `8e6bd7d40db0`, cellules 6 et 8–11.

Le code remplace plusieurs variables de contexte par leurs effectifs, somme des
composantes thématiques, puis applique une régression LightGBM régularisée sur
dix plis mélangés. Il rapporte la RMSE par pli et sur les prévisions hors pli,
moyenne les dix prévisions de test et borne la sortie entre deux constantes.

**Réemploi.** Les opérations `count`, `frequency` et `sum` séparent effectif,
proportion et total. Les fréquences sont estimées uniquement sur l’apprentissage.
Utiliser `task="regression"` et `clip=(borne_basse, borne_haute)` si les bornes
sont justifiées par la définition de la grandeur. Avec `clip="train"` elles
sont estimées dans le pli. Mesurer aussi la MAE, le biais et l’effet sur les
extrêmes. Isoler dates ou territoires lorsque les observations sont dépendantes.

## 08 · Jointures, géométrie et variables de contexte

**Référence** `047cc05f5496`, cellules 7, 11–13 et 20–26.

Une table auxiliaire enrichit les événements. Le code extrait l’heure, combine
identité et heure, multiplie une moyenne par son effectif, calcule une direction
géographique, crée des indicatrices de seuil et agrège les directions par groupe
avec moyenne, minimum, maximum et écart-type. Il ajoute un sinus et un cosinus,
puis ajuste un classifieur CatBoost avec traitement catégoriel natif, validation
stratifiée 80/20, arrêt anticipé et calcul GPU demandé. La sortie est une classe.

**Réemploi.** `join_lookup` rejette les relations qui multiplieraient les lignes.
Les opérations `calendar`, `cross`, `product`, `bearing`, `threshold`,
`aggregate` et `cyclic` rendent ces calculs paramétrables. Pour un cycle de
sept jours, l’angle vaut 2π × jour / 7. Le cap est une direction en degrés,
pas une distance. Une moyenne arithmétique entre 359° et 1° serait trompeuse.
Pour une direction moyenne, agréger les composantes sinus et cosinus. Si toutes
les alternatives d’une demande sont disponibles simultanément, les résumer
avant le découpage par demande. Sinon, utiliser uniquement les informations
connues au moment de la décision. Les seuils issus de l’exploration doivent être
fixés dans l’apprentissage.

## 09 · Deux familles d’arbres sur les mêmes plis

**Référence** `8b96e8173369`, cellules 8, 12 et 19–26.

Deux attributs territoriaux sont encodés puis déclarés catégoriels. CatBoost
et LightGBM utilisent les mêmes cinq plis équilibrés sur une population
auxiliaire. Le code mesure l’AUC de chaque famille, moyenne les prévisions de
ses plis puis accorde un poids de 50 % à chacune.

**Réemploi.** `CompetitionPipeline(stratify_col=..., models=...)` conserve
les mêmes partitions pour tous les candidats. L’encodage `ordinal` réserve
−1 aux modalités inconnues. Le prétraitement par défaut prévoit un groupe
résiduel pour les catégories rares. En présence de champs catégoriels natifs,
adapter les types et la configuration de l’estimateur. Examiner aussi la
calibration, la précision moyenne et la stabilité par population.

## 10 · Architecture séquentielle et contrôle de l’apprentissage

**Référence** `7afc00d6489a`, cellules 9–15 et 18–23.

Le notebook décrit une régression sur séquences et attributs de contexte.
L’architecture combine des représentations apprises, des blocs récurrents
bidirectionnels résiduels, des convolutions, un mécanisme d’attention et une
sortie continue. La procédure prévoit un entraînement par lots, une validation
par groupes sur dix plis, un suivi de la perte quadratique, une sauvegarde par
pli et une moyenne des prédictions. Les résultats annoncés ne sont pas vérifiés.

**Réemploi.** Les principes repris dans le moteur tabulaire sont l’isolation des
groupes, les prédictions hors pli, un historique de scores mesurés et la sélection
d’un budget d’apprentissage sur validation interne. Le réseau spécialisé n’est
pas porté dans Polystat. La cellule 14 réinitialise l’état de l’arrêt anticipé
à chaque époque et écrit une valeur aléatoire dans le journal de validation.
Ce journal ne constitue donc pas une preuve de performance du modèle.

## 11 · Mesures temporelles et exclusion de journées entières

**Référence** `f321af890bd1`, cellules 4, 9–11 et 13–15.

Le code décompose un horodatage, croise jour et heure puis mois et jour,
ordonne les observations et calcule les deux voisins de chaque mesure ainsi
que leurs différences. Les cinq plis gardent chaque journée dans un seul bloc.
Un LightGBM fournit les probabilités. Leur moyenne est convertie en classes
avec un seuil strictement supérieur à 0,5. L’entraînement suit l’AUC, tandis
que la validation publiée par le code suit le taux de bonnes classifications.

**Réemploi.** `ordered_features` conserve l’ordre d’entrée et isole les séries.
Le décalage positif pointe vers le passé. Les noms des deux décalages du fichier
peuvent prêter à confusion. Un décalage négatif utilise le futur. Il exige
`retrospective=True` pour une reconstruction hors ligne. Pour prévoir, préférer
`CompetitionFeatures` avec `lag` ou `lag_diff` et une séparation chronologique
par `time_col`. Grouper par journée ne suffit pas à empêcher une journée future
de servir à prédire une journée passée. Le seuil de Polystat inclut l’égalité.
Pour reprendre la convention stricte, appliquer explicitement `scores > 0.5`.

## Contrôles communs avant soumission

1. Écrire les rôles des colonnes et la liste des variables réellement disponibles.
   Écarter identifiants techniques, dates de connaissance et totaux révélant
   l’élément caché. Ne jamais identifier le test par exclusion d’identifiants
   après concaténation.
2. Conserver un jeu indépendant. Archiver les clés des observations et des plis,
   les frontières temporelles, les graines, le schéma des classes et les versions.
   Une même entité ne doit pas se trouver de part et d’autre d’une séparation
   destinée à tester la généralisation à de nouvelles entités.
3. Ajuster les transformations, les imputations et le nombre d’itérations sans
   consulter les réponses du pli d’évaluation. L’arrêt par budgets de Polystat
   utilise des réentraînements successifs. Le coût diffère d’un arrêt natif
   surveillant chaque itération.
4. Réconcilier chaque table de scores sur la clé complète. Documenter les sources
   externes. Le moteur peut contrôler l’alignement et la finitude des valeurs,
   sans prouver que les modèles externes ont exclu leurs lignes de validation.
5. Comparer le meilleur modèle simple, la moyenne uniforme, les poids déclarés
   et l’empilement sur une population réservée. Si cette comparaison détermine
   le choix final, prévoir encore un test indépendant ou une validation imbriquée.
6. Vérifier la forme de sortie attendue, les valeurs admissibles et l’ordre du
   gabarit avant d’écrire le CSV. Aucun des fichiers privés n’est embarqué dans
   la bibliothèque.
