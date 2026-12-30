# Hypothèses et limites scientifiques

## Partitions
Le train est le seul jeu utilisé pour estimer les paramètres du scorecard et
du modèle. Test et OOT ne servent qu'à l'évaluation. Il faut définir une
date de disponibilité pour chaque variable, et exclure variables protégées,
futures ou proxies inappropriés. La librairie ne détermine pas automatiquement
l'admissibilité d'une variable métier.

## Risque de crédit

Le [guide Crédit](CREDIT.md) détaille les cohortes de défaut, le choix des modèles,
l’actualisation des recouvrements et l’estimation des marges de conservatisme.
Le [guide à maturité](CREDIT_LIFETIME.md) distingue les pertes comptables pondérées
par scénario des paramètres de capital et expose les limites des simulations.

## ChiMerge

Les [partitions de covariables](DISCRETISATION.md) sont apprises séparément dans chaque pli.
Leurs tests de séparation et de stabilité doivent être examinés sur une population indépendante.

Pré-bins de quantiles disjoints, table 2 lignes par paires de bins adjacents,
colonnes de classes. La plus forte p-value indique le plus faible désaccord
statistique (contrairement à la fusion du p minimal dans le script fourni).
On fusionne jusqu'au maximum de bins, puis si la similarité justifie ou que
le support est insuffisant. Les p-values sont des heuristiques de binning,
non des tests confirmatoires après sélection.
WOE = log(share non-event / share event), smoothing additif.
Le score PDO élevé correspond à un PD plus faible. La normalisation 0–1000
est apprise sur les bornes train et n'est pas ajoutée aux contributions PDO.

## Inférence
OLS HC3 suppose une structure d'observations adaptée; la covariance cluster/HAC
n'est pas substituée à HC3. Test F affiché classique. Logit MLE et Cox MLE
sont non pénalisés, avec covariance par information observée et tests Wald
asymptotiques. La séparation, la faible fréquence des événements ou un design
singulier peuvent rendre les résultats invalides; ces cas sont signalés ou refusés.
Les p-values après sélection de variables sont descriptives, pas confirmatoires.
Cox pénalisé et stabilité de signe n'ont pas de p-values MLE automatiques.
Les résidus de Schoenfeld sont disponibles pour examiner l'hypothèse PH.

## Tables longitudinales

`LandmarkFeatures` part d’une table principale avec une ligne par entité.
L’identifiant doit être unique et renseigné. Chaque table auxiliaire précise sa clé
avec `id_col` si elle diffère de celle de la table principale. Les lignes sans
correspondance sont refusées. Une table vide conserve ses en-têtes.

- `anchor` désigne un instant numérique commun ou une colonne d’instants. Exprimer
  les dates, les fenêtres, les pentes et les échelles de récence dans une unité cohérente.
  Les deux bornes des fenêtres sont incluses et relatives à la coupure.
- `baseline` énumère uniquement les variables connues à la coupure. Le constructeur
  refuse l’identifiant, la colonne de coupure, la cible et le domaine déclarés.
  Vérifier la disponibilité réelle des autres variables avant de les inclure.
- `measurements` décrit les mesures, leur date et les valeurs à agréger.
  Les bornes de validité `bounds` utilisent les noms de sortie. Les doublons d’un
  même instant sont réduits à leur médiane. Pour une variable dérivée de plusieurs
  lignes, appliquer `ps.as_of` avant tout calcul susceptible de consulter le futur.
- `histories` utilise `start_col` et, si disponibles, `end_col` et `category_col`.
  Un événement terminé après la coupure ne contribue ni aux fins ni aux durées.
  Les catégories sont fixées par `levels` ou apprises sur les historiques passés
  lors de `fit`. Les catégories inconnues sont comptées dans une colonne distincte.
  Pour une validation avec apprentissage des catégories, ajuster la préparation
  dans chaque pli ou fixer à l’avance un dictionnaire indépendant des données.
- `recipe=ps.FeatureRecipe(...)` calcule les interactions après assemblage.
  L’opération `sum` préserve une ligne entièrement manquante. `count_known` compte
  les valeurs numériques renseignées. `structural_zero` complète une valeur
  manquante de `a` uniquement si son total `b` est connu et nul.
  `recency` calcule 1 / (1 + âge / tau) pour un âge positif ou nul et tau positif.

La méthode `target` soustrait la coupure de `time_col` et exige une durée positive
et un événement binaire. Les colonnes de résultat sont `duration` et `event`.
`domains` retourne la colonne `domain_col` indexée comme les variables.
`predict_by_domain` attend une série de même index ou un tableau dans le même ordre.
`prediction_frame` peut aligner les résultats sur un modèle de fichier avec `template`.
Les identifiants doivent alors correspondre exactement une fois chacun.

## Survie
Censure à droite, durées positives. Deux observations de même durée sont
comparables seulement si l'une a événement et l'autre est censurée. Le
risque élevé signifie un événement plus précoce. Le C-index macro de domaine
moyenne les domaines évaluables, détails disponibles séparément. La génération
des paires d'entraînement est bornée et reproductible; le score exact utilise un arbre de Fenwick en O(n log n). Les noyaux exacts ont un plafond de taille par défaut.
Le choix des hyperparamètres des candidats est fixé dans le catalogue
avant CV, la recette/pondération est sélectionnée dans les plis internes.
Les stress tests sont des scénarios synthétiques, pas des validations
cliniques. Une sélection par stress peut ne rien améliorer sur du réel.
La bootstrap d'observations fixes est conditionnelle aux prédictions déjà
entraînées; une ligne doit correspondre à une entité indépendante. Pour
des observations longitudinales répétées, agréger par entité ou utiliser
un bootstrap à clusters spécifique. La gestion des horizons de label/purge
et des folds simultanément temporels et groupés reste à définir.
La discrétisation du hazard omet les bins censurés en cours d'intervalle.
Les pseudo-cibles martingales ne sont pas probabilités de survie calibrées.
Le score de risque des ensembles ne doit pas être interprété en PD à un horizon.

## Transport de domaine
L'AUC d'un classificateur domaine mesure la séparabilité; elle n'établit pas à
elle seule l'hypothèse de covariate shift. Les rapports de densité sont
estimés cross-fit, corrigés des proportions sources/cibles, tronqués et
rétrécis vers 1; ESS et overlap peuvent refuser l'adaptation.
L'alignement quantile couvre uniquement les variables explicitement autorisées,
préserve l'ordre intra-variable, mais peut effacer un effet légitime. Une
adaptation de batch cible est transductive. Le gate sur proxies source est
seulement un filtre préalable; il ne constitue pas de preuve de transportabilité.
Ne jamais utiliser les labels cibles pour régler l'adaptation.
L’adaptation par lot et le reclassement par domaine demandent une activation explicite.

## Visualisation et marchés

Les figures Plotly sont interactives dans les notebooks compatibles et les rapports autonomes.
Matplotlib reste disponible dans `polystat.static`. Seul le suivi local demandé explicitement
ouvre une connexion au fournisseur. Les calculs à partir d’un tableau sont hors ligne.
Voir [la méthode de prévision et les contrôles chronologiques](MARCHES.md).

## Portée de la validation

Les tests utilisent des jeux synthétiques, y compris pour l’exemple de compétition.
Les données réelles de compétition, les options XGBoost, CatBoost et SHAP
et les sources historiques absentes du dépôt ne font pas partie de cette validation.
