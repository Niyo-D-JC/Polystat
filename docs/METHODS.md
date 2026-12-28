# Hypothèses et limites scientifiques

## Partitions
Le train est le seul jeu utilisé pour estimer les paramètres du scorecard et
du modèle. Test et OOT ne servent qu'à l'évaluation. Il faut définir une
date de disponibilité pour chaque variable, et exclure variables protégées,
futures ou proxies inappropriés. La librairie ne détermine pas automatiquement
l'admissibilité d'une variable métier.

## ChiMerge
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
Le preset n'active pas automatiquement l'adaptation transductive.

## Visualisation
Les graphiques Matplotlib sont exportés avec thème uniforme. Le dashboard est
une interface HTML hors ligne de consultation : filtres, tris, exports CSV
et comparateur de métriques. Aucune intégration serveur ou authentification
n'est incluse. Si un serveur Dash/Plotly est souhaité, ajouter une couche
d'interface optionnelle autour des mêmes tables. Aucune comparaison objective
avec ggplot2 n'est revendiquée.

## Tests externes manquants
XGBoost/CatBoost et SHAP : adaptateurs optionnels, non exécutés dans cet
environnement. La vraie base Novartis n'était pas jointe. Le preset et les
notebooks sont vérifiés sur fixtures synthétiques. Le dépôt v0.1.0 original
est absent du workspace, la fusion complète reste à effectuer via le script.
