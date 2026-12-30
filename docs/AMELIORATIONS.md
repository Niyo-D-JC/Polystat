# Améliorations prioritaires

## Séries temporelles et imputation

- Comparer les modèles à des prévisions historiques horodatées de facteurs. Intégrer les révisions
  macroéconomiques et les dates de publication aux calendriers de chaque série.
- Étendre la validation aux prévisions hiérarchiques réconciliées entre plusieurs entités.
  Tester les ruptures en ligne et étudier la calibration des bandes lors des changements de régime.
- Ajouter des imputations multiples stochastiques avec agrégation des estimations et des variances.
  Mesurer la sensibilité aux absences liées aux valeurs non observées.

## Tâches spécialisées

- Tester les politiques apprises sur des trajectoires indépendantes avec les probabilités de la politique historique.
- Étendre le classement aux requêtes datées et la recommandation aux nouveaux utilisateurs. Comparer les liens proposés aux arêtes apparues ultérieurement.
- Mesurer la sensibilité de l’uplift à la confusion non observée et à l’écrêtage des propensions.
- Évaluer les masques par image sur des annotations indépendantes et auditer le risque de réidentification avant diffusion de données synthétiques.

## Validation, versions et exploitation

- Étendre les [notebooks générés](STARTER.md) aux panels multi-actifs et aux calendriers de places.
  Mesurer la sensibilité aux longueurs de blocs et aux retards de publication.
- Évaluer la sélection de variables stables par validation imbriquée sur des portefeuilles autorisés.
  Comparer la perte prédictive et la réduction des alertes de dérive avant toute exclusion automatique.

- Confronter les décisions du [moteur de compétition](VALIDATION.md) à des jeux externes
  autorisés. Étudier l’effet des seuils de pondération et la robustesse sur des périodes de crise.
- Qualifier les pilotes SQL et Spark sur l’infrastructure cible. Mesurer mémoire, temps de réponse
  et coûts de transfert avec des distributions réalistes. L’entraînement demeure local.
- Relier le [registre des versions](DONNEES_VERSIONS.md) aux habilitations et aux politiques
  de conservation de l’établissement. Tester les restaurations dans un environnement isolé.
- Étendre le [pont IFRS 9](STRESS_ATTRIBUTION.md) aux changements de durée résiduelle
  et de référentiel de scénarios. Vérifier les hypothèses contrefactuelles avec les métiers.

## Risque de crédit

- Valider les seuils des classes sur plusieurs cohortes matures. Définir les tolérances par produit et unité de risque, analyser les inversions récurrentes et mesurer la perte de discrimination liée au regroupement.
- Valider les projections des dossiers ouverts sur plusieurs arrêtés historiques. Modéliser les cures, les redéfauts et les tirages après défaut. Justifier le choix des fenêtres de ralentissement par segment.
- Réentraîner les modèles dans le bootstrap, mesurer la dépendance temporelle et tester la robustesse des marges sur plusieurs cycles. Conserver un registre des anomalies et des décisions de revue.
- Mesurer les erreurs des scénarios macroéconomiques hors période. Étendre le calcul aux actifs acquis ou créés dépréciés, aux restructurations et aux règles de sortie de défaut de chaque établissement.
- Versionner les règles locales d’éligibilité, planchers, pondérations et garanties. Rapprocher les RWA du crédit avec les autres risques avant tout calcul à l’échelle de l’établissement.

## Climat et ESG

- Rapprocher les identifiants groupe, entreprise, facilité, titre et site sur un portefeuille réel autorisé. Mesurer les expositions sans données, les retards et la part de proxies par secteur.
- Intégrer des cartes d’aléas et des trajectoires macroclimatiques versionnées. Valider les courbes de dommage sur sinistres observés, la corrélation spatiale, les cumuls de périls et les clauses d’assurance.
- Calibrer les sensibilités par secteur, zone et horizon. Tester des variantes de répercussion du coût carbone, d’adaptation et de couverture d’assurance. Rapprocher le choc du scénario macroéconomique pour isoler les doubles comptes.
- Étendre l’attribution des émissions aux autres classes d’actifs et contrôler les doubles comptes de chaîne de valeur. Faire valider les conventions de qualité et les règles d’exclusion par une fonction indépendante.
- Backtester les allocations sur données datées avec frais de transaction, limites de rotation et contraintes sectorielles. Tester des structures de spreads et de volatilité par maturité.

## Pricing et gestion de portefeuille

- Intégrer calendriers de paiement, conventions de décompte des jours, intérêts courus et courbes distinctes pour projection et actualisation.
- Ajouter des dividendes discrets et une calibration de surface sous contraintes d’absence d’arbitrage. Tester les barrières en surveillance continue et les sensibilités des paiements discontinus.
- Comparer la sélection de titres à une optimisation exacte sous contrainte de cardinalité. Intégrer les entrées et sorties historiques de l’indice, un délai d’exécution et des coûts variables de liquidité.

## 1. Fiabilité des données et des prévisions

- Intégrer le calendrier exact de chaque place, ses demi-séances et jours fériés. Afficher
  une date cible en plus du nombre de séances et prendre en compte la clôture dès confirmation.
- Contrôler les cours ajustés, les fractionnements, dividendes, suspensions, trous et corrections.
  Conserver des historiques datés tels qu’ils étaient disponibles à chaque prévision.
- Étendre la validation à plusieurs actifs, périodes et régimes de volatilité. Réserver une période
  finale indépendante de tout choix de méthode. Suivre la couverture des plages et les écarts
  au cours inchangé. Estimer l’incertitude avec un rééchantillonnage par blocs.
- Ajouter des tests d’intégration optionnels sur des flux autorisés d’actions et d’ETF.
  Mesurer le retard de cotation effectif et distinguer marché fermé, quota atteint et panne réseau.

## 2. Usage quotidien

- Permettre le changement d’actif et d’intervalle depuis la page, avec liste de suivi,
  comparaison en base 100, corrélations glissantes et alertes de seuil configurables.
- Mutualiser les lectures de flux, mettre en cache les clôtures et actualiser les indicateurs
  de façon incrémentale. Tester la reprise après une longue déconnexion.
- Ajouter des indicateurs de liquidité et un second fournisseur de contrôle lorsque les droits
  de diffusion le permettent. Séparer clairement données différées et données en direct.
- Harmoniser la langue des vues historiques et proposer des alternatives textuelles accessibles
  pour chaque graphique. Paginer les grandes tables et réduire le poids des rapports autonomes.

## 3. Bibliothèque statistique

- Ajouter une intégration continue Windows et Linux sur plusieurs versions de Python, pandas et
  scikit-learn. Anticiper la migration du paramètre de pénalisation des régressions logistiques.
- Tester les options SHAP, CatBoost et XGBoost et les exemples sur des jeux de validation
  autorisés. Documenter les performances sur de grands volumes.
- Étendre la purge par groupe, date et maturité des cibles déjà disponible dans `AutoCompetition`
  aux sélections imbriquées de `RobustSurvivalExperiment`. Étudier la calibration à horizon fixe.
- Accepter directement les dates horodatées dans `LandmarkFeatures` et automatiser
  l’apprentissage des catégories dans chaque pli de validation imbriquée.
- Prévoir une migration vérifiée des anciens modèles persistés si des exemples historiques et
  les sources de la version 0.1.0 deviennent disponibles.
