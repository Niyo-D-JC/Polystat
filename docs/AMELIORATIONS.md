# Améliorations prioritaires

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
- Tester les options SHAP, CatBoost et XGBoost et les préréglages sur des jeux de validation
  autorisés. Documenter les performances sur de grands volumes.
- Combiner groupes et dates dans la validation en survie, en tenant compte du délai de disponibilité
  des cibles. Étudier la calibration des probabilités à horizon fixe.
- Prévoir une migration vérifiée des anciens modèles persistés si des exemples historiques et
  les sources de la version 0.1.0 deviennent disponibles.
