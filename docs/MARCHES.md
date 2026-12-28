# Marchés financiers avec Polystat

**Orientations purement statistiques. Ces résultats ne constituent pas des conseils en investissement.**
Les pertes sont possibles et les scénarios ne garantissent aucun cours futur.
Le module lit des données publiques ou autorisées et n’envoie aucun ordre.

## Passer du rapport au suivi

Le [rapport de démonstration](../reports/Polystat_Marches.html) embarque un historique
artificiel et fonctionne hors ligne. Pour suivre un instrument, démarrer une commande depuis un
environnement où Polystat est installé. Ouvrir ensuite [la page locale](http://127.0.0.1:8765).
Ctrl+C arrête le service. Un autre instrument peut être ouvert dans un second terminal sur un port différent.

```bash
polystat-market BTC/EUR --interval 5
polystat-market ETH/USD --interval 60 --port 8766
```

La commande équivalente est `python -m polystat.market`. Les intervalles sont exprimés
en minutes, avec les valeurs 1, 5, 15, 30, 60, 240 et 1440. Avec `--export rapport.html`,
la commande écrit un instantané interactif puis s’arrête. `--demo --export rapport.html`
ne contacte aucun fournisseur.

### Cryptoactifs

Le connecteur Kraken récupère les [bougies historiques](https://docs.kraken.com/api-reference/market-data/get-ohlc-data)
puis écoute le [canal OHLC WebSocket](https://docs.kraken.com/exchange/api-reference/spot-websocket-v2/ohlc).
La dernière bougie REST est en formation. Chaque mise à jour remplace les valeurs cumulées
de la période, volume compris. Polystat recharge l’historique à la bascule de date UTC
ou après un saut d’intervalle. Une transaction entraîne une mise à jour. Il peut s’écouler
du temps sans nouvelle transaction. Le navigateur interroge le serveur local chaque seconde
tant qu’il est visible et actif. Pause suspend l’affichage. La réception côté Python continue.

### Actions, ETF et devises

Définir `TWELVE_DATA_API_KEY` dans l’environnement du processus. Éviter les clés dans les
notebooks, les arguments de commande, les exports ou le dépôt. La clé reste côté Python
et passe dans l’en-tête [d’authentification](https://twelvedata.com/docs/introduction/quickstart).

```bash
polystat-market AAPL --provider twelve --interval 15 --refresh 60
polystat-market EUR/USD --provider twelve --interval 60 --port 8766
```

Ce connecteur interroge [Time series](https://twelvedata.com/docs/market-data/time-series)
toutes les 60 secondes par défaut, au minimum toutes les 15 secondes.
Chaque lecture appelle le service deux fois, une fois si l’intervalle est journalier.
Ajuster `--refresh` aux quotas. Les droits, les délais de cotation et les horaires varient selon
le compte et l’instrument. Les cours sont demandés avec ajustement des fractionnements.
Les volumes peuvent être absents. Aucune valeur fictive ne les remplace.

Les bougies intrajournalières sont demandées en UTC. Les journées portent une date de marché.
À défaut de fuseau dans la réponse, Polystat utilise [les conventions du fournisseur](https://support.twelvedata.com/en/articles/5745849-timezones)
pour les devises et les cryptoactifs. La date locale **et** la date UTC doivent avoir dépassé
la journée modélisée. Ce choix prudent peut différer la prise en compte d’une clôture déjà connue.
Le dernier cours affiché peut ainsi différer de la référence des projections.

### Incidents et fraîcheur

Distinguer l’heure de réception de celle de l’ouverture de la bougie. Un marché fermé ou un
flux retardé peut produire des réponses récentes contenant des cours anciens.
Au démarrage, un symbole refusé, une clé absente ou un historique invalide entraîne une erreur.
Après démarrage, le serveur conserve le dernier résultat en cas de coupure et retente la connexion.
Aucune démonstration ne prend automatiquement le relais. Le serveur écoute uniquement sur
`127.0.0.1` et doit rester local.

## API Python

```python
import polystat as ps

# Hors ligne
df = ps.market_demo()
etude = ps.analyze_market(df, "Série artificielle", calendar="sessions")
print(etude)                 # avertissement, observations et projections
print(etude.backtest)        # une ligne par méthode et par horizon
print(etude.patterns)        # suites historiques des formes détectées
print(etude.indicators.tail())
ps.market_plot(df).show()
ps.forecast_plot(etude).show()
ps.market_dashboard(etude, "analyse.html")

# Avec accès réseau
instantane = ps.fetch_market("BTC/EUR", interval=15)
print(instantane.received, instantane.status)
print(instantane.analysis)
ps.market_dashboard(instantane, "instantane.html")
```

`ps.watch_market("BTC/EUR", interval=5)` est un itérateur Python de cotations.
Le premier élément est un instantané REST. L’appelant gère les erreurs et la reconnexion.
`ps.serve_market("BTC/EUR", interval=5)` lance le serveur avec reprise automatique.
Les méthodes acceptent également `provider="twelve"`.

### Données personnelles ou CSV

```python
import pandas as pd
import polystat as ps

donnees = pd.read_csv("historique.csv", parse_dates=["date"])
etude = ps.analyze_market(donnees, "Mon instrument", calendar="sessions")
```

Fournir **un seul instrument**, au moins 150 bougies journalières **déjà clôturées**,
en ordre croissant. Le tableau doit comporter une colonne `date` ou un index daté,
`open`, `high`, `low`, `close` et éventuellement `volume`. Les prix doivent être positifs
et cohérents, le volume positif ou nul. Les doublons sont refusés. Les historiques continus
doivent contenir chaque jour. Le mode séances détecte les écarts grossiers de fréquence.
Il n’identifie pas la totalité des jours fériés ou des séances manquantes.
Vérifier la place de cotation, la devise et les opérations sur titres en amont.
Pour étudier des données intrajournalières sans les utiliser comme des journées,
appeler `ps.market_indicators(df)` ou `ps.market_plot(df)`.

## Lecture du graphique

- Les boutons **30**, **90** et **Tout** règlent le nombre de bougies visibles parmi les 260
  dernières. La légende affiche ou masque les courbes, les repères et la clôture.
- Les moyennes mobiles simples portent sur 20 et 50 périodes. Les bandes de Bollinger encadrent
  la première à deux écarts-types. Le support et la résistance reprennent les extrêmes des
  20 périodes **précédentes**, ce qui permet d’observer une sortie du canal.
- Le RSI et l’ATR utilisent un lissage de Wilder sur 14 périodes. Le RSI vaut 50 sur un
  historique plat. La MACD compare les moyennes exponentielles 12 et 26, son signal utilise
  9 périodes. Les seuils 30 et 70 décrivent une situation extrême sans promettre de retournement.
  Voir les [indicateurs techniques de Fidelity](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/overview).
- Si le volume existe, Polystat calcule son rapport à la moyenne des 20 périodes précédentes
  ainsi que le cumul signé OBV. La volatilité utilise l’écart-type des 20 derniers rendements
  logarithmiques. Le repli est mesuré depuis le maximum des clôtures disponibles.
- Un losange repère la première règle satisfaite dans cet ordre de priorité.

| Forme | Règle de détection |
|---|---|
| Doji | Corps au plus égal à 10 % d’une amplitude positive |
| Englobante haussière ou baissière | Deux corps de sens opposé, le dernier englobe le précédent |
| Marteau ou marteau inversé | Une mèche mesure au moins deux corps et l’autre au plus un demi-corps |
| Bougie intérieure | Extrêmes strictement contenus dans la bougie précédente |
| Marubozu | Corps couvrant au moins 90 % d’une amplitude positive |

Ce sont des descriptions géométriques. Le tableau associé calcule le rendement médian et la
fréquence des hausses une semaine après la forme, sur les occurrences dont l’issue est connue.
Des observations rares ou chevauchantes ne permettent pas de conclure à un effet reproductible.

## Projections et validation

| Horizon affiché | Marché à séances | Marché continu |
|---|---:|---:|
| 1 jour | 1 séance | 1 jour |
| 1 semaine | 5 séances | 7 jours |
| 1 mois | 21 séances | 30 jours |

Il s’agit de nombres d’observations. Une semaine fériée ou une séance de change partielle
peut décaler l’échéance civile. Chaque estimation est un prix dans l’unité de l’instrument.

| Méthode | Calcul |
|---|---|
| Inchangé | Dernière clôture, référence commune |
| Dérive | Rendement logarithmique moyen des 60 derniers jours extrapolé sur l’horizon |
| Retour à la moyenne | Résorption de l’écart du log-prix à sa moyenne sur 20 périodes avec demi-vie supposée de 10 périodes |
| Ridge | Régression directe du rendement logarithmique futur sur les rendements à 1, 5 et 20 périodes, la volatilité et l’écart à la moyenne. Standardisation locale, pénalité 10 et au plus 252 cibles connues |
| Ensemble | Médiane des quatre variations logarithmiques, puis conversion en prix |

La [validation chronologique à origine glissante](https://otexts.com/fpp3/toolbox.html)
reproduit la prévision sur au plus 120 dates récentes par horizon. À chaque date, le modèle
utilise seulement les cibles déjà arrivées à échéance. Chaque horizon est évalué séparément.

- **MAE** et **RMSE** mesurent les erreurs dans l’unité du cours. **MAPE** mesure l’erreur
  relative absolue moyenne. Une erreur plus faible est préférable.
- **Justesse** donne la fraction des directions correctes parmi les variations prévues et
  réalisées non nulles. **Directions** indique le dénominateur. Pour le cours inchangé,
  cette statistique reste vide.
- **Bas80** et **Haut80** délimitent une plage indicative. On applique au log-prix de
  l’ensemble le quantile empirique supérieur à 80 % des erreurs absolues logarithmiques.
  **Couverture80** mesure la part des observations tombées dans les plages historiques
  avec au moins 20 erreurs déjà connues à chaque date. **N80** donne l’effectif évalué.
  Les tableaux Python expriment les proportions sur l’échelle 0–1.
- Les horizons se chevauchent. Les erreurs ne sont donc pas indépendantes. Cette plage
  n’offre aucune garantie de couverture en cas de rupture de régime. L’évaluation des prix
  ne simule ni positions, ni frais, ni exécution. Toujours comparer les erreurs à celles
  du cours inchangé avant d’interpréter un scénario.
