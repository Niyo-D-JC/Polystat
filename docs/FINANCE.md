# Pricing et gestion de portefeuille

[Rapport interactif](../reports/Polystat_Finance.html) · [Notebook de pricing](../notebooks/14_pricing.ipynb) · [Notebook de gestion](../notebooks/15_asset_management.ipynb)

Les valeurs calculées dépendent des modèles et des données fournis. Les simulations et les études
historiques sont des orientations statistiques. Elles ne constituent pas des conseils en investissement.

## Retrouver les cinq scripts

| Classe du script | Entrée recommandée avec `import polystat as ps` | Évolution |
|---|---|---|
| `Pricing` | `ps.Pricing(data=table)`, `ps.black_scholes`, `ps.greeks`, `ps.VolatilitySurface` | Dividendes, rho, calcul vectorisé, sélection des cotations et inversion par racine |
| `Optional_Excotic` | `ps.ExoticOptions`, `ps.monte_carlo`, `ps.finite_greeks` | Trajectoires reproductibles, réduction de variance, incertitude et barrières activantes |
| `Zero_Coupons` | `ps.ZeroCurve` | Valorisation sur les vraies échéances des flux, interpolation, calibration et construction à partir de taux au pair |
| `Management` | `ps.Portfolio.from_prices`, `ps.Portfolio.from_parameters` | Rendements cohérents avec les poids, contraintes, contributions au risque, frontière efficiente |
| `IndexReplication` | `ps.replicate_index`, `ps.backtest_replication` | Écarts observés, limite du nombre de titres, dérive des poids, frais et fenêtres glissantes |

Les cinq noms restent importables. Les constructeurs ne téléchargent rien. Pour un ancien notebook,
appeler explicitement `get_data()` avant de lire l’attribut `data`. Les adaptateurs peuvent aussi
charger les cours lors de la première demande de calcul si seul le symbole a été fourni.
Les noms et les conventions des arguments principaux sont repris. Les erreurs de données et les
contraintes impossibles lèvent une exception. Les sorties de calcul sont décrites ci-dessous.

## 1. Actions et options

Prix par unité de sous-jacent, durée `T` en années, taux sans risque `r` et dividende `q` continus.
Taux et volatilités annuels en décimales. Par exemple, `.20` représente 20 %.
Les fonctions principales suivent l’ordre `S, K, T, r, sigma`.
Les méthodes historiques `Pricing.compute_greeks` et `delta_greek` conservent l’ordre
`K, T, S, sigma, r`. Utiliser des arguments nommés en cas de doute.

```python
import polystat as ps

prix = ps.black_scholes(100, 100, 1, .05, .20)
vol = ps.implied_volatility(prix, 100, 100, 1, .05)
print(prix, vol)  # 10.45058… et 0.20
print(ps.greeks(100, 100, 1, .05, .20, option_type="put", q=.01))
print(ps.binomial_price(100, 105, .5, .03, .25, "put", steps=600, american=True))
```

- `black_scholes` accepte des tableaux NumPy compatibles. À l’échéance, le prix est le
  paiement intrinsèque. À volatilité nulle, il est calculé sur la trajectoire déterministe.
- `greeks` renvoie le prix, delta, gamma, vega, theta et rho. Le theta mesure l’effet
  du temps qui passe, en années. Diviser par 365 pour une approximation journalière.
  Pour un mouvement de **1 point de pourcentage**, multiplier vega ou rho par 0,01.
  Les sensibilités analytiques exigent une durée et une volatilité strictement positives.
- `binomial_price` utilise l’arbre de Cox–Ross–Rubinstein. Pour l’exercice américain, comparer
  plusieurs nombres de pas. Les dividendes en espèces ne sont pas modélisés séparément.
  Voir les [conventions des grecques](https://www.optionseducation.org/advancedconcepts/understanding-options-greeks)
  et les [moteurs de valorisation QuantLib](https://quantlib-python-docs.readthedocs.io/en/latest/pricing_engines/options.html).
- `option_strategy` additionne des jambes signées de même sous-jacent, échéance et volatilité.
  Exemple de straddle, `ps.option_strategy(100, 1, .03, .2, [(1,100,"call"), (1,100,"put")])`.
  À `T=0`, le calcul donne le paiement brut, avant prime. Les raccourcis `call_spread` et
  `butterfly_spread` reprennent respectivement les quantités 1/−1 et 1/−2/1.

### Cotations de marché

```python
quotes = ps.option_demo()
chain = ps.Pricing(data=quotes)
table = chain.calculate_greeks(r=.03)
print(table[["K", "T", "option_type", "quote_source", "IV", "iv_status", "Delta"]])
surface = ps.VolatilitySurface(table)
print(surface.price(100, 102, .75, .03))  # prix puis volatilité
ps.volatility_plot(table).show()
```

Une ligne par prix d’exercice et échéance. Colonnes `S`, `K`, `T` et au moins un prix
`C` ou `P`, ou une paire `callBid/callAsk` ou `putBid/putAsk`.
`ps.compute_iv(quotes, r=.03, q=0., price="auto")` garde toutes les lignes.
En mode auto, une fourchette positive non croisée est prioritaire. Les milieux de
fourchette sont essayés par écart absolu croissant, puis les derniers échanges.
Pour imposer une source, choisir `price="mid"` ou `price="last"`.

| Statut | Interprétation |
|---|---|
| `ok` | Volatilité strictement positive obtenue par recherche de racine |
| `at_bound` | Borne basse atteinte, volatilité nulle |
| `invalid_contract`, `zero_time`, `expired` | Contrat invalide, durée nulle ou échéance passée |
| `no_quote`, `out_of_bounds` | Cotation absente ou prix incompatible avec une volatilité européenne finie |

Une option américaine peut sortir des bornes du modèle européen. Une dernière transaction peut
également être ancienne. L’inversion reste une volatilité **équivalente européenne**.
L’interpolation travaille sur la variance totale `IV² × T`, d’abord en log-strike puis en
maturité, pour un unique sous-jacent observé au même instant. Par défaut, le prix d’exercice
doit être couvert aux deux échéances voisines. `extrapolate=True` prolonge les valeurs aux bords.
Cette surface ne garantit pas l’absence d’arbitrages entre les différentes options.

### Yahoo Finance facultatif

Installer `python -m pip install -e ".[yahoo]"` dans le dépôt. La source est distincte du
suivi WebSocket du [module Marchés](MARCHES.md). Les appels dépendent des conditions de
disponibilité et d’usage du fournisseur. Voir les interfaces [historique](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
et [options](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.html).

```python
prices = ps.download_prices(["MSFT", "AAPL"], "2022-01-01", "2025-01-01")
quotes = ps.option_chain("AAPL", max_expiries=3)
print(ps.compute_iv(quotes, r=.03).iv_status.value_counts())
```

Les historiques sont ajustés par défaut et la date de fin est exclue. Les chaînes utilisent
la dernière clôture disponible et le nombre de jours calendaires divisé par 365,25.
L’heure précise d’expiration et la simultanéité des prix ne sont pas garanties.
Pour une analyse intrajournalière, fournir directement un tableau avec un spot synchronisé
et une durée résiduelle en fraction d’année.

## 2. Simulation et produits exotiques

```python
args = (100., 100., 1., .03, .20)
result = ps.monte_carlo(*args, product="asian", window=.5, control_variate=True,
                        n_paths=40000, n_steps=64, seed=102)
print(result.price, result.standard_error, result.ci_low, result.ci_high)
print(ps.monte_carlo(*args, product="barrier", barrier=120, barrier_type="up-and-out"))
print(ps.finite_greeks(ps.monte_carlo, *args, product="asian", window=.5, control_variate=True))
```

Le mouvement brownien géométrique est simulé sous la mesure risque-neutre. La graine locale
par défaut vaut 102. Les paiements sont actualisés à la date initiale. La simulation travaille
par lots. Pour récupérer les trajectoires, appeler `simulate_black_scholes` ou
`asian_option_monte_carlo`, qui renvoie aussi les moyennes et la moyenne non actualisée de
`S(T) - K` utilisée dans le script initial.

- Produits disponibles, `european`, `asian`, `geometric_asian` et `barrier`.
  La moyenne inclut les deux extrémités de la fenêtre. Une fenêtre partielle commence
  précisément à `T-window`, puis les observations sont régulièrement espacées jusqu’à T.
- Les paires antithétiques requièrent un nombre pair de trajectoires, au moins quatre.
  L’erreur type utilise les moyennes de paires indépendantes. Pour l’asiatique arithmétique,
  le contrôle géométrique retranche le paiement géométrique simulé et réintroduit le prix
  analytique de `geometric_asian` sur les mêmes dates, avec un coefficient de 1.
- Les barrières `up-and-out`, `down-and-out`, `up-and-in` et `down-and-in` sont observées
  aux dates simulées, y compris au départ. Toucher la barrière suffit. Aucun remboursement
  de sortie n’est prévu. Un franchissement entre deux dates peut passer inaperçu.
- L’intervalle normal à 95 % par défaut quantifie uniquement le bruit de simulation.
  Les grecques numériques emploient des différences centrées à graine commune.
  Pour les paiements discontinus et le gamma, varier le pas et la taille de l’échantillon.

## 3. Taux, obligations, FRA et swaps

```python
curve = ps.ZeroCurve([.5, 1, 2, 3, 5], [.025, .026, .029, .031, .033])
print(curve.discount([0, .5, 2]))
print(curve.forward_rate(1, 1.5))
print(curve.bond_cashflows(2.25, .04, face=100, interval=.5))
print(curve.bond_metrics(5, .04, face=100, interval=.5))
k = curve.swap_rate(5, interval=.5, start=1)
print(curve.swap_value(k, 5, interval=.5, start=1, notional=1_000_000))
```

`ZeroCurve` reçoit des taux zéro **continus en décimales**. `discount(0)=1`.
Le mode `log_discount` interpole le logarithme du facteur d’actualisation.
Autres méthodes, `linear`, `log_rate` sur log(1+taux) et `nelson_siegel` avec échelle
strictement positive calibrée sur au moins quatre échéances. Le dernier mode ajuste les
observations par moindres carrés. Voir la [documentation des courbes zéro-coupon de la BRI](https://www.bis.org/publications/paper-25-zero-coupon-yield-curves-technical-documentation).
Au-delà du dernier point, l’extrapolation est désactivée par défaut.

- `ZeroCurve.from_discounts` accepte les facteurs directement. `ZeroCurve.from_par` construit
  une courbe à partir de taux de swaps au pair, avec une cotation par date de paiement commune.
- Le taux de coupon est annuel. Chaque coupon est proportionnel à la fraction d’année écoulée,
  y compris la dernière période courte. Le dernier flux comprend aussi le principal.
  Le prix est calculé à l’émission, sans coupon couru, défaut ou calendrier de jours ouvrés.
  Les métriques donnent rendement continu, duration de Fisher–Weil, convexité et DV01
  approchée pour un déplacement parallèle d’un point de base.
- Le FRA est à capitalisation simple. Le taux de swap vaut la différence des facteurs de début
  et de fin divisée par l’annuité actualisée. La valorisation à courbe unique suppose que la
  première période n’a pas commencé. `payer=True` signifie payeur du fixe.
- L’adaptateur `Zero_Coupons` reprend les entrées historiques en pourcentage, avec des taux
  annuels aux dates 1, 2, etc., ou un tableau `Maturity` et `Rate`. Un coupon y est un montant
  par période complète. Les facteurs fournis sont prioritaires. La méthode historique log-linéaire
  retourne des décimales et l’ajustement historique Nelson–Siegel conserve l’unité des entrées.

## 4. Gestion de portefeuille

```python
prices, benchmark = ps.portfolio_demo()
p = ps.Portfolio.from_prices(prices, freq="week", covariance="ledoit_wolf")
a = p.optimize("min_variance", bounds=(0, .6))
print(a.weights, a.expected_return, a.volatility, a.risk_contributions)
print(ps.historical_risk(p.returns @ a.weights, confidence=.95))
ps.frontier_plot(p.efficient_frontier(25, bounds=(0, .6))).show()
```

Une ligne par date, une colonne par actif. Fournir des prix strictement positifs, synchronisés,
de même devise et ajustés de manière cohérente. Le mode `missing="drop"` exclut explicitement
les lignes incomplètes avant échantillonnage. La semaine se termine le vendredi, avec la
dernière observation commune disponible. Les périodes partielles sont conservées.

`Portfolio(returns, periods_per_year=252)` reçoit des rendements **simples**.
`Portfolio.from_parameters(mu, covariance)` reçoit directement les hypothèses annuelles.
`price_returns(prices, kind="log")` fournit les rendements logarithmiques pour les analyses
qui les demandent. La construction de portefeuille utilise la moyenne arithmétique et la
covariance annualisées par 252, 52 ou 12, ou un facteur fourni. Utiliser 365 pour une série
journalière continue. L’estimateur de covariance peut être empirique ou régularisé par Ledoit–Wolf.

| Méthode de `optimize` | Critère |
|---|---|
| `min_variance` | Variance minimale, éventuellement sous un rendement annuel minimal `target_return` |
| `max_sharpe` | Rapport rendement excédentaire sur volatilité, avec taux annuel `risk_free` et excédent positif réalisable |
| `risk_parity` | Écarts quadratiques aux contributions égales au risque, en positions longues |
| `min_cvar` | Espérance de perte dans la queue historique à une période, optimisée par programmation linéaire |

La somme des poids vaut un. Les bornes par défaut sont 0 et 1. Pour autoriser la vente à
découvert, choisir explicitement des bornes compatibles. Un dictionnaire de bornes peut être
fourni pour chaque actif. Les contributions au risque représentent des fractions de variance.
Une contrainte peut empêcher une égalité parfaite. La VaR et la CVaR historiques sont exprimées
en **pertes par période**. La CVaR requiert des observations. Voir les références sur
[l’allocation moyenne-variance](https://docs.mosek.com/portfolio-cookbook/markowitz.html),
[les budgets de risque](https://docs.mosek.com/portfolio-cookbook/risk_parity.html) et
[les mesures de risque](https://docs.mosek.com/portfolio-cookbook/riskmeasures.html).

## 5. Réplication et test historique

```python
test = ps.backtest_replication(prices, benchmark, freq="week", lookback=52,
                               rebalance="month", max_assets=3, cost_bps=5)
print(test.summary)
print(test.trades.head())
print(test.weights.tail())
ps.backtest_plot(test).show()
```

`replicate_index` reçoit des rendements simples. L’objectif `tracking_error` minimise la variance
de l’écart au benchmark. L’objectif `mse` pénalise aussi un écart moyen systématique.
`penalty` ajoute une pénalité quadratique sur les poids. Si `max_assets` est fixé, le solveur
conserve les plus grands poids de la solution complète puis réoptimise sur ce sous-ensemble.
Le plafond est respecté. La sélection est heuristique et l’optimalité globale du sous-ensemble
n’est pas garantie. Voir la [gestion relative à un indice](https://docs.mosek.com/portfolio-cookbook/benchmarkrel.html).

`backtest_portfolio` accepte les quatre stratégies précédentes ainsi que `equal`.
Les deux fonctions de test utilisent des **prix** et exigent des dates identiques pour les actifs
et l’indice. Les poids sont estimés sur les rendements connus à la clôture de décision.
L’exécution est supposée possible à cette clôture. Le premier rendement suivant est conservé.
Les poids dérivent ensuite avec les cours jusqu’au prochain arbitrage. Choisir `period`,
`month`, `quarter` ou `year`. Les coûts s’appliquent à chaque montant acheté ou vendu,
achat initial compris. Un remplacement intégral peut ainsi représenter deux fois le capital.

`growth` capitalise les rendements nets en base 1. `weights` contient les poids cibles,
`trades` les fenêtres de calcul et les coûts. `tracking_error` est l’écart-type annualisé des
rendements actifs. Ces simulations ignorent le financement, la fiscalité, la liquidité,
le glissement de prix et les modifications historiques des constituants. Contrôler en particulier
le biais de survivance et les délais de disponibilité avant toute utilisation réelle.
