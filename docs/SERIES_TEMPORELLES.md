# Séries temporelles et économétrie

Le [notebook 23](../notebooks/23_series_temporelles.ipynb) utilise deux séries artificielles liées à long terme. Il permet de comparer la prévision du niveau, l'ajustement à l'équilibre et la variance des erreurs. Pour reproduire les deux nouveaux notebooks à partir des sources, installer `python -m pip install -e ".[timeseries,notebooks]"` puis lancer `python scripts/check_econometrics.py`.

## Première étude

```python
import polystat as ps

options = dict(
    target="mesure", time_col="date", features=["facteur"],
    models=["arima", "sarima", "arimax", "ecm", "ardl", "vecm"],
    order=(1, 1, 0), seasonal_order=(1, 0, 0, 5), season=5,
    horizons=[1, 5, 10], origins=10, step=5,
    imputation="ffill", target_fill="ffill",
    volatility=["arch", "garch", "egarch"], distribution="t",
    volatility_input="residuals", mean_model="arima",
)
source = "data/starter_dynamics.csv"
result = ps.time_series_study(source, **options)
print(result.output)
print(result.tables["backtest"])
print(result.tables["volatility_backtest"])
result.plot().show()
ps.starter_notebook(source, "analyse.ipynb", task="time_series", **options)
```

`time_series_study` accepte aussi une `pandas.Series` ordonnée à index unique. Pour une table, choisir les noms des rôles et des facteurs. Les sources de données passent par le même chargement local que les [autres tâches](TACHES.md). Dans `run_task` et `starter_notebook`, indiquer `task="time_series"`. Le paramètre `test` y joue le rôle de `future`.

L'étude traite une seule série cible, à raison d'une ligne par instant. Les horizons comptent les observations. Cinq pas peuvent représenter cinq séances, cinq heures ou cinq mois. Contrôler `calendar`, les doublons, les jours sans cotation, les fuseaux et la disponibilité des publications. Une date absente de la table n'est jamais insérée automatiquement. La saison est exprimée en pas. Avec une colonne de temps irrégulière, le modèle conserve les distances en nombres de lignes.

L'appel léger `ps.run_task(data, "time_series", target=..., time_col=...)` conserve la persistance, le retard saisonnier et la régression Ridge sans dépendance économétrique. Préciser `models` pour le parcours complet. `ps.time_series_study` l'active directement, avec persistance, lissage et ARIMA par défaut, ou ARIMAX si des facteurs sont fournis. `progress=True` active la progression si tqdm est installé.

## Modèles de niveau

| Familles | Paramètres et résultats à contrôler |
| --- | --- |
| `naive`, `seasonal_naive`, `drift` | Dernière mesure, dernier cycle ou pente moyenne. La persistance est incluse dans chaque comparaison. |
| `ar`, `ma`, `arma`, `arima` | `order=(p,d,q)`. Les formes AR, MA et ARMA imposent une différenciation nulle et retiennent les composantes correspondantes. |
| `sarima`, `sarimax`, `arimax` | `seasonal_order=(P,D,Q,s)` pour les deux formes saisonnières. Les variantes X demandent des covariables. |
| `auto_arima` | Sélection par BIC parmi les ordres convergés. Les huit combinaisons de 0 et 1 pour p, d, q forment la grille initiale. La remplacer avec `order_grid`. |
| `holt`, `ets`, `theta`, `local_trend` | Tendance amortie, Holt-Winters additif, Theta ou tendance linéaire locale en espace d'état. `season=1` désactive la saison dans les modèles compatibles. |
| `var`, `var_diff` | Prévision jointe des niveaux ou des différences avec retour aux niveaux. Examiner les racines et la stabilité. |
| `ecm`, `ardl`, `vecm` | Correction d'erreur conditionnelle en deux étapes, retards distribués avec forme UECM, ou système vectoriel cointégré. |

Les ordres et certains paramètres acceptent un dictionnaire par modèle, par exemple `order={"arima": (1,1,1), "sarima": (2,1,0)}` et `lags={"var":2, "vecm":1}`. Employer une saison commune pour les diagnostics. Les paramètres `trend` dépendent du modèle. Pour ARIMA, la constante est activée par défaut en l'absence de différenciation. Examiner les ordres essayés, l'optimisation et les coefficients dans les tables suffixées `_orders` et `_coefficients`. La famille ARIMA utilise [SARIMAX de statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html).

## Diagnostics et correction d'erreur

```python
import pandas as pd
import polystat as ps

d = pd.read_csv("data/starter_dynamics.csv", parse_dates=["date"]).set_index("date").ffill()
y, x = d["mesure"], d[["facteur"]]
tests = ps.series_diagnostics(y, season=5, trend="ct")
print(tests["stationarity"])
print(ps.cointegration_tests(d[["mesure", "facteur"]], lags=1)["johansen"])
ecm = ps.TimeSeriesModel("ecm", lags=1).fit(y, x)
print(ecm.tables_["equilibrium"])
print(ecm.tables_["coefficients"])
scenario = pd.DataFrame({"facteur": [x.iloc[-1, 0]] * 5})
print(ecm.forecast(5, future_exog=scenario))
print(ps.residual_tests(ecm.residuals_))
```

1. Vérifier les unités et tracer les niveaux et leurs différences. Les diagnostics donnent moments glissants, décomposition STL robuste, pics du périodogramme et ACF/PACF. Les signaux de rupture dans `history` comparent deux fenêtres contiguës, dont une future. Ils sont rétrospectifs et restent hors des modèles.
2. Lire ADF et Phillips–Perron sous l'hypothèse de racine unitaire et KPSS sous celle de stationnarité. Comparer les conclusions avec constante (`c`) ou tendance (`ct`). Des bornes tabulées, des ruptures ou un historique court peuvent rendre la conclusion incertaine. Consulter `note`.
3. Étudier l'ordre d'intégration et la relation économique avant de choisir un modèle. `cointegration_tests` prend la première colonne comme réponse pour Engle–Granger. Johansen teste les rangs par la trace. Les tests de Granger sur différences fournissent aussi des valeurs p corrigées par Benjamini–Hochberg. La précédence prédictive ne démontre aucune causalité structurelle.
4. L'ECM estime l'équilibre en niveaux, puis la variation de la réponse sur le déséquilibre précédent, les variations contemporaines des facteurs et les différences retardées. Les erreurs types de la seconde équation sont HAC. Avec un écart défini comme la réponse moins son équilibre, un coefficient négatif indique un rappel local. Examiner également la dynamique complète et les résidus.
5. Pour `ardl`, `lags` règle les retards de la réponse et `driver_lags` ceux des facteurs. Le modèle expose la forme [UECM](https://www.statsmodels.org/stable/generated/statsmodels.tsa.ardl.UECM.html) et le [test de bornes de Pesaran, Shin et Smith](https://www.statsmodels.org/stable/generated/statsmodels.tsa.ardl.UECMResults.bounds_test.html) au cas 3, avec constante non restreinte et sans tendance. Le test est proposé jusqu'à neuf facteurs. Écarter les séries I(2). Au seuil retenu, une statistique entre les bornes reste indécise. Au-dessus de la borne haute, on rejette l'absence de relation en niveaux sous les hypothèses du test.
6. Le [VECM](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.vecm.VECM.html) expose les vecteurs de cointégration `beta` et les vitesses d'ajustement `alpha`. `lags` compte les différences retardées, `rank` vaut 1 par défaut. `rank="auto"` réestime le rang par trace à 5 % dans chaque fenêtre. En cas de rang nul ou plein, réexaminer le VAR en différences ou en niveaux. Valider séparément les termes déterministes.
7. Examiner Ljung–Box sur les résidus puis leurs carrés, ARCH LM et Jarque–Bera. Vérifier les tailles d'échantillon et les degrés de liberté avant de multiplier les spécifications.

## Volatilité et association ARIMA–GARCH

```python
mean = ps.TimeSeriesModel("arima", order=(1, 1, 0)).fit(y)
risk = ps.VolatilityModel("garch", p=1, q=1, distribution="t").fit(mean.residuals_)
vol = risk.forecast(10)
print(vol)
print(mean.forecast_variance(vol.variance))
print(risk.tables_["residuals"])
```

Les lois `normal`, `t`, `skewt` et `ged` concernent les innovations ARCH. Les familles comprennent `arch`, `garch`, `gjr` ou `gjr-garch`, `egarch`, `tarch`, `aparch`, `figarch`, `harch` et la référence `ewma`. Préciser par exemple `volatility_options={"harch":{"p":[1,5,20]}, "egarch":{"p":1,"o":1,"q":1,"simulations":5000}}`. `decay` règle EWMA. Les ajustements divisent les innovations par leur écart type et supposent une moyenne nulle. Les coefficients sont exprimés sur cette échelle, les écarts types prévus sont reconvertis dans les unités d'entrée. Pour les dynamiques non linéaires, les [projections à plusieurs pas](https://arch.readthedocs.io/en/latest/univariate/forecasting.html) utilisent des simulations reproductibles quand la formule analytique est indisponible.

| `volatility_input` | Variable modélisée et proxy pour la validation |
| --- | --- |
| `difference` | Variation à chaque pas et son carré, par défaut. |
| `log_return` | Logarithme du rapport de deux niveaux positifs successifs, en unité décimale. |
| `levels` | Innovations déjà centrées. Utiliser uniquement des observations adaptées à une moyenne conditionnelle nulle. |
| `residuals` | Résidus du candidat ARIMA nommé dans `mean_model`. La validation porte sur le carré de l'erreur de prévision du niveau à chaque horizon. |

En mode `residuals`, la variance au pas h des innovations reste dans `innovation_variance`. La colonne `variance` additionne les variances futures pondérées par le carré des [réponses impulsionnelles ARIMA](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAXResults.impulse_responses.html). Cette estimation en deux étapes suppose des innovations non corrélées et traite les paramètres et le scénario comme fixés. Elle se rapporte à `mean_model`, même si une autre famille remporte la comparaison de niveaux.

## Validation chronologique et lecture des sorties

- `origins` plafonne le nombre de réestimations, `step` leur espacement et `train_window` la longueur maximale de l'historique de chaque ajustement. Par défaut, la fenêtre croît avec le temps. Les mêmes origines sont utilisées pour tous les horizons. Le minimum technique de trois origines ne suffit généralement pas à conclure.
- Les facteurs ARIMAX, SARIMAX, ECM et ARDL sont maintenus à leur dernière valeur lors du backtest. Un chemin final `future` doit fournir chaque pas jusqu'au plus grand horizon, avec des dates uniques postérieures à l'historique. `exog_mode="known"` n'est justifié que si toutes les valeurs futures étaient connues dès chaque origine, par exemple un calendrier fixé. Les VAR et VECM projettent eux-mêmes les facteurs.
- L'[imputation](IMPUTATION.md) des facteurs est réestimée par origine. `target_fill` permet seulement une méthode fondée sur le passé et exige une première observation réelle. Les échéances sans mesure réelle restent hors des scores. Examiner `history.imputed`. Un remplissage peut atténuer la volatilité et modifier les tests.
- `backtest` distingue les erreurs descriptives sur tout l'historique des scores de sélection et de validation. Le début du dernier bloc, proche de 70 % des origines observables, fixe la coupure de chaque horizon. Seules comptent pour la sélection les erreurs déjà arrivées à maturité à cette date. La plus petite MAE sur un ensemble complet d'au moins deux échéances l'emporte. La persistance sert de repli explicite. Contrôler `selection_n`, `validation_n`, `validation_complete` et `failures`.
- `validation_coverage` utilise une largeur fixée avant la validation. Les bandes finales de `output` réestiment le quantile empirique des erreurs absolues disponibles, au niveau `confidence`. Les échéances superposées, les changements de régime et la sélection réduisent la portée de cette mesure. Aucune couverture future n'est garantie. Les intervalles spécifiques à certains modèles restent dans `forecasts`.
- Pour chaque horizon et chaque unité, une perte QLIKE plus faible est préférable. Le calcul emploie `log(variance) + proxy / variance`. Lire `paired_qlike` sur les origines communes et contrôler `paired_n`. Le carré d'une seule observation constitue un proxy bruité de la variance latente.

Pour un actif coté, vérifier également les ajustements de cours, le calendrier, les coûts et la fraîcheur des données. Les résultats constituent des orientations statistiques et ne sont pas des conseils en investissement.
