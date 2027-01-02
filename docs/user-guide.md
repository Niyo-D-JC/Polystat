# Polystat user guide

**Polystat is a Python toolkit for credit risk modeling, model audit and independent validation.** It also covers statistical inference, machine learning, survival analysis, time series, financial markets, derivatives pricing, asset management, climate risk and ESG analysis.

Use one API to build a model, evaluate it on a later population, reconcile reported figures with the underlying data and export the evidence. If you already have predictions from another system, you can start with the audit and backtesting tools.

[Source code](https://github.com/Niyo-D-JC/Polystat) · [Example workflows](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/README.md) · [Jupyter notebooks](https://github.com/Niyo-D-JC/Polystat/tree/master/notebooks/) · [Sample reports](https://github.com/Niyo-D-JC/Polystat/tree/master/reports/)

## Installation

Polystat requires **Python 3.10 or later**. Install the core package in a virtual environment.

```bash
python -m pip install polystat
```

Add only the optional dependencies you need. For example, to work with multiple data engines, fit time series models and export reports, run the following command.

```bash
python -m pip install "polystat[data,timeseries,reports]"
```

| Extra | What it adds |
| --- | --- |
| `data` | Polars, DuckDB, PyArrow and SQLAlchemy |
| `fast` | Optional Numba compilation for supported numerical kernels |
| `native-build` | Packaging tools for local C, C++ or Rust builds, with a separate system compiler |
| `cuda12`, `cuda13` | Choose one CuPy distribution matching your NVIDIA CUDA environment |
| `spark` | PySpark and Arrow integration for an existing Spark environment |
| `binning` | Constrained optimal binning with OptBinning |
| `timeseries` | Econometric models through statsmodels and arch |
| `boosting`, `shap`, `umap` | Optional XGBoost, CatBoost and LightGBM estimators, SHAP explanations and UMAP embeddings |
| `notebooks`, `progress` | Jupyter tools and optional tqdm progress bars |
| `reports` | Excel, Word, PDF and PowerPoint exports alongside standalone HTML |
| `yahoo` | Optional Yahoo Finance price and option data |
| `qa` | Playwright for browser checks |

The examples below run locally with synthetic data unless marked as repository examples or live feeds. Model fitting, interpretation and audit calculations do not require a remote AI service. Some generated narratives, notebooks and sample reports are in French.

## Numerical engines

The default `python` engine keeps the standard Python, NumPy and SciPy implementations. No compiler or GPU is required. Select an engine for one operation, a temporary scope or subsequent work in the current context. Automatic selection keeps dense linear algebra on NumPy and considers available CPU accelerators for selected loops.

```python
import polystat as ps

with ps.use_engine("auto", validate_results=True, audit_trail=True):
    task = ps.somers_d([0.1, 0.6, 0.4], [0.2, 0.7, 0.3],
                       weights=[2., 3., 1.], lazy=True)
    print(task.compute())
    print(ps.acceleration_log(clear=True))
```

The [engine guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/acceleration.md) describes kernel coverage, C and C++ builds, Rust, Numba, BLAS, CUDA, validation tolerances and platform requirements. The [offline example](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/acceleration.py) compares results on identical observations.

## Quick start with a credit portfolio

Fit probability of default (PD), loss given default (LGD) and credit conversion factor (CCF) models on historical cohorts. Use a separate year to calibrate PD and reserve the last year for evaluation.

```python
import polystat as ps

loans = ps.credit_risk_demo(random_state=102)
train = loans.loc[loans["year"] < 2022]
calibration = loans.loc[loans["year"] == 2022]
holdout = loans.loc[loans["year"] == 2023]

model = ps.CreditRiskModel(
    features={
        "pd": ["segment", "usage", "overdue"],
        "lgd": ["coverage", "overdue"],
        "ccf": ["usage", "overdue"],
    },
    default_col="default",
    lgd_col="lgd",
    ead_col="ead",
    drawn_col="drawn",
    limit_col="limit",
)
model.fit(train).calibrate_pd(calibration)
estimates = model.predict(holdout)
print(estimates[["pd", "lgd", "ccf", "ead", "el"]].head())
print(model.evaluate(holdout))
print("Portfolio expected loss", estimates["el"].sum())
```

Here, CCF converts unused credit into additional exposure at default (EAD). The `el` column is the product of PD, LGD and EAD for each facility. For example, a 2% PD, 40% LGD and 100,000 of exposure give an expected loss of 800 in exposure currency. Use `ps.ifrs9_ecl` for discounted monthly paths and stage-specific horizons.

### Backtest the predictions

Continue with the same holdout. The thresholds below are illustrative. In an independent review, set them from the applicable policy before inspecting the results.

```python
scored = holdout.assign(score=estimates["pd"])
rules = [
    ps.BacktestRule("auc", "min", 0.70, 0.60, source="Example policy"),
    ps.BacktestRule("brier", "max", 0.10, 0.13, source="Example policy"),
]
engine = ps.BacktestEngine(
    rules, parameter="pd", observed="default", predicted="score",
    period="year", segment="segment",
)
checks = engine.run(scored)
print(checks[["period", "segment", "metric", "measured", "status"]])
```

Higher AUC indicates stronger ranking. Lower Brier loss indicates smaller squared probability errors. A result can meet its policy target yet differ from a value reported by another implementation. Supply the original exercise results through `submitted` to investigate those differences separately.

[Credit modeling](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/CREDIT.md) · [Credit notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/16_credit_risk.ipynb) · [Credit report](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Credit.html)

## Model audit and independent validation

Use `ModelValidation` for frozen predictions and `IndependentValidation` to add benchmarks, subgroup analysis, stress tests and implementation comparisons. `ModelAudit` brings together the modeling rationale, data quality, representativeness, feature construction, statistical assumptions, explainability, code review and backtests.

**Repository example.** Run this block from the root of a source checkout. The [synthetic audit case](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/audit_model.py) includes a policy and deliberately inconsistent submissions for testing reconciliation.

```python
import polystat as ps
from examples.audit_model import sample

model, development, validation, population = sample()
audit = ps.ModelAudit(
    parameter="pd", observed="default", predicted="score",
    features=["usage", "overdue", "coverage"], id_col="id",
    period="year", segment="segment", decision_col="decision",
    maturity_col="mature", rules="examples/audit_policy.csv",
    expected_periods=[2021, 2022, 2023],
)
review = audit.run(
    validation, development=development, population=population, model=model,
    sources=["examples/audit_model.py", "examples/audit_exercises.ipynb"],
    as_of="2024-12-31", n_resamples=20,
)
print(review.findings())
print(review.proofs("thresholds"))
print(review.backtests.query("segment == 'ALL'"))
```

`inspect_sources` examines Python files and notebook cells without executing submitted code. When evidence is available, source references include file names, fingerprints, line or cell locations and redacted excerpts. A located statement alone cannot establish that the submitted process actually ran.

[Audit guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/AUDIT.md) · [Audit notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/27_audit_modeles.ipynb) · [Dataiku DSS recipe](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/dataiku_audit_recipe.py) · [HTML report](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Audit.html) · [Excel workbook](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Audit.xlsx)

### PRIIPs Key Information Document review

The first supported product is a **one-year index autocall**. The workflow keeps three questions separate.

1. Can the disclosed scenarios, amounts, risk indicators and costs be reproduced under the supplied dated conventions?
2. How sensitive is the independent valuation to calibration, model choice and simulation settings?
3. Which existing controls are supported by evidence, and which require further testing?

The pricing challengers cover Black-Scholes, Dupire local volatility, Heston, Bates, SABR, local stochastic volatility and Hull-White. Independent valuations are sensitivity analyses. They must never be presented as regulatory performance scenarios.

**Repository example.** Use the [synthetic autocall dossier](https://github.com/Niyo-D-JC/Polystat/tree/master/examples/priips_autocall/) to collect the reconciliation and a single independent valuation.

```python
import polystat as ps

plan = ps.PRIIPSAudit(seed=102).run("examples/priips_autocall", lazy=True)
print(plan.comparison.explain())
gaps, prices = ps.collect(plan.comparison, plan.model("Black-Scholes"))
print(gaps[["metric", "gap", "status"]])
print(prices[["model", "fair_value", "ci_low", "ci_high"]])
```

A positive gap means the recalculated amount exceeds the disclosed amount in the stated unit. For a full report, call `plan.export("review.html").collect()`. Review missing inputs, contractual terms and the applicable legal texts before drawing conclusions. The calculations do not certify compliance.

[Scope and assumptions](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/PRIIPS.md) · [Review notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/28_audit_dic_autocall.ipynb) · [HTML report](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_DIC.html) · [Excel workbook](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_DIC.xlsx)

## Credit modeling and portfolio risk

| Question | Tools and interpretation |
| --- | --- |
| How do I model the risk components? | Fit `PDModel`, `LGDModel`, `CCFModel` or `EADModel` separately. Use `CreditRiskModel` to combine them and compare direct EAD estimation with CCF-based exposure. |
| How do I define homogeneous pools? | Use `fit_classes` on calibration data, `predict_classes` on new cases and `validate_classes` on independent outcomes. Examine adjacent-class separation, within-class heterogeneity and concentration. |
| How well does the model rank losses? | `somers_d` measures directional concordance, including ties. `somers_interval` can resample whole borrowers. Inspect calibration separately. |
| How do I estimate loss over the remaining life? | Combine IFRS 9 stages 1–3, monthly exposure schedules, scenario weights, discounted recoveries and marginal default probabilities. |
| How do I study credit cycles and capital? | Compare point-in-time and through-the-cycle PD, rating migrations, downturn LGD, incomplete workouts, margins of conservatism and standardized or internal ratings-based RWA calculations. |
| What explains a change in portfolio losses? | Reconcile two snapshots with `financial_attribution` or `ifrs9_attribution`. Analyze common factor shocks, reverse stress tests and network effects separately. |

[Lifetime credit risk](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/CREDIT_LIFETIME.md) · [Lifetime loss notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/17_credit_lifetime.ipynb) · [Risk classes](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/CLASSES.md) · [Stress testing and attribution](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/STRESS_ATTRIBUTION.md)

### Binning and reference groups

The credit component models discretize eligible predictors by default. Set `columns` to restrict the transformation. Use `discretization=False` for compatible estimators when continuous inputs are preferred. A weight-of-evidence scorecard requires groups.

```python
import polystat as ps

loans = ps.credit_risk_demo()
train = loans.loc[loans["year"] < 2022]
features = ["usage", "coverage", "overdue", "segment"]
pd_model = ps.PDModel(discretization={
    "columns": ["usage", "coverage", "segment"],
    "method": "quantile",
    "reference": "lowest",
    "per_column": {
        "usage": {"method": "tree", "fixed_splits": [0.5]},
        "coverage": {"method": "merge", "reference": "highest"},
    },
}).fit(train[features], train["default"])
print(pd_model.discretizer_.reference_table_)
print(pd_model.contrasts())
```

The example keeps the 50% utilization boundary and compares coverage groups against the highest observed training risk. Other methods include uniform intervals, one-dimensional k-means, expert cuts, conditional inference trees, ChiMerge, MDLP and optional optimal binning. Fit the entire transformation inside each training fold. Changing a reference changes how the coefficients should be read.

[Discretization guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/DISCRETISATION.md) · [Binning notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/25_discretisation_credit.ipynb)

### Scorecards and interactive reporting

```python
import polystat as ps

X, y, dates = ps.credit_demo()
card = ps.Scorecard(base_score=600, base_odds=50, pdo=20).fit(X.iloc[:720], y.iloc[:720])
later = X.iloc[720:]
grades = card.grade_report(later, y.iloc[720:])
print(card.stability(later))
print(card.explain(later).head())

chart = ps.bin_plot(grades, "grade")
report = ps.Dashboard("Credit review")
report.add("Calibration", charts={"Risk grades": chart}, tables={"Grades": grades})
report.export("credit_review.html")
```

Higher points mean lower estimated default risk. In this example, 600 points represents good-to-bad odds of 50 to 1. Adding 20 points doubles those odds. The scorecard exposes smoothed weight of evidence, information value, grade cutoffs and additive score contributions. Grade-level Wilson intervals quantify sampling uncertainty and are separate from margins of conservatism.

Use `DataPartitions` and `fit_split` to keep training, test and out-of-time samples distinct. `ps.credit_dashboard` and `ps.survival_dashboard` build reports for evaluation samples. Plotly figures support zooming, interactive legends and standalone HTML export. Matplotlib alternatives are available from `polystat.static`.

[Scorecard notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/09_credit_scorecard.ipynb) · [Model Studio](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Model_Studio.html)

## Feature selection, model comparison and uncertainty

The [competition guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/competition.md) covers fold-specific transformations, segment models, stacking, keyed submission blends and masked-item recommendation. The [worked notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/30_competition_pipelines.ipynb) uses synthetic data and runs offline.

`StableFeatureSelector` evaluates predictive information, time and domain stability, redundancy, missingness, sign consistency, feature availability, acquisition cost and leakage risk. The decision table links each proposed action to the underlying diagnostics.

```python
import polystat as ps

loans = ps.credit_risk_demo(3600)
development = loans.loc[loans["year"] < 2022]
selector = ps.StableFeatureSelector(objective="pd", time_col="year", bootstrap=30)
selector.fit(development[["year", "usage", "overdue", "coverage", "segment"]],
             development["default"])
print(selector.summary())
print(selector.get_feature_names_out())
```

- **Missing data.** `DataImputer` supports simple, group-based, past-only and predictive strategies. `compare_imputations` masks known cells to compare reconstruction errors. Use `AutoCompetition` to check the downstream effect of each imputation and model combination.
- **Model selection.** `AutoCompetition(selector=selector, selection="pareto")` refits selection within each training fold. Compare performance, stability, uncertainty, complexity, execution time and interpretability on a common set of splits.
- **Population changes.** Investigate adversarial validation, covariate shift, concept drift, population stability index (PSI), domain adaptation and importance weighting. Inspect effective sample size before accepting estimated weights.
- **Uncertainty.** Resample observations, entities or blocks of dates. Repeat selection, binning or complete credit-model fitting inside each replication. Other tools cover multiple imputation, quantile regression, Bayesian regression and split, conditional or adaptive conformal prediction.

[Imputation guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/IMPUTATION.md) · [Imputation notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/24_imputation_credit.ipynb) · [Model validation](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/VALIDATION.md) · [Scientific review](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/REVUE_SCIENTIFIQUE.md) · [Review notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/26_revue_scientifique.ipynb) · [Review report](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Revue_Scientifique.html)

## Financial markets, pricing and asset management

The offline market example uses synthetic daily candles. It produces technical indicators, candlestick diagnostics, historical forecasting errors and projections over one day, one week and one month.

```python
import polystat as ps

market = ps.analyze_market(ps.market_demo(), "Synthetic index", calendar="sessions")
print(market.forecasts)
print(market.backtest)
ps.market_dashboard(market, "market_review.html")
```

The `sessions` calendar uses 1, 5 and 21 observations. The `24/7` calendar uses 1, 7 and 30 daily observations. Forecasts use completed daily candles independently of the intraday display interval.

**Statistical estimates only.** Forecasts are uncertain and do not constitute investment advice. Polystat does not place orders.

### Optional live feeds

These commands require network access. The first opens a local dashboard backed by Kraken data. The second uses Twelve Data and requires the `TWELVE_DATA_API_KEY` environment variable.

```bash
polystat-market BTC/USD --interval 15
polystat-market AAPL --provider twelve --interval 60
```

Run one command at a time and visit `http://127.0.0.1:8765` while it is running. Availability, update frequency, delays and quotas depend on the provider. For a fully local demonstration, use `polystat-market --demo --export market.html`.

[Market guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/MARCHES.md) · [Market notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/13_marches.ipynb) · [Offline market report](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Marches.html)

### Options, term structures and portfolio replication

```python
import polystat as ps

print(ps.greeks(S=100, K=100, T=1, r=0.03, sigma=0.20))
asian = ps.monte_carlo(100, 100, 1, 0.03, 0.20, product="asian",
                       control_variate=True, seed=102)
print(asian.price, asian.standard_error)

curve = ps.ZeroCurve([0.5, 1, 2, 5], [0.02, 0.025, 0.027, 0.03])
print(curve.bond_metrics(5, coupon_rate=0.04, interval=0.5))

prices, benchmark = ps.portfolio_demo()
portfolio = ps.Portfolio.from_prices(prices, covariance="ledoit_wolf")
print(portfolio.optimize("risk_parity").weights)
backtest = ps.backtest_replication(prices, benchmark, max_assets=3, cost_bps=5)
print(backtest.summary)
```

Use years for maturities and decimal units for annual rates and volatilities. The example charges five basis points of turnover. Compare alternative allocations using the same prices, rebalance dates and transaction cost assumptions.

[Finance guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/FINANCE.md) · [Derivatives pricing](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/14_pricing.ipynb) · [Asset management](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/15_asset_management.ipynb) · [Finance report](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Finance.html)

### Climate risk and ESG

Build issuer snapshots using publication dates, assess indicator coverage and estimate financed emissions. Combine physical hazards, vulnerability curves, adaptation and insurance with transition assumptions such as a carbon price. `ClimateStress` carries a common scenario, origin and horizon across the credit, market, pricing and portfolio modules.

Use `stress_credit`, `stress_market`, `stress_option`, `stress_bond` and `stress_portfolio` to investigate individual channels. `optimize_esg` applies portfolio constraints and `stress_book` aggregates results across scenarios. The assumed sensitivities and the quality of the underlying issuer data determine how to interpret the results.

[Climate and ESG guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/CLIMAT_ESG.md) · [Cross-asset workflow](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/18_classes_climat_esg.ipynb) · [ESG report](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_ESG.html) · [Preview](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/preview/esg.png)

## Time series and volatility

Install the `timeseries` extra for this example. Compare several conditional mean models using the same forecast origins and inspect the volatility of the forecast errors.

```python
import numpy as np
import pandas as pd
import polystat as ps

rng = np.random.default_rng(102)
driver = 40 + rng.normal(size=200).cumsum()
series = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=200),
    "driver": driver,
    "response": 12 + 1.5 * driver + rng.normal(size=200),
})
study = ps.time_series_study(
    series, target="response", time_col="date", features=["driver"],
    models=["arima", "sarima", "ecm", "ardl", "vecm"],
    season=5, order=(1, 1, 0), horizons=[1, 5, 10], origins=10, step=5,
    volatility=["arch", "garch", "egarch"],
    volatility_input="residuals", mean_model="arima",
)
print(study.output)
print(study.tables["volatility_backtest"])
```

Check stationarity, cointegration and residual dependence before interpreting the estimates. For conditional forecasts, use only driver observations or scenarios available at each forecast origin. `VolatilityModel` returns the conditional variance and standard deviation for each step in the original sampling frequency.

[Econometrics guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/SERIES_TEMPORELLES.md) · [Time series notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/23_series_temporelles.ipynb) · [Reproducible examples](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/econometrics.py)

## Survival analysis and longitudinal data

`LandmarkFeatures` joins baseline records, repeated measurements and histories at an entity-specific cutoff. In the example below, the reading of 95 occurs after the decision date for machine M2. Only the earlier reading is eligible.

```python
import pandas as pd
import polystat as ps

machines = pd.DataFrame({
    "id": ["M2", "M1"], "cutoff": [5, 10], "hours": [300, 740],
    "follow_up": [13, 30], "failure": [1, 0],
})
readings = pd.DataFrame({
    "machine": ["M1", "M2", "M2"], "day": [9, 4, 6], "degrees": [31, 26, 95],
})
builder = ps.LandmarkFeatures(
    id_col="id", anchor="cutoff", time_col="follow_up", event_col="failure",
    baseline={"usage": "hours"},
    measurements={"sensor": dict(table="readings", id_col="machine", time_col="day",
                                 values={"temperature": "degrees"})},
)
X = builder.fit_transform(machines, {"readings": readings})
y = builder.target(machines)
assert X.loc["M2", "sensor__temperature__last"] == 26
assert y.loc["M2", "duration"] == 8
```

For censored outcomes, pass two columns in order, follow-up duration and event status. An event flag of 1 indicates an observed event and 0 indicates right censoring.

```python
import polystat as ps

X, y = ps.survival_demo(n=320)
experiment = ps.RobustSurvivalExperiment(
    ps.SurvivalConfig(outer_folds=3, inner_folds=2),
    models={"cox": ps.WeightedCox(alpha=0.65),
            "pairs": ps.PairwiseRanker(ipcw=True),
            "hazard": ps.DiscreteHazard()},
    scenarios=[
        ps.StressScenario("missing", "missing", ("measure__marker",), fraction=0.25),
        ps.StressScenario("shift", "marginal", ("measure__marker",), scale=0.4),
        ps.StressScenario("mix", "case_mix", case_mix_column="patient__age"),
    ],
).fit(X.iloc[:240], y[:240])
risk = experiment.predict(X.iloc[240:], profile="robust")
print(ps.concordance(y[240:], risk))
```

Larger risk scores rank subjects as more likely to experience earlier events. Other estimators include `StableCox`, `KernelRanker`, `MartingaleForest` and optional boosted survival models. The [competition case study](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/novartis.py) keeps dataset-specific column names outside the package.

[Methods](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/METHODS.md) · [Survival notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/10_robust_survival_competition.ipynb) · [Competition notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/12_novartis_short.ipynb)

## Statistical inference and explainability

- `DataDiagnostics` examines missingness, Kruskal–Wallis tests, effect sizes, categorical association, multiple testing, correlations and variance inflation.
- `InferenceRegression` supports linear and logistic inference. `CoxInference` reports hazard ratios and Schoenfeld residuals. Use a complete numeric design with identifiable coefficients.
- `FeatureRecipe`, `historical_count`, `longitudinal_features` and `HistoryFeatures` build predictors from raw observations and dated histories.
- `grouped_permutation`, `partial_dependence`, `ale`, `local_explanation` and optional SHAP describe model behavior. These associations alone do not establish causal effects.
- `interpret_test` and `interpret_tests` distinguish statistical significance from practical importance. Supply the null hypothesis, effect and materiality threshold for the analysis at hand.

[Statistical outputs notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/11_statistical_outputs.ipynb) · [Validation and competition notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/19_validation_et_competition.ipynb)

## Data engines and lazy execution

Use pandas directly or connect Polars, SQL, DuckDB and Spark through the optional integrations. Push filtering, projection and aggregation to the source where supported. Estimator fitting takes place locally on a bounded sample. For larger scoring jobs, use `score_batches` and `streaming_metrics`.

```python
import polystat as ps

source = ps.scan(ps.credit_risk_demo())
summary = (
    source.filter(ps.col("year") >= 2022)
    .select("year", "default")
    .aggregate("year", {"cases": ("default", "count"), "default_rate": ("default", "mean")})
)
print(summary.explain())
print(summary.collect())
```

Calls run immediately by default. Use `ps.lazy` for deferred functions and model construction, `ps.defer` for a trusted callable, or `lazy=True` where supported. Collect related outputs with `ps.collect` to share computation. Keep source connections open until collection finishes.

[Data engines and versioning](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/DONNEES_VERSIONS.md) · [Lazy execution](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/LAZY.md) · [Lazy workflow notebook](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/29_calcul_differe.ipynb) · [File import examples](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/chargement_donnees.py)

## Starter notebooks and specialized tasks

`inspect_dataset` proposes a plan based on the data and the roles you supply. `starter_notebook` writes an editable notebook for review before execution. If the target is ambiguous, start with exploration and document the intended outcome.

```python
import polystat as ps

X, y, dates = ps.credit_demo()
training = X.assign(default=y, date=dates, id=range(len(X)))
notebook = ps.starter_notebook(
    training, "credit_study.ipynb", parameter="pd", target="default",
    time_col="date", id_col="id", imputation=["median", "predictive", "ffill"],
)
print(notebook)
```

For a local file, the equivalent command-line entry point is `polystat-starter`. This example uses the CSV files in a **source checkout**.

```bash
polystat-starter data/credit_train.csv study.ipynb --parameter pd --target default --time-col date --id-col id --test data/starter_credit_test.csv --sample-submission data/starter_format.csv
```

Open the notebook in Jupyter and run the reviewed cells to produce `study_outputs/submission.csv` in template order. When the input is an in-memory table, the generator also saves a clear-text snapshot beside the notebook. Use an authorized directory and review the files before sharing them.

In addition to classification, regression and survival, the catalog provides **19 specialized tasks**.

| Area | Tasks |
| --- | --- |
| Discovery | Clustering, dimensionality reduction, anomaly detection, association rules, density estimation |
| Ordered and structured data | Time series, ranking, recommendation, count modeling, ordinal regression, multilabel prediction, sequence labeling, image segmentation, graph analysis |
| Decisions and uncertainty | Causal inference and uplift, offline reinforcement learning, constrained optimization, synthetic generation, uncertainty quantification |

```python
import polystat as ps

X, _, _ = ps.credit_demo()
segments = ps.run_task(
    X, "clustering", features=["balance", "debt_ratio", "tenure_years"], max_k=5,
)
print(segments.tables["partitions"])
print(ps.task_catalog()[["title", "roles"]])
print(ps.transpositions("survival"))
```

Use `with ps.progress():` or `progress=True` on supported operations to enable optional progress bars. When converting survival to ordinal outcomes, early censoring can leave the true band unknown. Inspect `survival_to_ordinal` and `person_period` before choosing a representation.

[Starter guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/STARTER.md) · [Credit](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/20_starter_credit.ipynb) · [Markets](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/21_starter_marche.ipynb) · [Survival](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/22_starter_survie.ipynb) · [Task guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/TACHES.md) · [Task examples](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/task_starters.py) · [Notebook bundle](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Starter_Tasks.zip)

## Reproducibility, versioning and reports

`WorkRegistry` stores model revisions, provenance, supporting artifacts and review decisions. Use it to compare revisions or reassess them on a common population. Only load trusted serialized objects. Models can contain training information, and deserializing a joblib file can execute code.

`RiskReport` exports standalone HTML and, with the `reports` extra, Excel, Word, PDF and PowerPoint documents. HTML files embed the supplied data and charts. Download them to view locally and check their contents before distribution.

[Portfolio review](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Risques.html) · [Preview](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/preview/risk_review.png) · [Excel](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Risques.xlsx) · [Word](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Risques.docx) · [PDF](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Risques.pdf) · [PowerPoint](https://github.com/Niyo-D-JC/Polystat/blob/master/reports/Polystat_Risques.pptx)

### Offline API reference

Import the public API from `polystat`. The default random seed is 102. In Jupyter, use Shift+Tab or enter `ps.somers_d?` to inspect a definition. Python's built-in help also works offline.

```python
import polystat as ps

help(ps.somers_d)
help(ps.Discretizer.set_cutpoints)
help(ps.ifrs9_ecl)
```

Docstrings describe inputs, units, learned attributes, output conventions and examples. Attributes ending in `_` usually describe state available after fitting.

### Development from source

Run these commands from the [repository](https://github.com/Niyo-D-JC/Polystat) root. Example scripts, sample data, notebooks and prebuilt reports live in the repository.

```bash
python -m pip install -e ".[data,timeseries,notebooks,reports]"
python -m unittest discover -s tests -v
```

The optional Spark integration test needs a working Java and Spark setup and `POLYSTAT_SPARK_TEST=1`. Market feed tests use simulated responses. See the [example guide](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/README.md) for reproduction commands, the [data inventory](https://github.com/Niyo-D-JC/Polystat/blob/master/data/README.md) for synthetic inputs and the [roadmap](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/AMELIORATIONS.md) for remaining work.
