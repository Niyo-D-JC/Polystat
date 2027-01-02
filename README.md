![Polystat](https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/docs/brand/polystat.gif)

# Statistics, financial risk and model audit in Python

[![Release 0.1.1](https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/docs/brand/release.png)](https://pypi.org/project/polystat/) [![Python 3.10 or later](https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/docs/brand/python.png)](https://github.com/Niyo-D-JC/Polystat/blob/master/pyproject.toml) [![Eager and lazy execution](https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/docs/brand/execution.png)](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/LAZY.md) [![Jupyter notebooks](https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/docs/brand/notebooks.png)](https://github.com/Niyo-D-JC/Polystat/tree/master/notebooks)

**Polystat** helps analysts build statistical models, test them on new populations and trace audit findings back to the data or code that supports them. Start with raw observations or bring predictions from an existing model for independent validation.

[User guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md) · [Examples](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/README.md) · [Notebooks](https://github.com/Niyo-D-JC/Polystat/tree/master/notebooks) · [Sample reports](https://github.com/Niyo-D-JC/Polystat/tree/master/reports) · [Source code](https://github.com/Niyo-D-JC/Polystat)

## Get started

```bash
python -m pip install polystat
```

How much would a change in default probability affect a loan's expected loss? Try two scenarios on the same exposure.

```python
import polystat as ps

loss = ps.expected_loss(pd=[0.02, 0.04], lgd=0.40, ead=100_000)
print(loss.tolist())  # [800.0, 1600.0]
```

[![With 40% loss given default and €100,000 exposure, increasing default probability from 2% to 4% raises expected loss from €800 to €1,600.](https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/docs/brand/expected-loss.gif)](https://github.com/Niyo-D-JC/Polystat/raw/refs/heads/master/docs/expected-loss.html)

**[Download the interactive example](https://github.com/Niyo-D-JC/Polystat/raw/refs/heads/master/docs/expected-loss.html)** and open it locally to change all three inputs. [View the still diagram](https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/docs/brand/expected-loss.png).

This example uses one common risk horizon. For monthly default probabilities, scenario weights and discounted cash flows, see the [IFRS 9 workflow](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/17_credit_lifetime.ipynb).

## What can I do with Polystat?

| Area | Workflows |
| --- | --- |
| [Credit risk](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/16_credit_risk.ipynb) | Estimate PD, LGD, EAD and CCF. Define risk classes, model migrations and assess margins of conservatism and capital requirements. |
| [Model audit](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/27_audit_modeles.ipynb) | Reconcile backtests, investigate discrepancies and link findings to Python lines, notebook cells and submitted evidence. |
| [Statistics and machine learning](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#feature-selection-model-comparison-and-uncertainty) | Compare models across time and domains, detect drift, test feature stability and quantify uncertainty. |
| [Survival analysis](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#survival-analysis-and-longitudinal-data) | Model censored outcomes, construct longitudinal features and measure concordance on held-out subjects. |
| [Markets and time series](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#time-series-and-volatility) | Analyze candles, backtest forecasts and model volatility with ARCH and GARCH. |
| [Pricing and asset management](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#options-term-structures-and-portfolio-replication) | Price derivatives, simulate paths, build portfolios and backtest index replication. |
| [Climate risk and ESG](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#climate-risk-and-esg) | Assess portfolio emissions, stress exposures and apply sustainability constraints to allocations. |

For a structured product review, the [PRIIPs autocall example](https://github.com/Niyo-D-JC/Polystat/blob/master/notebooks/28_audit_dic_autocall.ipynb) separates disclosure reconciliation from independent pricing sensitivities. The calculations do not certify compliance. Market projections are statistical illustrations and do not constitute investment advice.

## How well does the model perform a year later?

The [credit portfolio walkthrough](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#quick-start-with-a-credit-portfolio) fits the model on 2018–2021 observations, calibrates default probabilities on 2022 and reserves 2023 for evaluation.

![Synthetic loan example. Fit on 3,200 loans, calibrate on 800 different loans and evaluate ranking on 800 held-out loans.](https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/docs/brand/validation.gif)

[View the still diagram](https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/docs/brand/validation.png) · [Open the backtest example](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#backtest-the-predictions)

Ranking and calibration answer different questions. AUC measures how well the scores order cases. To check whether predicted probabilities match observed default rates, inspect calibration by cohort and risk group.

## Work with your data

Use pandas directly or connect [Polars, SQL, DuckDB and Spark](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#data-engines-and-lazy-execution). Install only the extras your workflow needs.

```bash
python -m pip install "polystat[data,timeseries,notebooks,reports]"
```

Generate an editable notebook from a synthetic credit dataset. Review the proposed features, time split and validation steps before running its cells.

```python
import polystat as ps

loans = ps.credit_risk_demo(random_state=102)
ps.starter_notebook(
    loans[["year", "segment", "usage", "overdue", "default"]],
    "credit_study.ipynb", parameter="pd", target="default", time_col="year",
)
```

The [notebook guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#starter-notebooks-and-specialized-tasks) also covers regression, survival and 19 specialized tasks, including clustering, ranking, causal inference and optimization.

## Run locally and share the evidence

- **Execution.** Run immediately or build a lazy plan. The default Python implementation needs no compiler. The [engine guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/acceleration.md) explains when to use Numba, C, C++, Rust, BLAS or CUDA and how to check results against Python.
- **Review.** [Record model versions](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md#reproducibility-versioning-and-reports), revisit earlier work and export interactive HTML, Excel, Word, PDF or PowerPoint reports.
- **Integration.** Inspect Python and notebook sources locally, or use the [Dataiku recipe](https://github.com/Niyo-D-JC/Polystat/blob/master/examples/dataiku_audit_recipe.py). Local modeling and interpretation work offline. Optional live feeds require a connection.

Some sample reports, generated narratives and notebooks are in French. The [English user guide](https://github.com/Niyo-D-JC/Polystat/blob/master/docs/user-guide.md) includes the complete installation matrix, runnable examples and development instructions.
