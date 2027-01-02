# Polystat examples

Run the examples from the root of a source checkout with Polystat installed. The [installation guide](../docs/user-guide.md#installation) lists the optional dependencies. The [data inventory](../data/README.md) explains the synthetic datasets. Some scripts contain additional commented examples in French.

## Cross-fit and combine predictors

Run [the competition example](competition_pipeline.py) with `python examples/competition_pipeline.py`. It writes two classification submissions and a list of ranked suggestions under `competition_outputs/`. The [walkthrough](../notebooks/30_competition_pipelines.ipynb) includes an interactive fold comparison. See the [competition guide](../docs/competition.md) for the required column roles and validation assumptions.

## Compare numerical engines

Run [the acceleration example](acceleration.py) with `python examples/acceleration.py`. It compares weighted ranking, dense products and seeded simulation on local synthetic observations. The [engine guide](../docs/acceleration.md) explains how to select a compiler or CUDA toolchain.

## Load a local dataset

```bash
python examples/chargement_donnees.py
```

The [file import example](chargement_donnees.py) reads the supplied [credit sample](../data/credit_train.csv), checks the keys and prints a profile. Its default path writes no files.

To use your own data, work on a copy of the script.

1. In `charger`, comment out the default `contrats = ps.read_starter_data(...)` assignment.
2. Select **one reader** and uncomment its code lines. Keep their indentation and leave the explanatory comments in place.
3. Change the directory, filename and, for Excel, the sheet name. The default directory is `data/`.
4. Adapt the optional column mapping before the checks. The credit example expects `id`, `date`, `income` and `default`. Each identifier and date pair must be unique. The outcome must be present and coded 0 or 1. Other Polystat workflows accept different column roles.

| Input | Settings to check |
| --- | --- |
| CSV and TSV | Delimiter, decimal mark, character encoding, day and month order, and identifier type |
| Excel `.xlsx` and `.xls` | Use openpyxl for recent workbooks or xlrd for legacy files. Store identifiers as text at the source if leading zeros matter. |
| Excel with multiple sheets | The join on `sector` expects a unique sector key in the lookup sheet. |
| Parquet, table-oriented JSON and JSON Lines | Match the reader to the serialization format. The Parquet example reads only the required fields. |
| Polars, DuckDB and SQLite | Keep connections open until collection. The SQLite example uses a read-only database and a parameterized query. |
| Spark | Supply an existing Spark session and a path accessible to its workers. The final collected table must fit in local memory. |
| Deferred Excel loading | Wrap `pandas.read_excel` with `ps.defer`. The reader runs on collection and the example checks a row limit. |

The [project configuration](../pyproject.toml) lists the `reports`, `data` and `spark` extras. Legacy Excel support requires xlrd separately.

## Choose a workflow

The commented alternatives appear beside the code they modify. Replace the original reader when switching sources. Run optional diagnostics after preparing the input or fitting the estimator they use.

| Goal | Start here | Try next |
| --- | --- | --- |
| Credit risk and scoring | [PD, LGD and CCF](credit_risk.py) · [Binning](discretization.py) | Map source fields, compare logistic PD models and reuse cut points and references out of time. |
| Lifetime loss and climate | [Credit lifecycle](credit_lifetime.py) · [Climate and ESG](climate_esg.py) | Vary scenario weights, check emissions coverage and measure exposure-weighted Somers' D. |
| Markets, pricing and portfolios | [Markets](../notebooks/13_marches.ipynb) · [Finance](finance.py) · [Econometrics](econometrics.py) | Load historical candles, price a barrier option and vary trading costs. |
| Model comparison and survival | [Risk study](risk_study.py) · [Competition example](novartis.py) | Investigate population drift, compare saved revisions and load histories from multiple sheets. |
| Exploration and modeling | [Specialized tasks](task_starters.py) · [Notebook generation](starter_notebooks.py) · [Model Studio](model_studio.py) | Segment observations, flag anomalies and inspect individual score contributions. |
| Model audit | [Frozen model](audit_model.py) · [Dataiku recipe](dataiku_audit_recipe.py) · [Audit notebook](../notebooks/27_audit_modeles.ipynb) | Load threshold policies or submitted backtests. The Dataiku recipe expects a configured DSS environment. |
| PRIIPs and deferred execution | [Index autocall](../notebooks/28_audit_dic_autocall.ipynb) · [Lazy evaluation](../notebooks/29_calcul_differe.ipynb) | Collect a KID reconciliation or one model valuation and switch the quote reader. |

## Adapt a generated notebook

Locate the cell containing `raw = load_source("train")` and replace that assignment with the chosen reader. Update the scoring input as well. If the roles, target or predictor names change, regenerate the notebook with `ps.starter_notebook` so that the analysis plan matches the data.

Check units, split dates, decision thresholds and chart labels. Clear the saved outputs and run the notebook from the first cell to avoid combining previous results with new data.

Some generation scripts use `overwrite=True`. Work on a copy to preserve a previous study. For an in-memory table the generator saves a clear-text snapshot under `<notebook_name>_inputs/`. Use an authorized folder and inspect the resulting files and outputs before sharing them.

## Reproduce the demonstrations

These commands write demonstration notebooks and reports. Run them in a development checkout where replacing those outputs is intentional.

```bash
python scripts/notebooks.py
python scripts/check_starters.py
python scripts/check_task_starters.py
python scripts/check_econometrics.py
python scripts/check_discretization.py
python scripts/check_scientific_workflow.py
python scripts/check_model_audit.py
python scripts/check_dic.py
python scripts/check_lazy.py
```

The notebook checks require the `notebooks` extra and a local Python kernel. Use `timeseries` for econometric models and `reports` for document exports. To reproduce the standalone reports, run the following scripts.

```bash
python examples/model_studio.py
python examples/finance.py
python examples/credit_risk.py
python examples/climate_esg.py
python examples/risk_study.py
python -m polystat.market --demo --export reports/Polystat_Marches.html
python scripts/check_dashboard.py
```

The dashboard check needs the `qa` extra and a local Chrome or Chromium browser. See the [method notes](../docs/METHODS.md) and [source mapping](../docs/MAPPING.md) for additional background.
