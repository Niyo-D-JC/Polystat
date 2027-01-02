# Synthetic datasets

All records in this directory are artificial. They contain no real banking or clinical records. The credit, survival and longitudinal examples use the generators in `polystat.demo_data` with the default seed of 102.

| Files | Rows | Purpose |
| --- | --- | --- |
| `credit_train.csv`, `credit_test.csv`, `credit_oot.csv` | 720, 240 and 240 | Credit scoring with one row per synthetic identifier and separate development, test and out-of-time samples |
| `survival_train.csv`, `survival_test.csv` | 240 and 80 | Time-to-event analysis with right censoring. An event flag of 1 denotes an observed event. |
| `entities.csv`, `visits.csv` | 80 and 497 | Longitudinal feature construction with a cutoff at day 99. Later visits are included deliberately to test leakage prevention. |
| `starter_credit_test.csv`, `starter_format.csv` | 240 each | Unlabeled credit scoring records and a submission template in reverse identifier order to check key alignment |
| `starter_market.csv` | 320 | Synthetic daily price candles and volume for offline market analysis |
| `starter_dynamics.csv` | 200 | Two synthetic time series with six missing cells for econometric modeling and imputation |

From a source checkout, run `python examples/starter_notebooks.py` to recreate the scoring records, submission template and market data. Run `python examples/econometrics.py` to regenerate the time series and notebooks 23 and 24. Both commands replace the corresponding demonstration files.

See the [example guide](../examples/README.md) for alternative file formats and instructions for adapting the workflows to a different schema.
