# Competition pipelines

Start with the [runnable notebook](../notebooks/30_competition_pipelines.ipynb) or the
[Python example](../examples/competition_pipeline.py). Both use synthetic events,
devices and baskets. The same public objects are available from `polystat` and
`polystat.competition`. The workflows do not require a web service.

## Choose a design before seeing the final labels

| Prediction question | Appropriate starting point | What to reserve |
| --- | --- | --- |
| Which candidate survives population changes and missingness? | `ps.AutoCompetition` with stress scenarios, selection and a Pareto comparison | A later or external population |
| Will the event occur? How large will the outcome be? | `ps.CompetitionPipeline` with a named feature allowlist | Independent rows or groups |
| Is the same population mix expected at deployment? | `stratify_col` to balance a known stratum or default target stratification | Records representing all strata |
| Will an entire population be new? | `domain_col` for leave-one-domain-out validation | Whole domains |
| Does the process differ by operational segment? | `segment_col` for local estimators and a pooled fallback | Within-segment observations plus new segments |
| Will the model predict future periods? | `time_col`, `available_col` and `gap` | Future dates and labels unavailable at training time |
| Which currently absent item might complete a basket? | `ps.MaskedItemRecommender` | Entire entities before masking |
| Do I already have scores from several systems? | `ps.align_predictions`, `ps.blend_predictions` or `ps.CandidateStacker` | External labels for the final combination |
| Is the event time censored? | `ps.RobustSurvivalExperiment` | Independent subjects with censoring information |

The comparison engine and ensemble pipeline share the split and prediction checks.
The former evaluates robustness and selects candidates. The latter retains fold
models and builds ensembles. A result used to select candidates or tune weights is
a development result. Freeze the complete design before evaluating it separately.

## Fit a tabular ensemble

```python
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
import polystat as ps

data = ps.credit_risk_demo(random_state=102)
train = data.loc[data.year < 2023]
holdout = data.loc[data.year == 2023]
study = ps.CompetitionPipeline(
    "default", task="binary", features=["usage", "overdue", "segment"],
    time_col="year", folds=3,
    models={
        "linear": LogisticRegression(max_iter=1000),
        "trees": ExtraTreesClassifier(n_estimators=60, random_state=102),
    },
    meta_models={"stack": LogisticRegression(max_iter=1000)},
).fit(train)
print(study.scores_)
print(study.covered_.mean())
print(study.evaluate(holdout))
figure = study.plot_scores("auc")
```

1. Set a random state on every custom randomized estimator. Default estimators
   are seeded. Use the same feature availability rules for every candidate.
2. Folds preserve groups, unique times, label maturity and held-out domains where
   specified. With groups alone, use GroupKFold. Add an explicit `stratify_col`
   for StratifiedGroupKFold. A group can be a calendar day when records from a
   day must stay together. This does not enforce chronological forecasting.
   To reproduce an existing partition, pass `fold_col="partition"`. Its labels
   override `folds` and define disjoint validation sets. Supply `group_col` as
   well to reject split entities. Fixed partitions train on the complement, so
   they cannot implement chronological validation. Use `time_col` for that.
3. Each fold fits its own feature recipe, encoding, imputation and model on
   training rows. A segment expert requires `min_segment` records, variation and
   the complete class set. Unsupported and new segments use the global model.
   Inspect `segment_info_`. An entire class missing from a global training fold
   is an error. Reconsider the split or collect more support.
4. `oof_[name]` follows original row positions. `fold_ids_` is zero-based with
   -1 for uncovered rows. Early chronological rows remain NaN. `oof_frame()`
   exports only covered rows and retains the original fold names. Use the row
   position to restore the immutable source key before saving. `scores_` and
   `plot_scores` describe the first level only. Binary scores maximize negative
   Brier loss, multiclass scores maximize negative log loss and regression
   scores maximize negative RMSE. The table also includes natural-scale metrics.
5. The second level sees only rows with `covered_ == True`. Inference averages
   each base learner over its fold models, then applies the fitted stack. Multiple
   meta-models are averaged. For a fixed soft vote, omit `meta_models` and use
   `weights={"linear": 3, "trees": 2}` or leave weights unspecified for equal voting.
6. `predict` returns probabilities for `classes_[1]` in binary problems, a matrix
   in `classes_` order for multiclass problems and values for regression.
   `predict_labels` uses the chosen binary threshold or the maximum probability.
   `clip="train"` bounds regression predictions using extrema from each training
   fold. Prefer a known physical range when justified. Empirical clipping can
   hide genuine regime changes. Compare against an unclipped model.
7. For chronological applications choose a holdout after all training dates and
   remove any labels unavailable at the forecast origin before calling `fit`.
   All retained fold models contribute at prediction time. Do not score dates
   inside the training range with `predict` as a backtest.

### Boosting and checkpoint selection

The optional `boosting` extra includes LightGBM, CatBoost and XGBoost. Pass
cloneable classifiers or regressors in `models`. Keep training parameters
specific to the estimator. Use `preprocessor="passthrough"` with a compatible
model if inputs are already prepared, including native categorical fields.

```python
# Optional libraries, supplied locally by the analyst.
# from lightgbm import LGBMClassifier
# from xgboost import XGBClassifier
# from catboost import CatBoostClassifier
# models = {
#     "leaf": LGBMClassifier(random_state=102, verbosity=-1),
#     "depth": XGBClassifier(random_state=103, max_depth=4),
#     "category": CatBoostClassifier(random_seed=104, verbose=False, allow_writing_files=False),
# }
# rounds = {"leaf": ("n_estimators", [50, 100, 200]),
#           "depth": ("n_estimators", [50, 100, 200]),
#           "category": ("iterations", [50, 100, 200])}
# experiment = ps.CompetitionPipeline(
#     "default", features=["usage", "overdue", "segment"],
#     models=models, rounds=rounds, patience=1, folds=3,
# ).fit(train)
# print(experiment.round_history_)
```

For each outer fold, the last inner split follows the same validation rules.
The pipeline evaluates increasing iteration budgets, stops after `patience`
consecutive non-improvements and refits the best setting on the outer training
fold. The global search also defines the segment budgets. Check
`round_history_` for the score, best budget and sample sizes. This generic search
performs new fits, which can be more expensive than native early stopping.
Ensure enough distinct time levels, entities and classes for the inner split.
The outer validation response is never passed as an estimator evaluation set.

## Feature operations

`ps.CompetitionFeatures(operations, fill=..., max_missing=..., drop=...)` is a
cloneable transformer. Every dictionary has a unique `name` and a `kind`. An
operation can refer to an earlier output. Original columns are retained unless
filtered or dropped. `max_missing=.8` excludes inputs at or above 80% missing
in the training partition. `fill={"x": "median", "flag": -1}` learns a median
and applies a declared sentinel. Check that the sentinel is out of domain.
A derived expression can still read fields scheduled for removal at the end.

| Kind | Arguments beyond name | Interpretation |
| --- | --- | --- |
| `sum`, `count_known` | `columns` | Total or number of non-missing values |
| `product`, `difference`, `ratio`, `relative_change` | `a`, `b` | Interactions, differences and safe divisions from FeatureRecipe |
| `date_difference` | `a`, `b` | Elapsed days between dates |
| `calendar` | `a`, `part` and optional `format` | Year, quarter, month, day, ISO week, weekday, hour, minute or normalized date |
| `cyclic` | `a`, `period` | Two columns ending in _sin and _cos with angle 2πx / period |
| `threshold` | `a`, `value` | Strictly above the threshold, preserving missingness |
| `cross` | `columns` | Joint categorical value without ambiguous separator concatenation |
| `bearing` | `columns` | Start latitude, longitude and destination latitude, longitude, in degrees. Direction clockwise from north. Undefined directions stay missing |
| `count`, `frequency` | `by` | Training group count or proportion. New groups map to zero |
| `ordinal` | `by` | Training category code, -1 if unseen. Codes carry no economic ordering |
| `aggregate` | `a`, `by`, `stat` | Training group mean, min, max, median, sum, std or nunique. New groups map to missing |
| `lag`, `lag_diff` | `a`, `time`, optional `by` and `shift` | Prior measurement or current minus prior, using strictly earlier training rows only |

Use `ps.join_lookup(events, attributes, keys=["site", "device"])` for a frozen
many-to-one reference known at the decision date. Duplicate keys and overlapping
attributes raise errors. For histories use as-of joins. A grouped mean over a
whole training period is appropriate only for attributes available at the time
that statistic will be used. Do not feed the outcome into these operations.

For online observations already available as a series, `ps.ordered_features`
sorts within each entity and restores input order. Positive shifts look backward.
Negative shifts require `retrospective=True` and are suitable only for offline
reconstruction with genuine access to subsequent measurements. Do not combine
training and scoring tables before computing aggregate or temporal features.

## Reconstruct missing choices

Start from one complete row per entity and one 0/1 column per item. Separate
entities into development and evaluation sets first. Do not treat unknown
holdings as confirmed absences. For a basket containing A and C in a three-item
catalog, hiding A leaves C visible. The eligible candidates are A and B. Hiding
C creates a second query. Both queries must stay in the same validation fold.

- `masked_item_examples` produces one multiclass row per positive, or one binary
  row per eligible candidate per hidden positive. An entity holding h of m items
  produces h × (m − h + 1) binary rows. Query IDs are local to the call.
- `MaskedItemRecommender` keeps variants together using the original entity ID.
  It supports either first-level representation. With `fold_col`, the original
  entity partition is copied to every variant. Join `candidate_oof_` with
  `query_info_` on the generated `q_` column to recover source entities and folds.
  `stack_mode="binary"` learns
  from individual candidate scores. `stack_mode="multiclass"` combines the
  full candidate-by-model grid and a separate eligibility indicator. Every
  multiclass learner needs positive examples of every choice in training.
- Set `known="exclude"` for ranking, `known="zero"` to suppress observed items
  in a full grid or `known="one"` only to represent already observed holdings.
  Multiclass probability mass is normalized over eligible alternatives. Independent
  binary scores need not sum to one. Restoring ones changes the meaning of the
  output. Never present the restored grid as a choice distribution.
- `evaluate(unseen, k=3)` reports hit rate and mean reciprocal rank, both per
  hidden item and averaged per entity. Inspect empty baskets and single-candidate
  counts. Reconstruction measures recovery of existing holdings. To measure
  future purchases, reserve actual future interactions and evaluate those.
- Keep catalog and context columns disjoint. Exclude features computed from the
  unmasked basket. Recompute basket totals from visible holdings in the recipe.
  Each training and scoring design is subject to the 250,000-row local budget.

## Reconcile external files

```python
# A separate query key is required for every simulated choice.
# keys = ["query", "alternative"]
# aligned = ps.align_predictions(
#     {"tree": "tree_oof.csv", "linear": "linear_oof.csv"}, keys=keys,
#     value={"tree": "probability", "linear": "prediction"}, template=labels,
# )
# training = aligned.merge(labels, on=keys, validate="one_to_one")
# stack = ps.CandidateStacker(
#     {"logit": LogisticRegression()}, scores=["tree", "linear"],
#     candidate_col="alternative", target_col="chosen", mode="multiclass",
# ).fit(training)
# scoring = ps.align_predictions(
#     {"tree": "tree_new.csv", "linear": "linear_new.csv"}, keys=keys,
#     value={"tree": "probability", "linear": "prediction"},
# )
# result = scoring[keys].assign(score=stack.predict(scoring))
# ps.write_submission(result, "submission.csv")
```

Files can be replaced by tables. CSV keys are read as strings to keep leading
zeros. Use the same key types in the template. The reconciliation rejects
duplicates, incomplete identities, missing or additional rows and nonfinite scores.
It cannot prove how external scores were produced. Keep the original entity,
fold assignments, data version, training cutoff and seed alongside every export.
A stack fitted on in-sample predictions is invalid even with perfect key alignment.

For nested fixed mixtures call `blend_predictions` twice, or multiply weights
along each path and sum them by source. Shared base models create correlated
errors. Do not count a vote containing the same learners as independent evidence.

## Execution

Tables pass through `ps.as_frame` and support pandas, Polars, SQLSource, DuckDB
and Spark with bounded local materialization. Use explicit SQL ordering when row
order matters. Pass `lazy=True` to defer training, scoring or file alignment.
Keep connection objects alive through collection. `with ps.progress():` enables
optional progress bars. Models, scores and CSV outputs remain local.
