"""Reproducible competition workflows on synthetic observations with no external data."""
# %% [markdown]
# # Cross-fitting, blending and masked choices
#
# Reproduce three tasks with Polystat. The main validation set is independent
# of the folds used to fit each stack. Change the column roles to adapt this
# notebook to your own data. All generated files go under competition_outputs.
# %%
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

import polystat as ps

output = Path("competition_outputs")
seed = 102
rng = np.random.default_rng(seed)

# Alternative local inputs. Keep the same schema for development and prediction.
# data = pd.read_csv("train.csv", dtype={"case": "string"})
# data = pd.read_excel("train.xlsx", sheet_name="events")
# data = pd.read_parquet("events.parquet")
# data = ps.as_frame(ps.SQLSource(connection, "SELECT * FROM events"))
# data = ps.as_frame(polars_table)  # DuckDB relations and Spark frames also work.

# %% [markdown]
# ## 1. Predict an event in several populations
#
# The operational segment determines the expert. A second field balances the
# composition of folds. These are different from holding out an entire domain.
# Each contract occurs once. Repeated contracts would require group_col.
# %%
n = 540
data = pd.DataFrame({
    "case": np.arange(n), "area": rng.choice(["north", "west", "east"], n),
    "source": rng.choice(["desk", "web"], n),
    "count": rng.integers(1, 25, n), "rate": rng.normal(size=n),
    "arrival": pd.date_range("2025-01-01", periods=n, freq="h"),
})
data["event"] = (data.rate + .07 * data["count"] + rng.normal(size=n) > .9).astype(int)
data.loc[::19, "rate"] = np.nan
lookup = pd.DataFrame({"source": ["web", "desk"], "capacity": [8, 2]})
data = ps.join_lookup(data, lookup, keys="source")
dev, holdout = data.iloc[:420], data.iloc[420:]
recipe = ps.CompetitionFeatures([
    dict(kind="calendar", a="arrival", part="hour", name="hour"),
    dict(kind="cyclic", a="hour", period=24, name="clock"),
    dict(kind="product", a="rate", b="count", name="volume"),
    dict(kind="cross", columns=["source", "hour"], name="channel_hour"),
    dict(kind="frequency", by="channel_hour", name="support"),
], fill={"rate": "median"}, drop=["arrival", "hour", "channel_hour"], max_missing=.8)
models = {
    "linear": LogisticRegression(max_iter=500),
    "forest": ExtraTreesClassifier(n_estimators=32, min_samples_leaf=4, random_state=seed),
}
plan = ps.CompetitionPipeline(
    "event", features=["count", "rate", "arrival", "source", "capacity"],
    recipe=recipe, stratify_col="source", segment_col="area", min_segment=40,
    models=models, meta_models={"stack": LogisticRegression()}, folds=3,
).fit(dev, lazy=True)
study = plan.collect()
print(study.scores_.round(3))
print(study.segment_info_)
print("Independent evaluation", study.evaluate(holdout).round(3))
figure = study.plot_scores("auc")
# figure.show()  # Optional interactive display in a local notebook.

# %% [markdown]
# ## 2. Compare a fixed blend and a fitted stack
#
# The coefficients here are fixed before inspecting the holdout. The second
# table is deliberately reversed. A missing key would stop the blend.
# %%
scoring = holdout.drop(columns="event")
base = study.predict_models(scoring)
tables = {key: scoring[["case"]].assign(p=values) for key, values in base.items()}
tables["forest"] = tables["forest"].iloc[::-1]
submission = ps.blend_predictions(
    tables, keys="case", value="p", weights={"linear": 3, "forest": 2},
    output="event", template=scoring[["case"]],
)
stacked = ps.submission_frame(scoring.case, study.predict(scoring),
                              id_col="case", prediction_col="event")
assert submission.case.tolist() == stacked.case.tolist()
print(ps.write_submission(submission, output / "blend.csv"))
print(ps.write_submission(stacked, output / "submission.csv"))
# Compare local files using paths in place of tables. Read CSV keys as text.
# aligned = ps.align_predictions({"a": "a.csv", "b": "b.csv"},
#                                keys=["case", "item"], value={"a": "p", "b": "score"})

# %% [markdown]
# ## 3. Forecast with a frozen history
#
# At each validation date use only past training measurements from the same
# device. Select a tree budget inside the outer training fold. Measurement
# values in the evaluation batch do not update a frozen history.
# %%
series = pd.DataFrame({"day": np.repeat(np.arange(60), 4), "device": np.tile(list("abcd"), 60)})
series["reading"] = rng.normal(size=len(series))
series["response"] = .6 * series.reading + rng.normal(scale=.25, size=len(series))
history = ps.CompetitionFeatures([
    dict(kind="lag", time="day", by="device", a="reading", name="previous"),
    dict(kind="lag_diff", time="day", by="device", a="reading", name="change"),
], drop=["day", "device"])
forecast = ps.CompetitionPipeline(
    "response", features=["day", "device", "reading"], task="regression",
    time_col="day", folds=3, recipe=history, clip="train",
    models={"ridge": Ridge(), "boost": GradientBoostingRegressor(random_state=seed)},
    rounds={"boost": ("n_estimators", [8, 16, 32])}, patience=1,
).fit(series[series.day < 48])
print("OOF coverage", forecast.covered_.mean())
print(forecast.round_history_)
print(forecast.evaluate(series[series.day >= 48]))

# %% [markdown]
# ## 4. Recommend an unobserved item
#
# Simulate a missing item for each positive. Group variants by the original
# account and learn a multiclass stack on binary candidate predictions.
# Retrieval metrics use new accounts. Known items are excluded from ranking.
# %%
catalog = ["pass", "course", "book", "ticket"]
baskets = pd.DataFrame(rng.binomial(1, .4, (160, len(catalog))), columns=catalog)
baskets["account"] = np.arange(len(baskets))
baskets["visits"] = rng.integers(1, 20, len(baskets))
train, unseen = baskets.iloc[:120], baskets.iloc[120:]
recommender = ps.MaskedItemRecommender(
    catalog, id_col="account", features=["visits"], mode="binary", folds=3,
    models=models, stack_mode="multiclass", meta_models={"choice": LogisticRegression()},
).fit(train)
print(recommender.evaluate(unseen, k=2))
suggestions = recommender.predict(unseen, top_k=2)
print(suggestions.head(8))
print(ps.write_submission(suggestions, output / "recommendations.csv"))
# Only use known="one" if a full holding matrix is required by the scoring contract.
# full = recommender.predict(unseen, known="one", item_col="product", score_col="prediction")
# Direct choice model without a meta-learner.
# direct = ps.MaskedItemRecommender(catalog, id_col="account", mode="multiclass").fit(train)
