"""Tests of the public interface on a non-clinical, multi-table dataset."""
import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal
from sklearn.base import clone

import polystat as ps


class TestLandmark(unittest.TestCase):
    def setUp(self):
        self.base = pd.DataFrame({
            "machine": ["C", "A", "B"], "asof": [10, 5, 6], "hours": [3, 10, 2],
            "site": ["remote", "local", "remote"], "end": [11, 12, 21], "failed": [1, 0, 1],
        }, index=[12, 9, 33])
        self.tables = {
            "log": pd.DataFrame({"unit": ["A", "A", "A", "A", "C", "B"],
                                 "day": [1, 1, 5, 6, 8, 6], "C": [2, 4, 8, 90, 4, -1]}),
            "jobs": pd.DataFrame({"machine": ["A", "C", "C", "A"], "start": [1, 2, 7, 6],
                                  "stop": [7, 4, 8, 9], "type": ["a", "a", "b", "future"]}),
        }

    @staticmethod
    def builder(rename=None):
        def col(key):
            return (rename or {}).get(key, key)

        return ps.LandmarkFeatures(
            col("machine"), anchor=col("asof"), time_col=col("end"), event_col=col("failed"),
            domain_col=col("site"), baseline={"usage": col("hours")},
            measurements={"sensor": dict(
                table=col("log"), id_col=col("unit"), time_col=col("day"),
                values={"temp": col("C")}, bounds={"temp": (0, 100)}, scale=1.,
                baseline_window=(-5, -3), late_window=(-2, 0),
            )},
            histories={"maintenance": dict(
                table=col("jobs"), start_col=col("start"), end_col=col("stop"),
                category_col=col("type"), taus=(2, 6),
            )},
            recipe=ps.FeatureRecipe([
                dict(kind="ratio", name="per_hour", a="sensor__temp__last", b="usage"),
            ]),
        )

    def test_invariant_after_renaming_all_inputs(self):
        model = self.builder()
        X = model.fit_transform(self.base, self.tables)
        y = model.target(self.base)
        # Include names that resemble internal columns.
        names = dict(zip([*self.base, "log", "jobs", "unit", "day", "C", "start", "stop", "type"],
                         ["ref", "t0", "h", "zone", "exit", "status", "tab1", "tab2",
                          "_value", "_relative", "time", "_start", "_ended", "entity"]))
        other = self.builder(names)
        renamed = self.base.rename(columns=names)
        tables = {names[k]: v.rename(columns=names).iloc[::-1] for k, v in self.tables.items()}
        Z = other.fit_transform(renamed, tables)
        assert_frame_equal(X, Z.rename_axis("machine"))
        assert_frame_equal(y, other.target(renamed).rename_axis("machine"))
        self.assertEqual(list(X.index), ["C", "A", "B"])
        self.assertEqual(model.domains(self.base).to_dict(), {"C": "remote", "A": "local", "B": "remote"})
        self.assertEqual(other.domains(renamed).to_dict(), model.domains(self.base).to_dict())
        self.assertTrue(set(self.base).isdisjoint(X))
        assert_allclose(y, [[1, 1], [7, 0], [15, 1]])
        assert_allclose(X.loc["A", ["sensor__temp__baseline", "sensor__temp__late",
                                    "sensor__temp__slope", "per_hour"]], [3, 8, 1.25, .8])
        self.assertEqual(X.loc["B", "sensor__temp__n"], 0)
        self.assertEqual(X.loc["A", "maintenance__completed"], 0)
        self.assertEqual(X.loc["C", "maintenance__switches"], 1)
        self.assertFalse(any("future" in c for c in X))

    def test_no_future_or_outcome_influence(self):
        model = self.builder()
        X = model.fit_transform(self.base, self.tables)
        log = self.tables["log"].copy()
        log.loc[3, "C"] = 30
        jobs = self.tables["jobs"].copy()
        jobs.loc[0, "stop"] = 500
        jobs.loc[3, "type"] = "b"
        test = self.base.drop(columns=["end", "failed", "site"])
        tables = {"log": log, "jobs": jobs}
        assert_frame_equal(X, model.transform(test, tables))
        assert_frame_equal(X, clone(model).fit_transform(test, tables))
        with self.assertRaisesRegex(ValueError, "overlap"):
            model.transform(test, tables, require_new_ids=True)

    def test_filter_before_derivation_and_history_with_distinct_keys(self):
        readings = self.tables["log"]
        past = ps.as_of(readings, self.base, "unit", "day", "asof", entity_id_col="machine")
        self.assertEqual(past.loc[past.unit == "A", "C"].max(), 8)
        self.assertEqual(len(readings), 6)
        jobs = self.tables["jobs"].rename(columns={"machine": "_start", "type": "_ended"})
        history = ps.HistoryFeatures("_start", "start", "stop", "_ended", entity_id_col="machine")
        history.fit(jobs, self.base, "asof")
        H = history.transform(jobs, self.base, "asof")
        self.assertEqual(H.loc["C", "history__switches"], 1)
        self.assertEqual(H.loc["A", "history__completed"], 0)
        self.assertEqual(history.levels_, ["a", "b"])
        with self.assertRaises(ValueError):
            ps.as_of(readings, self.base.iloc[:1], "unit", "day", "asof", entity_id_col="machine")

    def test_unseen_levels_and_empty_measurements(self):
        model = self.builder().fit(self.base, self.tables)
        new = pd.DataFrame({"machine": ["D"], "asof": [7], "hours": [2]})
        tables = {"log": self.tables["log"].iloc[:0],
                  "jobs": pd.DataFrame({"machine": ["D"], "start": [1], "stop": [3], "type": ["z"]})}
        X = model.transform(new, tables, require_new_ids=True)
        self.assertEqual(list(X), model.columns_)
        self.assertEqual(X.loc["D", "maintenance__unknown_category_n"], 1)
        self.assertEqual(X.loc["D", "sensor__temp__n"], 0)
        self.assertTrue(np.isnan(X.loc["D", "per_hour"]))

    def test_invalid_inputs(self):
        for role in ("site", "machine", "asof", "end", "failed"):
            with self.subTest(role=role), self.assertRaises(ValueError):
                self.builder().set_params(baseline={"alias": role}).fit(self.base, self.tables)
        for change in (dict(asof=np.inf), dict(asof=np.nan), dict(machine="D"), dict(machine=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.builder().fit(self.base.assign(**change), self.tables)
        for change in (dict(end=4), dict(failed=.5), dict(failed=np.nan), dict(end=np.inf)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.builder().target(self.base.assign(**change))
        for bad in (self.tables["log"].assign(unit="D"), self.tables["log"].assign(unit=None),
                    self.tables["log"].drop(columns="C")):
            with self.assertRaises(ValueError):
                self.builder().fit(self.base, {**self.tables, "log": bad})
        with self.assertRaisesRegex(ValueError, "Missing auxiliary"):
            self.builder().fit(self.base, {})

    def test_baseline_only_and_reusable_recipes(self):
        base = self.base.assign(n=[0, 2, np.nan], count=[np.nan, 1., np.nan])
        recipe = ps.FeatureRecipe([
            dict(kind="structural_zero", name="fixed", a="count", b="n"),
            dict(kind="sum", name="total", columns=["n", "fixed"]),
            dict(kind="count_known", name="known", columns=["n", "fixed"]),
            dict(kind="recency", name="decay", a="hours", tau=2),
        ])
        model = ps.LandmarkFeatures("machine", anchor=4, baseline=["hours", "n", "count"],
                                    time_col="end", event_col="failed", recipe=recipe)
        X = model.fit_transform(base)
        assert_allclose(X.fixed, [0, 1, np.nan])
        assert_allclose(X.total, [0, 3, np.nan])
        assert_allclose(X.known, [2, 2, 0])
        assert_allclose(X.decay, [2/5, 1/6, .5])
        assert_allclose(model.target(base).duration, [7, 8, 17])
        self.assertNotIn("fixed", base)


class TestDomains(unittest.TestCase):
    def test_profiles_order_and_ranks(self):
        X = pd.DataFrame({"load": np.arange(60.), "cycles": np.arange(60) % 4}, index=np.arange(100, 160))
        y = np.c_[61 - X.load, np.ones(len(X))]
        exp = ps.RobustSurvivalExperiment(
            ps.SurvivalConfig(outer_folds=2, inner_folds=2, stress_repeats=1),
            models={"a": ps.WeightedCox(columns=["load"]), "b": ps.WeightedCox(columns=["cycles"])},
            profile_models={"clean": ["a"], "robust": ["b"]},
        ).fit(X, y)
        Z = X.iloc[[18, 12, 5, 16, 10]]
        labels = pd.Series(["x", "y", "x", "y", "x"], index=Z.index)
        mapping = {"x": "clean", "y": "robust"}
        scores = exp.predict_by_domain(Z, labels, mapping)
        ranked = exp.predict_by_domain(Z, labels.to_numpy(), mapping, rank_within=True)
        for domain, profile in mapping.items():
            mask = labels == domain
            expected = exp.predict(Z.loc[mask], profile)
            assert_allclose(scores[mask], expected)
            assert_allclose(ranked[mask], ps.empirical_percentile(expected, expected))
        for bad in (labels.iloc[::-1], ["x"], ["x"] * 4 + [None], ["z"] * 5):
            with self.assertRaises(ValueError):
                exp.predict_by_domain(Z, bad, mapping)
        with self.assertRaises(ValueError):
            exp.predict_by_domain(Z, labels, {"x": "invalid", "y": "robust"})

    def test_prediction_template(self):
        def frame(keys, scores=(.25, .75), template=("02", "01")):
            return ps.prediction_frame(keys, scores, id_col="key", prediction_col="score",
                                       template=pd.DataFrame({"key": template, "discard": 0}))

        out = frame(["01", "02"])
        self.assertEqual(out.to_dict("list"), {"key": ["02", "01"], "score": [.75, .25]})
        for keys in (["01", "01"], ["01", "03"], [None, "01"], ["01"]):
            with self.assertRaises(ValueError):
                frame(keys)
        with self.assertRaises(ValueError):
            frame(["01", "02"], template=["01", "01"])
        with self.assertRaises(ValueError):
            frame(["01", "02"], scores=[np.nan, .1])
