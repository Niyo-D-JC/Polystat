"""Exercise generic competition recipes and account for leakage across folds and candidates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier

import polystat as ps


class FeatureTests(unittest.TestCase):
    def test_training_mappings_and_geography(self):
        train = pd.DataFrame(dict(s=["u", "u", "v"], x=[1., 3., np.nan], y=[2, 1, 0],
                                  t=["2025-02-01 06:00"] * 3, z=[np.nan, np.nan, 3]))
        recipe = ps.CompetitionFeatures([
            dict(kind="count", name="n", by="s"),
            dict(kind="frequency", name="pct", by="s"),
            dict(kind="ordinal", name="code", by="s"),
            dict(kind="aggregate", name="m", by="s", a="x", stat="mean"),
            dict(kind="cross", name="pair", columns=["s", "y"]),
            dict(kind="count", name="pair_n", by=["s", "y"]),
            dict(kind="calendar", name="hh", a="t", part="hour"),
            dict(kind="calendar", name="iso", a="t", part="week"),
            dict(kind="cyclic", name="clock", a="hh", period=24),
            dict(kind="threshold", name="flag", a="x", value=2),
            dict(kind="sum", name="total", columns=["x", "y"]),
            dict(kind="product", name="p", a="x", b="y"),
        ], max_missing=.6, fill={"x": "mean"}, drop=["t"])
        clone(recipe).fit(train)
        dev = recipe.fit_transform(train)
        self.assertNotIn("z", dev)
        self.assertEqual(dev.x.iloc[-1], 2.)
        self.assertEqual(dev.flag.tolist(), [0., 1., 0.])
        self.assertTrue(train.x.isna().any())
        future = train.iloc[:2].assign(x=[900, np.nan], s=["u", "unknown"])
        test = recipe.transform(future, lazy=True).collect()
        self.assertEqual(test.n.tolist(), [2, 0])
        self.assertEqual(test.m.iloc[0], 2)
        self.assertTrue(np.isnan(test.m.iloc[1]))
        self.assertEqual(test.code.tolist(), [0, -1])
        self.assertAlmostEqual(test.pct.iloc[0], 2/3)
        self.assertEqual(test.pair_n.tolist(), [1, 0])
        self.assertEqual(test.clock_sin.tolist(), [1., 1.])
        self.assertEqual(test.total.tolist(), [902, 3])
        geo = pd.DataFrame(dict(a=[0, 0], b=[0, 0], c=[0, 0], d=[1, 0]))
        bearing = ps.CompetitionFeatures([dict(kind="bearing", name="dir", columns=list("abcd"))])
        direction = bearing.fit_transform(geo).dir
        self.assertEqual(direction.iloc[0], 90)
        self.assertTrue(np.isnan(direction.iloc[1]))

    def test_fold_history_and_panel_boundaries(self):
        data = pd.DataFrame(dict(t=[3, 1, 2, 1, 2], g=list("aaabb"), x=[4, 1, 2, 9, 3]),
                            index=[77, 12, 12, 15, 15])
        calculated = ps.ordered_features(data, time_col="t", columns="x", group_col="g")
        np.testing.assert_allclose(calculated.x__lag1, [2, np.nan, 1, np.nan, 9], equal_nan=True)
        self.assertTrue(data.index.equals(calculated.index))
        with self.assertRaises(ValueError):
            ps.ordered_features(data, time_col="t", columns="x", group_col="g", shifts=(-1,))
        future = ps.ordered_features(data, time_col="t", columns="x", group_col="g",
                                     shifts=(-1,), retrospective=True)
        self.assertEqual(future.x__lead1.iloc[3], 3)
        recipe = ps.CompetitionFeatures([
            dict(kind="lag", name="prev", time="t", by="g", a="x"),
            dict(kind="lag_diff", name="delta", time="t", by="g", a="x", shift=2)])
        learned = recipe.fit_transform(data)
        np.testing.assert_allclose(learned.prev, calculated.x__lag1, equal_nan=True)
        valid = pd.DataFrame(dict(t=[5, 4, 4, 2], g=list("abaa"), x=[17, 7, 19, 100]))
        z = recipe.transform(valid)
        self.assertEqual(z.prev.tolist(), [4, 3, 4, 1])
        self.assertEqual(z.delta.iloc[0], 15)
        with self.assertRaises(ValueError):
            recipe.fit(pd.concat([data, data]))

    def test_lookup(self):
        left = pd.DataFrame(dict(k=[2, 1, 9]), index=[8, 8, 3])
        ref = pd.DataFrame(dict(k=[1, 2], attr=[5, 8]))
        out = ps.join_lookup(left, ref, keys="k")
        self.assertTrue(left.index.equals(out.index))
        np.testing.assert_allclose(out.attr, [8, 5, np.nan], equal_nan=True)
        with self.assertRaises(ValueError):
            ps.join_lookup(left, pd.concat([ref, ref]), keys="k")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(128)
        self.df = pd.DataFrame(dict(x=rng.normal(size=180), g=np.repeat(np.arange(90), 2),
                                    z=np.tile(list("abc"), 60), t=np.repeat(np.arange(18), 10)))
        self.df["target"] = np.where(self.df.x + rng.normal(size=180) > 0, "yes", "no")
        self.models = dict(line=LogisticRegression(), tree=DecisionTreeClassifier(max_depth=3, random_state=5))

    def test_group_disjoint_crossfit_and_stack(self):
        m = ps.competition.CompetitionPipeline("target", features=["x", "z"], models=self.models,
            group_col="g", folds=3, meta_models={"lr": LogisticRegression()},
            recipe=ps.CompetitionFeatures([dict(kind="count", name="pop", by="z")]))
        plan = m.fit(self.df, lazy=True)
        self.assertFalse(hasattr(m, "covered_"))
        self.assertIs(plan.collect(), m)
        for split, (block, _, _) in zip(m.folds_, m.fold_models_):
            a, b = split.train, split.test
            self.assertFalse(set(self.df.g.iloc[a]) & set(self.df.g.iloc[b]))
            self.assertEqual(block[0].steps[0][1].state_["pop"].sum(), len(a))
            raw = self.df.iloc[b][["x", "z"]]
            expected = block[1]["line"].predict_proba(block[0].transform(raw))[:, 1]
            np.testing.assert_allclose(m.oof_["line"][b], expected)
        self.assertTrue(m.covered_.all())
        self.assertEqual(m.classes_.tolist(), ["no", "yes"])
        self.assertTrue(np.isfinite(m.evaluate(self.df).brier))
        self.assertEqual(len(m.plot_scores("auc").data), 2)
        self.assertTrue(set(m.predict_labels(self.df)) <= {"yes", "no"})
        self.assertEqual(len(m.scores_), 6)

    def test_routing_weights_and_reproducibility(self):
        d = self.df.copy()
        d.loc[:3, "z"] = "small"
        exp = ps.CompetitionPipeline("target", features="x", stratify_col="z", models=self.models,
                                     weights={"tree": 3, "line": 1}, segment_col="z", folds=3)
        m = exp.fit(d)
        self.assertIn("small", set(m.segment_info_.route))
        self.assertIn("local", set(m.segment_info_.route))
        data = d.iloc[:3].assign(z=["absent", None, "small"])
        p = m.predict_models(data)
        np.testing.assert_allclose(m.predict(data), (3*p["tree"] + p["line"])/4)
        np.testing.assert_allclose(clone(exp).fit(d).predict(data), m.predict(data))
        for base, _, _ in m.fold_models_:
            global_p = m._score_block(base, data[["x"]])
            self.assertTrue(np.isfinite(global_p["line"]).all())
        with self.assertRaises(ValueError):
            ps.CompetitionPipeline("target", features=["target"]).fit(d)

    def test_time_purge_clipping_and_warmup(self):
        d = self.df.assign(target=np.arange(len(self.df)), known=self.df.t + 1)
        m = ps.CompetitionPipeline("target", features=["x"], task="regression", time_col="t", gap=1,
                                   available_col="known", folds=3, clip="train", models={"base": Ridge()}).fit(d)
        self.assertFalse(m.covered_.all())
        self.assertTrue(np.isnan(m.oof_["base"][~m.covered_]).all())
        np.testing.assert_array_equal(m.oof_frame().row, np.flatnonzero(m.covered_))
        for s in m.folds_:
            self.assertLess(d.known.iloc[s.train].max(), d.t.iloc[s.test].min())
            self.assertLessEqual(m.oof_["base"][s.test].max(), d.target.iloc[s.train].max())
        self.assertIn("rmse", m.evaluate(d))
        with self.assertRaises(ValueError):
            clone(m).set_params(stratify_col="z").fit(d)

    def test_existing_folds_and_export(self):
        data = self.df.assign(partition=self.df.g % 3)
        m = ps.CompetitionPipeline("target", features=["x"], models=self.models,
                                   fold_col="partition", group_col="g").fit(data)
        scores = m.oof_frame()
        self.assertEqual(len(scores), 2 * len(data))
        self.assertFalse(scores.duplicated(["model", "row"]).any())
        np.testing.assert_array_equal(scores.fold, data.partition.iloc[scores.row])
        broken = data.copy()
        broken.loc[0, "partition"] = 1
        with self.assertRaises(ValueError):
            clone(m).fit(broken)
        with self.assertRaises(ValueError):
            clone(m).set_params(time_col="t").fit(data)
        with self.assertRaises(ValueError):
            clone(m).set_params(features=["x", "partition"]).fit(data)

    def test_multiclass_and_internal_patience(self):
        d = self.df.assign(target=self.df.z)
        m = ps.CompetitionPipeline("target", task="multiclass", features=["x"], folds=3,
            models={"prior": DummyClassifier(strategy="prior")},
            rounds={"prior": ("random_state", [1, 2, 3, 4])}, patience=1).fit(d)
        self.assertEqual(len(m.round_history_), 6)
        self.assertTrue((m.round_history_.best == 1).all())
        self.assertTrue((m.round_history_.train + m.round_history_.validation == 120).all())
        self.assertEqual(m.predict(d).shape, (len(d), 3))
        np.testing.assert_allclose(m.oof_frame()[["p0", "p1", "p2"]], m.oof_["prior"])
        np.testing.assert_allclose(m.predict(d).sum(axis=1), 1)
        self.assertIn("log_loss", m.evaluate(d))

    def test_keyed_file_blending(self):
        a = pd.DataFrame(dict(account=["001", "001", "003"], kind=["a", "b", "b"], u=[.1, .2, .3]))
        b = a.assign(v=1-a.u).drop(columns="u").iloc[::-1]
        keys = ["account", "kind"]
        values = {"A": "u", "B": "v"}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"scores.csv"
            b.to_csv(path, index=False)
            result = ps.blend_predictions(dict(A=a, B=path), keys=keys, value=values, template=b,
                                          weights=dict(A=3, B=1), lazy=True).collect()
            np.testing.assert_allclose(result.prediction, [.4, .35, .3])
            self.assertEqual(result.account.tolist(), ["003", "001", "001"])
        for bad in (b.iloc[:-1], pd.concat([b, b]), b.assign(v=float("nan")), b.assign(kind="z")):
            with self.assertRaises(ValueError):
                ps.align_predictions(dict(A=a, B=bad), keys=keys, value=values)
        with self.assertRaises(ValueError):
            ps.blend_predictions(dict(A=a, B=b), keys=keys, value=values, weights=dict(A=-1, B=4))


class ItemTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(102)
        self.items = ["x", "label", "z", "w"]
        self.baskets = pd.DataFrame(rng.binomial(1, .4, (90, 4)), columns=self.items)
        self.baskets["u"] = np.arange(90)
        self.baskets["extra"] = rng.normal(size=90)

    def test_masking_and_budget(self):
        d = pd.DataFrame(dict(id=["alpha", "beta"], a=[1, 0], b=[1, 0], c=[0, 0]))
        masked = ps.masked_item_examples(d, items=list("abc"), id_col="id")
        self.assertEqual(masked.label.tolist(), ["a", "b"])
        self.assertEqual(masked.a.tolist(), [0, 1])
        pairs = ps.masked_item_examples(d, items=list("abc"), id_col="id", mode="binary")
        self.assertEqual(pairs.groupby("query").label.sum().tolist(), [1, 1])
        self.assertEqual(len(pairs), 4)
        self.assertEqual(pairs.candidate.tolist(), ["a", "c", "b", "c"])
        with self.assertRaises(ValueError):
            ps.masked_item_examples(d, items=list("abc"), id_col="id", mode="binary", max_rows=3)
        with self.assertRaises(ValueError):
            ps.masked_item_examples(d.assign(c=2), items=list("abc"), id_col="id")

    def test_stacking_layouts_and_new_entities(self):
        train, test = self.baskets.iloc[:72], self.baskets.iloc[72:].copy()
        test.iloc[0, :4], test.iloc[1, :4] = 0, 1
        for mode, meta in (("multiclass", "binary"), ("binary", "multiclass"), ("multiclass", None)):
            m = ps.MaskedItemRecommender(self.items, id_col="u", mode=mode, features=["extra"], folds=3,
                models={"line": LogisticRegression()}, stack_mode=meta,
                meta_models=None if meta is None else {"linear": LogisticRegression()}).fit(train)
            for s in m.base_.folds_:
                self.assertFalse(set(m.groups_[s.train]) & set(m.groups_[s.test]))
            eligible = m.predict(test)
            self.assertEqual(len(eligible), int((test[self.items] == 0).sum().sum()))
            self.assertEqual(len(m.predict(test, known="one")), len(test) * len(self.items))
            self.assertTrue((m.predict(test.iloc[[1]], known="one").score == 1).all())
            self.assertEqual(len(m.predict(test.iloc[[1]], top_k=2)), 0)
            if meta != "binary":
                np.testing.assert_allclose(eligible.groupby("u").score.sum(), 1)
            best = m.predict(test, top_k=1)
            self.assertTrue(best.u.is_unique)
            metrics = m.evaluate(test, k=4)
            self.assertEqual(metrics.hit_rate, 1)
            self.assertGreater(metrics.mrr, 0)
            with self.assertRaises(ValueError):
                m.evaluate(train)

    def test_external_stack_alignment(self):
        d = pd.DataFrame(dict(q=[1, 1, 2, 2, 3, 3], alt=list("abbcca"),
                              hit=[0, 1, 0, 1, 0, 1], p=[.1, .8]*3, z=[.2, .7]*3))
        stack = ps.CandidateStacker({"m": LogisticRegression()}, scores=["p", "z"],
                                     query_col="q", candidate_col="alt", target_col="hit").fit(d)
        np.testing.assert_allclose(stack.predict(d), stack.predict(d.iloc[::-1])[::-1])
        with self.assertRaises(ValueError):
            stack.predict(d.assign(alt="absent"))
        with self.assertRaises(ValueError):
            stack.fit(d.assign(hit=0))

    def test_carry_entity_folds_through_masking(self):
        data = self.baskets.assign(block=self.baskets.u % 3)
        m = ps.MaskedItemRecommender(self.items, id_col="u", mode="binary", features=["extra"],
            models={"base": LogisticRegression()}, fold_col="block").fit(data)
        self.assertEqual(len(m.query_info_), int(data[self.items].sum().sum()))
        np.testing.assert_array_equal(m.query_info_.fold, m.query_info_.entity % 3)
        self.assertTrue(m.query_info_[m.q_].is_unique)
        self.assertTrue(len(m.predict(data.drop(columns="block"))))
