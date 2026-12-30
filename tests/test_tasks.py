"""Numerical, separation and export checks for specialized tasks and their starter cells."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import polystat as ps
from examples.task_starters import examples
from polystat.progress import track


class SpecializedTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = {task:(data, opts) for task, data, opts in examples()}

    def run_example(self, task, **options):
        data, defaults = self.samples[task]
        return ps.run_task(data, task, **{**defaults, **options})

    def test_docs(self):
        missing = []
        for f in Path(ps.__file__).parent.rglob("*.py"):
            tree = ast.parse(f.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not ast.get_docstring(node):
                        missing.append((str(f), getattr(node, "lineno", 0)))
        self.assertEqual(missing, [])

    def test_progress_context(self):
        args = range(4)
        self.assertIs(track(args, "test"), args)
        with patch.dict(sys.modules, {"tqdm.auto":None}), ps.progress():
            self.assertIs(track(args, "test"), args)
        if importlib.util.find_spec("tqdm"):
            with patch("tqdm.auto.tqdm", side_effect=lambda it, **kwargs: it) as bar:
                with ps.progress():
                    self.run_example("density", bandwidth=.5)
                    with ps.progress(False):
                        track(args, "hidden")
                track(args, "hidden")
                self.assertEqual(bar.call_count, 1)
                self.assertEqual(bar.call_args.kwargs["desc"], "Largeurs du noyau")

    def test_target_transpositions(self):
        t = pd.Series([1., 2., 2.5, 3., 9., 7.], index=list("abcdef"))
        band = ps.survival_to_ordinal(t, [1, 0, 1, 0, 1, 0], [1., 3., 7.])
        self.assertEqual(band.dropna().tolist(), [0, 1, 3, 3])
        self.assertTrue(band.loc[["b","d"]].isna().all())
        expanded = ps.person_period(t, [1, 0, 1, 0, 1, 0], [1., 3., 7.])
        self.assertEqual(expanded.groupby("subject").size().tolist(), [1,1,2,2,3,3])
        self.assertEqual(expanded.event.sum(), 2)
        out = ps.ordinal_thresholds(band, [0, 1, 2, 3])
        self.assertEqual(out.loc["c"].tolist(), [1,0,0])
        self.assertTrue(out.loc["b"].isna().all())
        lag = ps.lagged_supervised(range(10), lags=(1,3), horizon=2)
        self.assertEqual(lag.iloc[0].tolist(), [2,0,4])
        self.assertIn("survival_to_ordinal", ps.transpositions("survival").iloc[0,0])

    def test_discovery(self):
        frame = pd.DataFrame(dict(a=np.r_[np.arange(20), 200+np.arange(20)], b=np.arange(40)))
        clusters = ps.run_task(frame, "clustering", k=2)
        self.assertGreater(clusters.metrics["silhouette"], .6)
        self.assertEqual(clusters.output.cluster.nunique(), 2)
        pca = self.run_example("reduction")
        self.assertEqual(pca.output.shape, (180,2))
        self.assertTrue(0 < pca.metrics["explained_variance"] <= 1)
        self.assertEqual(self.run_example("reduction", method="autoencoder").output.shape, (180,2))
        for method in ["isolation", "lof"]:
            result = self.run_example("anomaly", method=method)
            self.assertGreater(result.output.flagged.sum(), 0)
        data, _ = self.samples["density"]
        held = data.iloc[:3]
        kde = self.run_example("density", test=held)
        self.assertEqual(len(kde.tables["bandwidths"]), 5)
        self.assertTrue(np.isfinite(kde.output.log_density).all())

    def test_baskets(self):
        data = pd.DataFrame(dict(b=[1,1,1,2,2,3,4], p=["a","a","b","a","b","a","c"]))
        out = ps.run_task(data, "association", transaction_col="b", item_col="p")
        rule = out.output[out.output.antecedent.map(lambda v: v == ("b",))].iloc[0]
        self.assertEqual(rule.support, .5)
        self.assertEqual(rule.confidence, 1.)
        self.assertAlmostEqual(rule.lift, 4/3)

    def test_temporal(self):
        data, options = self.samples["time_series"]
        before = self.run_example("time_series")
        changed = data.copy()
        changed.iloc[-1, 1] += 1000
        after = ps.run_task(changed, "time_series", **options)
        a, b = before.tables["errors"], after.tables["errors"]
        np.testing.assert_array_equal(a.predicted, b.predicted)
        self.assertTrue((a.origin < a.maturity).all())
        self.assertEqual(list(before.output.index), [1, 5, 20])
        with self.assertRaises(ValueError):
            ps.run_task(pd.concat([data, data.iloc[:1]]), "time_series", **options)

    def test_preference_and_retrieval(self):
        result = self.run_example("ranking")
        self.assertTrue(0 <= result.metrics["mean_ndcg"] <= 1)
        self.assertTrue((result.output.groupby(result.output.index//6)["rank"].min() == 1).all())
        data, _ = self.samples["recommendation"]
        rec = self.run_example("recommendation").output
        self.assertTrue(set(zip(data.customer,data["product"])).isdisjoint(set(zip(rec.user,rec["item"]))))

    def test_counts_and_ordinal(self):
        data, _ = self.samples["count"]
        test = data.iloc[:2].copy()
        test.iloc[1, :3] = test.iloc[0, :3]
        test["exposure"] = [1., 2.]
        for method in ("negative_binomial", "poisson"):
            result = self.run_example("count", method=method, test=test)
            self.assertAlmostEqual(result.output.expected.iloc[1], 2*result.output.expected.iloc[0])
        with self.assertRaises(ValueError):
            self.run_example("count", test=test.assign(exposure=0))
        result = self.run_example("ordinal")
        self.assertTrue((np.diff(result.fitted["cuts"]) > 0).all())
        np.testing.assert_allclose(result.output.filter(like="prob_").sum(axis=1), 1)
        with self.assertRaises(ValueError):
            self.run_example("ordinal", order=[0, 2])

    def test_structure(self):
        multi = self.run_example("multilabel")
        self.assertEqual(list(multi.output), ["m","p"])
        self.assertTrue(multi.output.ge(0).all().all() and multi.output.le(1).all().all())
        sequence = self.run_example("sequence")
        np.testing.assert_allclose(sequence.tables["transitions"].sum(axis=1), 1)
        self.assertEqual(sequence.output.groupby(sequence.output.index//6).size().min(), 6)
        self.assertEqual(self.run_example("segmentation").tables["image"].shape, (12,15))
        graph = self.run_example("graph")
        self.assertEqual(graph.metrics["edges"], 7)
        self.assertEqual(graph.output.degree.sum(), 14)
        links = graph.tables["links"]
        self.assertTrue(links.jaccard.between(0,1).all())
        self.assertFalse(((links.source == 3) & (links.destination == 4)).any())

    def test_causal(self):
        result = self.run_example("causal")
        self.assertAlmostEqual(result.metrics["ate"], 2., delta=.65)
        self.assertLess(result.metrics["lower"], result.metrics["upper"])
        with self.assertRaises(ValueError):
            self.run_example("causal", features=["action"])

    def test_constraints_and_policy(self):
        opt = self.run_example("optimization")
        self.assertEqual(opt.metrics["objective"], 12)
        self.assertLessEqual(opt.metrics["spent"], 7)
        policy = self.run_example("reinforcement").output
        self.assertAlmostEqual(policy.loc[0,"value"], 3.6)
        self.assertEqual(policy.loc[0,"action"], 1)
        with self.assertRaises(ValueError):
            self.run_example("reinforcement", discount=1.)

    def test_generation(self):
        gen = self.run_example("generation")
        pd.testing.assert_frame_equal(gen.output, self.run_example("generation").output)
        self.assertTrue(set(gen.output.category) <= {"A", "B"})
        text = ps.run_task(pd.DataFrame({"line":["one two", "one three"]}),
                           "generation", method="text", samples=8)
        self.assertTrue(text.output.text.isin(["one two", "one three"]).all())
        images = pd.DataFrame(np.arange(60).reshape(10,6), columns=list("abcdef"))
        out = ps.run_task(images, "generation", method="image", image_shape=[2,3], samples=5)
        self.assertEqual(out.output.shape, (5,6))
        self.assertEqual(out.tables["image"].shape, (2,3))

    def test_conformal(self):
        result = self.run_example("uncertainty")
        self.assertEqual(result.metrics["calibration_n"],36)
        self.assertTrue((result.output.lower <= result.output.prediction).all())
        self.assertTrue((result.output.prediction <= result.output.upper).all())
        with self.assertRaises(ValueError):
            self.run_example("uncertainty", coverage=.999)

    def test_starter_catalog(self):
        self.assertEqual(set(self.samples), set(ps.task_catalog().index))
        with tempfile.TemporaryDirectory() as folder:
            for task, (frame, opts) in self.samples.items():
                with self.subTest(task=task):
                    path = ps.starter_notebook(frame, Path(folder)/(task+".ipynb"), task=task, **opts)
                    doc = json.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual(doc["metadata"]["polystat"]["task"],task)
                    self.assertIn("ps.run_task", str(doc["cells"]))
                    self.assertEqual("submission.csv" in str(doc["cells"]), ps.task_catalog().loc[task,"row"])
                    for cell in doc["cells"]:
                        if cell["cell_type"] == "code":
                            compile("".join(cell["source"]), cell["id"], "exec")

    def test_shape_and_keys(self):
        data, _ = self.samples["count"]
        result = self.run_example("count", test=data.iloc[:8])
        template = pd.DataFrame({"id":range(7,-1,-1), "claims":0})
        sub = result.submission(prediction_col="claims", template=template)
        self.assertEqual(sub.id.tolist(), template.id.tolist())
        np.testing.assert_allclose(sub.claims, result.output.expected[::-1])
        with self.assertRaises(ValueError):
            result.submission(prediction_col="claims", template=template.assign(id=0))
        with self.assertRaises(ValueError):
            self.run_example("count", method="undefined")
        with self.assertRaises(ValueError):
            self.run_example("ordinal", misspelled=True)

    def test_outcome_guards(self):
        data, options = self.samples["ordinal"]
        with self.assertRaisesRegex(ValueError, "Copie"):
            ps.run_task(data.assign(copy=data.grade), "ordinal", **options)
        with self.assertRaises(ValueError):
            ps.run_task(data.drop(columns="grade"), "ordinal", **options)

    def test_cross_backend_row_identity(self):
        import sqlite3
        data = self.samples["density"][0]
        con = sqlite3.connect(":memory:")
        self.addCleanup(con.close)
        data.to_sql("cohort", con, index=False)
        sources = [ps.SQLSource(con, "select * from cohort order by id")]
        if importlib.util.find_spec("pyarrow"):
            if importlib.util.find_spec("polars"):
                import polars as pl
                sources.append(pl.from_pandas(data).lazy())
            if importlib.util.find_spec("duckdb"):
                import duckdb
                sources.append(duckdb.from_df(data))
        expected = ps.run_task(data, "density", bandwidth=.5).output
        for source in sources:
            actual = ps.run_task(source, "density", bandwidth=.5).output
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_index_type=False)


if __name__ == "__main__":
    unittest.main()
