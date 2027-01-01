"""Notebook contracts, model evaluation boundaries and local replay."""
import ast
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import io
import contextlib
import importlib.util

import numpy as np
import pandas as pd
import polystat as ps


class StarterTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "etude.ipynb"
        self.rng = np.random.default_rng(42)
        self.train = pd.DataFrame(dict(cle=[f"{i:04d}" for i in range(240)],
            secteur=self.rng.choice(["A", "B", "C"], 240), montant=self.rng.normal(size=240),
            cible=self.rng.integers(0, 2, 240)))

    def test_commented_input_alternatives(self):
        """Keep a single active reader and the alternative examples in new notebooks."""
        path = ps.starter_notebook(self.train, self.path, target="cible", id_col="cle")
        book = json.loads(path.read_text(encoding="utf-8"))
        cells = ("".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code")
        source = next(code for code in cells if "def load_source(role)" in code)
        for reader in ("pd.read_csv", "pd.read_excel", "ps.scan", "ps.read_starter_data", "ps.defer"):
            with self.subTest(reader=reader):
                self.assertIn(f"# raw = {reader}(", source)
        assignments = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "raw" for t in node.targets)]
        self.assertEqual(len(assignments), 1)
        self.assertEqual(ast.unparse(assignments[0].value), "load_source('train')")

    def test_auto_and_ambiguous(self):
        plan = ps.inspect_dataset(self.train)
        self.assertEqual((plan.task, plan.id_col), ("binary", "cle"))
        self.assertEqual(plan.features, ["secteur", "montant"])
        self.assertEqual(ps.inspect_dataset(self.train, target="secteur").task, "multiclass")
        data = self.train.assign(label=3)
        self.assertEqual(ps.inspect_dataset(data).task, "exploration")
        path = ps.starter_notebook(data, self.path)
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("AutoCompetition(", text)
        self.assertNotIn("write_submission(", text)
        self.assertFalse(self.path.with_name("etude_outputs").exists())
        with self.assertRaises(FileExistsError):
            ps.starter_notebook(self.train, path)
        with self.assertRaises(ValueError):
            ps.starter_notebook(data, path, test=self.train, overwrite=True)

    def test_anonymous_competition_and_explicit_groups(self):
        frame = self.train.rename(columns={"cible": "v53"})
        test = frame.head(8).drop(columns="v53")
        ps.starter_notebook(frame, self.path, test=test)
        book = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(book["metadata"]["polystat"]["task"], "binary")
        self.assertIn("v53", str(book["cells"][2]))
        data = self.train.assign(cle=np.arange(240)//3)
        plan = ps.inspect_dataset(data, group_col="cle", confidence=.9, max_psi=.03, n_resamples=55)
        self.assertIsNone(plan.id_col)
        split = ps.starter_split(data, plan)
        self.assertTrue(set(split.development.cle).isdisjoint(set(split.validation.cle)))
        self.assertEqual((plan.confidence, plan.max_psi, plan.n_resamples), (.9, .03, 55))

    def test_invalid_options_and_template_do_not_publish(self):
        for kwargs in (dict(confidence=1.), dict(n_resamples=0), dict(max_missing_change=2.),
                       dict(sample_submission=self.train[["cle", "cible"]])):
            with self.assertRaises(ValueError):
                ps.starter_notebook(self.train, self.path, **kwargs)
            self.assertFalse(self.path.exists())
            self.assertFalse((self.root / "etude_inputs").exists())

    def test_inspection_credit(self):
        data = ps.credit_risk_demo()
        data["ccf"] = (data.ead-data.drawn)/(data.limit-data.drawn)
        for parameter in ("pd", "lgd", "ead", "ccf"):
            plan = ps.inspect_dataset(data, parameter=parameter, rigorous=False, stability=False,
                                      segment_col="segment", exposure_col="limit")
            self.assertTrue(plan.stability and plan.rigorous)
            self.assertEqual(plan.domain, "credit")
            self.assertFalse(set(plan.features) & {"default", "lgd", "ccf", "ead", "year", "limit"})
            eligible = ps.prepare_starter(data, plan)
            self.assertEqual(len(eligible), len(data) if parameter == "pd" else data.default.sum())
            self.assertEqual(len(ps.starter_split(eligible, plan).cv), 3)
        with self.assertRaises(ValueError):
            ps.inspect_dataset(data, parameter="pd", features=["lgd"])
        with self.assertRaises(ValueError):
            ps.inspect_dataset(data, parameter="lgd", features=["default"])
        bad = data.assign(limit=-1)
        with self.assertRaises(ValueError):
            ps.prepare_starter(bad, plan)

    def test_workout_incomplete(self):
        base = ps.credit_risk_demo()
        base["termine"] = np.where(base.default, base.index % 2, np.nan)
        base["connu"] = np.where(base.termine == 1, base.year, np.nan)
        plan = ps.inspect_dataset(base, parameter="lgd", closed_col="termine", available_col="connu")
        cohort = ps.prepare_starter(base, plan)
        self.assertTrue((cohort.termine == 1).all())
        self.assertTrue((cohort.default == 1).all())
        self.assertEqual(len(ps.prepare_starter(base[plan.features], plan, scoring=True)), len(base))

    def test_time_group_and_maturity_purge(self):
        d = self.train.assign(t=np.repeat(np.arange(24), 10), group=np.arange(240))
        d["known"] = d.t + 2
        d.loc[0, "group"] = d.group.iloc[-1]
        plan = ps.inspect_dataset(d, time_col="t", group_col="group", gap=1, available_col="known")
        split = ps.starter_split(ps.prepare_starter(d, plan), plan)
        dev, cal, val = split.development, split.calibration, split.validation
        self.assertNotIn(d.group.iloc[-1], dev.group.to_list())
        self.assertLess(dev.known.max(), cal.t.min())
        self.assertLess(cal.known.max(), val.t.min())
        for fold in split.cv:
            self.assertLess(dev.known.iloc[fold.train].max(), dev.t.iloc[fold.test].min())
        self.assertTrue(set(dev.index).isdisjoint(set(cal.index) | set(val.index)))
        stability, detail = ps.stability_audit(split, plan)
        self.assertEqual(len(detail), len(plan.features)*len(split.cv))
        self.assertTrue(detail.q_value.dropna().between(0, 1).all())
        split.validation.loc[:, "montant"] = 1.e6
        pd.testing.assert_frame_equal(stability, ps.stability_audit(split, plan)[0])

    def test_domain_holdouts(self):
        data = self.train.assign(region=np.tile(list("ABCDEF"), 40))
        plan = ps.inspect_dataset(data, domain_col="region")
        part = ps.starter_split(data, plan)
        self.assertTrue(set(part.development.region).isdisjoint(set(part.validation.region)))
        self.assertTrue(set(part.development.region).isdisjoint(set(part.calibration.region)))
        for fold in part.cv:
            self.assertTrue(set(part.development.region.iloc[fold.train]).isdisjoint(
                set(part.development.region.iloc[fold.test])))

    def test_invalid_key_leak_and_maturity(self):
        cases = [(self.train.assign(cle="un"), {"id_col": "cle"}),
                 (self.train.assign(copie=self.train.cible), {}),
                 (self.train.assign(t=1), {"time_col": "t"}),
                 (self.train.assign(t=2, r=1), {"time_col": "t", "available_col": "r"}),
                 (self.train.assign(cible=np.nan), {}),
                 (self.train, {"features": ["cible"]})]
        for data, opts in cases:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                ps.starter_notebook(data, self.path, **opts)
            self.assertFalse(self.path.exists())

    def test_csv_and_contract(self):
        path = self.root / "test.csv"
        self.train.to_csv(path, sep=";", index=False)
        d = ps.read_starter_data(path)
        self.assertEqual(d.cle.iloc[0], "0000")
        with self.assertRaises(ValueError):
            ps.read_starter_data(path, max_rows=239)
        template = pd.DataFrame(dict(key=["0001", "0000"], prob=0.))
        out = ps.submission_frame(d.cle[:2], [.4, .9], id_col="key", prediction_col="prob", template=template)
        self.assertEqual(out.prob.tolist(), [.9, .4])
        ps.write_submission(out, self.root / "sub.csv")
        self.assertEqual(ps.read_starter_data(self.root / "sub.csv").key[0], "0001")
        for keys in (["0001", "0001"], ["0001", "0009"], [None, "0001"]):
            with self.assertRaises(ValueError):
                ps.submission_frame(keys, [.2, .4], template=template, id_col="key", prediction_col="prob")
        with self.assertRaises(ValueError):
            ps.submission_frame([2], [np.nan])

    def test_multiclass_schema(self):
        labels = ["chat", "chien", "oiseau"]
        mapping = dict(zip(labels, ["a", "b", "c"]))
        template = pd.DataFrame(dict(c=[0], id=[55], b=[0], a=[0]))
        frame = ps.submission_frame([55], [[.1, .2, .7]], labels=labels, class_columns=mapping,
                                    template=template)
        self.assertEqual(list(frame), list(template))
        self.assertEqual(frame.c[0], .7)
        with self.assertRaises(ValueError):
            ps.submission_frame([55], [[.1, .9, .7]], labels=labels)

    def test_market_chronology(self):
        raw = ps.market_demo(240).reset_index().rename(columns={"close": "dernier"})
        plan = ps.inspect_dataset(raw, bars={"close": "dernier"}, domain="market")
        bars = ps.prepare_market(raw.iloc[::-1], plan)
        before = ps.review_market(bars, plan)
        self.assertEqual(before.comparison.lag.tolist(), [0, 4, 20])
        self.assertTrue((before.errors.maturity > before.errors.origin).all())
        bars.iloc[-1, 0] *= 1.3
        after = ps.review_market(bars, plan)
        np.testing.assert_array_equal(before.errors.ensemble, after.errors.ensemble)
        self.assertFalse(before.errors.actual.equals(after.errors.actual))
        with self.assertRaises(ValueError):
            ps.prepare_market(pd.concat([raw, raw.iloc[:1]]), plan)
        bad = ps.market_demo(160).reset_index().assign(high=0)
        with self.assertRaises(ValueError):
            ps.starter_notebook(bad, self.path)

    def test_calendar_and_market_error_reference(self):
        bars = ps.market_demo(220)
        bars.index = pd.date_range("2020-01-01", periods=len(bars), name="date")
        raw = ps.read_starter_data(bars)
        plan = ps.inspect_dataset(raw, calendar="24/7")
        study = ps.review_market(ps.prepare_market(raw, plan), plan)
        self.assertEqual(study.comparison.lag.tolist(), [0, 6, 29])
        first = study.errors.iloc[0]
        at_origin = bars.loc[first.origin, "close"]
        realized = bars.loc[first.maturity, "close"]
        self.assertAlmostEqual(first.baseline_error, at_origin/realized-1)
        self.assertAlmostEqual(first.ensemble_error, first.ensemble/realized-1)
        with self.assertRaises(ValueError):
            ps.prepare_market(raw.drop(index=45), plan)

    def test_incomplete_class_mapping(self):
        data = self.train.drop(columns="cible")
        with self.assertRaises(ValueError):
            ps.starter_notebook(data, self.path, target="secteur", class_columns={"A": "a", "B": "b"})
        self.assertFalse(self.path.exists())

    def test_sql_snapshot_and_escaped_column(self):
        con = sqlite3.connect(":memory:")
        self.addCleanup(con.close)
        self.train.to_sql("cohorte", con, index=False)
        ps.starter_notebook(ps.SQLSource(con, "select * from cohorte"), self.path)
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertNotIn("select *", str(doc))
        snap = ps.read_starter_data(self.root / "etude_inputs" / "train.json")
        self.assertEqual(snap.cle.tolist(), self.train.cle.tolist())
        strange = "champ'\nraise RuntimeError('oops')\n#"
        d = self.train.rename(columns={"montant": strange})
        ps.starter_notebook(d, self.path, overwrite=True)
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(doc["nbformat"], 4)
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                compile("".join(cell["source"]), "starter", "exec")

    @unittest.skipUnless(importlib.util.find_spec("IPython"), "IPython is optional")
    def test_replay_regression(self):
        train = self.train.drop(columns="cible").assign(mesure=self.rng.normal(size=240))
        sample = self.train.iloc[:6].drop(columns="cible")
        template = sample[["cle"]].iloc[::-1].assign(estime=0.)
        ps.starter_notebook(train, self.path, target="mesure", test=sample, sample_submission=template)
        book = json.loads(self.path.read_text(encoding="utf-8"))
        namespace = {}
        with patch("IPython.display.display"), patch.object(Path, "cwd", return_value=self.root), \
                contextlib.redirect_stdout(io.StringIO()):
            for cell in book["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
        frame = ps.read_starter_data(self.root / "etude_outputs" / "submission.csv")
        self.assertEqual(frame.cle.tolist(), template.cle.tolist())
        np.testing.assert_allclose(frame.estime, namespace["scores"][::-1])


if __name__ == "__main__":
    unittest.main()
