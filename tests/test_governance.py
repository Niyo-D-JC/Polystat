import importlib.util
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import polystat as ps


class InterpretationTests(unittest.TestCase):
    def test_individual_explanation(self):
        ref = pd.DataFrame(dict(a=[0], b=[2], c=[1]))
        data = pd.DataFrame(dict(a=[3], b=[4], c=[2]))
        out = ps.local_explanation(lambda x: x.a*x.b+x.c, data, ref, groups={"ab":["a","b"], "c":"c"})
        self.assertAlmostEqual(out.contribution.sum(), 13)
        self.assertAlmostEqual(out.attrs["residual"], 0.)
        self.assertAlmostEqual(out.iloc[0].contribution, 12.)
        with self.assertRaises(ValueError):
            ps.local_explanation(lambda x:x.a, data, ref, groups={"ab":["a", "b"]})

    def test_interpret_statistical_evidence(self):
        message = ps.interpret_test("pearson", .01, effect=.02, materiality=.10, interval=(-.05, .06))
        self.assertIn("rejeter", message)
        self.assertIn("tolérance", message)
        self.assertIn("causalité", message)
        self.assertIn("équivalence", ps.interpret_test("welch", .2))
        self.assertIn("indisponible", ps.interpret_test("ks", np.nan))
        self.assertIn("faibles", ps.interpret_test("chi2", .01, min_expected=1.))
        with self.assertRaises(ValueError):
            ps.interpret_test("unknown", .05)
        table = ps.interpret_tests(pd.DataFrame({"p": [.04, .1, np.nan]}), test="kruskal", p_col="p")
        self.assertAlmostEqual(table.q_value.iloc[0], .08)
        self.assertIn("équivalence", table.interpretation.iloc[0])

    def test_rules(self):
        x = pd.DataFrame(dict(out=[0]*99+[1], c=[None]*20+list(range(80))))
        x["copy"] = x.out
        out = ps.recommend_methods(x, target="out", features=["c", "copy"])
        self.assertTrue(out.trigger.str.contains("minoritaire").any())
        self.assertTrue(out.trigger.str.contains("Copie").any())
        self.assertTrue(out.trigger.str.contains("Manquants").any())


class RegistryTests(unittest.TestCase):
    def test_multi_parameter_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ps.WorkRegistry(folder)
            metrics = pd.DataFrame({"auc":[.7, np.nan], "bias":[.01,.02]}, index=["pd","lgd"])
            key = store.save("multi", LinearRegression(), author="A", description="test", metrics=metrics)
            record = store.inspect("multi", key)
            self.assertIsNone(record["metrics"]["lgd.auc"])
            rows = store.reassess("multi", [key], pd.DataFrame({"field":[0]}), trusted=True,
                                  evaluator=lambda m, d: metrics)
            self.assertEqual(rows.loc[key, "pd.auc"], .7)

    def test_import_past_work(self):
        x = pd.DataFrame(dict(a=[0.,1.,2.]))
        with tempfile.TemporaryDirectory() as folder:
            path = ps.save_model(LinearRegression().fit(x,x.a), Path(folder)/"archive.joblib")
            registry = ps.WorkRegistry(Path(folder)/"registry")
            with self.assertRaises(PermissionError):
                registry.import_model("demo", path)
            v = registry.import_model("demo", path, trusted=True, expected_type=LinearRegression,
                                      author="dev", description="Legacy")
            self.assertIn("artifacts/original.joblib", registry.inspect("demo",v)["files"])
            np.testing.assert_allclose(registry.load("demo",v,trusted=True).predict(x),x.a,atol=1e-10)

    def test_history_lineage_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            registry = ps.WorkRegistry(folder)
            d = pd.DataFrame(dict(p=[1.,2.,3.,4.]))
            model = LinearRegression().fit(d,d.p*2)
            v1 = registry.save("case", model, author="analyst", description="base", data=d,
                               metrics={"loss":.2}, revision="v1")
            model.fit(d,d.p*3)
            v2 = registry.save("case", model, author="analyst", description="changed", data=d,
                               parent=v1, metrics={"loss":.15})
            self.assertEqual(len(registry.history("case")), 2)
            self.assertEqual(registry.inspect("case",v2)["parent"], v1)
            with self.assertRaises(FileExistsError):
                registry.save("case", model, author="analyst", description="bad", revision=v1)
            with self.assertRaises(PermissionError):
                registry.load("case", v1)
            with self.assertRaises(PermissionError):
                registry.load("case", v1, trusted=True, require_approved=True)
            with self.assertRaises(ValueError):
                registry.review("case", v1, reviewer="Analyst", decision="approved", rationale="self")
            registry.review("case", v1, reviewer="independent", decision="approved", rationale="validated")
            original = registry.load("case",v1,trusted=True,require_approved=True,strict_environment=True)
            np.testing.assert_allclose(original.predict(d), d.p*2)
            delta = registry.compare("case",v1,v2).set_index("field")
            self.assertAlmostEqual(delta.loc["loss", "delta"], -.05)
            comparison = registry.reassess("case",[v1,v2],d,trusted=True,
                                           evaluator=lambda m,x: {"mean": m.predict(x).mean()})
            np.testing.assert_allclose(comparison["mean"], [5., 7.5])
            self.assertNotEqual(ps.data_fingerprint(d)["fingerprint"], ps.data_fingerprint(d.iloc[::-1])["fingerprint"])
            registry.review("case",v1,reviewer="owner",decision="retired",rationale="replaced")
            self.assertEqual(len(registry.reviews("case",v1)),2)
            with self.assertRaises(ValueError):
                registry.history("../bad")
            (Path(folder)/"case"/v1/"model.joblib").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                registry.load("case",v1,trusted=True)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        d = ps.credit_risk_demo(1000)
        self.data = d.assign(guess=.04+d.usage*.08)
        self.validator = ps.ModelValidation(parameter="pd", observed="default", predicted="guess",
            segment="segment", period="year", features=["usage","overdue","segment"],
            thresholds={"max_bias": .05})

    def test_reference_and_class_validation(self):
        ref = self.data[self.data.year < 2022]
        new = self.data[self.data.year >= 2022]
        scale = ps.HomogeneousClasses("pd").fit(ref.guess,ref.default)
        report = self.validator.run(new, reference=ref, scale=scale, n_resamples=30)
        self.assertEqual(report.summary().n, len(new))
        self.assertIn("Dérive conditionnelle", report.tables)
        self.assertIn("Classes", report.tables)
        self.assertTrue(report.tables["Calibration"].interpretation.str.len().gt(1).all())
        no_labels = self.validator.run(new, reference=ref.drop(columns="default"), n_resamples=0)
        self.assertNotIn("Dérive conditionnelle", no_labels.tables)
        with self.assertRaises(ValueError):
            self.validator.run(new.assign(guess=2.))

    def test_external_regression_and_single_class(self):
        fixed = self.validator.run(self.data.assign(default=0), n_resamples=20)
        self.assertTrue(fixed.issues.status.eq("unavailable").any())
        y = pd.DataFrame(dict(loss=[.3, .4, .45, .6]*10, estimate=[.33, .3, .5, .55]*10, size=[1, 2, 1, 4]*10))
        result = ps.ModelValidation(parameter="lgd", observed="loss", predicted="estimate",
                                    exposure="size").run(y, n_resamples=30)
        self.assertAlmostEqual(result.metrics.economic_bias,y["size"]@(y.estimate-y.loss))
        self.assertTrue(np.isfinite(result.metrics.somers_d))

    def test_html(self):
        result = self.validator.run(self.data, n_resamples=20)
        with tempfile.TemporaryDirectory() as folder:
            page = result.export(Path(folder)/"result.html")
            text = page.read_text(encoding="utf-8")
            self.assertIn("Synthèse",text)
            self.assertIn("Plotly.newPlot",text)
            self.assertNotIn('<script src=',text)

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ["docx","pptx","reportlab","xlsxwriter","openpyxl"]),
                         "Install reports extras")
    def test_office_and_pdf(self):
        from openpyxl import load_workbook
        result = self.validator.run(self.data, n_resamples=30)
        report = ps.RiskReport.from_validation(result)
        report.add("Liste", "Révision", tables={"Source":pd.DataFrame(dict(value=["=2+2","é"]))})
        with tempfile.TemporaryDirectory() as folder:
            paths = report.bundle(folder)
            for ext in ("docx","pptx","xlsx"):
                with ZipFile(paths[ext]) as z:
                    self.assertIsNone(z.testzip())
            self.assertTrue(paths["pdf"].read_bytes().startswith(b"%PDF"))
            book = load_workbook(paths["xlsx"], read_only=True)
            self.assertEqual(book.worksheets[-1]["A6"].data_type, "s")
            book.close()
