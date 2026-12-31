"""Audit workflow tests on controlled scores and offline Dataiku interfaces."""
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import polystat as ps


class SourceTests(unittest.TestCase):
    def test_notebook_and_python_are_not_executed(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            script = p/"recipe.py"
            script.write_text(f"""POLYSTAT_AUDIT = {{"design":{{"method":"logit"}}}}
open({str(p/'unexpected')!r},"w")
password = 'secret-placeholder'
x = dataiku.Dataset("a").get_dataframe()
Z = encoder.fit_transform(x)
train_test_split(Z)
""",encoding="utf-8")
            book = dict(cells=[dict(cell_type="markdown",source="not code"),
                dict(cell_type="code",source=["%matplotlib inline\n","m.fit(X_test, y_test)"],
                     execution_count=4,outputs=[dict(output_type="error",evalue="private-output")]),
                dict(cell_type="code",source="x.shift(-1)",execution_count=2,outputs=[])])
            path = p/"recipe.ipynb"
            path.write_text(json.dumps(book),encoding="utf-8")
            r = ps.inspect_sources([script,path])
            self.assertFalse((p/"unexpected").exists())
            self.assertEqual(len(r.inventory),2)
            self.assertEqual(r.declarations["design"]["method"],"logit")
            self.assertTrue({"credential","materialization","before_split","seed","magic","lead",
                             "heldout_fit","cell_error","order"}<=set(r.findings.rule))
            self.assertEqual(r.findings.loc[r.findings.rule=="heldout_fit","cell"].item(),2)
            self.assertNotIn("secret-placeholder",str(r))
            self.assertNotIn("private-output",str(r))

    def test_literal_only_and_syntax(self):
        src = ps.inspect_sources({"a.py":"POLYSTAT_AUDIT = build()","b.py":"def bad("})
        self.assertEqual(set(src.findings.rule),{"manifest","syntax"})
        with self.assertRaises(ValueError):
            ps.inspect_sources({"a.json":'{"design":{}}',"b.py":"POLYSTAT_AUDIT={'design':{'owner':'A'}}"})
        with self.assertRaises(ValueError):
            ps.ModelAudit(parameter="pd",observed="y",predicted="p").run(
                sources={"a.json":'{"exercises":"scores.csv"}'})

    def test_documentary_only(self):
        r = ps.ModelAudit(parameter="binary",observed="y",predicted="p").run(sources={"m.py":"x = 1"})
        self.assertEqual(r.verdict,"unavailable")
        self.assertEqual(r.findings().set_index("id").loc["code","status"],"pass")
        self.assertIsNone(r.validation)
        self.assertTrue(r.report().pages)

    def test_notebook_json_evidence(self):
        book = dict(cells=[dict(cell_type="code",source=["display(x)"],execution_count=2,
            outputs=[dict(output_type="display_data",data={"application/json":
                     {"polystat_audit":{"exercises":[{"metric":"auc","result":.8}]}}})])])
        evidence = ps.inspect_sources({"nb.ipynb":json.dumps(book)})
        self.assertEqual(evidence.declarations["exercises"][0]["result"],.8)


class Backtests(unittest.TestCase):
    def test_inclusive_thresholds(self):
        for direction,target,limit,vals in [
                ("min",.7,.6,[.7,.6,.4]),("max",.1,.2,[.1,.2,.3]),
                ("abs",.1,.2,[-.1,-.2,-.3]),("range",[.9,1.1],[.8,1.2],[1.1,.8,1.3])]:
            rule = ps.BacktestRule("metric",direction,target,limit)
            self.assertEqual([rule.evaluate(v) for v in vals+[np.nan]],["pass","watch","fail","unavailable"])
        with self.assertRaises(ValueError):
            ps.BacktestRule("auc","min",.5,.9)
        with self.assertRaises(ValueError):
            ps.BacktestRule("oe","range",[.7,1.2],[.8,1.3])

    def test_periods_support_and_reconciliation(self):
        data = pd.DataFrame(dict(period=[1,1,2,2],y=[0,1,0,0],p=[.1,.9,.3,.2],weight=[1,2,3,1]))
        runner = ps.BacktestEngine([ps.BacktestRule("auc","min",.8,.7,min_events=1),
            ps.BacktestRule("brier","max",.03,.06)],parameter="pd",observed="y",predicted="p",
            period="period",exposure="weight",expected_periods=[1,2,3])
        t = runner.run(data,submitted=[dict(period=1,metric="auc",result=.7),
            dict(period=1,metric="brier",result=.01),dict(period=4,metric="brier",result=.02)])
        q = t.set_index(["period","metric"])
        self.assertEqual(q.loc[("1","auc"),"reconciliation"],"écart")
        self.assertEqual(q.loc[("1","brier"),"reconciliation"],"rapproché")
        self.assertEqual(q.loc[("2","auc"),"status"],"unavailable")
        self.assertEqual(q.loc[("2","brier"),"status"],"fail")
        self.assertEqual(q.loc[("3","auc"),"reason"],"cohorte absente")
        self.assertEqual(q.loc[("4","brier"),"reported_status"],"pass")
        self.assertEqual(q.loc[("4","brier"),"status"],"unavailable")
        self.assertAlmostEqual(q.loc[("ALL","brier"),"measured"],.34/7)
        with self.assertRaises(ValueError):
            runner.run(data,submitted=[dict(metric="auc",result=.6)]*2)

    def test_declared_results_remain_distinct(self):
        meta = {"rules":[dict(metric="rmse",direction="max",target=1.,limit=2.)],
                "exercises":[dict(period=2024,metric="rmse",result=3.)]}
        r = ps.ModelAudit(parameter="lgd",observed="loss",predicted="p").run(
            sources={"review.json":json.dumps(meta)})
        self.assertEqual(r.backtests.reported_status.item(),"fail")
        self.assertEqual(r.backtests.status.item(),"unavailable")
        self.assertTrue(r.plot("rmse").data)

    def test_threshold_reconciliation_and_dates(self):
        d = pd.DataFrame(dict(y=[0,1],p=[.2,.8],period=pd.to_datetime(["2025-01-01"]*2)))
        audit = ps.ModelAudit(parameter="pd",observed="y",predicted="p",period="period",
                              rules=[ps.BacktestRule("auc","min",.8,.7)])
        r = audit.run(d,submitted=[dict(period="2025-01-01",metric="auc",result=1.,target=.6,limit=.5)],
                      n_resamples=0)
        self.assertEqual(r.backtests.iloc[-1].policy_match,"écart")
        self.assertEqual(r.backtests.iloc[-1].reconciliation,"rapproché")
        self.assertEqual(r.findings().set_index("id").loc["thresholds","status"],"fail")
        self.assertEqual(ps.somers_d([0,1],[.8,.1]),-1)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.d = ps.credit_risk_demo(1200)
        self.d["key"] = np.arange(len(self.d))
        self.d["ratio"] = self.d.drawn/self.d.limit
        self.d["known"] = self.d.year
        self.d["raw_overdue"] = self.d.overdue
        self.features = ["ratio","overdue"]
        self.dev = self.d.iloc[:800].copy()
        self.test = self.d.iloc[800:].copy()
        self.model = LogisticRegression().fit(self.dev[self.features],self.dev.default)
        for frame in (self.dev,self.test):
            frame["p"] = self.model.predict_proba(frame[self.features])[:,1]
        self.variables = {"ratio":dict(operation="ratio",sources=["drawn","limit"],definition="Utilisation",
                                      available_at="known",sign=1),
                          "overdue":dict(operation="identity",sources=["raw_overdue"],definition="Retards",
                                         availability_evidence="Document 2",sign=1)}
        self.audit = ps.ModelAudit(parameter="pd",observed="default",predicted="p",features=self.features,
            period="year",id_col="key",segment="segment",rules=[ps.BacktestRule("auc","min",.75,.6),
            ps.BacktestRule("bias","abs",.03,.05),ps.BacktestRule("oe","range",[.8,1.2],[.7,1.4])])

    def test_overlap_partial_policy_and_mismatched_local_scores(self):
        test = self.test.copy()
        test.iloc[0,test.columns.get_loc("key")] = self.dev.key.iloc[0]
        test.iloc[0,test.columns.get_loc("year")] = self.dev.year.iloc[0]
        test["p"] *= .8
        result = self.audit.run(test,development=self.dev,model=self.model,n_resamples=0,
            submitted=[dict(metric="auc",result=.7,target=.75,limit=.6)])
        states = result.findings().set_index("id").status
        self.assertEqual(states["overlap"],"fail")
        self.assertEqual(states["outputs"],"fail")
        self.assertEqual(states["xai"],"fail")
        self.assertEqual(states["thresholds"],"unavailable")
        self.assertEqual(result.backtests.loc[result.backtests.reported.notna(),"policy_match"].item(),"partiel")

    def test_complete_recalculation(self):
        regulation = dict(reference="R",jurisdiction="local",version="v1",requirement="Reproduire le score",
                          controls=["outputs"],evidence="Réconciliation du score",owner="A",valid_from="2024-01-01")
        result = self.audit.run(self.test,development=self.dev,model=self.model,variables=self.variables,
            regulations=[regulation],as_of="2024-03-01",n_resamples=20,
            submitted=[dict(period=2023,metric="auc",result=.01)],
            actions={"reconcile":{"owner":"Audit"}})
        states = result.findings().set_index("id").status
        for key in ["outputs","framework","lineage","scores","xai","overlap"]:
            self.assertEqual(states[key],"pass")
        self.assertEqual(states["reconcile"],"fail")
        self.assertEqual(result.verdict,"fail")
        self.assertEqual(len(result.backtests),36)
        self.assertIn("calibration_slope",result.validation.metrics)
        self.assertEqual(len(result.tables["Généralisation"]),2)
        self.assertEqual(len(result.tables["Corrélations"]),2)
        self.assertIn("Audit",result.tables["Actions"].owner.to_list())
        with tempfile.TemporaryDirectory() as folder:
            output = result.export(Path(folder)/"report.html")
            self.assertIn("Backtesting",output.read_text(encoding="utf-8"))

    def test_invalid_predictions_and_late_features(self):
        d = self.test.copy()
        d.iloc[0,d.columns.get_loc("p")] = 2.
        d["known"] = d.year+1
        d["raw_overdue"] += 1
        result = self.audit.run(d,development=self.dev,variables=self.variables,model=self.model,n_resamples=0)
        state = result.findings().set_index("id").status
        self.assertEqual(state["outputs"],"fail")
        self.assertEqual(state["lineage"],"fail")
        self.assertEqual(state["invalid_validation"],"fail")
        self.assertIsNone(result.validation)
        self.assertTrue(result.backtests.status.eq("unavailable").any())

    def test_maturity_and_framework(self):
        d = self.test.assign(decision="2020-01-01",mature="2023-01-01")
        d.loc[d.year==2023,"mature"] = "2024-01-01"
        audit = ps.ModelAudit(parameter="pd",observed="default",predicted="p",period="year",
            rules=[ps.BacktestRule("brier","max",.25)],decision_col="decision",maturity_col="mature")
        regulation = dict(reference="R",jurisdiction="local",version="v1",requirement="Revue",
                          controls=["code"],evidence="missing.py",owner="A",valid_from="2024-01-01")
        r = audit.run(d,as_of="2023-06-01",regulations=[regulation],sources={"a.py":"# input\nx = 1"})
        self.assertEqual(r.findings().set_index("id").loc["maturity","status"],"fail")
        self.assertEqual(r.backtests.set_index("period").loc["2023","status"],"unavailable")
        self.assertEqual(r.backtests.set_index("period").loc["2022","status"],"pass")
        self.assertEqual(r.tables["Matrice réglementaire"].status.item(),"unavailable")
        self.assertFalse(d.default.isna().any())

    def test_files_and_external_contributions(self):
        parts = pd.DataFrame(dict(key=self.test.key,base_value=.05,ratio=self.test.p-.05,overdue=0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"predictions.csv"
            self.test.to_csv(path,index=False)
            result = self.audit.run(path,contributions=parts.iloc[::-1],n_resamples=0)
            self.assertEqual(result.findings().set_index("id").loc["xai","status"],"pass")
            with self.assertRaises(ValueError):
                self.audit.run(path,contributions=parts.iloc[1:],n_resamples=0)

    def test_continuous_benchmark_and_drift(self):
        dev = self.dev.assign(loss=self.dev.usage,p=self.dev.usage)
        test = self.test.assign(loss=self.test.usage,p=.5)
        audit = ps.ModelAudit(parameter="regression",observed="loss",predicted="p",
            features=self.features,period="year",rules=[ps.BacktestRule("mae","max",.05,.1)])
        result = audit.run(test,development=dev,population=test.assign(ratio=100.),n_resamples=0)
        states = result.findings().set_index("id").status
        self.assertEqual(states["overfit"],"watch")
        self.assertEqual(states["population"],"watch")
        self.assertEqual(states["backtest"],"fail")

    def test_dataiku_recipe(self):
        class Dataset:
            def __init__(self,data=None):
                self.data = data
            def iter_dataframes(self,chunksize):
                yield self.data.iloc[:10]
                yield self.data.iloc[10:]
            def write_with_schema(self,data):
                self.data = data
        class Folder:
            def get_download_stream(self,path):
                return io.BytesIO(b"import dataiku\ntrain=dataiku.Dataset('train')\n")
            def upload_data(self,path,data):
                self.page = data
        folder,findings,exercises = Folder(),Dataset(),Dataset()
        result = ps.audit_dataiku(self.audit,validation=Dataset(self.test),development=Dataset(self.dev),
            evidence_folder=folder,paths=["recipe.py"],report_folder=folder,
            findings_output=findings,backtests_output=exercises,n_resamples=0)
        self.assertEqual(len(findings.data),len(result.findings()))
        self.assertEqual(len(exercises.data),36)
        self.assertIn(b"Plotly",folder.page)
        with self.assertRaises(ValueError):
            ps.audit_dataiku(self.audit,validation=Dataset(self.test),max_rows=5)
        with self.assertRaises(ValueError):
            ps.audit_dataiku(self.audit,validation=findings,findings_output=findings)
