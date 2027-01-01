"""Cross-engine lazy plans, effect boundaries and scoped DIC projections."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import importlib.util
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import polystat as ps


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT/"examples"/"priips_autocall"


class PlanTests(unittest.TestCase):
    def test_import_and_discovery_are_lightweight(self):
        code = """import polystat as ps, sys
assert 'StableFeatureSelector' in dir(ps) and 'PRIIPSAudit' in dir(ps.lazy)
assert ps.lazy(3).collect() == 3
assert not set(('numpy','pandas','sklearn','plotly','polystat.pricing')).intersection(sys.modules)
"""
        subprocess.run([sys.executable,"-B","-c",code],check=True,
                       env={**os.environ,"PYTHONPATH":str(ROOT/"src")})

    def test_graph_sharing_and_no_accidental_compute(self):
        calls = []
        def source():
            calls.append(1)
            return pd.DataFrame(dict(x=[1,2,3], y=[4,5,6]))
        a = ps.defer(source)
        sub = a[a.x>1]
        answer = {"sum":sub["y"].sum(),"other":[2+a.x.max(),sub.iloc[:1]]}
        for action in (bool,iter,np.asarray):
            with self.assertRaises(TypeError):
                action(a)
        self.assertIn("source",ps.explain_plan(answer))
        self.assertIn("collect",repr(sub))
        self.assertFalse(calls)
        result = ps.collect(answer)
        self.assertEqual(result["sum"],11)
        self.assertEqual(result["other"][0],5)
        self.assertEqual(calls,[1])
        self.assertEqual(a.x.max().compute(),3)
        self.assertEqual(len(calls),2)

    def test_persistent_cache_lifecycle_and_retry(self):
        calls = []
        def sometimes():
            calls.append(1)
            if len(calls)==1:
                raise RuntimeError("retry")
            return len(calls)
        node = ps.defer(sometimes).persist()
        with self.assertRaisesRegex(RuntimeError,"retry"):
            node.collect()
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(lambda i:node.collect(),range(8))),[2]*8)
        self.assertIn("[cached]",node.explain())
        node.clear_cache()
        self.assertEqual(node.collect(),3)
        self.assertNotIn("sensitive",ps.lazy("sensitive").explain())

    def test_deep_graph_and_iterators(self):
        root = ps.lazy(0)
        for _ in range(1200):
            root += 1
        self.assertEqual(root.collect(),1200)
        stream = ps.defer(iter,[1,2])
        with self.assertRaisesRegex(TypeError,"One-shot"):
            ps.collect(stream,stream)
        with self.assertRaisesRegex(TypeError,"One-shot"):
            stream.persist().collect()
        self.assertEqual(stream.pipe(list).collect(),[1,2])
        circular = []
        circular.append(circular)
        with self.assertRaises(ValueError):
            ps.defer(len,circular)

    def test_functions_constructors_and_methods(self):
        x = ps.lazy.pricing.black_scholes(100,100,1,.03,.20)
        self.assertAlmostEqual(x.collect(),ps.black_scholes(100,100,1,.03,.20))
        d = pd.DataFrame({"a":[1.,3.,np.nan],"b":[1.,2.,3.]})
        model = ps.lazy.DataImputer(strategy="median").fit(d)
        self.assertEqual(model.transform(d).collect().a.iloc[-1],2.)
        self.assertEqual(ps.impute(d,lazy=True).collect().a.iloc[-1],2.)
        self.assertEqual(ps.lazy(ps.black_scholes)(100,100,1,.03,.20).collect(),x.collect())
        self.assertTrue(callable(ps.progress))
        self.assertIs(ps.credit.PDModel,ps.PDModel)

    def test_audit_sources_and_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/"missing.py"
            evidence = ps.inspect_sources([source],lazy=True)
            out = root/"audit.html"
            plan = ps.ModelAudit(parameter="pd",observed="y",predicted="p").run(
                sources=[source],lazy=True)
            report = plan.export(out)
            self.assertFalse(out.exists())
            with self.assertRaises(FileNotFoundError):
                evidence.collect()
            source.write_text("model.fit(X_test, y)",encoding="utf-8")
            self.assertIn("heldout_fit",evidence.collect().findings.rule.tolist())
            checks,path = ps.collect(plan.findings(),report)
            self.assertIn("code",checks.id.tolist())
            self.assertTrue(path.is_file())

    def test_task_backtest_and_dataiku(self):
        d = pd.DataFrame(dict(y=[0,1,1,0],p=[.12,.8,.7,.2],x=[5,4,3,7]))
        rule = ps.BacktestRule("auc","min",.8)
        bt = ps.BacktestEngine([rule],parameter="pd",observed="y",predicted="p")
        self.assertEqual(bt.run(d,lazy=True).collect().measured.item(),1.)
        data = ps.lazy.credit_risk_demo(500)
        self.assertEqual(ps.inspect_dataset(data,target="default",lazy=True).collect().target,"default")
        ds = []
        class Table:
            def iter_dataframes(self,chunksize):
                ds.append(chunksize)
                yield d
            def write_with_schema(self,table):
                ds.append(len(table))
        plan = ps.audit_dataiku(ps.ModelAudit(parameter="pd",observed="y",predicted="p",rules=[rule]),
                               validation=Table(),findings_output=Table(),lazy=True,n_resamples=0)
        self.assertFalse(ds)
        self.assertEqual(len(plan.collect().findings()),ds[-1])


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.table = pd.DataFrame(dict(row=[1,2,3,4,5,6],area=["a","b","a","b","b","c"],
                              x=[.5,None,1.,2.,4.,8.],y=[1.,2.,1.,1.,2.,3.]))

    def verify(self,source):
        q = ps.scan(source,max_rows=1).filter((ps.col("area").isin(["a","b"]))&
                      ~(ps.col("x")<1.)).select("area","x","y")
        with self.assertRaisesRegex(ValueError,"budget"):
            q.collect()
        grouped = q.aggregate("area",{"avg":("x","mean"),"count":("x","count"),"s":("y","sum")})
        out = grouped.collect().set_index("area")
        self.assertEqual(out.at["b","avg"],3.)
        self.assertEqual(out.at["b","count"],2)
        self.assertEqual(out.at["b","s"],3.)
        self.assertEqual(out.at["a","avg"],1.)
        self.assertEqual(ps.aggregate(q,"area",{"m":("x","max")},lazy=True).collect().m.max(),4)
        self.assertEqual(sum(map(len,q.batches(2).collect())),3)
        self.assertEqual(ps.streaming_metrics(q,observed="x",predicted="y",lazy=True).collect()["n"],3)
        self.assertEqual(len(q.limit(1).collect()),1)
        self.assertEqual(len(ps.scan(source).filter(ps.col("x").is_null()).collect()),1)
        empty = ps.scan(source).filter(ps.col("x")>1000.).select("x","y").collect()
        self.assertTrue(empty.empty)
        self.assertEqual(list(empty),["x","y"])

    def test_pandas_predicates_and_bounds(self):
        self.verify(self.table)
        with self.assertRaises(TypeError):
            bool(ps.col("x")==1.)
        with self.assertRaises(ValueError):
            ps.scan(self.table).limit(-1)
        with self.assertRaises(ValueError):
            ps.scan(self.table).select("x","x")
        with self.assertRaises(ValueError):
            ps.scan(self.table).aggregate("area",{"min_x":("x","min")},max_groups=1).collect()

    def test_scoring_bypasses_terminal_collect(self):
        from sklearn.linear_model import LinearRegression
        data = ps.scan(self.table,max_rows=1).filter(ps.col("x").is_not_null())
        fit = self.table.dropna()
        model = ps.defer(LinearRegression).fit(fit[["x"]],fit.y)
        prediction = ps.score_batches(model,data,id_col="row",features=["x"],batch_size=2,lazy=True)
        actual = pd.concat(prediction.collect())
        self.assertEqual(list(actual.row),list(fit.row))
        np.testing.assert_allclose(actual.prediction,model.predict(fit[["x"]]).collect())

    def test_delayed_file_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"analysis.ipynb"
            book = ps.starter_notebook(ps.lazy.credit_risk_demo(500),path,target="default",lazy=True)
            self.assertFalse(path.exists())
            book.collect()
            self.assertTrue(path.is_file())

    def test_sql_binding_and_no_queries_until_collect(self):
        with closing(sqlite3.connect(":memory:")) as con:
            self.table.to_sql("input",con,index=False)
            calls = []
            con.set_trace_callback(calls.append)
            sql = ps.SQLSource(con,"SELECT * FROM input WHERE row > ?",(0,))
            q = ps.scan(sql).filter((ps.col("row")>1)&(ps.col("area")!="x' OR 1=1 --"))
            self.assertNotIn("1=1",q.explain())
            source = q.native().collect()
            self.assertNotIn("1=1",source.query)
            self.assertFalse(calls)
            self.assertEqual(len(q.collect()),5)
            self.verify(sql)
            write = q.to_backend("sql",connection=con,table="output")
            self.assertFalse(any("output" in x for x in calls))
            write.collect()
            self.assertEqual(con.execute("select count(*) from output").fetchone()[0],5)

    @unittest.skipUnless(importlib.util.find_spec("sqlalchemy"),"SQLAlchemy optional")
    def test_sqlalchemy(self):
        import sqlalchemy
        engine = sqlalchemy.create_engine("sqlite://")
        try:
            self.table.to_sql("sample",engine,index=False)
            self.verify(ps.SQLSource(engine,"SELECT * FROM sample WHERE row > :lower",{"lower":0}))
        finally:
            engine.dispose()

    @unittest.skipUnless(importlib.util.find_spec("duckdb"),"DuckDB optional")
    def test_duckdb(self):
        import duckdb
        with duckdb.connect() as con:
            self.verify(con.from_df(self.table))

    @unittest.skipUnless(importlib.util.find_spec("polars"),"Polars optional")
    def test_polars(self):
        import polars as pl
        self.verify(pl.from_pandas(self.table).lazy())

    def test_file_boundaries_and_partial_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"input.csv"
            plan = ps.scan(path,max_rows=5)
            self.assertIn("scan",plan.explain())
            with self.assertRaises(FileNotFoundError):
                plan.collect()
            self.table.to_csv(path,index=False)
            self.verify(path)
            z = plan.limit(4).filter(ps.col("area")=="b").batches(2)
            self.assertEqual(pd.concat(z.collect()).row.tolist(),[2,4])
            d = pd.DataFrame({"g":["a"]*50002,"x":[1.]*50000+[None,5.]})
            d.to_csv(path,index=False)
            values = plan.aggregate("g",{"avg":("x","mean"),"n":("x","count"),"s":("x","sum")}).collect()
            self.assertEqual(values.n.item(),50001)
            self.assertAlmostEqual(values.avg.item(),50005/50001)
            self.assertEqual(values.s.item(),50005)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"),"Arrow optional")
    def test_parquet(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"sample.parquet"
            self.table.to_parquet(path,index=False)
            self.verify(path)
            if importlib.util.find_spec("polars"):
                native = ps.scan(path,engine="polars").select("area").native().collect()
                self.assertEqual(type(native).__name__,"LazyFrame")

class DICPlanTests(unittest.TestCase):
    def setUp(self):
        self.audit = ps.PRIIPSAudit(models=["Black-Scholes","Hull-White"],steps=8,mc_paths=800)

    def test_no_io_and_branch_pruning(self):
        from polystat.audit.priips import engine
        with patch.object(engine,"_piece",wraps=engine._piece) as read, \
                patch.object(engine,"challenge_models",wraps=engine.challenge_models) as price, \
                patch.object(engine,"regulatory_case",wraps=engine.regulatory_case) as regulatory:
            plan = self.audit.run(CASE,lazy=True)
            self.assertNotIn("price",plan.comparison.explain())
            self.assertEqual(read.call_count,0)
            a,b = ps.collect(plan.scenarios,plan.comparison)
            self.assertEqual(len(a),4)
            self.assertIn("run_id",b)
            self.assertEqual(regulatory.call_count,1)
            self.assertEqual(price.call_count,0)
            parts = [c.args[1] for c in read.call_args_list]
            self.assertCountEqual(parts,["TERMS","CURVE","HISTORY","POLICY","DIC","PRODUCER"])
            read.reset_mock()
            output = plan.model("Black-Scholes").collect()
            self.assertEqual(output.model.item(),"Black-Scholes")
            self.assertEqual(price.call_count,1)
            self.assertEqual(regulatory.call_count,1)
            self.assertCountEqual([c.args[1] for c in read.call_args_list],["TERMS","CURVE","OPTIONS"])
            self.assertEqual(output.attrs["trace"]["models"],["Black-Scholes"])
            with self.assertRaises(ValueError):
                plan.model("Bates")

    def test_single_execution_matches_full(self):
        from polystat.audit.priips import engine
        plan = self.audit.run(CASE,lazy=True)
        with patch.object(engine,"challenge_models",wraps=engine.challenge_models) as price:
            a,b,c = ps.collect(plan.model("Hull-White"),plan.models,plan)
            self.assertEqual(price.call_count,2)
            self.assertEqual(a.fair_value.item(),b.fair_value.iloc[-1])
            pd.testing.assert_series_equal(b.fair_value,c.models.fair_value)
        eager = self.audit.run(CASE)
        pd.testing.assert_frame_equal(c.comparison,eager.comparison)
        pd.testing.assert_frame_equal(c.models,eager.models)

    def test_late_missing_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self.audit.run(Path(folder)/"missing",lazy=True)
            self.assertIn("read HISTORY",plan.tables["Scénarios"].explain())
            with self.assertRaises(FileNotFoundError):
                plan.scenarios.collect()

    def test_namespace_and_direct_projections(self):
        from polystat.audit.priips import engine
        with patch.object(engine,"_piece",wraps=engine._piece) as read:
            plan = ps.lazy.PRIIPSAudit().run(CASE)
            self.assertIsInstance(plan,ps.PRIIPSPlan)
            self.assertEqual(read.call_count,0)
            frame = plan.tables["Classement"].collect()
            self.assertEqual(frame.category.item(),3)
            self.assertEqual([call.args[1] for call in read.call_args_list],["TERMS"])
        with patch.object(engine,"challenge_models",side_effect=AssertionError("unexpected pricing")):
            self.assertEqual(plan.tables["Calcul du risque"].collect().mrm.item(),5)
            self.assertFalse(plan.tables["Paramètres"].collect().empty)
            self.assertFalse(plan.tables["Inventaire"].collect().empty)
