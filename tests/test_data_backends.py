import importlib.util
from contextlib import closing
import os
import sqlite3
import sys
import unittest

import numpy as np
import pandas as pd

import polystat as ps


class DataTests(unittest.TestCase):
    def setUp(self):
        self.d = pd.DataFrame(dict(key=list("abcd"), region=["n", "s", "s", "n"], obs=[2., 3., 1., 5.],
                                   pred=[1., 2., 4., 4.], w=[1., 1., .5, 2.]))

    def verify(self, source):
        data = ps.as_frame(source)
        self.assertEqual(len(data), 4)
        with self.assertRaises(ValueError):
            ps.as_frame(source, max_rows=3)
        table = ps.aggregate(source, "region", {"average": ("obs", "mean"), "amount": ("obs", "sum"),
                                                "n": ("obs", "count")}).set_index("region")
        self.assertAlmostEqual(float(table.loc["s", "average"]), 2.)
        self.assertAlmostEqual(float(table.loc["n", "amount"]), 7.)
        self.assertEqual(table.loc["n", "n"], 2)
        values = ps.streaming_metrics(source, observed="obs", predicted="pred", weight="w", batch_size=2)
        expected = ps.credit_metrics(self.d.obs, self.d.pred, weights=self.d.w)
        self.assertAlmostEqual(values.rmse, expected["rmse"])
        self.assertAlmostEqual(values.bias, expected["bias"])
        self.assertEqual(sum(map(len, ps.iter_batches(source, 3))), 4)

    def test_pandas_and_sql(self):
        self.verify(self.d)
        with closing(sqlite3.connect(":memory:")) as con:
            ps.to_backend(self.d, "sql", connection=con, table="cases")
            self.verify(ps.SQLSource(con, "SELECT * FROM cases WHERE obs >= ?", (1,)))
            with self.assertRaises(ValueError):
                ps.to_backend(self.d, "sql", connection=con, table="cases")
        with self.assertRaises(ValueError):
            ps.SQLSource(None, "DROP TABLE sample")

    @unittest.skipUnless(importlib.util.find_spec("sqlalchemy"), "Install data extras")
    def test_sqlalchemy(self):
        import sqlalchemy
        engine = sqlalchemy.create_engine("sqlite://")
        with engine.begin() as con:
            ps.to_backend(self.d, "sql", connection=con, table="cases")
            self.verify(ps.SQLSource(con, "SELECT * FROM cases WHERE obs >= :v", {"v": 1}))
        self.verify(ps.SQLSource(engine, "SELECT * FROM cases"))
        engine.dispose()

    @unittest.skipUnless(importlib.util.find_spec("polars"), "Install data extras")
    def test_polars_and_lazy(self):
        df = ps.to_backend(self.d, "polars")
        self.verify(df)
        self.verify(df.lazy())

    @unittest.skipUnless(importlib.util.find_spec("duckdb"), "Install data extras")
    def test_duckdb(self):
        import duckdb
        with duckdb.connect() as con:
            self.verify(ps.to_backend(self.d, "duckdb", connection=con))
            con.execute("CREATE TABLE cases AS SELECT * FROM (VALUES ('a','n',2.,1.,1.),"
                        "('b','s',3.,2.,1.),('c','s',1.,4.,.5),('d','n',5.,4.,2.)) t(key,region,obs,pred,w)")
            self.verify(ps.SQLSource(con, "SELECT * FROM cases"))

    @unittest.skipUnless(os.environ.get("POLYSTAT_SPARK_TEST") == "1", "Set POLYSTAT_SPARK_TEST=1 with Java")
    def test_spark(self):
        from pyspark.sql import SparkSession
        os.environ.update(PYSPARK_PYTHON=sys.executable, SPARK_LOCAL_IP="127.0.0.1")
        spark = (SparkSession.builder.master("local[1]").appName("PolystatTests")
                 .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "2")
                 .getOrCreate())
        try:
            frame = ps.to_backend(self.d, "spark", connection=spark)
            self.verify(frame)
            selected = ps.scan(frame,max_rows=1).filter(ps.col("obs")>1.).select("region","obs")
            result = selected.aggregate("region",{"total":("obs","sum")}).collect()
            self.assertEqual(result.set_index("region").total.to_dict(),{"n":7.,"s":3.})
        finally:
            spark.stop()

    def test_streaming_scores(self):
        from sklearn.linear_model import LinearRegression
        model = LinearRegression().fit(self.d[["obs"]], self.d.pred)
        result = pd.concat(ps.score_batches(model, self.d, features=["obs"], id_col="key", batch_size=2))
        np.testing.assert_allclose(result.prediction, model.predict(self.d[["obs"]]))
        self.assertEqual(list(result.key), list("abcd"))
        with self.assertRaises(ValueError):
            ps.aggregate(self.d, "region", {"bad": ("obs", "bogus")})
