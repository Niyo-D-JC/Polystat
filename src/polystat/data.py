"""Bounded ingestion, native aggregation and batch scoring for tabular data."""
from .progress import track
from dataclasses import dataclass
from contextlib import nullcontext
from itertools import islice

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SQLSource:
    """A trusted SELECT with bound parameters, on a caller-owned connection."""
    connection: object
    query: str
    params: object = None

    def __post_init__(self):
        """Validate that the caller supplied a selection query before accessing the caller-owned
        connection.
        """
        if not self.query.strip().lower().startswith(("select ", "select\n", "with ", "with\n")):
            raise ValueError("Supply a SELECT on a read-only connection.")


def _kind(data):
    """Identify the top-level provider module without importing optional dataframe engines."""
    return type(data).__module__.split(".")[0].lstrip("_")


def _checked(data):
    """Reject duplicate or nontext column labels that would make schema-based selection ambiguous."""
    if not data.columns.is_unique or not all(isinstance(c, str) for c in data):
        raise ValueError("Use unique text column names.")
    return data


def _batches(data, size):
    """Yield bounded pandas chunks from an in-memory table, database query or supported lazy backend."""
    if isinstance(data, pd.DataFrame):
        for start in range(0, len(data), size):
            yield data.iloc[start:start+size].copy()
    elif isinstance(data, SQLSource):
        con, sql, params = data.connection, data.query, data.params
        if _kind(con) == "sqlalchemy":
            from sqlalchemy import text
            from sqlalchemy.engine import Engine
            with con.connect() if isinstance(con, Engine) else nullcontext(con) as connection:
                stmt = text(sql).execution_options(stream_results=True)
                with connection.execute(stmt, params or {}) as result:
                    while rows := result.fetchmany(size):
                        yield pd.DataFrame.from_records(rows, columns=list(result.keys()), coerce_float=True)
        else:
            cursor = con.cursor()
            try:
                cursor.execute(sql) if params is None else cursor.execute(sql, params)
                names = [c[0] for c in cursor.description]
                while rows := cursor.fetchmany(size):
                    yield pd.DataFrame.from_records(rows, columns=names, coerce_float=True)
            finally:
                cursor.close()
    elif _kind(data) == "polars":
        parts = data.iter_slices(n_rows=size) if hasattr(data, "iter_slices") else data.collect_batches(chunk_size=size)
        for part in parts:
            yield part.to_pandas()
    elif _kind(data) == "duckdb":
        reader = data.to_arrow_reader(size) if hasattr(data, "to_arrow_reader") else data.fetch_record_batch(size)
        for batch in reader:
            yield batch.to_pandas()
    elif _kind(data) == "pyspark":
        stream = data.toLocalIterator()
        while rows := list(islice(stream, size)):
            yield pd.DataFrame.from_records(rows, columns=data.columns, coerce_float=True)
    else:
        raise TypeError("Expected pandas, Polars, SQLSource, a DuckDB relation or a Spark DataFrame.")


def iter_batches(data, batch_size=50000):
    """Emit bounded pandas DataFrames without collecting an entire remote table."""
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Positive batch size required.")
    for frame in track(_batches(data, batch_size), "Lots de données"):
        yield _checked(frame)


def as_frame(data, *, max_rows=250000):
    """Materialize a bounded table. Never silently truncate a training population."""
    if not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError("Positive row budget required.")
    if isinstance(data, pd.DataFrame):
        if len(data) > max_rows:
            raise ValueError("Row budget exceeded. Filter, aggregate or stream first.")
        return _checked(data.copy())
    kind = _kind(data)
    if kind in ("pyspark", "duckdb", "polars"):
        data = data.limit(max_rows+1)
    parts, total = [], 0
    for part in iter_batches(data, min(50000, max_rows+1)):
        total += len(part)
        if total > max_rows:
            raise ValueError("Row budget exceeded. Filter, aggregate or stream first.")
        parts.append(part)
    if not parts:
        raise ValueError("Empty data source.")
    return pd.concat(parts, ignore_index=True)


def to_backend(frame, backend="pandas", *, connection=None, table=None):
    """Convert results. SQL writes a new table only. Spark uses the supplied session."""
    frame = _checked(frame)
    if backend == "pandas":
        return frame.copy()
    if backend == "polars":
        import polars as pl
        return pl.from_pandas(frame)
    if backend == "duckdb":
        import duckdb
        return (connection if connection is not None else duckdb).from_df(frame)
    if backend == "spark" and connection is not None:
        return connection.createDataFrame(frame)
    if backend == "sql" and connection is not None and table and table.isidentifier():
        return frame.to_sql(table, connection, if_exists="fail", index=False, chunksize=5000)
    raise ValueError("Unknown backend or missing session/table name.")


def _quoted(name, mark='"'):
    """Quote a single SQL identifier for the selected dialect, escaping embedded delimiters."""
    return mark + name.replace(mark, mark*2) + mark


def aggregate(data, by, measures, *, max_groups=100000):
    """Execute grouped aggregates in the source engine. measures={alias: (field, op)}."""
    keys = [by] if isinstance(by, str) else list(by)
    ops = dict(mean="AVG", sum="SUM", min="MIN", max="MAX", count="COUNT")
    if (not keys or not measures or len(set(keys+list(measures))) != len(keys)+len(measures)
            or any(op not in ops for _, op in measures.values()) or max_groups < 1):
        raise ValueError("Require distinct keys and outputs and supported aggregations.")
    kind = _kind(data)
    if isinstance(data, pd.DataFrame):
        spec = {name: (field, op if op != "sum" else lambda x: x.sum(min_count=1))
                for name, (field, op) in measures.items()}
        out = data.groupby(keys, dropna=False, observed=True).agg(**spec).reset_index()
    elif kind == "polars":
        import polars as pl
        exprs = []
        for name, (field, op) in measures.items():
            col = pl.col(field)
            expr = pl.when(col.count() > 0).then(col.sum()) if op == "sum" else getattr(col, op)()
            exprs.append(expr.alias(name))
        out = data.group_by(keys).agg(exprs)
    elif kind == "pyspark":
        from pyspark.sql import functions as F
        out = data.groupBy(*[F.col(_quoted(k, "`")) for k in keys]).agg(*[
            getattr(F, op)(F.col(_quoted(field, "`"))).alias(name)
            for name, (field, op) in measures.items()])
    elif kind == "duckdb" or isinstance(data, SQLSource):
        group = ", ".join(map(_quoted, keys))
        spec = ", ".join(f"{ops[op]}({_quoted(field)}) AS {_quoted(name)}"
                         for name, (field, op) in measures.items())
        if kind == "duckdb":
            out = data.aggregate(group + ", " + spec, group)
        else:
            sql = data.query.strip().rstrip(";")
            out = SQLSource(data.connection, f"SELECT {group}, {spec} FROM ({sql}) src GROUP BY {group}", data.params)
    else:
        raise TypeError("Unknown backend.")
    return as_frame(out, max_rows=max_groups)


def score_batches(model, data, *, features, id_col, batch_size=50000):
    """Stream predictions without assuming input row order across engines."""
    for batch in iter_batches(data, batch_size):
        if batch[id_col].isna().any():
            raise ValueError("Missing identifier.")
        values = model.predict(batch[list(features)])
        if isinstance(values, pd.DataFrame):
            if not values.index.equals(batch.index):
                raise ValueError("Prediction rows changed order.")
            result = values.copy()
        else:
            values = np.asarray(values)
            if values.ndim == 2:
                result = pd.DataFrame(values, columns=[f"p{i}" for i in range(values.shape[1])], index=batch.index)
            else:
                result = pd.DataFrame({"prediction": values}, index=batch.index)
        result.insert(0, id_col, batch[id_col])
        yield result


def streaming_metrics(data, *, observed, predicted, weight=None, batch_size=50000):
    """One pass over a portfolio, constant extra memory across batches."""
    totals = np.zeros(7)
    for batch in iter_batches(data, batch_size):
        y, p = (batch[k].to_numpy(float) for k in (observed, predicted))
        w = np.ones(len(y)) if weight is None else batch[weight].to_numpy(float)
        if not np.isfinite([y, p, w]).all() or (w < 0).any():
            raise ValueError("Invalid streaming observations.")
        e = p-y
        totals += [len(y), w.sum(), w@y, w@p, w@np.abs(e), w@(e**2), w@w]
    n, mass, actual, estimate, absolute, squared, w2 = totals
    if not np.isfinite(totals).all() or mass <= 0:
        raise ValueError("Require finite totals and positive weight.")
    return pd.Series(dict(n=int(n), weight=mass, observed=actual/mass, predicted=estimate/mass,
                          bias=(estimate-actual)/mass, mae=absolute/mass, rmse=np.sqrt(squared/mass),
                          effective_n=mass**2/w2))
