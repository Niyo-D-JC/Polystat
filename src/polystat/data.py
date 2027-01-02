"""Bounded ingestion, native aggregation and batch scoring for tabular data."""
from .acceleration.kernels import product as _product
from .progress import track
from .execution import Lazy, lazy_option
from functools import wraps
from dataclasses import dataclass
from contextlib import nullcontext
from itertools import islice

import numpy as np
import pandas as pd


class _BatchSource:
    """Internal protocol for repeatable, bounded local readers."""

    def batches(self,size,*,include_empty=False):
        """Return a fresh iterator of at most size rows per frame.

        Parameters
        ----------
        size : int
            Maximum batch length in rows.
        include_empty : bool, default=False
            Emit a schema-bearing empty batch when no rows are available.
        """
        raise NotImplementedError


def _native_option(fn):
    """Route scan inputs to their native plan for both direct and delayed streaming calls.

    Parameters
    ----------
    fn : callable
        Function to invoke with the supplied arguments.
    """
    delayed = lazy_option(fn)
    position = 1 if fn.__name__=="score_batches" else 0
    @wraps(delayed)
    def routed(*args,lazy=False,**kwargs):
        """Keep bounded collection after aggregation or avoid it altogether for streams.

        Parameters
        ----------
        *args : sequence
            Positional arguments forwarded in the order received.
        lazy : bool, default=False
            Return a deferred computation. Work starts when the result is collected.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.
        """
        if not isinstance(lazy,bool):
            raise TypeError("lazy must be a boolean.")
        data = args[position] if len(args)>position else kwargs.get("data")
        if isinstance(data,Lazy):
            from .query import LazyFrame
            if isinstance(data,LazyFrame):
                if fn.__name__=="aggregate":
                    out = data.aggregate(*args[1:],**{k:v for k,v in kwargs.items() if k!="data"})
                    return out if lazy else out.collect()
                if len(args)>position:
                    args = (*args[:position],data.native(),*args[position+1:])
                else:
                    kwargs["data"] = data.native()
        return delayed(*args,lazy=lazy,**kwargs)
    return routed


@dataclass(frozen=True)
class SQLSource:
    """A trusted SELECT with bound parameters, on a caller-owned connection.

    Attributes
    ----------
    connection : object
        Open database connection or execution session, kept available until evaluation ends.
    query : str
        SQL statement executed on the supplied connection.
    params : object, optional
        Bound values matching the query placeholders, separate from the SQL text.
    """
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
    """Identify the top-level provider module without importing optional dataframe engines.

    Parameters
    ----------
    data : object
        Supported tabular source or deferred data plan. Keep source connections open until
        collection.
    """
    return type(data).__module__.split(".")[0].lstrip("_")


def _checked(data):
    """Reject duplicate or nontext column labels that would make schema-based selection ambiguous.

    Parameters
    ----------
    data : object
        Supported tabular source or deferred data plan. Keep source connections open until
        collection.
    """
    if not data.columns.is_unique or not all(isinstance(c, str) for c in data):
        raise ValueError("Use unique text column names.")
    return data


def _batches(data, size, *, include_empty=False):
    """Yield bounded pandas chunks from an in-memory table, database query or supported lazy backend.

    Parameters
    ----------
    data : object
        Supported tabular source or deferred data plan. Keep source connections open until
        collection.
    size : int
        Maximum batch length in rows.
    include_empty : bool, default=False
        Emit a schema-bearing empty batch when no rows are available.
    """
    if isinstance(data,_BatchSource):
        yield from data.batches(size,include_empty=include_empty)
    elif isinstance(data, Lazy):
        yield from _batches(data.collect(),size,include_empty=include_empty)
    elif isinstance(data, pd.DataFrame):
        for start in range(0, len(data), size):
            yield data.iloc[start:start+size].copy()
    elif isinstance(data, SQLSource):
        empty = True
        con, sql, params = data.connection, data.query, data.params
        if _kind(con) == "sqlalchemy":
            from sqlalchemy import text
            from sqlalchemy.engine import Engine
            with con.connect() if isinstance(con, Engine) else nullcontext(con) as connection:
                stmt = text(sql).execution_options(stream_results=True)
                with connection.execute(stmt, params or {}) as result:
                    names = list(result.keys())
                    while rows := result.fetchmany(size):
                        empty = False
                        yield pd.DataFrame.from_records(rows, columns=names, coerce_float=True)
        else:
            cursor = con.cursor()
            try:
                cursor.execute(sql) if params is None else cursor.execute(sql, params)
                names = [c[0] for c in cursor.description]
                while rows := cursor.fetchmany(size):
                    empty = False
                    yield pd.DataFrame.from_records(rows, columns=names, coerce_float=True)
            finally:
                cursor.close()
        if empty and include_empty:
            yield pd.DataFrame(columns=names)
    elif _kind(data) == "polars":
        empty = True
        parts = data.iter_slices(n_rows=size) if hasattr(data, "iter_slices") else data.collect_batches(chunk_size=size)
        for part in parts:
            empty = False
            yield part.to_pandas()
        if empty and include_empty:
            yield pd.DataFrame(columns=data.collect_schema().names())
    elif _kind(data) == "duckdb":
        empty = True
        reader = data.to_arrow_reader(size) if hasattr(data, "to_arrow_reader") else data.fetch_record_batch(size)
        for batch in reader:
            empty = False
            yield batch.to_pandas()
        if empty and include_empty:
            yield pd.DataFrame(columns=data.columns)
    elif _kind(data) == "pyspark":
        empty = True
        stream = data.toLocalIterator()
        while rows := list(islice(stream, size)):
            empty = False
            yield pd.DataFrame.from_records(rows, columns=data.columns, coerce_float=True)
        if empty and include_empty:
            yield pd.DataFrame(columns=data.columns)
    else:
        raise TypeError("Expected pandas, Polars, SQLSource, a DuckDB relation or a Spark DataFrame.")


@_native_option
def iter_batches(data, batch_size=50000):
    """Emit bounded pandas DataFrames without collecting an entire remote table.

    Parameters
    ----------
    data : object
        Supported tabular source or deferred data plan. Keep source connections open until
        collection.
    batch_size : int, default=50000
        Requested number of observations per input chunk. The underlying reader can return smaller
        batches.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.

    Yields
    ------
    pandas.DataFrame
        One observed batch at a time. Keep the underlying connection open until the iterator is
        exhausted.
    """
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Positive batch size required.")
    for frame in track(_batches(data, batch_size), "Lots de données"):
        yield _checked(frame)


@lazy_option
def as_frame(data, *, max_rows=250000, allow_empty=False):
    """Materialize a bounded table. Never silently truncate a training population.

    Parameters
    ----------
    data : object
        Supported tabular source or deferred data plan. Keep source connections open until
        collection.
    max_rows : int, default=250000
        Hard limit on the locally collected result. Exceeding it raises an error instead of
        sampling.
    allow_empty : bool, default=False
        Accept a zero-row result and retain its column definitions.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.

    Returns
    -------
    pandas.DataFrame
        Collected rows in source order subject to the configured size guard.
    """
    if not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError("Positive row budget required.")
    if isinstance(data, Lazy):
        data = data.collect()
    if isinstance(data, pd.DataFrame):
        if len(data) > max_rows:
            raise ValueError("Row budget exceeded. Filter, aggregate or stream first.")
        return _checked(data.copy())
    kind = _kind(data)
    if kind in ("pyspark", "duckdb", "polars"):
        data = data.limit(max_rows+1)
    parts, total = [], 0
    batches = _batches(data,min(50000,max_rows+1),include_empty=allow_empty)
    for part in track(batches,"Lots de données"):
        total += len(part)
        if total > max_rows:
            raise ValueError("Row budget exceeded. Filter, aggregate or stream first.")
        parts.append(_checked(part))
    if not parts:
        raise ValueError("Empty data source.")
    return pd.concat(parts, ignore_index=True)


@lazy_option
def to_backend(frame, backend="pandas", *, connection=None, table=None):
    """Convert results. SQL writes a new table only. Spark uses the supplied session.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    backend : str, default='pandas'
        Destination table engine.
    connection : object, optional
        Open database connection or execution session, kept available until evaluation ends.
    table : str, optional
        Destination table name in the selected backend.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.

    Returns
    -------
    object
        Object accepted by the destination engine or result of writing the named SQL table.
    """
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
    """Quote a single SQL identifier for the selected dialect, escaping embedded delimiters.

    Parameters
    ----------
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    mark : str, default='"'
        Identifier quoting character for the SQL dialect.
    """
    return mark + name.replace(mark, mark*2) + mark


def _aggregate_native(data, by, measures):
    """Build the grouped table in its original engine, before bounded collection.

    Parameters
    ----------
    data : object
        Supported tabular source or deferred data plan. Keep source connections open until
        collection.
    by : sequence of str
        Grouping fields defining one row per distinct combination.
    measures : mapping
        Map output names to (input field, aggregation) pairs.
    """
    keys = [by] if isinstance(by, str) else list(by)
    ops = dict(mean="AVG", sum="SUM", min="MIN", max="MAX", count="COUNT")
    if (not keys or not measures or len(set(keys+list(measures))) != len(keys)+len(measures)
            or any(op not in ops for _, op in measures.values())):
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
    return out


@_native_option
def aggregate(data, by, measures, *, max_groups=100000):
    """Execute grouped aggregates in the source engine. measures={alias: (field, op)}.

    Parameters
    ----------
    data : object
        Supported tabular source or deferred data plan. Keep source connections open until
        collection.
    by : sequence of str
        Grouping fields defining one row per distinct combination.
    measures : mapping
        Map output names to (input field, aggregation) pairs.
    max_groups : int, default=100000
        Maximum number of aggregate rows allowed in the result.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.

    Returns
    -------
    pandas.DataFrame
        Group keys and one output field per measure, calculated before final collection where
        supported.
    """
    if isinstance(data,Lazy):
        data = data.collect()
    return as_frame(_aggregate_native(data,by,measures),max_rows=max_groups)


@_native_option
def score_batches(model, data, *, features, id_col, batch_size=50000):
    """Stream predictions without assuming input row order across engines.

    Parameters
    ----------
    model : estimator
        Model used to compute predictions for the requested sample.
    data : object
        Supported tabular source or deferred data plan. Keep source connections open until
        collection.
    features : sequence of str
        Names of the variables to use, in design order.
    id_col : str
        Nonmissing record identifier retained with the prediction in every output batch.
    batch_size : int, default=50000
        Requested number of observations per input chunk. The underlying reader can return smaller
        batches.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.

    Yields
    ------
    pandas.DataFrame
        One table per input batch with the supplied identifier and prediction fields. Consume the
        iterator before closing the input source.
    """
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


@_native_option
def streaming_metrics(data, *, observed, predicted, weight=None, batch_size=50000):
    """One pass over a portfolio, constant extra memory across batches.

    Parameters
    ----------
    data : object
        Supported tabular source or deferred data plan. Keep source connections open until
        collection.
    observed : str
        Field containing the realized response.
    predicted : str
        Field containing the model estimate to assess.
    weight : str, optional
        Optional nonnegative observation-weight field.
    batch_size : int, default=50000
        Requested number of observations per input chunk. The underlying reader can return smaller
        batches.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.

    Returns
    -------
    pandas.Series
        Sample count, total weight, weighted outcome and prediction means and error metrics
        accumulated across batches.
    """
    totals = np.zeros(7)
    for batch in iter_batches(data, batch_size):
        y, p = (batch[k].to_numpy(float) for k in (observed, predicted))
        w = np.ones(len(y)) if weight is None else batch[weight].to_numpy(float)
        if not np.isfinite([y, p, w]).all() or (w < 0).any():
            raise ValueError("Invalid streaming observations.")
        e = p-y
        totals += [len(y), w.sum(), _product(w, y), _product(w, p), _product(w, np.abs(e)), _product(w, e**2), _product(w, w)]
    n, mass, actual, estimate, absolute, squared, w2 = totals
    if not np.isfinite(totals).all() or mass <= 0:
        raise ValueError("Require finite totals and positive weight.")
    return pd.Series(dict(n=int(n), weight=mass, observed=actual/mass, predicted=estimate/mass,
                          bias=(estimate-actual)/mass, mae=absolute/mass, rmse=np.sqrt(squared/mass),
                          effective_n=mass**2/w2))
