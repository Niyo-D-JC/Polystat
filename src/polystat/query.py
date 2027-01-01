"""Composable, bounded table plans with native operations and explicit batch boundaries."""
from dataclasses import dataclass, replace
from functools import reduce
import operator
from pathlib import Path

import pandas as pd

from .execution import Lazy, defer
from .data import (SQLSource, _BatchSource, _aggregate_native, _checked, _kind, _quoted,
                   as_frame, iter_batches, score_batches, streaming_metrics, to_backend)


_COMPARISONS = {"=":operator.eq, "<>":operator.ne, "<":operator.lt,
                "<=":operator.le, ">":operator.gt, ">=":operator.ge}


def _name(value):
    """Ensure one literal column name is provided, never an expression fragment.

    Parameters
    ----------
    value : str
        Candidate column identifier.
    """
    if not isinstance(value,str) or not value or "\x00" in value:
        raise ValueError("Use a nonempty column name.")
    return value


@dataclass(frozen=True)
class Predicate:
    """Portable comparison tree. Compose with &, | and ~, using parentheses around comparisons.

    Attributes
    ----------
    op : str
        Comparison, logical or table operation to apply.
    left : object
        Column expression, predicate or literal on the specified side of the operation.
    right : object, optional
        Column expression, predicate or literal on the specified side of the operation.
    """
    op: str
    left: object
    right: object = None

    def __post_init__(self):
        """Keep the set of portable operators closed even for explicit construction."""
        if self.op in ("AND","OR","NOT"):
            if not isinstance(self.left,Predicate) or (self.op!="NOT" and not isinstance(self.right,Predicate)):
                raise TypeError("Combine column predicates only.")
        else:
            _name(self.left)
            if self.op not in (*_COMPARISONS,"IS NULL","IS NOT NULL"):
                raise ValueError("Unknown operation.")
            if self.op in _COMPARISONS and (not pd.api.types.is_scalar(self.right) or pd.isna(self.right)):
                raise ValueError("Use a scalar literal or is_null().")

    def __and__(self,other):
        """Require both predicates.

        Parameters
        ----------
        other : object
            Column expression, predicate or literal on the specified side of the operation.
        """
        return Predicate("AND",self,other)

    def __or__(self,other):
        """Require at least one predicate.

        Parameters
        ----------
        other : object
            Column expression, predicate or literal on the specified side of the operation.
        """
        return Predicate("OR",self,other)

    def __invert__(self):
        """Negate a predicate following SQL null semantics."""
        return Predicate("NOT",self)

    def __bool__(self):
        """Reject ambiguous Python conjunctions and chained comparisons."""
        raise TypeError("Use & and | with parenthesized predicates.")


class Column:
    """A portable column reference used solely for predicates.

    Parameters
    ----------
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    """
    def __init__(self,name):
        """Reference a literal column without opening the source schema.

        Parameters
        ----------
        name : str
            Human-readable identifier used in tables and diagnostic messages.
        """
        self.name = _name(name)

    def is_null(self):
        """Select missing values in the source engine.

        Returns
        -------
        Predicate
            Unevaluated row condition for use with LazyFrame.filter.
        """
        return Predicate("IS NULL",self.name)

    def is_not_null(self):
        """Select present values in the source engine.

        Returns
        -------
        Predicate
            Unevaluated row condition for use with LazyFrame.filter.
        """
        return Predicate("IS NOT NULL",self.name)

    def isin(self,values):
        """Build a nonempty disjunction of equality tests for a small collection.

        Parameters
        ----------
        values : sequence
            Candidate values for set membership.

        Returns
        -------
        Predicate
            Unevaluated row condition for use with LazyFrame.filter.
        """
        values = tuple(values)
        if not values:
            raise ValueError("Supply at least one value.")
        return reduce(operator.or_,(self==v for v in values))


def _comparison(symbol):
    """Create one validated comparison operator.

    Parameters
    ----------
    symbol : str
        Comparison operator represented by the generated method.
    """
    def compare(self,other):
        """Compare a named column to a scalar at execution time.

        Parameters
        ----------
        other : object
            Column expression, predicate or literal on the specified side of the operation.
        """
        return Predicate(symbol,self.name,other)
    return compare


for _symbol,_function in _COMPARISONS.items():
    setattr(Column,"__"+_function.__name__+"__",_comparison(_symbol))


def col(name):
    """Start a portable filter, e.g. (col("year") >= 2024) & col("loss").is_not_null().

    Parameters
    ----------
    name : str
        Human-readable identifier used in tables and diagnostic messages.

    Returns
    -------
    Column
        Symbolic field reference. Combine comparisons with & or | and parenthesize each comparison.
    """
    return Column(name)


def _condition(test,engine,column):
    """Compile the predicate with the native expression API of the selected engine.

    Parameters
    ----------
    test : Predicate
        Boolean expression constructed with col and comparison operators.
    engine : str
        Execution backend. Auto uses the input source, polars enables native file scanning.
    column : callable
        Resolve a field name in the backend’s expression language.
    """
    op = test.op
    if op in ("AND","OR","NOT"):
        left = _condition(test.left,engine,column)
        if op=="NOT":
            return ~left
        right = _condition(test.right,engine,column)
        return left & right if op=="AND" else left | right
    value = column(test.left)
    if op in ("IS NULL","IS NOT NULL"):
        if engine=="pandas":
            missing = value.isna()
        elif engine=="pyspark":
            missing = value.isNull()
        else:
            missing = value.is_null()
        return missing if op=="IS NULL" else ~missing
    result = _COMPARISONS[op](value,test.right)
    if engine=="pandas":
        return result.astype("boolean").mask(value.isna())
    return result


def _sql_filter(source,test):
    """Bind scalar values with named SQLAlchemy/SQLite parameters or DB-API positional markers.

    Parameters
    ----------
    source : object
        Unevaluated table, relation, file descriptor or deferred source factory.
    test : Predicate
        Boolean expression constructed with col and comparison operators.
    """
    kind = _kind(source.connection)
    named = isinstance(source.params,dict) or kind=="sqlalchemy"
    values = dict(source.params or {}) if named else list(source.params or ())
    def render(expr):
        """Render only validated operators and quoted identifiers, binding every literal.

        Parameters
        ----------
        expr : Predicate
            Boolean expression constructed with col and comparison operators.
        """
        op = expr.op
        if op=="NOT":
            return f"(NOT {render(expr.left)})"
        if op in ("AND","OR"):
            return f"({render(expr.left)} {op} {render(expr.right)})"
        field = _quoted(expr.left)
        if op not in _COMPARISONS:
            return f"({field} {op})"
        if named:
            name = f"ps_bound_{len(values)}"
            while name in values or name in source.query:
                name += "_"
            values[name] = expr.right
            marker = ("$" if kind=="duckdb" else ":")+name
        else:
            values.append(expr.right)
            marker = "%s" if kind in ("psycopg","psycopg2","pymysql") else "?"
        return f"({field} {op} {marker})"
    query = source.query.strip().rstrip(";")
    clause = render(test)
    return SQLSource(source.connection,f"SELECT * FROM ({query}) src WHERE {clause}",
                     values if named else tuple(values))


def _apply(source,kind,arg):
    """Apply one relational operation to a native query, DataFrame or streamed file.

    Parameters
    ----------
    source : object
        Unevaluated table, relation, file descriptor or deferred source factory.
    kind : str
        Comparison, logical or table operation to apply.
    arg : object
        Operand for the table operation, such as a filter, column selection or row limit.
    """
    if isinstance(source,_File):
        return replace(source,operations=source.operations+((kind,arg),))
    if isinstance(source,SQLSource):
        if kind=="filter":
            return _sql_filter(source,arg)
        projection = ", ".join(map(_quoted,arg)) if kind=="select" else "*"
        end = f" LIMIT {arg}" if kind=="limit" else ""
        query = source.query.strip().rstrip(";")
        return SQLSource(source.connection,f"SELECT {projection} FROM ({query}) src{end}",source.params)
    engine = _kind(source)
    if isinstance(source,pd.DataFrame):
        if kind=="limit":
            return source.iloc[:arg]
        if kind=="select":
            return source.loc[:,list(arg)]
        return source.loc[_condition(arg,"pandas",source.__getitem__).fillna(False)]
    if engine not in ("polars","pyspark","duckdb"):
        raise TypeError("Unsupported table provider.")
    if kind=="limit":
        return source.limit(arg)
    if engine=="polars":
        import polars as pl
        column = pl.col
    elif engine=="pyspark":
        from pyspark.sql import functions as F
        def column(name):
            """Select a quoted Spark identifier including dots in the label.

            Parameters
            ----------
            name : str
                Human-readable identifier used in tables and diagnostic messages.
            """
            return F.col(_quoted(name,"`"))
    else:
        import duckdb
        column = duckdb.ColumnExpression
    if kind=="select":
        if engine=="duckdb":
            return source.project(", ".join(map(_quoted,arg)))
        return source.select(*(column(k) for k in arg))
    return source.filter(_condition(arg,engine,column))


@dataclass(frozen=True)
class _File(_BatchSource):
    """Repeatable pandas CSV or Arrow parquet stream with per-reader limit accounting.

    Attributes
    ----------
    path : Path
        Local file location, resolved from the working directory when relative.
    options : dict
        File-reader settings passed to the selected backend when the plan executes.
    operations : tuple, default=()
        Ordered transformations to apply to each source batch.
    """
    path: Path
    options: dict
    operations: tuple = ()

    def _read(self,size):
        """Open lazily and release the reader even if a consumer stops early.

        Parameters
        ----------
        size : int
            Maximum batch length in rows.
        """
        if self.path.suffix.lower() in (".parquet",".pq"):
            import pyarrow.parquet as pq
            with pq.ParquetFile(self.path) as reader:
                for batch in reader.iter_batches(batch_size=size,**self.options):
                    yield batch.to_pandas()
        else:
            with pd.read_csv(self.path,chunksize=size,**self.options) as reader:
                yield from reader

    def batches(self,size,*,include_empty=False):
        """Execute projections, filters and limits in their requested order across chunks.

        Parameters
        ----------
        size : int
            Maximum batch length in rows.
        include_empty : bool, default=False
            Emit a schema-bearing empty batch when no rows are available.
        """
        remaining = {i:v for i,(op,v) in enumerate(self.operations) if op=="limit"}
        found,frame = False,None
        for frame in self._read(size):
            for i,(op,arg) in enumerate(self.operations):
                frame = _apply(frame,op,remaining[i] if op=="limit" else arg)
                if op=="limit":
                    remaining[i] -= len(frame)
            if len(frame):
                found = True
                yield _checked(frame)
            if 0 in remaining.values():
                break
        if not found and include_empty and frame is not None:
            yield _checked(frame.iloc[:0])


def _source(data,engine,options):
    """Create a file scan or use the caller's table without resolving it at planning time.

    Parameters
    ----------
    data : object
        Supported frame, relation, SQLSource, deferred input or local CSV, TSV or Parquet path. File
        format is inferred from the suffix.
    engine : str
        Execution backend. Auto uses the input source, polars enables native file scanning.
    options : dict
        File-reader settings passed to the selected backend when the plan executes.
    """
    if isinstance(data,(Path,str)):
        if "://" in str(data) or str(data).startswith(("//","\\\\")):
            raise ValueError("Local files only.")
        path = Path(data)
        ext = path.suffix.lower()
        if ext not in (".csv",".tsv",".parquet",".pq"):
            raise ValueError("Expected CSV, TSV or Parquet.")
        if engine=="polars":
            import polars as pl
            if ext in (".parquet",".pq"):
                return pl.scan_parquet(path,**options)
            if ext==".tsv":
                options.setdefault("separator","\t")
            return pl.scan_csv(path,**options)
        if engine not in ("auto","pandas"):
            raise ValueError("File engines are pandas and polars.")
        if ext==".tsv":
            options.setdefault("sep","\t")
        return _File(path,options)
    if engine!="auto" or options:
        raise ValueError("Reader options apply to files only.")
    if isinstance(data,pd.DataFrame):
        return _checked(data)
    if _kind(data)=="polars" and hasattr(data,"lazy"):
        return data.lazy()
    return data

def _group(source,keys,measures,max_groups):
    """Combine file aggregates with bounded group state. Mean uses sums and non-null counts.

    Parameters
    ----------
    source : object
        Unevaluated table, relation, file descriptor or deferred source factory.
    keys : sequence of str
        Grouping fields identifying each aggregate row.
    measures : mapping
        Map output names to (input field, aggregation) pairs.
    max_groups : int
        Maximum number of aggregate rows allowed in the result.
    """
    if not isinstance(source,_BatchSource):
        return _aggregate_native(source,keys,measures)
    partial,combine,means = {},{},{}
    for name,(field,op) in measures.items():
        partial[name] = (field,"sum" if op=="mean" else op)
        combine[name] = (name,"sum" if op in ("mean","sum","count") else op)
        if op=="mean":
            temp = f"__count_{len(means)}"
            while temp in measures or temp in keys or temp in partial:
                temp += "_"
            means[name] = temp
            partial[temp] = (field,"count")
            combine[temp] = (temp,"sum")
    state = None
    for part in iter_batches(source):
        group = _aggregate_native(part,keys,partial)
        if state is not None:
            group = _aggregate_native(pd.concat([state,group],ignore_index=True),keys,combine)
        if len(group)>max_groups:
            raise ValueError("Group budget exceeded.")
        state = group
    if state is None:
        return pd.DataFrame(columns=[*keys,*measures])
    for name,temp in means.items():
        counts = state.pop(temp)
        state[name] = state[name]/counts.where(counts>0)
    return state


class LazyFrame(Lazy):
    """A bounded pandas result backed by a composable native query or batched local file.

    select, filter, limit and aggregate stay upstream of pandas collection. batches,
    streaming_metrics and score_batches bypass full collection. Use native() to
    request the provider's relation, query, DataFrame or local stream explicitly.

    Parameters
    ----------
    source : object
        Unevaluated table, relation, file descriptor or deferred source factory.
    max_rows : int
        Hard limit on the locally collected result. Exceeding it raises an error instead of
        sampling.
    """
    __slots__ = ("_source_plan","_budget")

    def __init__(self,source,max_rows):
        """Keep native execution distinct from the final pandas materialization.

        Parameters
        ----------
        source : object
            Unevaluated table, relation, file descriptor or deferred source factory.
        max_rows : int
            Hard limit on the locally collected result. Exceeding it raises an error instead of
            sampling.
        """
        if not isinstance(max_rows,int) or max_rows<1:
            raise ValueError("Positive row budget required.")
        self._source_plan,self._budget = source,max_rows
        super().__init__(as_frame,(source,),dict(max_rows=max_rows,allow_empty=True),label=f"pandas <= {max_rows} rows")

    def native(self):
        """Return the upstream plan without a pandas conversion.

        Returns
        -------
        Lazy
            Plan exposing the native source or intermediate backend object instead of collecting a
            pandas result.
        """
        return self._source_plan

    def _step(self,op,arg):
        """Append a relational operation and preserve the terminal row budget.

        Parameters
        ----------
        op : str
            Comparison, logical or table operation to apply.
        arg : object
            Operand for the table operation, such as a filter, column selection or row limit.
        """
        return LazyFrame(Lazy(_apply,(self.native(),op,arg),label=op),self._budget)

    def select(self,*columns):
        """Project unique text columns in order.

        Parameters
        ----------
        *columns : sequence of str
            Names of the variables to use, in design order.

        Returns
        -------
        LazyFrame
            New plan with the requested projection, row condition or row cap. The prior plan remains
            reusable.
        """
        if len(columns)==1 and isinstance(columns[0],(tuple,list)):
            columns = tuple(columns[0])
        if not columns or len(set(columns))!=len(columns):
            raise ValueError("Choose distinct columns.")
        return self._step("select",tuple(_name(c) for c in columns))

    def filter(self,predicate):
        """Filter rows using a portable col() predicate evaluated by the provider.

        Parameters
        ----------
        predicate : Predicate
            Boolean expression constructed with col and comparison operators.

        Returns
        -------
        LazyFrame
            New plan with the requested projection, row condition or row cap. The prior plan remains
            reusable.
        """
        if not isinstance(predicate,Predicate):
            raise TypeError("Use a col() expression.")
        return self._step("filter",predicate)

    def limit(self,n):
        """Explicitly request the first n rows in provider order, before later operations.

        Parameters
        ----------
        n : int
            Maximum number of rows to pass to downstream operations.

        Returns
        -------
        LazyFrame
            New plan with the requested projection, row condition or row cap. The prior plan remains
            reusable.
        """
        if type(n) is not int or n<1:
            raise ValueError("Positive row limit required.")
        return self._step("limit",n)

    def aggregate(self,by,measures,*,max_groups=100000):
        """Group upstream of collection. Provide {alias: (field, op)} aggregations.

        Parameters
        ----------
        by : sequence of str
            Grouping fields defining one row per distinct combination.
        measures : mapping
            Map output names to (input field, aggregation) pairs.
        max_groups : int, default=100000
            Maximum number of aggregate rows allowed in the result.

        Returns
        -------
        LazyFrame
            Grouped plan containing the keys and named measures. The output guard limits groups, not
            underlying input rows.
        """
        keys = (by,) if isinstance(by,str) else tuple(by)
        if not isinstance(max_groups,int) or max_groups<1:
            raise ValueError("Positive group budget required.")
        node = Lazy(_group,(self.native(),keys,measures,max_groups),label="aggregate")
        return LazyFrame(node,max_groups)

    def batches(self,batch_size=50000):
        """Collect to an iterator of bounded pandas batches without loading the complete frame.

        Parameters
        ----------
        batch_size : int, default=50000
            Maximum number of observations processed together in one batch.

        Returns
        -------
        Lazy
            Collect to obtain an iterator of pandas batches. Keep the underlying source open until
            iteration finishes.
        """
        return defer(iter_batches,self.native(),batch_size)

    def streaming_metrics(self,**kwargs):
        """Calculate error metrics with a single bounded pass at execution.

        Parameters
        ----------
        **kwargs : dict
            Named arguments forwarded to the underlying operation.

        Returns
        -------
        Lazy
            Collect to compute summary errors from successive batches without concatenating the
            input.
        """
        return defer(streaming_metrics,self.native(),**kwargs)

    def score_batches(self,model,**kwargs):
        """Use a fitted or delayed model to produce one iterator of predictions.

        Parameters
        ----------
        model : estimator
            Model used to compute predictions for the requested sample.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.

        Returns
        -------
        Lazy
            Collect to obtain an iterator of pandas batches. Keep the underlying source open until
            iteration finishes.
        """
        return defer(score_batches,model,self.native(),**kwargs)

    def to_backend(self,backend,**kwargs):
        """Schedule bounded conversion, including optional caller-authorized SQL writes.

        Parameters
        ----------
        backend : str
            Destination table engine.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.

        Returns
        -------
        Lazy
            Deferred conversion. If a destination table is specified the write occurs at collection.
        """
        return defer(to_backend,self,backend,**kwargs)


def scan(data,*,max_rows=250000,engine="auto",**options):
    """Prepare a table query without source I/O. Use a frame, SQLSource, relation or local path.

    Local CSV/TSV and Parquet use bounded batches by default. engine="polars"
    opts into its native scanner. options go to the corresponding file reader.
    Pass a defer(...) plan to construct a source only when required.

    Parameters
    ----------
    data : object
        Supported frame, relation, SQLSource, deferred input or local CSV, TSV or Parquet path. File
        format is inferred from the suffix.
    max_rows : int, default=250000
        Hard limit on the locally collected result. Exceeding it raises an error instead of
        sampling.
    engine : str, default='auto'
        Execution backend. Auto uses the input source, polars enables native file scanning.
    **options : dict
        File-reader settings passed to the selected backend when the plan executes.

    Returns
    -------
    LazyFrame
        Composable table plan. Use select, filter or aggregate before collect to restrict local
        materialization.

    Examples
    --------
    >>> import pandas as pd
    >>> from polystat.query import scan, col
    >>> balances = pd.DataFrame({"id": ["A", "B"], "ead": [100, 250]})
    >>> plan = scan(balances).filter(col("ead") > 150).select("id")
    >>> plan.collect()["id"].tolist()
    ['B']
    """
    return LazyFrame(Lazy(_source,(data,engine,options),label="scan"),max_rows)
