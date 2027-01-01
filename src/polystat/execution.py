"""Explicit, local deferred execution. Nothing is evaluated by inspection or display."""
from collections import Counter
from collections.abc import Iterator
from functools import wraps
from inspect import Parameter, signature
import operator
import sys
from threading import RLock
from types import ModuleType

from .progress import track

_MISSING = object()
_CACHE_LOCK = RLock()


def _identity(value):
    """Return one materialized value as a distinct cache boundary.

    Parameters
    ----------
    value : object
        Input leaf or nested collection containing deferred computations.
    """
    return value


def _invoke(fn,/,*args,**kwargs):
    """Call a resolved method or other deferred callable.

    Parameters
    ----------
    fn : callable
        Function to invoke with the supplied arguments.
    *args : sequence
        Positional arguments forwarded in the order received.
    **kwargs : dict
        Named arguments forwarded to the underlying operation.
    """
    return fn(*args,**kwargs)


def _tree(value,visit,active=None):
    """Copy plain containers, replacing plans without walking user objects or iterators.

    Parameters
    ----------
    value : object
        Input leaf or nested collection containing deferred computations.
    visit : callable
        Transformation applied to each deferred node in the input structure.
    active : set, optional
        Container identities on the current recursion path for cycle detection.
    """
    if isinstance(value,Lazy):
        return visit(value)
    kind = type(value)
    if kind not in (dict,list,tuple,slice):
        return value
    active = set() if active is None else active
    if id(value) in active:
        raise ValueError("A deferred argument contains a cycle.")
    active.add(id(value))
    try:
        if kind is dict:
            return {k:_tree(v,visit,active) for k,v in value.items()}
        if kind is slice:
            return slice(*(_tree(v,visit,active) for v in (value.start,value.stop,value.step)))
        return kind(_tree(v,visit,active) for v in value)
    finally:
        active.remove(id(value))


def _schedule(targets):
    """Create an iterative postorder, cutting off dependencies at filled cache nodes.

    Parameters
    ----------
    targets : sequence
        Requested results, including nested containers of deferred values.
    """
    ordered,seen,active = [],set(),set()
    stack = [(node,False) for node in reversed(targets)]
    while stack:
        node,ready = stack.pop()
        key = id(node)
        if key in seen:
            continue
        if ready:
            active.remove(key)
            seen.add(key)
            ordered.append(node)
        elif key in active:
            raise ValueError("Cyclic deferred computation.")
        else:
            active.add(key)
            stack.append((node,True))
            if node._stored is _MISSING:
                stack.extend((parent,False) for parent in reversed(node._parents))
    return ordered


def _roots(targets):
    """List all requested nodes, retaining duplicates for one-shot stream checks.

    Parameters
    ----------
    targets : sequence
        Requested results, including nested containers of deferred values.
    """
    roots = []
    _tree(targets,roots.append)
    return roots


def explain_plan(*targets):
    """Describe only reachable operations and reuse, without printing data, paths or query text.

    Parameters
    ----------
    *targets : sequence
        Requested results, including nested containers of deferred values.

    Returns
    -------
    str
        Execution order and shared dependencies. Inspection does not read the sources or fit
        estimators.
    """
    with _CACHE_LOCK:
        ordered = _schedule(_roots(targets))
        ids = {id(node):i for i,node in enumerate(ordered,1)}
        lines = []
        for i,node in enumerate(ordered,1):
            cached = node._stored is not _MISSING
            parents = [] if cached else [str(ids[id(dep)]) for dep in node._parents]
            mode = " [cached]" if cached else " [persist]" if node._cache else ""
            lines.append(f"{i}. {node._label}"+mode+(" <- "+", ".join(parents) if parents else ""))
        return "\n".join(lines)


def _execute(targets,roots,nodes):
    """Evaluate once per identity and release intermediate references at their last use.

    Parameters
    ----------
    targets : sequence
        Requested results, including nested containers of deferred values.
    roots : sequence
        Terminal calculations required by the requested results.
    nodes : sequence
        Reachable computations in dependency order.
    """
    remaining = Counter(map(id,roots))
    for node in nodes:
        if node._stored is _MISSING:
            remaining.update(map(id,node._parents))
    values = {}
    def resolve(plan):
        """Resolve a known parent without causing a second evaluation.

        Parameters
        ----------
        plan : Lazy
            Deferred operation whose dependencies or computed value are needed.
        """
        return values[id(plan)]
    for node in track(nodes,"Plan de calcul"):
        key = id(node)
        if node._stored is not _MISSING:
            values[key] = node._stored
            continue
        try:
            args,kwargs = _tree(node._inputs,resolve)
            result = node._fn(*args,**kwargs)
            if isinstance(result,Iterator) and (remaining[key]>1 or node._cache):
                raise TypeError("One-shot iterators cannot be cached or shared. Use separate streams or defer(list, stream).")
            if node._cache:
                node._stored = result
            values[key] = result
            del result,args,kwargs
        except Exception as exc:
            if hasattr(exc,"add_note"):
                exc.add_note("Polystat · "+node._label)
            raise
        for parent in node._parents:
            pid = id(parent)
            remaining[pid] -= 1
            if remaining[pid]==0:
                del values[pid]
    answer = _tree(targets,resolve)
    return answer[0] if len(answer)==1 else answer


def collect(*targets):
    """Evaluate one or multiple outputs together, sharing dependencies within this call.

    Nested lists, tuples and dictionary values are supported. One target returns its
    value, multiple targets return a tuple. Each new call evaluates afresh except at
    explicit persist boundaries. Effects such as writes are performed in request order.

    Parameters
    ----------
    *targets : sequence
        Requested results, including nested containers of deferred values.

    Returns
    -------
    object
        Single realized value or tuple in request order. Shared dependencies are evaluated once
        within this collection.

    Examples
    --------
    >>> from polystat.execution import collect, defer
    >>> total = defer(sum, [10, 20, 30])
    >>> collect(total, total / 3)
    (60, 20.0)
    """
    if not targets:
        raise ValueError("Supply at least one result.")
    roots = _roots(targets)
    nodes = _schedule(roots)
    if any(n._cache for n in nodes):
        # Serialize cache population and invalidation. Uncached plans need no lock.
        with _CACHE_LOCK:
            return _execute(targets,roots,_schedule(roots))
    return _execute(targets,roots,nodes)


class Lazy:
    """A deferred call with explicit collection, composable attributes and arithmetic.

    Use defer or the lazy namespace to construct plans. Lists, tuples and mapping
    values are captured structurally. Tables, estimator instances and connections
    stay caller-owned and must remain usable until execution.

    Parameters
    ----------
    fn : callable
        Function to invoke with the supplied arguments.
    args : sequence, default=()
        Positional arguments forwarded in the order received.
    kwargs : dict, optional
        Named arguments forwarded to the underlying operation.
    label : str, optional
        Human-readable identifier used in tables and diagnostic messages.
    cache : bool, default=False
        Retain a successfully computed result across collections until cleared.
    """
    __slots__ = ("_fn","_inputs","_parents","_label","_cache","_stored")
    __array_priority__ = 10000

    def __init__(self,fn,args=(),kwargs=None,*,label=None,cache=False):
        """Capture a call without touching the values of any upstream plans.

        Parameters
        ----------
        fn : callable
            Function to invoke with the supplied arguments.
        args : sequence, default=()
            Positional arguments forwarded in the order received.
        kwargs : dict, optional
            Named arguments forwarded to the underlying operation.
        label : str, optional
            Human-readable identifier used in tables and diagnostic messages.
        cache : bool, default=False
            Retain a successfully computed result across collections until cleared.
        """
        if not callable(fn) or isinstance(fn,Lazy):
            raise TypeError("Use plan(...) to call a deferred function.")
        self._fn = fn
        self._cache = cache
        self._stored = _MISSING
        self._label = label or getattr(fn,"__qualname__",type(fn).__name__)
        parents = []
        def remember(plan):
            """Preserve object identity for shared graph inputs.

            Parameters
            ----------
            plan : Lazy
                Deferred operation whose dependencies or computed value are needed.
            """
            parents.append(plan)
            return plan
        self._inputs = _tree((args,kwargs or {}),remember)
        self._parents = tuple(parents)

    def collect(self):
        """Run this plan and return its actual result, including a generator if applicable.

        Returns
        -------
        object
            Materialized value of this plan. Repeated collections may repeat reads, fitting and
            writes.
        """
        return collect(self)

    compute = collect

    def explain(self):
        """Print-safe dependency graph. Calls neither the source nor the estimator.

        Returns
        -------
        str
            Execution order and shared dependencies. Inspection does not read the sources or fit
            estimators.
        """
        return explain_plan(self)

    def persist(self):
        """Return a new boundary retaining the first successful result in memory until cleared.

        Returns
        -------
        Lazy
            New deferred boundary retaining its first successful result for reuse across
            collections.

        Notes
        -----
        Persist the shared upstream operation before building the dependent branches. Changes to a
        file or mutable input after the first successful collection are invisible to this cached
        result until clear_cache is called.
        """
        return Lazy(_identity,(self,),label="cache",cache=True)

    def clear_cache(self):
        """Forget this boundary only. Previously returned values remain owned by the caller."""
        if not self._cache:
            raise ValueError("Clear the handle returned by persist().")
        with _CACHE_LOCK:
            self._stored = _MISSING

    def pipe(self,fn,/,*args,**kwargs):
        """Pass the resolved value as first positional argument of another operation.

        Parameters
        ----------
        fn : callable
            Function to invoke with the supplied arguments.
        *args : sequence
            Positional arguments forwarded in the order received.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.

        Returns
        -------
        Lazy
            Unevaluated call. Its inputs are resolved when the plan or a downstream result is
            collected.
        """
        return defer(fn,self,*args,**kwargs)

    def __getattr__(self,name):
        """Build a delayed attribute lookup, without exposing implicit conversion protocols.

        Parameters
        ----------
        name : str
            Human-readable identifier used in tables and diagnostic messages.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        return Lazy(getattr,(self,name),label="."+name)

    def __call__(self,*args,**kwargs):
        """Call a deferred method, constructor or function after its dependencies.

        Parameters
        ----------
        *args : sequence
            Positional arguments forwarded in the order received.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.
        """
        return Lazy(_invoke,(self,*args),kwargs,label=self._label+"()")

    def __getitem__(self,key):
        """Delay selection by label, position, slice or deferred boolean mask.

        Parameters
        ----------
        key : object
            Index, slice or mapping key to apply to the computed result.
        """
        return Lazy(operator.getitem,(self,key),label="getitem")

    def __repr__(self):
        """Keep notebook display inert and free of argument data."""
        return f"<{type(self).__name__} {self._label} · use .collect()>"

    def __bool__(self):
        """Prevent accidental truth tests on a plan."""
        raise TypeError("Use .collect() before testing a deferred value.")

    def __iter__(self):
        """Do not implicitly consume a source from iteration or unpacking."""
        raise TypeError("Use .collect() before iteration or unpacking.")

    def __array__(self,*args,**kwargs):
        """Prevent implicit conversion of the graph into a NumPy object array.

        Parameters
        ----------
        *args : sequence
            Array conversion arguments rejected before any evaluation. Collect the result first.
        **kwargs : dict
            Keyword arguments from the attempted implicit conversion, ignored when raising the
            error.
        """
        raise TypeError("Use .collect() or defer the NumPy operation.")


def _binary(fn,reverse=False):
    """Build an operator that combines deferred and ordinary operands.

    Parameters
    ----------
    fn : callable
        Function to invoke with the supplied arguments.
    reverse : bool, default=False
        Put the other operand on the left when evaluating the operation.
    """
    def operation(self,other):
        """Build a binary expression without materializing either operand.

        Parameters
        ----------
        other : object
            Constant or deferred operand paired with this node.
        """
        return defer(fn,other,self) if reverse else defer(fn,self,other)
    return operation


for _op in ("add","sub","mul","truediv","floordiv","mod","pow","matmul","and","or","xor",
            "eq","ne","lt","le","gt","ge"):
    _fn = getattr(operator,_op+"_" if _op in ("and","or") else _op)
    setattr(Lazy,"__"+_op+"__",_binary(_fn))
    if _op not in ("eq","ne","lt","le","gt","ge"):
        setattr(Lazy,"__r"+_op+"__",_binary(_fn,True))
Lazy.__hash__ = None


def _unary(fn):
    """Create an inert unary operator for one plan.

    Parameters
    ----------
    fn : callable
        Function to invoke with the supplied arguments.
    """
    def operation(self):
        """Evaluate the unary operator at collection."""
        return defer(fn,self)
    return operation


for _op in ("neg","pos","invert","abs"):
    setattr(Lazy,"__"+_op+"__",_unary(getattr(operator,_op)))


def defer(fn,/,*args,**kwargs):
    """Schedule an arbitrary trusted callable, including a zero-argument source factory.

    Parameters
    ----------
    fn : callable
        Function to invoke with the supplied arguments.
    *args : sequence
        Positional arguments forwarded in the order received.
    **kwargs : dict
        Named arguments forwarded to the underlying operation.

    Returns
    -------
    Lazy
        Unevaluated call. Its inputs are resolved when the plan or a downstream result is collected.
    """
    if isinstance(fn,Lazy):
        return fn(*args,**kwargs)
    return Lazy(fn,args,kwargs)


class _Namespace:
    """Mirror an existing module or class without mutating its immediate API.

    Parameters
    ----------
    obj : object
        Target exposing classes and functions wrapped for deferred execution.
    """
    def __init__(self,obj):
        """Store the namespace. No source IO or model construction takes place.

        Parameters
        ----------
        obj : object
            Target exposing classes and functions wrapped for deferred execution.
        """
        self._obj = obj

    def __getattr__(self,name):
        """Expose public operations, nested modules, class methods and constants.

        Parameters
        ----------
        name : str
            Human-readable identifier used in tables and diagnostic messages.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        value = getattr(self._obj,name)
        if self._obj is sys.modules[__package__] and name in ("scan","col","defer"):
            return value
        if isinstance(value,(ModuleType,type)):
            return _Namespace(value)
        if callable(value):
            @wraps(value)
            def delayed(*args,**kwargs):
                """Build a lazy call to an existing public operation.

                Parameters
                ----------
                *args : sequence
                    Positional arguments forwarded in the order received.
                **kwargs : dict
                    Named arguments forwarded to the underlying operation.
                """
                if getattr(value,"_polystat_lazy",False):
                    return value(*args,lazy=True,**kwargs)
                return defer(value,*args,**kwargs)
            return delayed
        return value

    def __call__(self,*args,**kwargs):
        """Defer a constructor, or wrap a callable/value via lazy(value).

        Parameters
        ----------
        *args : sequence
            Positional arguments forwarded in the order received.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.
        """
        if isinstance(self._obj,ModuleType):
            if self._obj is not sys.modules[__package__] or len(args)!=1 or kwargs:
                raise TypeError("Use lazy(value), lazy.function(...) or defer(fn, ...).")
            return args[0] if isinstance(args[0],Lazy) else Lazy(_identity,args,label="value")
        if "_lazy_new" in vars(self._obj):
            return self._obj._lazy_new(*args,**kwargs)
        return defer(self._obj,*args,**kwargs)

    def __dir__(self):
        """Expose the regular namespace for completion in notebooks and IDEs."""
        return [k for k in dir(self._obj) if not k.startswith("_")]


lazy = _Namespace(sys.modules[__package__])


def lazy_option(fn):
    """Add an explicit keyword-only lazy flag to selected existing entry points.

    Parameters
    ----------
    fn : callable
        Function to invoke with the supplied arguments.

    Returns
    -------
    callable
        Wrapper preserving immediate execution by default and accepting lazy=True for deferred
        execution.
    """
    @wraps(fn)
    def wrapped(*args,lazy=False,**kwargs):
        """Skip execution when a deferred result is explicitly requested.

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
        return defer(fn,*args,**kwargs) if lazy else fn(*args,**kwargs)
    sig = signature(fn)
    params = list(sig.parameters.values())
    index = next((i for i,v in enumerate(params) if v.kind==Parameter.VAR_KEYWORD),len(params))
    params.insert(index,Parameter("lazy",Parameter.KEYWORD_ONLY,default=False))
    wrapped.__signature__ = sig.replace(parameters=params)
    wrapped._polystat_lazy = True
    wrapped.__doc__ = (fn.__doc__ or "")+"\n\n    With lazy=True defer the call until collect()."
    return wrapped
