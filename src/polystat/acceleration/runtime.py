"""Context-local engine policy, explicit capability checks and bounded numerical audit records."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache, wraps
from importlib import import_module
from inspect import Parameter, signature
import os
import platform
from time import perf_counter

import numpy as np

from .. import __version__
from ..execution import lazy_option


class EngineUnavailable(RuntimeError):
    """The requested implementation cannot run in the current environment."""


@dataclass(frozen=True)
class _Options:
    """Immutable execution preferences for the current thread or asynchronous context.

    Attributes
    ----------
    engine : str
        Python by default. An explicit accelerator must be usable or the call fails.
    n_jobs : int
        Upper bound on workers for independent native chunks. Minus one uses available CPUs.
    validate_results : bool
        Recompute with the reference and reject discrepancies beyond the documented tolerance.
    audit_trail : bool
        Retain a bounded history without recording input values.
    precision : str
        Required arithmetic format. Only float64 is accepted.
    deterministic : bool
        Require ordered reductions within each CPU kernel and host-generated random inputs.
    fast_math : bool
        Must remain false. Relaxed arithmetic is unsupported.
    """
    engine: str = "python"
    n_jobs: int = 1
    validate_results: bool = False
    audit_trail: bool = False
    precision: str = "float64"
    deterministic: bool = True
    fast_math: bool = False


_OPTIONS = ContextVar("polystat_engine", default=_Options())
_LOG = ContextVar("polystat_log", default=())
_SEED = ContextVar("polystat_seed", default=None)
_NAMES = ("python", "auto", "numba", "c", "cpp", "rust", "native", "cuda", "blas")
_CPU = ("c", "cpp", "rust", "numba")


def _settings(engine, changes):
    """Validate overrides before changing any context state.

    Parameters
    ----------
    engine : str or None
        Backend name or None to inherit the active one.
    changes : dict
        Individual replacements for fields of the current immutable policy.
    """
    if engine is not None:
        name = {"c++": "cpp", "gpu": "cuda"}.get(engine, engine)
        if name not in _NAMES:
            raise ValueError(f"Unknown engine {engine!r}. Choose from {_NAMES}.")
        changes["engine"] = name
    opt = replace(_OPTIONS.get(), **changes)
    if type(opt.n_jobs) is not int or (opt.n_jobs != -1 and opt.n_jobs < 1):
        raise ValueError("n_jobs must be a positive integer or -1.")
    if type(opt.audit_trail) is not bool or type(opt.validate_results) is not bool:
        raise TypeError("audit_trail and validate_results must be booleans.")
    if opt.precision != "float64" or opt.deterministic is not True or opt.fast_math is not False:
        raise ValueError("Use precision='float64', deterministic=True and fast_math=False.")
    return opt


def configure(engine=None, **options):
    """Set defaults for subsequent calls in the current context and return the new settings.

    Parameters
    ----------
    engine : str or None
        python (default), auto, c, cpp, rust, native, numba, cuda or blas. None keeps the
        existing choice. Native searches C, C++ and Rust in order. BLAS targets products only.
    **options : keyword arguments
        n_jobs limits independent compiled workers. validate_results compares with Python.
        audit_trail records timings. precision='float64', deterministic=True and
        fast_math=False are the supported numerical policy. Unspecified fields are inherited.
    """
    _OPTIONS.set(_settings(engine, options))
    return get_config()


def get_config():
    """Return a detached copy of the active preferences. Changing it cannot change execution."""
    return asdict(_OPTIONS.get())


@contextmanager
def use_engine(engine=None, **options):
    """Temporarily override execution preferences and restore them even after an exception.

    Parameters
    ----------
    engine : str or None
        Implementation to use during computation. With deferred plans surround collect()
        or specify the engine directly on the deferred operation.
    **options : keyword arguments
        Settings accepted by configure, including n_jobs, audit_trail and validate_results.
    """
    token = _OPTIONS.set(_settings(engine, options))
    try:
        yield
    finally:
        _OPTIONS.reset(token)


def acceleration_log(*, clear=False):
    """Return copies of up to 512 latest audited kernel calls in chronological order.

    Parameters
    ----------
    clear : bool, default=False
        Remove the entries from this context after reading. Entries contain metadata only.
    """
    entries = [item.copy() for item in _LOG.get()]
    if clear:
        _LOG.set(())
    return entries


def accelerated(fn):
    """Add call-local engine selection and lazy execution without changing positional arguments.

    Parameters
    ----------
    fn : callable
        Numerical entry point whose child kernels inherit the selected execution preferences.
    """
    sig = signature(fn)

    @wraps(fn)
    def scoped(*args, engine=None, **kwargs):
        """Apply the engine only to this operation, including its nested calls.

        Parameters
        ----------
        *args : tuple
            Positional inputs of the numerical operation.
        engine : str or None
            A temporary override. None inherits the active execution context.
        **kwargs : dict
            Named arguments of the original function.
        """
        with (use_engine(engine) if engine is not None else nullcontext()):
            token = None
            if _OPTIONS.get().audit_trail:
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                for key in ("seed", "random_state"):
                    if key in bound.arguments:
                        seed = bound.arguments[key]
                        if seed is None and fn.__name__ == "simulate_black_scholes":
                            from ..common import DEFAULT_RANDOM_STATE
                            seed = DEFAULT_RANDOM_STATE
                        token = _SEED.set(int(seed) if isinstance(seed, (int, np.integer)) else None)
                        break
            try:
                return fn(*args, **kwargs)
            finally:
                if token is not None:
                    _SEED.reset(token)

    params = list(sig.parameters.values())
    pos = next((i for i, p in enumerate(params) if p.kind == Parameter.VAR_KEYWORD), len(params))
    params.insert(pos, Parameter("engine", Parameter.KEYWORD_ONLY, default=None))
    scoped.__signature__ = sig.replace(parameters=params)
    scoped.__doc__ = (fn.__doc__ or "") + (
        "\n\n    engine : str, optional\n        Override the active numerical engine for this call. "
        "Use python for the reference, auto for portable selection or a specific accelerator.")
    return lazy_option(scoped)


def _probe(name):
    """Resolve an implementation without invoking any statistical procedure.

    Parameters
    ----------
    name : str
        Concrete backend identifier. Only cuda queries the local device driver.
    """
    if name in ("python", "auto"):
        return np.__version__
    if name == "native":
        return _choose_native()
    try:
        if name in ("c", "cpp", "rust"):
            from ._native import library
            return library(name)._version
        if name == "blas":
            return import_module("scipy").__version__
        if name == "numba":
            jit = import_module("numba")
            if jit.config.DISABLE_JIT:
                raise EngineUnavailable("Numba JIT is disabled.")
            return jit.__version__
        cp = import_module("cupy")
        if cp.cuda.runtime.getDeviceCount() < 1 or getattr(cp.cuda.runtime, "is_hip", False):
            raise EngineUnavailable("An NVIDIA CUDA device is required.")
        return cp.__version__
    except Exception as exc:
        raise EngineUnavailable(f"{name} unavailable: {exc}") from exc


def available_engines(*, probe_cuda=True):
    """Report detected implementations and versions or reasons for unavailability.

    Parameters
    ----------
    probe_cuda : bool, default=True
        False omits CUDA to avoid initializing its driver. A positive detection does not
        guarantee sufficient device memory for a particular input.
    """
    result = {}
    for key in _NAMES:
        if key == "cuda" and not probe_cuda:
            continue
        try:
            result[key] = dict(available=True, version=_probe(key), reason=None)
        except EngineUnavailable as exc:
            result[key] = dict(available=False, version=None, reason=str(exc))
    return result


def _choose_native():
    """Return the first locally loadable, ABI-compatible CPU library."""
    for name in ("c", "cpp", "rust"):
        try:
            _probe(name)
            return name
        except EngineUnavailable:
            continue
    raise EngineUnavailable("No native library found. Run python -m polystat.acceleration.build.")


def _select(name, work):
    """Keep vectorized NumPy for dense products and prefer native loops on large samples.

    Parameters
    ----------
    name : str
        Kernel name used to evaluate implementation coverage.
    work : int
        Number of ranked observations or primitive operations for this kernel.
    """
    request = _OPTIONS.get().engine
    if request == "native":
        return _choose_native(), None
    if request == "blas" and name != "matmul":
        return "python", "BLAS applies only to matrix products"
    if request != "auto":
        return request, None
    threshold = {"rank": 2048, "contrast": 32768, "gather": 32768, "ewma": 8192}.get(name)
    if threshold is not None and work >= threshold:
        try:
            return _choose_native(), None
        except EngineUnavailable:
            if name == "rank" and work >= 8192:
                try:
                    _probe("numba")
                    return "numba", None
                except EngineUnavailable:
                    pass
        return "python", "no eligible CPU accelerator"
    return "python", "small sample or vectorized reference"


@lru_cache(maxsize=None)
def _jit(name):
    """Compile the selected loop lazily without filesystem caches or relaxed arithmetic.

    Parameters
    ----------
    name : str
        Name of a normalized array kernel in the loops module.
    """
    from . import _loops
    from numba import njit
    return njit(nogil=True, fastmath=False)(getattr(_loops, name))


def _cpu(engine, name, args, shape, jobs):
    """Split independent output rows only. Preserve all reductions and RNG order.

    Parameters
    ----------
    engine : str
        Concrete JIT or native CPU implementation.
    name : str
        Kernel identifier. Prefix sums and rank trees are always serial.
    args : tuple
        Contiguous arrays and scalar parameters validated by the kernel layer.
    shape : tuple
        Output dimensions used to allocate private, nonaliasing storage.
    jobs : int
        Requested worker count or minus one for the local CPU count.
    """
    out = np.empty(shape, dtype=np.float64)
    compile_seconds = 0.
    if engine == "numba":
        from numba import typeof
        function = _jit(name)
        types = tuple(map(typeof, (*args, out)))
        if types not in function.signatures:
            start = perf_counter()
            function.compile(types)
            compile_seconds = perf_counter()-start
    else:
        from ._native import library
        function = getattr(library(engine), name)
    workers = min((os.cpu_count() or 1) if jobs == -1 else jobs, 32, shape[0])
    if name not in ("matmul", "gather", "contrast", "step") or workers < 2 or args[0].size < 32768:
        function(*args, out)
        return out, 1, compile_seconds
    bounds = np.linspace(0, shape[0], workers+1, dtype=int)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for lo, hi in zip(bounds, bounds[1:]):
            block = slice(lo, hi)
            sliced = tuple(v[block] for v in args[:-1]) + (args[-1],) if name == "step" else (
                args[0][block], *args[1:])
            futures.append(pool.submit(function, *sliced, out[block]))
        for job in futures:
            job.result()
    return out, workers, compile_seconds


def dispatch(name, args, shape, reference, work):
    """Execute one kernel, optionally checking numerical parity and recording its provenance.

    Parameters
    ----------
    name : str
        Operation identifier shared by all implementations.
    args : tuple
        Contiguous normalized inputs. All random draws happen upstream.
    shape : tuple
        Expected output shape before public scalar or vector conversion.
    reference : callable
        Zero-argument implementation producing an independent result on the same inputs.
    work : int
        Input size used for conservative automatic selection.
    """
    options = _OPTIONS.get()
    if options.engine == "python" and not options.audit_trail:
        return reference()
    start = perf_counter()
    engine, reason = options.engine, None
    compile_seconds = validation_seconds = 0.
    workers, error, version, status = 1, None, None, "failed"
    try:
        engine, reason = _select(name, work)
        version = _probe(engine)
        if engine == "python":
            result = reference()
        elif engine in _CPU:
            result, workers, compile_seconds = _cpu(engine, name, args, shape, options.n_jobs)
        elif engine == "blas":
            from scipy.linalg.blas import dgemm
            result = dgemm(1., *args)
        else:
            from ._cuda import execute
            result = execute(name, args)
        if options.validate_results and engine != "python":
            validation_start = perf_counter()
            expected = reference()
            np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12, equal_nan=True,
                                       err_msg=f"{engine} failed validation for {name}")
            finite = np.isfinite(expected)
            error = float(np.max(np.abs(result[finite]-expected[finite]), initial=0.))
            validation_seconds = perf_counter()-validation_start
        status = "ok"
        return result
    except Exception as exc:
        reason = type(exc).__name__
        raise
    finally:
        if options.audit_trail:
            entry = dict(kernel=name, requested=options.engine, engine=engine, version=version,
                         shape=shape, work=int(work), workers=workers, precision=options.precision,
                         polystat_version=__version__, completed_utc=datetime.now(timezone.utc).isoformat(),
                         jit_seconds=compile_seconds, validation_seconds=validation_seconds,
                         seconds=perf_counter()-start, max_abs_error=error, reason=reason,
                         seed=_SEED.get(), machine=platform.machine(), status=status)
            _LOG.set((*_LOG.get()[-511:], entry))
