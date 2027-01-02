"""Typed bindings to the packaged or explicitly built Polystat C ABI."""
import ctypes
from functools import lru_cache, partial
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from .build import default_directory, filename

_D = ctypes.c_double
_N = ctypes.c_size_t
_F = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
_I = np.ctypeslib.ndpointer(np.int64, flags=("C_CONTIGUOUS", "ALIGNED"))
_OUT = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
_SIGNATURES = {
    "rank": [_N, _N, _N, _N, _I, _I, _F, _I, _OUT, _OUT, _OUT],
    "matmul": [_N, _N, _N, _F, _F, _OUT],
    "paths": [_N, _N, _F, _F, _F, _D, _OUT, _OUT],
    "gather": [_N, _N, _I, _F, _OUT],
    "contrast": [_N, _N, _N, _F, _I, _F, _OUT],
    "step": [_N, _F, _F, _F, _F, _D, _OUT],
    "ewma": [_N, _F, _D, _OUT],
}


def _call(name, function, *buffers):
    """Derive all ABI dimensions from the validated inputs and allocate scratch buffers.

    Parameters
    ----------
    name : str
        Native kernel identifier.
    function : ctypes function
        Function pointer with an exact signature and void result.
    *buffers : tuple
        Contiguous arrays and scalars followed by an independent writable output buffer.
    """
    *args, out = buffers
    a = args[0]
    if name == "rank":
        codes, flags, w, ends, levels, signed = args
        if (len(flags) != len(a) or len(w) != len(a) or len(a) == 0 or
                codes.min() < 0 or codes.max() >= levels):
            raise ValueError("Unsafe rank buffer dimensions.")
        function(len(a), len(ends), levels, signed, codes, flags, w, ends,
                 np.zeros(levels+1), np.zeros(levels), out)
    elif name == "matmul":
        function(*a.shape, args[1].shape[1], *args, out)
    elif name == "paths":
        function(*a.shape, *args, np.zeros(a.shape[1]), out)
    elif name == "gather":
        function(*a.shape, *args, out)
    elif name == "contrast":
        function(*a.shape, len(args[1]), *args, out)
    else:
        function(len(a), *args, out)


def library(engine):
    """Locate a trusted library without consulting the working directory or system search path.

    Parameters
    ----------
    engine : str
        Native implementation. An explicit POLYSTAT_NATIVE_DIR overrides all other locations.
    """
    override = os.environ.get("POLYSTAT_NATIVE_DIR")
    return _resolve(engine, override)


@lru_cache(maxsize=12)
def _resolve(engine, override):
    """Cache successful lookups, allowing a different explicit directory in another run.

    Parameters
    ----------
    engine : str
        Name of the selected native implementation.
    override : str or None
        Explicit library directory or None to search the package and interpreter prefix.
    """
    if override and not Path(override).is_absolute():
        raise ValueError("POLYSTAT_NATIVE_DIR must be absolute.")
    roots = [Path(override)] if override else [Path(__file__).parent/"_lib", default_directory()]
    for root in roots:
        path = root/filename(engine)
        if path.is_file():
            return _load(path.resolve())
    raise FileNotFoundError(f"Build with python -m polystat.acceleration.build --engine {engine}")


@lru_cache(maxsize=12)
def _load(path):
    """Check ABI compatibility once before exposing any typed routine.

    Parameters
    ----------
    path : pathlib.Path
        Absolute path to a shared object produced by the offline build.
    """
    lib = ctypes.CDLL(str(path))
    lib.ps_abi.argtypes = []
    lib.ps_abi.restype = ctypes.c_int
    if lib.ps_abi() != 1:
        raise RuntimeError("Expected Polystat numerical ABI version 1.")
    result = SimpleNamespace(_version="ABI 1", _handle=lib)
    for name, types in _SIGNATURES.items():
        fn = getattr(lib,"ps_"+name)
        fn.argtypes = types
        fn.restype = None
        setattr(result, name, partial(_call, name, fn))
    return result
