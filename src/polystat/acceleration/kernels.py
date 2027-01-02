"""Shape, dtype and indexing contracts shared by all numerical engines."""
import numpy as np

from . import _loops
from .runtime import _OPTIONS, accelerated, dispatch


def _double(value):
    """Provide an aligned row-major float64 buffer, copying only when required.

    Parameters
    ----------
    value : array-like
        Real-valued numerical input, possibly strided or broadcast.
    """
    return np.require(value, dtype=np.float64, requirements=("C", "A"))


def _indices(value):
    """Use fixed-width indices on both 32-bit and 64-bit hosts.

    Parameters
    ----------
    value : array-like
        Integral ranks, sampling indices or block boundaries.
    """
    return np.require(value, dtype=np.int64, requirements=("C", "A"))


def _plain_python():
    """Identify the uninstrumented default path, keeping NumPy views and BLAS strides intact."""
    options = _OPTIONS.get()
    return options.engine == "python" and not options.audit_trail


def product(a, b):
    """Route ordinary double precision products while preserving labeled and sparse dispatch.

    Parameters
    ----------
    a : object
        Left operand. Pandas alignment, sparse matrices and user-defined operators stay intact.
    b : object
        Right operand. Non-double and higher-dimensional products retain NumPy semantics.
    """
    if (_plain_python() or type(a) is not np.ndarray or type(b) is not np.ndarray
            or a.dtype != np.float64 or b.dtype != np.float64
            or a.ndim not in (1,2) or b.ndim not in (1,2)
            or not a.size or not b.size or a.shape[-1] != b.shape[0]):
        return a @ b
    left = a.reshape(1,-1) if a.ndim == 1 else a
    right = b.reshape(-1,1) if b.ndim == 1 else b
    shape = (left.shape[0], right.shape[1])
    args = (left, right) if _OPTIONS.get().engine in ("python","auto","blas") else (
        _double(left), _double(right))
    out = dispatch("matmul", args, shape, lambda: left @ right, left.size*right.shape[1])
    return out.reshape(a.shape[:-1]+b.shape[1:])[()]


def quadratic_rows(x, matrix):
    """Evaluate the diagonal of X M X-transpose without forming an observations-square matrix.

    Parameters
    ----------
    x : 2D array
        Design rows, one per hypothesis or predicted observation.
    matrix : 2D array
        Square covariance matrix aligned with design columns.
    """
    if _plain_python():
        return np.einsum("ij,jk,ik->i", x, matrix, x, optimize=True)
    return np.einsum("ij,ij->i", product(x, matrix), x)


@accelerated
def matmul(left, right):
    """Multiply two real dense vectors or matrices in float64 using the selected engine.

    Parameters
    ----------
    left : array-like
        Positional left operand of shape (m, k) or (k,).
    right : array-like
        Positional right operand of shape (k, n) or (k,). Labels are ignored.

    Returns
    -------
    numpy.ndarray or scalar
        Matrix, vector or scalar following NumPy vector-promotion rules.
    """
    a, b = np.asarray(left), np.asarray(right)
    if any(v.ndim not in (1,2) or v.dtype.kind not in "biuf" for v in (a,b)):
        raise ValueError("Require one- or two-dimensional real numeric operands.")
    if a.shape[-1] != b.shape[0]:
        raise ValueError("Matrix inner dimensions must agree.")
    return product(np.asarray(a, float), np.asarray(b, float))


def rank_plan(key, scores, events=None):
    """Sort once for repeated weight changes without retaining quadratic pair matrices.

    Parameters
    ----------
    key : array
        Observed outcome for Somers' D or negative follow-up for survival concordance.
    scores : array
        Risk or predicted outcome corresponding to each observation.
    events : array or None
        Event indicators for survival. None switches to signed concordance.
    """
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    levels, codes = np.unique(scores[order], return_inverse=True)
    flags = np.ones(len(key), np.int64) if events is None else _indices(events[order])
    ends = np.r_[np.flatnonzero(sorted_key[1:] != sorted_key[:-1])+1, len(key)]
    return order, _indices(codes.ravel()), flags, _indices(ends), len(levels), int(events is None)


def rank_score(plan, weights):
    """Apply a prepared rank plan to one set of nonnegative observation weights.

    Parameters
    ----------
    plan : tuple
        Ordering, rank codes, flags, block boundaries, rank count and signed convention.
    weights : array
        One finite weight per original observation, before sorting.
    """
    order, codes, flags, ends, levels, signed = plan
    args = (codes, flags, _double(weights[order]), ends, levels, signed)

    def reference():
        """Use the same comparison convention without compilation or device transfers."""
        out = np.empty(1)
        # Python scalars avoid creating a NumPy scalar on every tree traversal.
        _loops.rank(codes.tolist(), flags.tolist(), args[2].tolist(), ends.tolist(), levels, signed, out)
        return out

    value = dispatch("rank", args, (1,), reference, len(order))[0]
    return float(np.clip(value, -1. if signed else 0., 1.))


def paths(noise, scale, drift, spot):
    """Transform pre-generated normal draws into spot paths without changing the random stream.

    Parameters
    ----------
    noise : 2D array
        Time by path matrix of independent or antithetic Gaussian draws.
    scale : array
        Diffusion coefficient per time interval.
    drift : array
        Integrated log drift per interval.
    spot : float
        Initial asset price.
    """
    noise, scale, drift = map(_double, (noise, scale, drift))
    if noise.ndim != 2 or scale.shape != drift.shape or scale.shape != (len(noise),):
        raise ValueError("One scale and drift per time step required.")
    shape = (noise.shape[0]+1, noise.shape[1])

    def reference():
        """Evaluate the vectorized recurrence without modifying its input or duplicating the result."""
        out = np.empty(shape)
        out[0] = spot
        work = out[1:]
        np.multiply(noise, scale[:,None], out=work)
        work += drift[:,None]
        np.cumsum(work, axis=0, out=work)
        np.exp(work, out=work)
        work *= spot
        return out

    return dispatch("paths", (noise, scale, drift, float(spot)), shape, reference, noise.size)


def gather(values, indices):
    """Compute bootstrap row sums, checking all positions before crossing the native boundary.

    Parameters
    ----------
    values : array
        Finite population of possible innovations or cluster totals.
    indices : 2D integer array
        Resampled positions, with repetitions allowed.
    """
    if _plain_python():
        return values[indices].sum(axis=1)
    values = _double(values)
    indices = _indices(indices)
    if (values.ndim != 1 or indices.ndim != 2 or
            (indices.size and (indices.min() < 0 or indices.max() >= len(values)))):
        raise ValueError("Invalid bootstrap sample matrix.")
    return dispatch("gather", (indices, values), (len(indices),),
                    lambda: values[indices].sum(axis=1), indices.size)


def contrast(rows, ends, sd):
    """Evaluate the permutation null for numerical conditional-inference tree splits.

    Parameters
    ----------
    rows : 2D array
        One centered permutation per row.
    ends : integer array
        Admissible split positions measured as cumulative left counts.
    sd : array
        Positive scale at each admissible split.
    """
    rows, ends, sd = _double(rows), _indices(ends), _double(sd)
    if (rows.ndim != 2 or ends.ndim != 1 or sd.shape != ends.shape or not len(ends)
            or np.any(sd <= 0) or ends[0] < 1 or ends[-1] > rows.shape[1] or np.any(np.diff(ends) <= 0)):
        raise ValueError("Invalid split sizes or standard deviations.")
    return dispatch("contrast", (rows, ends, sd), (len(rows),),
                    lambda: np.max(np.abs(rows.cumsum(axis=1)[:,ends-1])/sd, axis=1), rows.size)


def step(carry, vol, brownian, jumps, dt):
    """Update simulated log equity levels under path-dependent rate, volatility and jump inputs.

    Parameters
    ----------
    carry : float or array
        Integrated net carry for the step.
    vol : float or array
        Instantaneous volatility per path.
    brownian : array
        Pre-generated Brownian increments.
    jumps : float or array
        Compensated jump returns.
    dt : float
        Interval length in years.
    """
    if _plain_python():
        return carry-.5*vol**2*dt+vol*brownian+jumps
    arrays = tuple(map(_double, np.broadcast_arrays(carry, vol, brownian, jumps)))
    if arrays[0].ndim != 1:
        raise ValueError("Require one-dimensional simulation inputs.")
    return dispatch("step", (*arrays, float(dt)), arrays[0].shape,
                    lambda: carry-.5*vol**2*dt+vol*brownian+jumps, len(arrays[0]))


def ewma(values, decay):
    """Filter a finite variance series with the first value as the initial condition.

    Parameters
    ----------
    values : array
        Squared innovations sorted from oldest to newest.
    decay : float
        Weight assigned to previous variance, strictly between zero and one.
    """
    import pandas as pd
    x = _double(values)
    if x.ndim != 1 or not len(x) or not 0 < decay < 1:
        raise ValueError("Expected a nonempty series and a decay in (0, 1).")
    return dispatch("ewma", (x,float(decay)), x.shape,
                    lambda: pd.Series(x).ewm(alpha=1-decay, adjust=False).mean().to_numpy(), len(x))
