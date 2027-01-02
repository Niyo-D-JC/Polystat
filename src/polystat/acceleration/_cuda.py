"""CUDA array implementations. Only an explicit CUDA request initializes CuPy."""
import numpy as np


def _rank(xp, codes, flags, weights, ends, levels, signed):
    """Use parallel prefix queries over score bits, with linear storage and no pair matrix.

    Parameters
    ----------
    xp : module
        CuPy on device. NumPy can exercise the same algorithm in offline parity tests.
    codes : int64 array
        Score ranks in conditioning order.
    flags : int64 array
        Observed events, zero for censoring.
    weights : array
        Nonnegative subject weights.
    ends : array
        Exclusive tie block boundaries.
    levels : int
        Number of distinct ranks.
    signed : int
        One selects Somers' D, zero selects the survival C-index.
    """
    n = len(codes)
    if n*(levels+1) >= 2**63:
        raise OverflowError("Too many ranks for 64-bit CUDA keys.")
    # Place censors first in each block. All tied events use the same prefix.
    block = np.searchsorted(ends, np.arange(n), side="right")
    order = np.argsort(2*block+flags, kind="stable")
    f = flags[order]
    cut = ends-np.add.reduceat(f,np.r_[0,ends[:-1]])
    limit = xp.asarray(cut[block[order]])
    rank = xp.asarray(codes[order])
    w = xp.asarray(weights[order])
    index = xp.arange(n, dtype=xp.int64)
    total = xp.concatenate((xp.zeros(1),xp.cumsum(w)))[limit]
    wins = xp.zeros(n)
    # Each smaller rank belongs to exactly one left sibling of the current rank.
    for bit in range(max(1, (int(levels)-1).bit_length())):
        bucket = rank >> bit
        keys = bucket*(n+1)+index
        perm = xp.argsort(keys)
        ordered = keys[perm]
        prefix = xp.concatenate((xp.zeros(1), xp.cumsum(w[perm])))
        if bit == 0:
            start = rank*(n+1)
            wins += .5*(prefix[xp.searchsorted(ordered, start+limit)] -
                        prefix[xp.searchsorted(ordered, start)])
        start = (bucket-1)*(n+1)
        mass = prefix[xp.searchsorted(ordered, start+limit)]-prefix[xp.searchsorted(ordered, start)]
        wins += xp.where(bucket & 1, mass, 0.)
    event_weight = w*xp.asarray(f)
    den = xp.sum(event_weight*total)
    num = xp.sum(event_weight*(2*wins-total if signed else wins))
    return xp.where(den > 0, num/xp.where(den > 0,den,1.), xp.nan).reshape(1)


def _calculate(xp, name, args):
    """Apply CUDA-compatible array operations with one host transfer per input and output.

    Parameters
    ----------
    xp : module
        Array namespace with CUDA or compatible CPU primitives.
    name : str
        Numerical kernel identifier.
    args : tuple
        Normalized host arrays and scalars. Random draws have already been fixed on the CPU.
    """
    if name == "rank":
        return _rank(xp, *args)
    a = [xp.asarray(v) if isinstance(v,np.ndarray) else v for v in args]
    if name == "matmul":
        return xp.matmul(*a)
    if name == "paths":
        noise, scale, drift, spot = a
        increments = noise*scale[:,None]+drift[:,None]
        return xp.vstack((xp.full(noise.shape[1],spot), spot*xp.exp(xp.cumsum(increments,axis=0))))
    if name == "gather":
        return a[1][a[0]].sum(axis=1)
    if name == "contrast":
        rows, ends, sd = a
        return xp.max(xp.abs(xp.cumsum(rows,axis=1)[:,ends-1])/sd,axis=1)
    if name == "step":
        carry, vol, brownian, jumps, dt = a
        return carry-.5*vol*vol*dt+vol*brownian+jumps
    if name == "ewma":
        values, decay = a
        # Compose affine transforms by doubling the prefix length.
        result = (1.-decay)*values
        result[0] = values[0]
        offset, multiplier = 1, decay
        while offset < len(result):
            result[offset:] = result[offset:]+multiplier*result[:-offset]
            offset *= 2
            multiplier *= multiplier
        return result
    raise ValueError(f"Unknown CUDA kernel {name}.")


def execute(name, args):
    """Return a synchronized NumPy result from the active CUDA device.

    Parameters
    ----------
    name : str
        Supported numerical operation.
    args : tuple
        Host arguments already checked by the kernel layer.
    """
    import cupy
    return cupy.asnumpy(_calculate(cupy,name,args))
