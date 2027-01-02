"""Array loops shared with Numba. No allocation proportional to the number of subject pairs."""
import math
import numpy as np


def rank(codes, flags, weights, ends, levels, signed, out):
    """Accumulate comparable pair masses with a Fenwick tree over dense score ranks.

    Parameters
    ----------
    codes : int64 array
        Zero-based score codes in increasing outcome or decreasing follow-up order.
    flags : int64 array
        Events are one. Same-time censoring enters the comparison pool before events.
    weights : float64 array
        Nonnegative subject weights in sorted order.
    ends : int64 array
        Exclusive boundaries of consecutive blocks of equal conditioning values.
    levels : int
        Number of distinct scores.
    signed : int
        One computes Somers' D, zero computes concordance with half credit for ties.
    out : float64 array
        One output value, NaN when comparable mass is zero.
    """
    tree = [0.]*(levels+1)
    mass = [0.]*levels
    total = numerator = denominator = 0.
    left = 0
    for end in ends:
        for phase in range(2):
            if phase == 1:
                for i in range(left, end):
                    if flags[i]:
                        k = codes[i]
                        less = 0.
                        while k:
                            less += tree[k]
                            k -= k & -k
                        wins = less + 0.5*mass[codes[i]]
                        numerator += weights[i]*(2.*wins-total if signed else wins)
                        denominator += weights[i]*total
            for i in range(left, end):
                if flags[i] == phase:
                    k = codes[i]+1
                    mass[k-1] += weights[i]
                    total += weights[i]
                    while k <= levels:
                        tree[k] += weights[i]
                        k += k & -k
        left = end
    out[0] = numerator/denominator if denominator > 0 else np.nan


def matmul(a, b, out):
    """Multiply dense row-major matrices, retaining increasing inner-index order.

    Parameters
    ----------
    a : 2D array
        Left row block.
    b : 2D array
        Right factor shared by all row blocks.
    out : 2D array
        Dense matrix of pairwise row by column products.
    """
    out.fill(0.)
    for i in range(a.shape[0]):
        for k in range(a.shape[1]):
            for j in range(b.shape[1]):
                out[i, j] += a[i, k]*b[k, j]


def paths(noise, scale, drift, spot, out):
    """Fuse the scaled log increments, cumulative sum and exponentiation of GBM paths.

    Parameters
    ----------
    noise : 2D array
        Unit Gaussian draws, one row per time step.
    scale : array
        Volatility multiplied by the square root of each year fraction.
    drift : array
        Expected log return per interval.
    spot : float
        Initial price, identical across trajectories.
    out : 2D array
        Spot row followed by simulated future levels.
    """
    state = np.zeros(noise.shape[1])
    out[0, :] = spot
    for i in range(noise.shape[0]):
        for j in range(noise.shape[1]):
            state[j] += noise[i,j]*scale[i]+drift[i]
            out[i+1,j] = spot*math.exp(state[j])


def gather(indices, values, out):
    """Sum sampled values directly without a second matrix of gathered observations.

    Parameters
    ----------
    indices : 2D int64 array
        Each row lists the sampled positions for one bootstrap draw.
    values : array
        Population of possible values.
    out : array
        Sum per draw, with multiplicity.
    """
    for i in range(len(indices)):
        total = 0.
        for j in range(indices.shape[1]):
            total += values[indices[i,j]]
        out[i] = total


def contrast(rows, ends, sd, out):
    """Find the largest standardized absolute prefix contrast per permutation.

    Parameters
    ----------
    rows : 2D array
        Independent permutations of centered observations.
    ends : int64 array
        Admissible left-bin sizes, sorted and positive.
    sd : array
        Positive null standard deviation for each candidate split.
    out : array
        Maximum statistics in permutation order.
    """
    for i in range(len(rows)):
        total = best = 0.
        left = 0
        for j in range(len(ends)):
            for k in range(left, ends[j]):
                total += rows[i,k]
            left = ends[j]
            best = max(best, abs(total)/sd[j])
        out[i] = best


def step(carry, vol, brownian, jumps, dt, out):
    """Compute one vector of log-price increments for equity and rate scenarios.

    Parameters
    ----------
    carry : array
        Integrated risk-free rate less integrated dividend yield for each path.
    vol : array
        Local instantaneous volatility in annualized units.
    brownian : array
        Brownian increments including the square root of elapsed time.
    jumps : array
        Compensated jump returns, zero for purely diffusive paths.
    dt : float
        Time step in years.
    out : array
        Simulated log returns, one per path.
    """
    for i in range(len(vol)):
        out[i] = carry[i]-.5*vol[i]*vol[i]*dt+vol[i]*brownian[i]+jumps[i]


def ewma(values, decay, out):
    """Filter squared innovations with an exponentially weighted recurrence.

    Parameters
    ----------
    values : array
        Nonempty chronological sequence of squared innovations.
    decay : float
        Fraction of the previous conditional variance retained each step.
    out : array
        Updated variance including the current observation, before forecasting lag.
    """
    out[0] = values[0]
    for i in range(1,len(values)):
        out[i] = decay*out[i-1]+(1.-decay)*values[i]
