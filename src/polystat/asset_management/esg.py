"""Portfolio-level ESG constraints and issuer-level scenario contributions."""
from ..acceleration.kernels import product as _product
from ..acceleration.runtime import accelerated
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from .portfolio import _align


def stress_portfolio(weights, stress):
    """Instantaneous equity stress. Issuer contributions sum to the portfolio return.

    Parameters
    ----------
    weights : array-like
        Capital fractions in asset order, matched by label when supplied as a Series.
    stress : ClimateStress
        Issuer-level shocks and scenario metadata, aligned by issuer identifier.

    Returns
    -------
    pandas.DataFrame
        Weight, stressed return and signed contribution for each issuer. Sum contribution to obtain
        the portfolio return.
    """
    if not isinstance(weights, pd.Series) or weights.empty:
        raise ValueError("Provide a nonempty Series of weights by issuer.")
    w = _align(weights, weights.index)
    ret = stress.align(weights.index).spot_multiplier - 1
    return pd.DataFrame({"weight": w, "return": ret, "contribution": w*ret})


@accelerated
def optimize_esg(portfolio, intensity, *, carbon_budget, scores=None, min_esg=None,
                 excluded=None, max_weight=1., target_return=None, benchmark=None):
    """Long-only minimum variance (or minimum tracking variance to a benchmark).

    All issuer inputs must be fully covered labelled Series. Carbon budget is a
    weighted intensity ceiling, not a financed-emissions target. Return Allocation.

    Parameters
    ----------
    portfolio : Portfolio
        Estimated investment universe supplying expected returns and covariance.
    intensity : array-like
        Carbon intensity per asset in the same units as the budget.
    carbon_budget : float
        Maximum weighted portfolio carbon intensity.
    scores : array-like, optional
        Model outputs in the order of the corresponding observations.
    min_esg : float, optional
        Lower bound on the weighted portfolio score.
    excluded : sequence, optional
        Asset labels whose weights must be zero.
    max_weight : float, default=1.0
        Largest capital fraction allowed for one asset.
    target_return : float, optional
        Minimum annual expected return expressed as a decimal.
    benchmark : array-like, optional
        Reference asset weights used to minimize active rather than absolute variance.

    Returns
    -------
    Allocation
        Feasible weights and annual risk statistics for the constrained universe.
    """
    names = portfolio.mu.index
    n = len(names)

    def vector(v, high=None):
        """Align an asset-level constraint vector to portfolio labels before optimization.

        Parameters
        ----------
        v : array-like
            Values to reorder to match the investment universe.
        high : float, optional
            Upper admissible component value.
        """
        if (not isinstance(v, pd.Series) or not v.index.is_unique or set(v.index) != set(names)
                or v.isna().any()):
            raise ValueError("Require complete ESG data with matching issuer labels.")
        x = v.reindex(names).to_numpy(float)
        if not np.isfinite(x).all() or (x < 0).any() or (high is not None and (x > high).any()):
            raise ValueError("Invalid ESG data.")
        return x

    if (not np.isfinite(carbon_budget) or carbon_budget < 0 or not 0 < max_weight <= 1
            or (scores is None) != (min_esg is None)):
        raise ValueError("Check carbon ceiling, maximum weight and paired score/floor.")
    rows, rhs = [vector(intensity)], [carbon_budget]
    if scores is not None:
        if not 0 <= min_esg <= 100:
            raise ValueError("ESG floor must lie in [0,100].")
        rows.append(-vector(scores, 100))
        rhs.append(-min_esg)
    if target_return is not None:
        if not np.isfinite(target_return):
            raise ValueError("Invalid target return.")
        rows.append(-portfolio.mu.to_numpy())
        rhs.append(-target_return)
    blocked = np.zeros(n) if excluded is None else vector(excluded, 1)
    if not np.isin(blocked, [0, 1]).all():
        raise ValueError("Exclusions must be boolean.")
    bounds = [(0., 0. if flag else max_weight) for flag in blocked]
    A, b = np.asarray(rows), np.asarray(rhs)
    scale = np.maximum(1., np.abs(A).max(axis=1))
    A, b = A/scale[:, None], b/scale
    solution = linprog(np.zeros(n), A_ub=A, b_ub=b, A_eq=np.ones((1, n)), b_eq=[1.],
                       bounds=bounds, method="highs")
    if not solution.success:
        raise ValueError("No feasible portfolio for the requested ESG and financial constraints.")
    ref = np.zeros(n) if benchmark is None else _align(benchmark, names)
    cov = portfolio.cov.to_numpy()
    cov = cov / max(np.abs(cov).max(), 1e-12)
    constraints = [dict(type="eq", fun=lambda w: w.sum()-1, jac=lambda w: np.ones(n)),
                   dict(type="ineq", fun=lambda w: b-_product(A, w), jac=lambda w: -A)]
    fit = minimize(lambda w: _product(_product(w-ref, cov), w-ref), solution.x,
                   jac=lambda w: _product(2*cov, w-ref), method="SLSQP",
                   bounds=bounds, constraints=constraints, options={"ftol": 1e-12, "maxiter": 1000})
    if (not fit.success or not np.isfinite(fit.x).all() or (_product(A, fit.x) > b+1e-9).any()
            or (fit.x < -1e-9).any() or (fit.x > (1-blocked)*max_weight+1e-9).any()):
        raise RuntimeError(f"ESG optimization failed. {fit.message}")
    return portfolio.evaluate(fit.x)
