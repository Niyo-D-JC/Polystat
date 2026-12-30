"""Cross-asset stress transmission, financial statements and reverse stress testing."""
from .progress import track
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .common import DEFAULT_RANDOM_STATE
from .credit import stress_credit, irb_rwa
from .data import as_frame
from .esg import ClimateStress
from .market import stress_market


def factor_scenarios(mean, covariance, *, draws=5000, df=None, random_state=DEFAULT_RANDOM_STATE):
    """Correlated Gaussian or scaled multivariate Student shocks with target covariance."""
    mu = pd.Series(mean, dtype=float)
    if (not mu.index.is_unique or mu.empty or not np.isfinite(mu).all()
            or not isinstance(draws, int) or draws < 2 or df is not None and (not np.isfinite(df) or df <= 2)):
        raise ValueError("Check scenario dimensions and tail degrees of freedom.")
    if isinstance(covariance, pd.DataFrame):
        if (set(mu.index) != set(covariance.columns) or set(mu.index) != set(covariance.index)
                or not covariance.index.is_unique or not covariance.columns.is_unique):
            raise ValueError("Covariance labels must match factor names.")
        covariance = covariance.loc[mu.index, mu.index]
    cov = np.asarray(covariance, float)
    if (cov.shape != (len(mu), len(mu)) or not np.isfinite(cov).all()
            or not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov).min() < -1e-12):
        raise ValueError("Invalid covariance matrix.")
    gen = np.random.default_rng(random_state)
    z = gen.multivariate_normal(np.zeros(len(mu)), cov, size=draws, check_valid="raise")
    if df is not None:
        z *= np.sqrt((df-2)/gen.chisquare(df, size=draws))[:, None]
    return pd.DataFrame(z+mu.to_numpy(), columns=mu.index)


def stress_losses(scenarios, losses, *, confidence=.975):
    """Revalue historical or simulated factors in one vectorized user function.

    Positive column values are losses in the same currency. Tail contributions
    use fractional mass at the empirical threshold, including all boundary ties.
    """
    s = as_frame(scenarios)
    values = losses(s.copy())
    if (not 0 < confidence < 1 or not isinstance(values, pd.DataFrame) or values.empty
            or not values.index.equals(s.index) or not values.columns.is_unique
            or not np.isfinite(values.to_numpy(float)).all()):
        raise ValueError("Return aligned finite loss components.")
    total = values.sum(axis=1)
    count = len(total)*(1-confidence)
    threshold = np.sort(total)[max(0, int(np.ceil(confidence*len(total)))-1)]
    tail = (total > threshold).astype(float)
    boundary = total == threshold
    tail[boundary] = np.clip((count-tail.sum())/boundary.sum(), 0, 1)
    contribution = values.mul(tail, axis=0).sum()/tail.sum()
    return dict(losses=values, total=total, var=float(threshold), expected_shortfall=float(contribution.sum()),
                contributions=contribution, tail_weights=tail/tail.sum())


def reverse_stress(loss, threshold, *, lower=0., upper=1., grid=101, tolerance=1e-7):
    """First upward breach along a scalar severity path, bracketed on a grid."""
    if (not np.isfinite([lower, upper, threshold, tolerance]).all() or lower >= upper
            or not isinstance(grid, int) or grid < 2 or tolerance <= 0):
        raise ValueError("Invalid search.")
    def difference(x):
        """Return the signed distance from the reverse-stress target at shock magnitude x."""
        y = float(loss(x))
        if not np.isfinite(y):
            raise ValueError("Non-finite stress response.")
        return y-threshold
    path = np.linspace(lower, upper, grid)
    prev = path[0]
    for point in path:
        if difference(point) >= 0:
            # Bisection also handles a discontinuity such as a stage migration.
            while point-prev > tolerance:
                mid = (point+prev)/2
                if mid == point or mid == prev:
                    break
                if difference(mid) >= 0:
                    point = mid
                else:
                    prev = mid
            return dict(breached=True, severity=float(point), loss=difference(point)+threshold)
        prev = point
    return dict(breached=False, severity=np.nan, loss=np.nan)


def contagion(shocks, transmission):
    """Linear propagation with explicit receiver rows, origin columns and stable feedback."""
    x = pd.Series(shocks, dtype=float)
    if (not isinstance(transmission, pd.DataFrame) or not x.index.is_unique or x.empty
            or set(x.index) != set(transmission.index) or set(x.index) != set(transmission.columns)
            or not transmission.index.is_unique or not transmission.columns.is_unique):
        raise ValueError("Network identifiers must match.")
    matrix = transmission.loc[x.index, x.index].to_numpy(float)
    if (not np.isfinite(x).all() or not np.isfinite(matrix).all() or (matrix < 0).any()
            or np.max(np.abs(np.linalg.eigvals(matrix))) >= 1):
        raise ValueError("Require a finite, nonnegative, stable transmission matrix.")
    full = np.linalg.solve(np.eye(len(x))-matrix, x)
    return pd.DataFrame(dict(direct=x, indirect=full-x, total=full))


def climate_accounts(accounts, stress, *, issuer_col, ebitda_col, interest_col, debt_col,
                     pd_col, coverage_beta, leverage_beta=0., minimum_ebitda=1.,
                     energy_cost_col=None, stranded_charge_col=None, network=None):
    """Derive a replacement PD shift from interest coverage and net leverage changes.

    Baseline EBITDA and interest are annual. Additional energy costs affect EBITDA.
    Exceptional write-downs affect the equity bridge only. Supply the leverage floor
    in the same currency as EBITDA. No duplicate additive PD shift.
    """
    d = as_frame(accounts).set_index(issuer_col, verify_integrity=True)
    effects = stress.align(d.index).copy()
    if not np.isfinite([coverage_beta, leverage_beta, minimum_ebitda]).all() or minimum_ebitda <= 0:
        raise ValueError("Invalid financial coefficients or leverage denominator floor.")
    def field(c):
        """Read one account-level scenario field in portfolio row order."""
        return d[c].astype(float) if c is not None else pd.Series(0., index=d.index)
    ebitda, interest, debt, pd0, energy, impairment = map(field, (ebitda_col, interest_col, debt_col, pd_col,
                                                                energy_cost_col, stranded_charge_col))
    if (not np.isfinite([ebitda, interest, debt, pd0, energy, impairment]).all() or (debt < 0).any()
            or (interest <= 0).any() or (impairment < 0).any() or not pd0.between(0, 1).all()):
        raise ValueError("Check annual accounts, gross debt, positive interest, PD and impairment.")
    costs = effects.net_cost + energy
    direct = costs.copy()
    if network is not None:
        costs = contagion(costs, network).total
    remaining = ebitda-costs
    coverage, stressed_coverage = ebitda/interest, remaining/interest
    leverage, stressed_leverage = debt/ebitda.clip(lower=minimum_ebitda), debt/remaining.clip(lower=minimum_ebitda)
    shift = coverage_beta*(coverage-stressed_coverage) + leverage_beta*(stressed_leverage-leverage)
    if not np.isfinite(shift).all():
        raise ValueError("Non-finite account transmission.")
    effects["pd_logit_shift"] = shift
    bridge = pd.DataFrame(dict(ebitda=ebitda, cost=direct, indirect=costs-direct, stressed_ebitda=remaining,
        coverage=coverage, stressed_coverage=stressed_coverage, leverage=leverage,
        stressed_leverage=stressed_leverage, floor_used=np.minimum(ebitda, remaining) < minimum_ebitda,
        pretax_equity_change=-costs-impairment, base_pd=pd0, stressed_pd=expit(logit(pd0)+shift)))
    return ClimateStress(stress.name, stress.horizon_year, stress.source, effects), bridge


@dataclass
class StressResult:
    """Group stress valuations and diagnostics for comparison with the reference book."""
    summary: pd.DataFrame
    detail: dict


def stress_book(stresses, *, credit=None, issuer_col=None, equity=None, pricers=None,
                capital=None, probabilities=None):
    """Run one or several dated snapshots. Never add RWA to P&L.

    Equity is a Series of current position values. Each pricer returns signed
    position values 'base' and 'stressed', including quantities. Credit uses
    direct EAD. Optional IRB sensitivities require separately specified inputs.
    """
    stresses = list(stresses)
    if not stresses or (credit is None and equity is None and not pricers):
        raise ValueError("Require scenarios and positions.")
    details, rows = {}, []
    if credit is not None:
        credit = as_frame(credit)
    if capital is not None and credit is None:
        raise ValueError("Capital sensitivity requires credit data.")
    for stress in stresses:
        key = (stress.name, stress.horizon_year)
        if key in details:
            raise ValueError("Duplicate scenario and year.")
        parts = {}
        row = dict(scenario=key[0], year=key[1], source=stress.source)
        if credit is not None:
            c = stress_credit(credit, stress, issuer_col=issuer_col)
            parts["credit"] = c
            row["delta_el"] = c.delta_el.sum()
            if capital is not None:
                def rwa(frame):
                    """Calculate risk-weighted assets under the chosen capital assumptions for one
                    scenario frame.
                    """
                    return irb_rwa(frame.pd, frame.lgd, frame.ead, **capital).rwa.sum()
                row["delta_rwa"] = rwa(c)-rwa(credit)
        if equity is not None:
            m = stress_market(equity, stress)
            parts["equity"] = m
            row["equity_loss"] = (m.price-m.stressed_price).sum()
        if pricers:
            p = pd.DataFrame({name: fn(stress) for name, fn in pricers.items()}).T
            if not np.isfinite(p[["base", "stressed"]].to_numpy(float)).all():
                raise ValueError("Non-finite valuation.")
            parts["instruments"] = p
            row["instrument_loss"] = (p.base-p.stressed).sum()
        row["combined_loss"] = sum(row.get(k, 0.) for k in ("delta_el", "equity_loss", "instrument_loss"))
        details[key] = parts
        rows.append(row)
    result = pd.DataFrame(rows)
    if probabilities is not None:
        weights = pd.Series(probabilities, dtype=float)
        if (not weights.index.is_unique or set(weights.index) != set(result.scenario)
                or not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError("Check scenario probabilities.")
        result["weight"] = result.scenario.map(weights)
        if not np.allclose(result.groupby("year").weight.sum(), 1., atol=1e-10, rtol=0):
            raise ValueError("Require weights summing to one at each horizon.")
        result["weighted_loss"] = result.combined_loss * result.weight
    return StressResult(result, details)


def climate_paths(issuers, scenarios, *, scenario_col, year_col, source_col, price_col,
                  join_cols=(), **kwargs):
    """Join dated, versioned external price trajectories to issuer assumptions.

    Map local scenario input fields through join_cols (e.g. country and sector).
    Any other non-key scenario columns become available as cost or sensitivity inputs.
    """
    from .esg import climate_stress
    firms, paths = as_frame(issuers), as_frame(scenarios)
    keys = list(join_cols)
    roles = [scenario_col, year_col, source_col, price_col, *keys]
    if (len(set(roles)) != len(roles) or paths[roles].isna().any().any()
            or paths.duplicated([scenario_col, year_col, *keys]).any() or firms[keys].isna().any().any()
            or set(firms).intersection(set(paths)-set(keys))):
        raise ValueError("Require distinct scenario fields, complete keys and one row per scenario/year/key.")
    result = []
    for (name, year), frame in track(paths.groupby([scenario_col, year_col], sort=True, observed=True), "Scénarios et dates"):
        if frame[source_col].nunique() != 1 or not str(year).isdigit():
            raise ValueError("Supply one version and an integer year per scenario horizon.")
        current = (firms.merge(frame, on=keys, how="left", validate="many_to_one") if keys
                   else firms.merge(frame, how="cross"))
        if current[price_col].isna().any():
            raise ValueError("Incomplete price trajectory for issuer geography/sector.")
        result.append(climate_stress(current, name=str(name), horizon_year=int(year),
            source=str(frame[source_col].iloc[0]), carbon_price=price_col, **kwargs))
    return result
