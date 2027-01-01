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
    """Correlated Gaussian or scaled multivariate Student shocks with target covariance.

    Parameters
    ----------
    mean : array-like
        Expected factor movements in scenario-factor order.
    covariance : 2D array-like
        Target covariance matrix of the factor changes.
    draws : int, default=5000
        Number of joint economic scenarios to simulate.
    df : float, optional
        Degrees of freedom of the Student law. Omit to use a multivariate normal distribution.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    pandas.DataFrame
        Simulated joint factor movements, with one scenario per row and one named factor per column.
    """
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

    Parameters
    ----------
    scenarios : pandas.DataFrame
        Simulated risk-factor changes, one row per joint realization.
    losses : callable
        Revalue all scenario rows and return loss columns in the same currency, with positive values
        representing losses.
    confidence : float, default=0.975
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.

    Returns
    -------
    dict
        Position and aggregate losses, loss quantile, expected shortfall and tail contributions on
        the same currency basis.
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
    """First upward breach along a scalar severity path, bracketed on a grid.

    Parameters
    ----------
    loss : callable
        Function returning the loss at a proposed stress magnitude.
    threshold : float
        Target loss in the same currency or units as the loss function.
    lower : float, default=0.0
        Endpoints of the search interval for the stress parameter.
    upper : float, default=1.0
        Endpoints of the search interval for the stress parameter.
    grid : int, default=101
        Number of trial stress levels used to bracket a threshold crossing.
    tolerance : float, default=1e-07
        Largest absolute discrepancy accepted on the original measurement scale.

    Returns
    -------
    dict
        Breach flag, stress severity and associated loss. A missing severity indicates no crossing
        found in the search interval.
    """
    if (not np.isfinite([lower, upper, threshold, tolerance]).all() or lower >= upper
            or not isinstance(grid, int) or grid < 2 or tolerance <= 0):
        raise ValueError("Invalid search.")
    def difference(x):
        """Return the signed distance from the reverse-stress target at shock magnitude x.

        Parameters
        ----------
        x : float
            Candidate stress magnitude.
        """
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
    """Linear propagation with explicit receiver rows, origin columns and stable feedback.

    Parameters
    ----------
    shocks : array-like
        First-round losses by entity in network order.
    transmission : 2D array-like
        Cross-entity coefficients transmitting shocks through the network.

    Returns
    -------
    pandas.DataFrame
        Direct, indirect and total impact by entity under the supplied propagation coefficients.
    """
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

    Parameters
    ----------
    accounts : pandas.DataFrame
        Annual issuer financial statements before climate shocks.
    stress : ClimateStress
        Issuer-level shocks and scenario metadata, aligned by issuer identifier.
    issuer_col : str
        Key matching each position to an issuer in the scenario.
    ebitda_col : str
        Operating earnings before interest, tax, depreciation and amortization.
    interest_col : str
        Annual interest expense in the same currency as earnings.
    debt_col : str
        Debt amount used to measure financial leverage.
    pd_col : str
        Default probability expressed as a fraction, with horizon matching the analysis.
    coverage_beta : float
        Log-odds sensitivities to coverage and leverage changes respectively.
    leverage_beta : float, default=0.0
        Log-odds sensitivities to coverage and leverage changes respectively.
    minimum_ebitda : float, default=1.0
        Positive denominator floor for leverage, expressed in earnings currency.
    energy_cost_col : str, optional
        Incremental energy expense deducted from operating earnings.
    stranded_charge_col : str, optional
        Exceptional asset impairment reflected in the equity adjustment.
    network : 2D array-like, optional
        Optional transmission matrix linking issuer shocks.

    Returns
    -------
    tuple
        Updated issuer stress and financial diagnostics underlying the replacement credit-risk
        shift.
    """
    d = as_frame(accounts).set_index(issuer_col, verify_integrity=True)
    effects = stress.align(d.index).copy()
    if not np.isfinite([coverage_beta, leverage_beta, minimum_ebitda]).all() or minimum_ebitda <= 0:
        raise ValueError("Invalid financial coefficients or leverage denominator floor.")
    def field(c):
        """Read one account-level scenario field in portfolio row order.

        Parameters
        ----------
        c : str
            Financial amount to extract from the issuer accounts.
        """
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
    """Group stress valuations and diagnostics for comparison with the reference book.

    Attributes
    ----------
    summary : pandas.DataFrame
        Aggregate results across observations.
    detail : dict
        Row-level contributions underlying the aggregate results.
    """
    summary: pd.DataFrame
    detail: dict


def stress_book(stresses, *, credit=None, issuer_col=None, equity=None, pricers=None,
                capital=None, probabilities=None):
    """Run one or several dated snapshots. Never add RWA to P&L.

    Equity is a Series of current position values. Each pricer returns signed
    position values 'base' and 'stressed', including quantities. Credit uses
    direct EAD. Optional IRB sensitivities require separately specified inputs.

    Parameters
    ----------
    stresses : sequence
        ClimateStress snapshots to evaluate independently.
    credit : pandas.DataFrame, optional
        Facility balances, issuer keys and baseline PD, LGD and EAD.
    issuer_col : str, optional
        Key matching each position to an issuer in the scenario.
    equity : pandas.Series, optional
        Current monetary equity positions indexed by issuer.
    pricers : mapping, optional
        Named functions returning signed base and stressed position values.
    capital : mapping, optional
        Additional assumptions for an internal-model RWA sensitivity.
    probabilities : mapping, optional
        Weights for aggregating scenario losses across the specified scenarios.

    Returns
    -------
    StressResult
        Scenario totals and component attribution. Keep changes in capital requirements separate
        from realized or projected losses.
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

                    Parameters
                    ----------
                    frame : pandas.DataFrame
                        Rows under analysis, indexed in observation order.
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

    Parameters
    ----------
    issuers : pandas.DataFrame
        Baseline issuer data to combine with scenario assumptions.
    scenarios : pandas.DataFrame
        Scenario assumptions keyed by issuer grouping fields, year and scenario name.
    scenario_col : str
        Scenario identifier linking paths and assumptions.
    year_col : str
        Calendar year identifying the scenario horizon.
    source_col : str
        Data provenance identifying the scenario or hazard provider.
    price_col : str
        Scenario carbon price per tonne of covered emissions.
    join_cols : sequence of str, default=()
        Common keys linking scenario levels to issuer records.
    **kwargs : dict
        Named arguments forwarded to the underlying operation.

    Returns
    -------
    list
        Dated issuer stress snapshots for the matched scenarios and horizons.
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
