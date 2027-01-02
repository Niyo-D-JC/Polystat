"""Incremental, issuer-level stress transmission. No implicit calibration."""
from ..acceleration.kernels import product as _product
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from .data import _fields, _numeric


def damage_curve(intensity, knots, fractions):
    """Piecewise linear vulnerability curve. Refuse extrapolation beyond known intensities.

    Parameters
    ----------
    intensity : float or array-like
        Physical severity of each event in the same units as the curve knots.
    knots : array-like
        Increasing intensity levels defining the interpolation grid.
    fractions : array-like
        Damage ratios in [0, 1] corresponding to the knots.

    Returns
    -------
    float or array-like
        Fraction of asset value damaged at each requested physical intensity.
    """
    x, y, z = (np.asarray(a, float) for a in (knots, fractions, intensity))
    if (x.ndim != 1 or len(x) < 2 or x.shape != y.shape or not np.isfinite([x, y]).all()
            or (np.diff(x) <= 0).any() or (np.diff(y) < 0).any() or y[0] < 0 or y[-1] > 1
            or not np.isfinite(z).all() or (z < x[0]).any() or (z > x[-1]).any()):
        raise ValueError("Provide increasing knots, monotone damage fractions and in-domain intensities.")
    result = np.interp(z, x, y)
    if isinstance(intensity, pd.Series):
        return pd.Series(result, index=intensity.index, name="damage")
    return result


def physical_risk(data, *, id_col, site_col, hazard_col, value_col, probability_col, damage_col,
                  adaptation_col=None, insured_col=None, deductible_col=None, limit_col=None):
    """Annual expected damage by site and peril, net of adaptation and insurance.

    One annual event per site/peril, fixed conditional damage. Use separate rows
    only for additive losses. The policy cap applies to the payout per event.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    id_col : str
        Unique observation or entity key used to align records across tables.
    site_col : str
        Physical location identifier linking assets to hazard observations.
    hazard_col : str
        Hazard type selecting the applicable vulnerability curve.
    value_col : str
        Value at risk in monetary units before the shock.
    probability_col : str
        Annual occurrence or exceedance probability, expressed as a fraction.
    damage_col : str
        Fraction of asset value destroyed by the event before mitigation.
    adaptation_col : str, optional
        Fraction of damage avoided through protective measures.
    insured_col : str, optional
        Share of eligible loss covered by insurance.
    deductible_col : str, optional
        Uninsured first-loss amount in the asset currency.
    limit_col : str, optional
        Upper bound on insurance compensation in currency units.

    Returns
    -------
    pandas.DataFrame
        Physical loss, mitigation and insurance amounts by exposure under the specified hazard
        assumptions.
    """
    optional = [adaptation_col, insured_col, deductible_col, limit_col]
    keys = [id_col, site_col, hazard_col]
    _fields(data, [*keys, value_col, probability_col, damage_col,
                   *(k for k in optional if k is not None)])
    if (data[keys].isna().any().any() or data.duplicated(keys).any()
            or (insured_col is None and (limit_col is not None or deductible_col is not None))):
        raise ValueError("Require unique site/peril records and explicit insurance shares for policies.")
    def amount(key, default=0., high=None):
        """Resolve a physical-risk input or its default and check nonnegative values against the
        permitted maximum.

        Parameters
        ----------
        key : str
            Source field to read and validate.
        default : float, default=0.0
            Fallback value for an omitted optional input.
        high : float, optional
            Largest allowed observation on the original scale.
        """
        return default if key is None else _numeric(data[key], low=0, high=high)

    prob = amount(probability_col, high=1)
    gross = amount(value_col) * amount(damage_col, high=1)
    mitigated = gross * (1 - amount(adaptation_col, high=1))
    payout = np.minimum((mitigated - amount(deductible_col)).clip(lower=0)
                        * amount(insured_col, high=1), amount(limit_col, np.inf))
    out = pd.DataFrame(dict(issuer=data[id_col], site=data[site_col], hazard=data[hazard_col],
                            probability=prob, event_loss=gross, mitigated=mitigated, payout=payout,
                            gross_aal=prob*gross, avoided_aal=prob*(gross-mitigated),
                            insured_aal=prob*payout, net_aal=prob*(mitigated-payout)))
    return out


def exceedance_aal(probabilities, losses):
    """Integrate an annual loss exceedance curve, with both tails supplied explicitly.

    Use annual aggregate loss quantiles, ordered by increasing exceedance
    probability from zero to one. Piecewise linear interpolation between knots.

    Parameters
    ----------
    probabilities : array-like
        Annual exceedance probabilities paired with the loss levels.
    losses : array-like
        Monetary losses at the corresponding return periods.

    Returns
    -------
    float
        Expected annual loss from the area under the loss-exceedance curve, in monetary units per
        year.
    """
    if (isinstance(probabilities, pd.Series) and isinstance(losses, pd.Series)
            and not probabilities.index.equals(losses.index)):
        raise ValueError("Exceedance probability and loss indices must match.")
    p, loss = np.asarray(probabilities, float), np.asarray(losses, float)
    if (p.ndim != 1 or p.shape != loss.shape or len(p) < 2 or not np.isfinite([p, loss]).all()
            or p[0] != 0 or p[-1] != 1 or (np.diff(p) <= 0).any()
            or (loss < 0).any() or (np.diff(loss) > 0).any()):
        raise ValueError("Cover [0,1] with increasing probabilities and nonincreasing losses.")
    return float(_product(np.diff(p), (loss[1:] + loss[:-1]) / 2))


@dataclass(frozen=True)
class ClimateSensitivity:
    """Response per unit incremental cost / revenue. Each input is a number or a column name.

    Positive sensitivities imply deterioration for positive net costs. Default zero
    means that the channel is switched off. Spread sensitivity is in basis points.

    Attributes
    ----------
    pd_log_odds : float | str, default=0.0
        Increase in default log odds per unit of incremental cost divided by revenue.
    lgd : float | str, default=0.0
        Additive increase in the corresponding decimal risk parameter per unit cost ratio.
    ccf : float | str, default=0.0
        Additive increase in the corresponding decimal risk parameter per unit cost ratio.
    log_ead : float | str, default=0.0
        Change in log exposure per unit cost ratio.
    log_recovery : float | str, default=0.0
        Sensitivity of the reduction in log recoveries to the incremental cost ratio.
    log_spot : float | str, default=0.0
        Sensitivity of the reduction in log equity value to the incremental cost ratio.
    spread_bps : float | str, default=0.0
        Credit-spread widening in basis points per unit cost ratio.
    volatility : float | str, default=0.0
        Additive annual volatility shift in decimal units per unit cost ratio.
    """
    pd_log_odds: float | str = 0.
    lgd: float | str = 0.
    ccf: float | str = 0.
    log_ead: float | str = 0.
    log_recovery: float | str = 0.
    log_spot: float | str = 0.
    spread_bps: float | str = 0.
    volatility: float | str = 0.


@dataclass
class ClimateStress:
    """Hold exposure-level climate shocks and aggregated impacts for reuse by risk and valuation
    modules.

    Attributes
    ----------
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    horizon_year : int
        Calendar year to which the shock applies.
    source : str
        Scenario origin, version or assumption identifier retained for traceability.
    effects : pandas.DataFrame
        Annual cost ratios and translated credit and market shocks indexed by issuer.
    """
    name: str
    horizon_year: int
    source: str
    effects: pd.DataFrame

    def align(self, issuers):
        """One-to-many join preserving position order. Never fill gaps with zero shocks.

        Parameters
        ----------
        issuers : array-like
            Issuer keys in the exact row order required by the receiving portfolio.

        Returns
        -------
        pandas.DataFrame
            Issuer effects in the order of the requested exposure keys, including repeated issuers.
        """
        ids = pd.Index(issuers)
        missing = ids.difference(self.effects.index, sort=False)
        if ids.hasnans or not self.effects.index.is_unique or len(missing):
            raise ValueError(f"Unmatched or ambiguous scenario identifiers {missing.tolist()}.")
        return self.effects.reindex(ids)


def climate_stress(data, *, name, horizon_year, source, sensitivity, id_col, revenue_col,
                   emissions_col=None, carbon_price=None, base_price=None, abatement_col=None,
                   pass_through_col=None, transition_cost_col=None, physical_col=None,
                   base_physical_col=None, chronic_cost_col=None, social_cost_col=None,
                   governance_cost_col=None):
    """Translate annual incremental costs versus a common baseline into a single stress snapshot.

    Prices per tonne and sensitivities can be scalars or names of issuer-specific
    columns. Omitted channels are off, missing observations in active channels fail.
    Carbon uses covered tonnes, not attributed portfolio emissions.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    horizon_year : int
        Calendar year to which the shock applies.
    source : str
        Scenario origin, version or assumption identifier retained for traceability.
    sensitivity : ClimateSensitivity
        Translation coefficients per unit incremental cost relative to revenue.
    id_col : str
        Unique observation or entity key used to align records across tables.
    revenue_col : str
        Annual issuer revenue in the currency used for costs and exposure.
    emissions_col : str, optional
        Annual covered issuer emissions in tonnes of CO2 equivalent.
    carbon_price : float or str, optional
        Scenario and reference currency costs per tonne respectively.
    base_price : float or str, optional
        Scenario and reference currency costs per tonne respectively.
    abatement_col : str, optional
        Fraction of covered emissions avoided under the scenario.
    pass_through_col : str, optional
        Fraction of additional carbon costs passed to customers.
    transition_cost_col : str, optional
        Additional annual transition spending in revenue currency.
    physical_col : str, optional
        Annual physical loss under the scenario and baseline respectively.
    base_physical_col : str, optional
        Annual physical loss under the scenario and baseline respectively.
    chronic_cost_col : str, optional
        Annual cost of persistent physical changes.
    social_cost_col : str, optional
        Incremental annual cost assigned to social risk.
    governance_cost_col : str, optional
        Incremental annual cost assigned to governance risk.

    Returns
    -------
    ClimateStress
        Annual cost changes and risk shocks keyed by issuer. Review the horizon, source and response
        coefficients before applying them to a portfolio.
    """
    if (not isinstance(sensitivity, ClimateSensitivity) or not isinstance(horizon_year, (int, np.integer))
            or not 1 <= horizon_year <= 9999 or not all(isinstance(s, str) and s.strip() for s in (name, source))):
        raise ValueError("Supply scenario name, year, source/version and financial sensitivities.")
    optional = [emissions_col, abatement_col, pass_through_col, transition_cost_col, physical_col,
                base_physical_col, chronic_cost_col, social_cost_col, governance_cost_col]
    _fields(data, [id_col, revenue_col, *(k for k in optional if k is not None)])
    if data[id_col].isna().any() or not data[id_col].is_unique or all(k is None for k in optional):
        raise ValueError("One row per issuer and at least one active channel required.")
    if (physical_col is None) != (base_physical_col is None):
        raise ValueError("Supply both stressed and baseline annual physical losses.")
    if emissions_col is None:
        if any(x is not None for x in (carbon_price, base_price, abatement_col, pass_through_col)):
            raise ValueError("Carbon parameters require covered emissions.")
    elif carbon_price is None or base_price is None:
        raise ValueError("Supply both stressed and reference carbon prices.")
    frame = data.set_index(id_col)
    out = pd.DataFrame(index=frame.index)

    def column(key, low=None, high=None):
        """Read a mapped climate input column and enforce the requested numeric bounds.

        Parameters
        ----------
        key : str
            Source field to read and validate.
        low : float, optional
            Smallest allowed observation on the original scale.
        high : float, optional
            Largest allowed observation on the original scale.
        """
        if key is None:
            return 0.
        if key not in frame:
            raise ValueError(f"Missing column {key}.")
        return _numeric(frame[key], low=low, high=high)

    def parameter(x, low=None):
        """Resolve a scalar or exposure-level sensitivity and enforce its optional lower limit.

        Parameters
        ----------
        x : float or str
            Scalar assumption or field name providing a value for each issuer.
        low : float, optional
            Smallest allowed observation on the original scale.
        """
        if isinstance(x, str):
            return column(x, low)
        if not np.isscalar(x) or not np.isfinite(x) or (low is not None and x < low):
            raise ValueError("Invalid scenario assumption.")
        return float(x)

    out["revenue"] = column(revenue_col)
    if (out.revenue <= 0).any():
        raise ValueError("Stress normalization needs positive annual revenues.")
    carbon = 0.
    if emissions_col is not None:
        price_change = (1-column(abatement_col, 0, 1))*parameter(carbon_price, 0) - parameter(base_price, 0)
        carbon = column(emissions_col, 0) * price_change * (1-column(pass_through_col, 0, 1))
    out["carbon"] = carbon
    out["transition"] = carbon + column(transition_cost_col)
    out["physical"] = column(physical_col, 0) - column(base_physical_col, 0) + column(chronic_cost_col)
    out["social"] = column(social_cost_col)
    out["governance"] = column(governance_cost_col)
    out["net_cost"] = out[["transition", "physical", "social", "governance"]].sum(axis=1)
    out["cost_ratio"] = out.net_cost / out.revenue
    shocks = {f.name: parameter(getattr(sensitivity, f.name))*out.cost_ratio for f in fields(sensitivity)}
    out["pd_logit_shift"] = shocks["pd_log_odds"]
    out["lgd_shift"] = shocks["lgd"]
    out["ccf_shift"] = shocks["ccf"]
    out["spread_bps"] = shocks["spread_bps"]
    out["vol_shift"] = shocks["volatility"]
    with np.errstate(over="ignore"):
        out["spot_multiplier"] = np.exp(-shocks["log_spot"])
        out["ead_multiplier"] = np.exp(shocks["log_ead"])
        out["recovery_multiplier"] = np.exp(-shocks["log_recovery"])
    if not np.isfinite(out).all().all() or (out.filter(like="_multiplier") <= 0).any().any():
        raise ValueError("Invalid stress magnitude. Check units and sensitivities.")
    return ClimateStress(name, horizon_year, source, out)
