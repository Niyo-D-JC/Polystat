"""Join regional hazard curves to site inventories and integrate physical losses."""
from ..progress import track
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import as_frame
from .data import _fields, _numeric
from .scenarios import damage_curve, exceedance_aal


@dataclass
class HazardResult:
    """Collect physical-hazard estimates and the position-level diagnostics used for portfolio
    aggregation.

    Attributes
    ----------
    curves : pandas.DataFrame
        Loss by hazard intensity or exceedance probability before aggregation.
    sites : pandas.DataFrame
        Located exposures with issuer, asset class, region and protection terms.
    issuers : pandas.DataFrame
        Physical losses aggregated across sites by issuer.
    """
    curves: pd.DataFrame
    sites: pd.DataFrame
    issuers: pd.DataFrame


def hazard_portfolio(sites, hazards, vulnerability, *, issuer_col, site_col, region_col, value_col,
                     asset_col, hazard_col, scenario_col, year_col, probability_col, intensity_col,
                     source_col, adaptation_col=None, insured_col=None, deductible_col=None, limit_col=None):
    """Regional loss exceedance curves by scenario, site and peril.

    vulnerability[(peril, asset_type)] = (intensity_knots, damage_fractions).
    Probability 0 denotes the supplied maximum loss, 1 the minimum. Aggregate
    expectations only for additive, non-overlapping damage components.

    Parameters
    ----------
    sites : pandas.DataFrame
        Located exposures with issuer, asset class, region and protection terms.
    hazards : pandas.DataFrame
        Hazard intensities and exceedance probabilities by location and scenario.
    vulnerability : mapping
        Map each (hazard type, asset type) pair to ordered intensity knots and corresponding damage
        fractions.
    issuer_col : str
        Key matching each position to an issuer in the scenario.
    site_col : str
        Physical location identifier linking assets to hazard observations.
    region_col : str
        Spatial key matching a site to the hazard estimates.
    value_col : str
        Value at risk in monetary units before the shock.
    asset_col : str
        Asset type selecting the damage relationship.
    hazard_col : str
        Hazard type selecting the applicable vulnerability curve.
    scenario_col : str
        Scenario identifier linking paths and assumptions.
    year_col : str
        Calendar year identifying the scenario horizon.
    probability_col : str
        Annual occurrence or exceedance probability, expressed as a fraction.
    intensity_col : str
        Physical severity in the units of the corresponding vulnerability curve.
    source_col : str
        Data provenance identifying the scenario or hazard provider.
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
    HazardResult
        Exceedance curves and annual loss estimates at site and issuer level, in asset currency.
    """
    s, h = as_frame(sites), as_frame(hazards)
    site_keys = [issuer_col, site_col, region_col, asset_col]
    curve_keys = [scenario_col, year_col, hazard_col]
    optional = [adaptation_col, insured_col, deductible_col, limit_col]
    _fields(s, [*site_keys, value_col, *[v for v in optional if v is not None]])
    _fields(h, [*curve_keys, region_col, probability_col, intensity_col, source_col])
    if (s[site_keys].isna().any().any() or s.duplicated([issuer_col, site_col]).any()
            or h[[*curve_keys, region_col, source_col]].isna().any().any()
            or h.duplicated([*curve_keys, region_col, probability_col]).any()
            or insured_col is None and (deductible_col is not None or limit_col is not None)):
        raise ValueError("Check site keys, curve knots and insurance fields.")
    def amount(col, maximum=None):
        """Read and validate a nonnegative amount from the current exposure row with an optional
        upper bound.

        Parameters
        ----------
        col : str
            Source field to read and validate.
        maximum : float, optional
            Largest allowed observation on the original scale.
        """
        return _numeric(s[col], low=0, high=maximum) if col is not None else 0.
    positions = pd.DataFrame(dict(issuer=s[issuer_col], site=s[site_col], region=s[region_col],
        asset=s[asset_col], value=amount(value_col), adaptation=amount(adaptation_col, 1.),
        share=amount(insured_col, 1.), deductible=amount(deductible_col),
        limit=amount(limit_col) if limit_col is not None else np.inf))
    h[probability_col] = _numeric(h[probability_col], low=0, high=1.)
    h[intensity_col] = _numeric(h[intensity_col])
    curves, annual = [], []
    for (name, year, hazard), table in h.groupby(curve_keys, sort=False, observed=True):
        if table[source_col].nunique() != 1 or not str(year).isdigit():
            raise ValueError("One documented source per hazard/scenario/year required.")
        for (region, asset), book in positions.groupby(["region", "asset"], sort=False, observed=True):
            group = table[table[region_col] == region].sort_values(probability_col)
            if group.empty or (hazard, asset) not in vulnerability:
                raise ValueError(f"No hazard or vulnerability coverage for {region}, {asset}, {hazard}.")
            p, intensity = group[probability_col].to_numpy(), group[intensity_col].to_numpy()
            damage = damage_curve(intensity, *vulnerability[(hazard, asset)])
            if (np.diff(intensity) > 0).any():
                raise ValueError("Hazard severity must decrease with exceedance probability.")
            for row in track(book.itertuples(index=False), "Expositions climatiques"):
                gross = row.value*damage
                after = gross*(1-row.adaptation)
                paid = np.minimum(np.maximum(after-row.deductible, 0.)*row.share, row.limit)
                net = after-paid
                keys = dict(scenario=name, year=int(year), source=group[source_col].iloc[0], hazard=hazard,
                            issuer=row.issuer, site=row.site, region=region, asset_type=asset)
                curves.append(pd.DataFrame(dict(**keys, probability=p, intensity=intensity, damage=damage,
                                                gross=gross, insured=paid, net=net)))
                annual.append(dict(**keys, gross_aal=exceedance_aal(p, gross),
                                   avoided_aal=exceedance_aal(p, gross*row.adaptation),
                                   insured_aal=exceedance_aal(p, paid), net_aal=exceedance_aal(p, net)))
    detail = pd.DataFrame(annual)
    amounts = ["gross_aal", "avoided_aal", "insured_aal", "net_aal"]
    grouped = detail.groupby(["scenario", "year", "issuer"], observed=True, as_index=False)[amounts].sum()
    return HazardResult(pd.concat(curves, ignore_index=True), detail, grouped)


def collateral_stress(data, *, ead_col, value_col, damage_col, recovery_rate_col, other_recovery_col=None,
                      insurance_col=None):
    """Conditional event severity for a single allocated collateral share per exposure.

    Use a scenario-specific event loss and recoverable insurance payment, never
    annual expected damage. All recoveries are net present values at default.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    ead_col : str
        Exposure at default in monetary units.
    value_col : str
        Value at risk in monetary units before the shock.
    damage_col : str
        Fraction of asset value destroyed by the event before mitigation.
    recovery_rate_col : str
        Share of surviving collateral value recoverable after realization costs.
    other_recovery_col : str, optional
        Recovery amount from sources other than this collateral.
    insurance_col : str, optional
        Insurance proceeds in the same monetary units as the collateral.

    Returns
    -------
    pandas.DataFrame
        Original and residual collateral values and the resulting recovery or loss impact.
    """
    d = as_frame(data)
    _fields(d, [c for c in (ead_col, value_col, damage_col, recovery_rate_col,
                             other_recovery_col, insurance_col) if c is not None])
    ead, value, damage = (_numeric(d[c], low=0) for c in (ead_col, value_col, damage_col))
    recovery = _numeric(d[recovery_rate_col], low=0, high=1)
    other = _numeric(d[other_recovery_col], low=0) if other_recovery_col is not None else 0.
    insured = _numeric(d[insurance_col], low=0) if insurance_col is not None else 0.
    if (ead <= 0).any() or (damage > value).any() or (damage < insured).any():
        raise ValueError("Require positive exposure and insured <= damage <= collateral value.")
    base_lgd = (1-(value*recovery+other)/ead).clip(lower=0.)
    stressed = (1-((value-damage)*recovery+other+insured)/ead).clip(lower=0.)
    return pd.DataFrame(dict(original_value=value, residual_value=value-damage,
                             base_lgd=base_lgd, stressed_lgd=stressed, delta_lgd=stressed-base_lgd,
                             delta_loss=(stressed-base_lgd)*ead))
