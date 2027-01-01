"""Apply a common stress to performing credit and discounted recovery paths."""
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from ..esg.data import _fields, _numeric
from .exposure import ead_from_ccf, expected_loss


def _stressed_pd(p, shift):
    # Preserve structural zero and one and avoid rounding on unchanged rows.
    """Adjust baseline default probabilities on the odds scale using the specified stress
    sensitivity.

    Parameters
    ----------
    p : array-like
        Event probabilities in observation order. Larger values indicate higher risk.
    shift : float or array-like
        Additive shock to the log odds of default.
    """
    return np.where(shift == 0, p, expit(logit(p) + shift))


def stress_credit(data, stress, *, issuer_col=None, pd_col="pd", lgd_col="lgd", ead_col="ead",
                  ccf_col=None, drawn_col=None, limit_col=None):
    """Apply a stress to PD, LGD and either direct EAD or conversion factors.

    Input by issuer index or explicit key. For conversion use all three line
    fields. Return canonical predictions plus the change in expected loss.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    stress : ClimateStress
        Issuer-level shocks and scenario metadata, aligned by issuer identifier.
    issuer_col : str, optional
        Key matching each position to an issuer in the scenario.
    pd_col : str, default='pd'
        Default probability expressed as a fraction, with horizon matching the analysis.
    lgd_col : str, default='lgd'
        Loss given default per unit of exposure, expressed as a fraction.
    ead_col : str, default='ead'
        Exposure at default in monetary units.
    ccf_col : str, optional
        Conversion factor applied to the available undrawn amount.
    drawn_col : str, optional
        Drawn balance at the observation date, in facility currency.
    limit_col : str, optional
        Contractual credit limit in the same currency as the drawn balance.

    Returns
    -------
    pandas.DataFrame
        Stressed parameters in input order for matched issuers. Use consistent units and the same
        projection horizon for all channels.
    """
    conversion = [ccf_col, drawn_col, limit_col]
    use_ccf = any(k is not None for k in conversion)
    if use_ccf and any(k is None for k in conversion):
        raise ValueError("CCF mode needs the CCF, drawn amount and limit.")
    _fields(data, [pd_col, lgd_col] + (conversion if use_ccf else [ead_col])
            + ([] if issuer_col is None else [issuer_col]))
    a = stress.align(data.index if issuer_col is None else data[issuer_col]).set_axis(data.index)
    p = _numeric(data[pd_col], low=0, high=1)
    loss = _numeric(data[lgd_col], low=0)
    out = pd.DataFrame(index=data.index)
    out["pd"] = _stressed_pd(p, a.pd_logit_shift)
    out["lgd"] = (loss + a.lgd_shift).clip(lower=0.)
    if use_ccf:
        drawn = _numeric(data[drawn_col], low=0)
        limit = _numeric(data[limit_col], low=0)
        ccf = _numeric(data[ccf_col], missing=True).where(limit > drawn, 0.)
        base = ead_from_ccf(drawn, limit, ccf)
        out["ccf"] = (ccf + a.ccf_shift).where(limit > drawn)
        out["ead"] = ead_from_ccf(drawn, limit, out.ccf.fillna(0.))
    else:
        base = _numeric(data[ead_col], low=0)
        out["ead"] = base * a.ead_multiplier
    out["el"] = expected_loss(out.pd, out.lgd, out.ead)
    out["base_el"] = expected_loss(p, loss, base)
    out["delta_el"] = out.el - out.base_el
    return out


def stress_credit_paths(paths, stress, *, issuer_col, stage_col, year_col=None,
                        pd_col="pd", lgd_col="lgd", ead_col="ead", cashflow_col="cashflow"):
    """Overlay one stress or an explicit year -> stress mapping on one IFRS 9 scenario.

    Annual conditional PD for stages 1/2. For stage 3 only positive net receipts
    change. Keep stages, effective interest rates and scenario weights external.

    Parameters
    ----------
    paths : pandas.DataFrame
        Baseline credit projections by facility, horizon and scenario.
    stress : ClimateStress
        Issuer-level shocks and scenario metadata, aligned by issuer identifier.
    issuer_col : str
        Key matching each position to an issuer in the scenario.
    stage_col : str
        Credit impairment stage coded 1, 2 or 3.
    year_col : str, optional
        Calendar year identifying the scenario horizon.
    pd_col : str, default='pd'
        Default probability expressed as a fraction, with horizon matching the analysis.
    lgd_col : str, default='lgd'
        Loss given default per unit of exposure, expressed as a fraction.
    ead_col : str, default='ead'
        Exposure at default in monetary units.
    cashflow_col : str, default='cashflow'
        Expected net collections for the period, in contract currency.

    Returns
    -------
    pandas.DataFrame
        Stressed parameters in input order for matched issuers. Use consistent units and the same
        projection horizon for all channels.
    """
    _fields(paths, [issuer_col, stage_col] + ([] if year_col is None else [year_col]))
    stage = _numeric(paths[stage_col])
    if not stage.isin([1, 2, 3]).all():
        raise ValueError("Invalid stage.")
    if year_col is None:
        if isinstance(stress, Mapping):
            raise ValueError("Year column required for a trajectory.")
        a = stress.align(paths[issuer_col]).set_axis(paths.index)
    else:
        years = _numeric(paths[year_col])
        if (not isinstance(stress, Mapping) or not years.isin(stress).all()
                or any(k != s.horizon_year for k, s in stress.items())):
            raise ValueError("An explicit stress matching each path year is required.")
        parts = []
        for year in years.unique():
            pos = np.flatnonzero(years.to_numpy() == year)
            parts.append(stress[year].align(paths[issuer_col].iloc[pos]).set_axis(pos))
        a = pd.concat(parts).sort_index().set_axis(paths.index)
    out = paths.copy()
    alive = stage != 3
    keys = [issuer_col, stage_col] + ([] if year_col is None else [year_col])
    amounts = ([pd_col, lgd_col, ead_col] if alive.any() else []) + ([cashflow_col] if (~alive).any() else [])
    _fields(paths, keys + amounts)
    for field in amounts:
        out[field] = _numeric(paths[field], missing=True)
    if alive.any():
        p = _numeric(paths.loc[alive, pd_col], low=0, high=1)
        loss = _numeric(paths.loc[alive, lgd_col], low=0)
        exposure = _numeric(paths.loc[alive, ead_col], low=0)
        out.loc[alive, pd_col] = _stressed_pd(p, a.pd_logit_shift[alive])
        out.loc[alive, lgd_col] = (loss + a.lgd_shift[alive]).clip(lower=0.)
        out.loc[alive, ead_col] = exposure * a.ead_multiplier[alive]
    if (~alive).any():
        receipt = _numeric(paths.loc[~alive, cashflow_col])
        out.loc[~alive, cashflow_col] = receipt.where(receipt <= 0, receipt*a.recovery_multiplier[~alive])
    return out
