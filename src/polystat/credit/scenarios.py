"""Apply monthly macro paths to a baseline exposure and recovery schedule."""
import numpy as np
import pandas as pd

from .ifrs9 import _check_columns
from .migration import ttc_to_pit


def scenario_paths(baseline, scenarios, *, id_col="id", month_col="month", scenario_col="scenario",
                   macro_month_col=None, pd_col="pd", lgd_col="lgd", ead_col="ead",
                   cashflow_col="cashflow", macro_model=None, reference=None,
                   factor_col=None, correlation=None, lgd_shift_col=None,
                   ead_multiplier_col=None, recovery_multiplier_col=None):
    """Expand baseline rows by scenario and revalue the parameters before ECL.

    A row contains either annual PD, LGD and EAD, or stage 3 receipts. Macro effects
    use a fitted logit model or a Gaussian factor with a scalar or per-row correlation.
    Missing months are rejected. Only positive receipts are scaled by recovery shocks.

    Parameters
    ----------
    baseline : pandas.DataFrame
        Unstressed monthly facility paths with risk parameters and optional cash flows.
    scenarios : pandas.DataFrame
        Macro conditions and risk adjustments by scenario and horizon.
    id_col : str, default='id'
        Unique observation or entity key used to align records across tables.
    month_col : str, default='month'
        Month number along the projected contract path, starting at 1.
    scenario_col : str, default='scenario'
        Scenario identifier linking paths and assumptions.
    macro_month_col : str, optional
        Time key in the scenario table when different from the facility path key.
    pd_col : str, default='pd'
        Default probability expressed as a fraction, with horizon matching the analysis.
    lgd_col : str, default='lgd'
        Loss given default per unit of exposure, expressed as a fraction.
    ead_col : str, default='ead'
        Exposure at default in monetary units.
    cashflow_col : str, default='cashflow'
        Expected net collections for the period, in contract currency.
    macro_model : MacroPDModel, optional
        Fitted macroeconomic model used to shift conditional default probabilities.
    reference : mapping, optional
        Macro levels at the baseline against which to measure scenario changes.
    factor_col : str, optional
        Standardized economic factor for the single-factor PD transformation.
    correlation : float or array-like, optional
        Asset correlation in [0, 1), controlling sensitivity to the common factor.
    lgd_shift_col : str, optional
        Additive LGD shock in decimal units.
    ead_multiplier_col : str, optional
        Factor applied to baseline exposure. One leaves it unchanged.
    recovery_multiplier_col : str, optional
        Factor applied to expected collections. One leaves them unchanged.

    Returns
    -------
    pandas.DataFrame
        Facility paths expanded by scenario and month, ready to pair with explicit scenario
        probabilities in ifrs9_ecl.
    """
    if (factor_col is None) != (correlation is None) or (factor_col is not None and macro_model is not None):
        raise ValueError("Use either a factor with correlation or a fitted macro model.")
    if reference is not None and macro_model is None:
        raise ValueError("A macro reference requires a fitted model.")
    period = month_col if macro_month_col is None else macro_month_col
    shocks = [c for c in (lgd_shift_col, ead_multiplier_col, recovery_multiplier_col, factor_col)
              if c is not None]
    _check_columns(scenarios, [scenario_col, period, *shocks])
    parameters = [pd_col, lgd_col, ead_col]
    if not any(c in baseline for c in parameters):
        parameters = []
    fields = [id_col, month_col, *parameters]
    if cashflow_col in baseline:
        fields.append(cashflow_col)
    elif not parameters:
        raise ValueError("Provide parameters or recovery paths.")
    _check_columns(baseline, fields)
    if (baseline[[id_col, month_col]].isna().any().any()
            or baseline.duplicated([id_col, month_col]).any()
            or scenarios[[scenario_col, period]].isna().any().any()
            or scenarios.duplicated([scenario_col, period]).any()):
        raise ValueError("Require unique and complete facility/month and scenario/month pairs.")
    base = baseline.reset_index(drop=True)
    names = pd.unique(scenarios[scenario_col])
    index = pd.MultiIndex.from_product([names, pd.unique(base[month_col])])
    available = scenarios.set_index([scenario_col, period])
    if not index.isin(available.index).all():
        raise ValueError("A scenario is missing a required forecast month.")
    order = np.tile(np.arange(len(base)), len(names))
    expanded = base.iloc[order].reset_index(drop=True)
    out = pd.DataFrame({"id": expanded[id_col], "scenario": np.repeat(names, len(base)),
                        "month": expanded[month_col]})
    lookup = pd.MultiIndex.from_arrays([out.scenario, out.month])
    macro = available.reindex(lookup).reset_index(drop=True)
    if parameters:
        source = expanded[parameters].astype(float)
        partial = source.isna().any(axis=1) & ~source.isna().all(axis=1)
        if partial.any():
            raise ValueError("Each performing path needs all three risk parameters.")
        performing = source[pd_col].notna()
        p = source.loc[performing, pd_col]
        if (not np.isfinite(source.loc[performing]).all().all() or not p.between(0, 1).all()
                or (source.loc[performing, [lgd_col, ead_col]] < 0).any().any()):
            raise ValueError("Invalid baseline PD, LGD or EAD.")
        if macro_model is not None and performing.any():
            p = macro_model.predict(macro.loc[performing], baseline_pd=p, reference=reference)
        elif factor_col is not None and performing.any():
            rho = expanded.loc[performing, correlation] if isinstance(correlation, str) else correlation
            p = ttc_to_pit(p, macro.loc[performing, factor_col], rho)
        out["pd"] = p
        out["lgd"] = source[lgd_col]
        out["ead"] = source[ead_col]
    else:
        performing = pd.Series(False, index=out.index)
    if cashflow_col in expanded:
        out["cashflow"] = expanded[cashflow_col].astype(float)
        if not np.isfinite(out.loc[~performing, "cashflow"]).all():
            raise ValueError("Missing or invalid expected net receipts.")
    elif not performing.all():
        raise ValueError("Missing recovery paths.")
    for name, column in [("lgd", lgd_shift_col), ("ead", ead_multiplier_col),
                         ("cashflow", recovery_multiplier_col)]:
        if column is None:
            continue
        shock = macro[column].astype(float)
        if name not in out or not np.isfinite(shock).all() or (name != "lgd" and (shock < 0).any()):
            raise ValueError(f"Invalid scenario shock for {name}.")
        if name == "lgd":
            out[name] = (out[name] + shock).clip(lower=0.)
        elif name == "cashflow":
            out[name] = out[name].where(out[name] <= 0, out[name] * shock)
        else:
            out[name] *= shock
    return out
