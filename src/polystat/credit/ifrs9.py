"""General impairment approach on a monthly grid, for assets other than POCI."""
from ..acceleration.kernels import product as _product
from ..acceleration.runtime import accelerated
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .exposure import _inputs


def _check_columns(frame, fields):
    """Require every declared contract or scenario field in the supplied table.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    fields : sequence of str
        Mandatory fields for the current stage of the calculation.
    """
    if (not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique
            or len(set(fields)) != len(fields) or not set(fields).issubset(frame)):
        raise ValueError(f"Expected a populated table with distinct columns {fields}.")


def ifrs9_stage(days_past_due, *, impaired=False, defaulted=False, qualitative_sicr=False,
                initial_pd=None, current_pd=None, relative_threshold=None, absolute_threshold=None,
                rebut_30=False, rebut_90=False):
    """Explain a configurable staging policy. Compare PDs on like-for-like remaining lives.

    Above 30 days suggests SICR. At 90 days the default backstop applies. A rebuttal
    only disables its own backstop. Explicit credit impairment always takes priority.

    Parameters
    ----------
    days_past_due : array-like
        Number of whole days in arrears per facility at assessment.
    impaired : bool or array-like, default=False
        Credit-impaired indicator triggering stage 3.
    defaulted : bool or array-like, default=False
        Indicator of existing default at the assessment date.
    qualitative_sicr : bool or array-like, default=False
        Qualitative evidence of significant credit deterioration triggering at least stage 2.
    initial_pd : float or array-like, optional
        Origination and assessment probabilities respectively, measured over comparable horizons.
    current_pd : float or array-like, optional
        Origination and assessment probabilities respectively, measured over comparable horizons.
    relative_threshold : float, optional
        Multiplicative deterioration threshold above one. A value of 2 requires at least a doubling
        and a strict increase.
    absolute_threshold : float, optional
        Minimum increase in PD as a fraction. A value of 0.02 means two percentage points.
    rebut_30 : bool or array-like, default=False
        Override the 30-day arrears presumption for the specified observations.
    rebut_90 : bool or array-like, default=False
        Override the 90-day arrears presumption for the specified observations.

    Returns
    -------
    pandas.DataFrame
        Assigned stage, reason and trigger diagnostics per facility. Inspect the reason to
        distinguish arrears, credit impairment and risk deterioration.

    Notes
    -----
    The arrears triggers in this implementation are strictly above 30 days and at least 90 days
    respectively. A rebuttal switches off the named trigger only. Explicit impairment or default
    still determines stage 3. When both deterioration thresholds are supplied either one can
    activate the quantitative trigger.

    Examples
    --------
    >>> from polystat.credit.ifrs9 import ifrs9_stage
    >>> ifrs9_stage([30, 31, 90])["stage"].tolist()
    [1, 2, 3]
    """
    use_pd = initial_pd is not None or current_pd is not None
    if use_pd and (initial_pd is None or current_pd is None):
        raise ValueError("Both comparable PDs are required.")
    if use_pd != (relative_threshold is not None or absolute_threshold is not None):
        raise ValueError("Provide both PDs and at least one explicit SICR threshold together.")
    inputs = [days_past_due, impaired, defaulted, qualitative_sicr, rebut_30, rebut_90]
    index, arrays = _inputs(*inputs, *([initial_pd, current_pd] if use_pd else []))
    dpd, impaired, defaulted, qualitative, r30, r90 = map(np.atleast_1d, arrays[:6])
    if (dpd < 0).any() or (dpd % 1).any() or not np.isin(arrays[1:6], [0, 1]).all():
        raise ValueError("Nonnegative integer arrears and binary flags required.")
    increased = np.zeros(len(dpd), bool)
    if use_pd:
        start, now = arrays[-2:]
        if ((start < 0) | (now < 0) | (start > 1) | (now > 1)).any():
            raise ValueError("Expected probabilities between 0 and 1.")
        if relative_threshold is not None:
            if not np.isfinite(relative_threshold) or relative_threshold <= 1:
                raise ValueError("Relative threshold must exceed 1.")
            increased |= (now > start) & (now >= start * relative_threshold)
        if absolute_threshold is not None:
            if not 0 < absolute_threshold <= 1:
                raise ValueError("Absolute threshold must be in (0, 1].")
            increased |= now >= start + absolute_threshold
    arrears = (dpd > 30) & (r30 == 0)
    late_default = (dpd >= 90) & (r90 == 0)
    triggers = [impaired == 1, defaulted == 1, late_default, qualitative == 1, arrears, increased]
    reason = np.select(triggers, ["impaired", "default", "90_days", "qualitative", "over_30_days",
                                  "pd_increase"], default="performing")
    stage = np.select(triggers, [3, 3, 3, 2, 2, 2], default=1)
    return pd.DataFrame({"stage": stage, "reason": reason, "pd_trigger": increased,
                         "arrears_trigger": arrears, "default_backstop": late_default}, index=index)


def amortizing_ead(principal, months, annual_rate, *, balloon=0., prepayment_rate=0.):
    """Opening balances for a level-payment loan, before each monthly instalment.

    The annual effective prepayment rate represents independent full redemptions.
    Its survival factor affects exposure only, never the default probability.

    Parameters
    ----------
    principal : float
        Opening balance in currency units.
    months : int
        Horizon in whole calendar months.
    annual_rate : float
        Effective annual interest rate in decimal form.
    balloon : float, default=0.0
        Principal amount retained until maturity, between zero and the opening balance.
    prepayment_rate : float, default=0.0
        Fraction prepaid per year applied to the surviving balance.

    Returns
    -------
    array-like
        Expected opening balance for each month, starting at principal and reflecting scheduled
        amortization and prepayments.
    """
    if (not isinstance(months, (int, np.integer)) or months <= 0
            or not np.isfinite([principal, annual_rate, balloon, prepayment_rate]).all()
            or not 0 <= balloon <= principal or annual_rate <= -1 or not 0 <= prepayment_rate <= 1):
        raise ValueError("Invalid amortization terms.")
    rate = np.log1p(annual_rate) / 12
    t = np.arange(months)
    share = (1 - t/months if rate == 0 else
             np.expm1(-rate * (months-t)) / np.expm1(-rate * months))
    balance = balloon + (principal - balloon) * share
    return balance * (1 - prepayment_rate) ** (t/12)


def _monthly_risk(probabilities, kind, groups):
    """Convert conditional or cumulative default curves to monthly probability masses within each
    ordered contract path.

    Parameters
    ----------
    probabilities : array-like
        Ordered probabilities for each monthly path, interpreted according to kind.
    kind : str
        Annual or monthly conditional probabilities, or cumulative probabilities since origination
        of the path. Use annual, monthly or cumulative.
    groups : array-like
        Group identifier for each row, keeping dependent observations together.
    """
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Invalid PD curve.")
    if kind == "cumulative":
        prior = probabilities.groupby(groups, sort=False).shift(fill_value=0.)
        marginal = probabilities - prior
        if (marginal < 0).any():
            raise ValueError("Cumulative PD must be nondecreasing.")
        return marginal, 1. - probabilities
    if kind == "annual":
        # Convert annual conditional probabilities under constant force within each month.
        with np.errstate(divide="ignore"):
            hazard = -np.expm1(np.log1p(-probabilities) / 12)
    elif kind == "monthly":
        hazard = probabilities
    else:
        raise ValueError("pd_kind must be annual, monthly or cumulative.")
    survival = (1 - hazard).groupby(groups, sort=False).cumprod()
    return hazard * survival.groupby(groups, sort=False).shift(fill_value=1.), survival


@dataclass
class ECLResult:
    """Store stage assignments, contract-level losses and supporting scenario projections for an
    expected credit loss calculation.

    Attributes
    ----------
    contracts : pandas.DataFrame
        Scenario-weighted allowance per facility with its impairment stage.
    scenarios : pandas.DataFrame
        Facility losses before probability weighting, separated by economic scenario.
    schedule : pandas.DataFrame
        Monthly default masses, discounted loss or recovery components and exposure inputs.
    """
    contracts: pd.DataFrame
    scenarios: pd.DataFrame
    schedule: pd.DataFrame

    @property
    def total(self):
        """Sum recognized expected credit loss across contracts in the common reporting currency.

        Returns
        -------
        float
            Sum of the recognized scenario-weighted losses in contract currency.
        """
        return float(self.contracts.ecl.sum())

    def by_stage(self):
        """Aggregate contract counts, lifetime losses and recognized losses by impairment stage.

        Returns
        -------
        pandas.DataFrame
            Number of facilities and aggregated expected loss by impairment stage.
        """
        return self.contracts.groupby("stage").agg(
            contracts=("ecl", "size"), lifetime_ecl=("lifetime_ecl", "sum"), ecl=("ecl", "sum"))


@accelerated
def ifrs9_ecl(contracts, paths, weights, *, id_col="id", stage_col="stage", months_col="months",
              eir_col="eir", path_id_col=None, scenario_col="scenario", month_col="month",
              pd_col="pd", pd_kind="annual", lgd_col="lgd", ead_col="ead",
              gross_col="gross", cashflow_col="cashflow"):
    """Monthly scenario-weighted ECL and detailed reconciliation to the reporting date.

    Supply a complete path per contract and scenario, months 1 through months_col.
    For stages 1 and 2, LGD is valued at the time of default. For stage 3 supply
    gross carrying amount and monthly expected net receipts through final recovery.

    Parameters
    ----------
    contracts : pandas.DataFrame
        One row per facility with its stage, remaining term and effective interest rate.
    paths : pandas.DataFrame
        One record for every facility, scenario and month through contractual maturity.
    weights : dict
        Nonnegative scenario probabilities keyed by name, summing to one.
    id_col : str, default='id'
        Unique observation or entity key used to align records across tables.
    stage_col : str, default='stage'
        Credit impairment stage coded 1, 2 or 3.
    months_col : str, default='months'
        Remaining contractual life in whole months.
    eir_col : str, default='eir'
        Annual effective interest rate in decimal form for present-value calculations.
    path_id_col : str, optional
        Facility key in paths. Use id_col when both tables share the key name.
    scenario_col : str, default='scenario'
        Scenario identifier linking paths and assumptions.
    month_col : str, default='month'
        Month number along the projected contract path, starting at 1.
    pd_col : str, default='pd'
        Probability field interpreted according to pd_kind, on the scenario and facility month grid.
    pd_kind : str, default='annual'
        Annual or monthly conditional probabilities, or cumulative probabilities since origination
        of the path. Use annual, monthly or cumulative.
    lgd_col : str, default='lgd'
        Loss given default per unit of exposure, expressed as a fraction.
    ead_col : str, default='ead'
        Exposure at default in monetary units.
    gross_col : str, default='gross'
        Gross carrying amount used as the basis for stage 3 shortfalls.
    cashflow_col : str, default='cashflow'
        Expected net collections for the period, in contract currency.

    Returns
    -------
    ECLResult
        Scenario-weighted facility losses, scenario totals and detailed monthly contributions. Use
        total for the portfolio allowance and schedule to trace individual amounts.

    Raises
    ------
    ValueError
        If facility keys or months are missing or duplicated, scenario probabilities are invalid, or
        the path lacks inputs required by the assigned stage.

    Notes
    -----
    For performing facilities each month contributes marginal default probability times LGD times
    EAD discounted by (1 + eir) raised to minus month/12. Stage 1 counts defaults in the first 12
    months or until earlier maturity. Stage 2 includes all remaining months. Stage 3 subtracts
    discounted net receipts from the gross balance. The facility-level allowance is floored at zero
    after scenario weighting. Compare contracts.ecl with contracts.lifetime_ecl to isolate the
    horizon effect.
    """
    key = id_col if path_id_col is None else path_id_col
    common = [id_col, stage_col, months_col, eir_col]
    _check_columns(contracts, common)
    _check_columns(paths, [key, scenario_col, month_col])
    ids = pd.Index(contracts[id_col])
    if ids.hasnans or not ids.is_unique:
        raise ValueError("One row per unique facility ID required.")
    w = pd.Series(weights, dtype=float)
    if (w.empty or w.index.hasnans or not w.index.is_unique or not np.isfinite(w).all()
            or (w < 0).any() or not np.isclose(w.sum(), 1., rtol=0., atol=1e-10)):
        raise ValueError("Scenario probabilities must be nonnegative and sum to one.")
    stage, periods, eir = (contracts[c].to_numpy(float) for c in common[1:])
    if (not np.isin(stage, [1, 2, 3]).all() or not np.isfinite(periods).all()
            or (periods < 1).any() or (periods % 1).any()
            or not np.isfinite(eir).all() or (eir <= -1).any()):
        raise ValueError("Invalid stage, remaining months or effective interest rate.")
    impaired = stage == 3
    path_fields = [key, scenario_col, month_col]
    if (~impaired).any():
        path_fields += [pd_col, lgd_col, ead_col]
    if impaired.any():
        path_fields.append(cashflow_col)
        _check_columns(contracts, [*common, gross_col])
    _check_columns(paths, path_fields)

    # Integer pair codes avoid collisions with any user column or index names.
    i, j = ids.get_indexer(paths[key]), w.index.get_indexer(paths[scenario_col])
    months = paths[month_col].to_numpy(float)
    if ((i < 0).any() or (j < 0).any() or not np.isfinite(months).all()
            or (months % 1).any() or (months < 1).any() or (months > periods[i]).any()):
        raise ValueError("Unknown ID, scenario or invalid forecast month.")
    pair = i * len(w) + j
    n_pairs = len(ids) * len(w)
    order = np.lexsort((months, pair))
    if (not np.array_equal(np.bincount(pair, minlength=n_pairs), np.repeat(periods, len(w)))
            or ((np.diff(pair[order]) == 0) & (np.diff(months[order]) == 0)).any()):
        raise ValueError("Require one row per facility, scenario and month through maturity.")
    i, j, months = i[order], j[order], months[order].astype(int)
    groups = pd.Series(pair[order])
    path = paths.iloc[order].reset_index(drop=True)
    alive = ~impaired[i]
    discount = (1 + eir[i]) ** (-months/12)
    detail = pd.DataFrame({"id": ids.take(i), "scenario": w.index.take(j), "month": months,
                           "stage": stage[i].astype(int), "discount": discount,
                           "marginal_pd": np.nan, "survival": np.nan,
                           "pv_loss": 0., "pv_receipt": 0.})
    if alive.any():
        p = path.loc[alive, pd_col].astype(float)
        marginal, survival = _monthly_risk(p, pd_kind, groups[alive])
        lgd = path.loc[alive, lgd_col].to_numpy(float)
        ead = path.loc[alive, ead_col].to_numpy(float)
        if not np.isfinite([lgd, ead]).all() or (lgd < 0).any() or (ead < 0).any():
            raise ValueError("Nonnegative finite LGD and EAD required.")
        detail.loc[alive, "marginal_pd"] = marginal
        detail.loc[alive, "survival"] = survival
        detail.loc[alive, "pv_loss"] = discount[alive] * marginal * lgd * ead
    gross = np.zeros(len(ids))
    if impaired.any():
        gross[impaired] = contracts.loc[impaired, gross_col].to_numpy(float)
        receipts = path.loc[~alive, cashflow_col].to_numpy(float)
        if not np.isfinite(receipts).all() or not np.isfinite(gross).all() or (gross < 0).any():
            raise ValueError("Stage 3 needs gross balances and finite expected net cash flows.")
        detail.loc[~alive, "pv_receipt"] = discount[~alive] * receipts
    first_year = detail.pv_loss.where(months <= 12, 0.).groupby(groups).sum().to_numpy()
    pv = (detail.pv_loss - detail.pv_receipt).groupby(groups).sum().to_numpy()
    lifetime = np.repeat(gross, len(w)) + pv
    if not np.isfinite(lifetime).all():
        raise ValueError("Non-finite discounted cash flows.")
    selected = np.where(np.repeat(stage, len(w)) == 1, first_year, lifetime)
    probs = np.tile(w.to_numpy(), len(ids))
    scenarios = pd.DataFrame({"id": ids.repeat(len(w)), "scenario": np.tile(w.index, len(ids)),
                              "weight": probs, "stage": np.repeat(stage.astype(int), len(w)),
                              "lifetime_loss": lifetime, "loss": selected,
                              "weighted_loss": selected * probs})

    def weighted(values):
        """Collapse scenario-specific values using their supplied probability weights.

        Parameters
        ----------
        values : array-like
            Scenario-specific amounts to combine using their probabilities.
        """
        return _product(values.reshape(len(ids), len(w)), w.to_numpy())

    # Apply the zero floor after weighting, so recoveries in different scenarios offset.
    before_floor = weighted(selected)
    result = pd.DataFrame({"stage": stage.astype(int), "months": periods.astype(int),
                           "ecl_12m": np.where(impaired, np.nan, weighted(first_year)),
                           "lifetime_ecl": np.maximum(0., weighted(lifetime)),
                           "before_floor": before_floor,
                           "ecl": np.maximum(0., before_floor)}, index=ids.rename("id"))
    return ECLResult(result, scenarios, detail)
