"""Single-horizon credit quantities. Amounts must use one currency and rates are decimals."""
import numpy as np
import pandas as pd


def _inputs(*values):
    """Broadcast scalars only. Never silently reorder or combine different facilities.

    Parameters
    ----------
    *values : sequence
        Numeric inputs to align or check jointly.
    """
    index = None
    size = None
    arrays = []
    for value in values:
        if isinstance(value, pd.Series):
            if index is not None and not value.index.equals(index):
                raise ValueError("Series indices must match in the same order.")
            index = value.index
        a = np.asarray(value, dtype=float)
        if a.ndim > 1 or not a.size or not np.isfinite(a).all():
            raise ValueError("Use finite scalars or nonempty one-dimensional arrays.")
        if a.ndim:
            if size is not None and len(a) != size:
                raise ValueError("Array lengths must match.")
            size = len(a)
        arrays.append(a)
    return index, np.broadcast_arrays(*arrays)


def _output(value, index, name):
    """Restore a labeled output when the calculation used indexed input vectors.

    Parameters
    ----------
    value : array-like
        Computed values in the original row order.
    index : pandas.Index
        Row labels used to align values and restore the output order.
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    """
    if index is not None:
        return pd.Series(value, index=index, name=name)
    return float(value) if np.ndim(value) == 0 else value


def _nonnegative(*values):
    """Check that all supplied exposure components are finite and nonnegative.

    Parameters
    ----------
    *values : sequence
        Numeric inputs to align or check jointly.
    """
    if any((v < 0).any() for v in values):
        raise ValueError("Amounts and loss estimates must be nonnegative.")


def realized_ccf(drawn, limit, ead, *, min_undrawn=0.):
    """Raw additional drawing / available limit. Undefined for insufficient headroom.

    Parameters
    ----------
    drawn : float or array-like
        Current utilization in currency units before default.
    limit : float or array-like
        Committed amount in the same currency as the drawn balance.
    ead : float or array-like
        Exposure at default in currency units, on the same basis as related cash flows.
    min_undrawn : float, default=0.0
        Strict lower bound on limit minus drawn. Equality or a smaller unused amount yields an
        undefined CCF.

    Returns
    -------
    float or array-like
        Incremental draw divided by unused credit, (ead - drawn) / (limit - drawn). An unusable
        denominator yields NaN. Realizations may lie outside [0, 1].

    Notes
    -----
    The observation date for drawn and limit must precede default. Keep negative conversion and
    amounts exceeding the original limit visible when diagnosing repayments and limit increases.

    Examples
    --------
    >>> from polystat.credit.exposure import realized_ccf
    >>> float(realized_ccf(drawn=60, limit=100, ead=90))
    0.75
    """
    index, (balance, line, actual) = _inputs(drawn, limit, ead)
    _nonnegative(balance, line, actual)
    if not np.isfinite(min_undrawn) or min_undrawn < 0:
        raise ValueError("min_undrawn must be finite and nonnegative.")
    unused = line - balance
    ratio = np.divide(actual - balance, unused, out=np.full(unused.shape, np.nan),
                      where=unused > min_undrawn)
    return _output(ratio, index, "ccf")


def ead_from_ccf(drawn, limit, ccf):
    """Reconstruct exposure with no additional availability on fully drawn or overdrawn lines.

    Parameters
    ----------
    drawn : float or array-like
        Current utilization in currency units before default.
    limit : float or array-like
        Committed amount in the same currency as the drawn balance.
    ccf : float or array-like
        Share of unused credit converted to additional exposure.

    Returns
    -------
    float or array-like
        Monetary exposure after applying the conversion factor to the currently undrawn balance.
    """
    index, (balance, line, factor) = _inputs(drawn, limit, ccf)
    _nonnegative(balance, line)
    exposure = balance + np.maximum(line - balance, 0.) * factor
    _nonnegative(exposure)
    return _output(exposure, index, "ead")


def realized_lgd(ead, recoveries, costs=0.):
    """Raw economic loss / EAD. Supply recoveries and costs at their default-date value.

    Parameters
    ----------
    ead : float or array-like
        Exposure at default in currency units, on the same basis as related cash flows.
    recoveries : float or array-like
        Amount collected on a defaulted facility, on the same valuation date as costs.
    costs : float or array-like, default=0.0
        Recovery expenses increasing economic loss in the same currency as EAD.

    Returns
    -------
    float or array-like
        (ead - recoveries + costs) / ead. A value of 0.40 represents a net loss of 40% of exposure.
    """
    index, (exposure, cash, expenses) = _inputs(ead, recoveries, costs)
    _nonnegative(cash, expenses)
    if (exposure <= 0).any():
        raise ValueError("LGD requires positive EAD.")
    return _output((exposure - cash + expenses) / exposure, index, "lgd")


def workout_lgd(defaults, flows, *, id_col, default_date_col, ead_col, date_col,
                recovery_col, cost_col=None, discount_rate, flow_id_col=None, as_of=None):
    """Discount dated collections and costs on ACT/365 fixed, one row per default episode.

    discount_rate is an annual effective scalar or a column of defaults. When as_of
    is supplied, results describe cash collected to date, including incomplete workouts.

    Parameters
    ----------
    defaults : pandas.DataFrame
        One record per default with exposure and default date.
    flows : pandas.DataFrame
        Dated recovery and cost transactions linked to defaults by identifier.
    id_col : str
        Unique observation or entity key used to align records across tables.
    default_date_col : str
        Date of entry into default.
    ead_col : str
        Exposure at default in monetary units.
    date_col : str
        Date associated with each record.
    recovery_col : str
        Cash received from recoveries, expressed as a positive amount.
    cost_col : str, optional
        Collection expenses as positive amounts, deducted from recoveries.
    discount_rate : float, str or array-like
        Annual effective discount rate as a decimal, common or supplied for each default.
    flow_id_col : str, optional
        Unique cash-flow key used to detect duplicate entries.
    as_of : date-like, optional
        Information cutoff. Exclude data that became available after this date.

    Returns
    -------
    pandas.DataFrame
        Discounted recoveries, discounted expenses and economic LGD by default. Keep incomplete
        workouts separate when estimating final severity.
    """
    foreign = id_col if flow_id_col is None else flow_id_col
    base_fields = [id_col, default_date_col, ead_col]
    flow_fields = [foreign, date_col, recovery_col]
    if isinstance(discount_rate, str):
        base_fields.append(discount_rate)
    if cost_col is not None:
        flow_fields.append(cost_col)
    for frame, fields in [(defaults, base_fields), (flows, flow_fields)]:
        if len(set(fields)) != len(fields) or not frame.columns.is_unique or not set(fields).issubset(frame):
            raise ValueError(f"Expected distinct columns including {fields}.")
    ids = pd.Index(defaults[id_col])
    if ids.empty or ids.hasnans or not ids.is_unique or not flows[foreign].isin(ids).all():
        raise ValueError("Require unique default IDs and matching cash flow IDs.")
    dates = pd.to_datetime(defaults[default_date_col], errors="raise")
    times = pd.to_datetime(flows[date_col], errors="raise")
    if dates.isna().any() or times.isna().any():
        raise ValueError("Missing default or flow date.")
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        if pd.isna(cutoff) or (dates > cutoff).any():
            raise ValueError("All defaults must be known by as_of.")
        keep = times <= cutoff
        flows, times = flows.loc[keep], times.loc[keep]
    rate = defaults[discount_rate] if isinstance(discount_rate, str) else discount_rate
    _, (exposure, rates) = _inputs(defaults[ead_col], rate)
    if (rates <= -1).any():
        raise ValueError("Annual effective rates must exceed -100%.")
    pos = ids.get_indexer(flows[foreign])
    elapsed = (times.reset_index(drop=True) - dates.iloc[pos].reset_index(drop=True))
    years = elapsed.dt.total_seconds().to_numpy() / (365 * 86400)
    if (years < 0).any():
        raise ValueError("Cash flow precedes default.")
    pv_factor = np.power(1. + rates[pos], -years)

    def totals(column):
        """Aggregate discounted workout amounts by default identifier with the applicable cash-flow
        sign.

        Parameters
        ----------
        column : str
            Cash-flow field to sum by default identifier.
        """
        if column is None:
            return np.zeros(len(ids))
        amount = flows[column].to_numpy(dtype=float)
        if not np.isfinite(amount).all() or (amount < 0).any():
            raise ValueError("Cash flows must be nonnegative and finite.")
        return np.bincount(pos, weights=amount * pv_factor, minlength=len(ids))

    recovered, costs = totals(recovery_col), totals(cost_col)
    lgd = realized_lgd(exposure, recovered, costs)
    return pd.DataFrame({"ead": exposure, "pv_recoveries": recovered, "pv_costs": costs,
                         "loss": exposure - recovered + costs, "lgd": lgd,
                         "n_flows": np.bincount(pos, minlength=len(ids))}, index=ids)


def expected_loss(pd, lgd, ead):
    """Estimate a performing exposure’s expected monetary loss over a common horizon.

    Parameters
    ----------
    pd : float or array-like
        Probability of default as a fraction between 0 and 1.
    lgd : float or array-like
        Loss per unit of exposure conditional on default, in decimal form.
    ead : float or array-like
        Exposure at default in currency units, on the same basis as related cash flows.

    Returns
    -------
    float or array-like
        PD times LGD times EAD in exposure currency. All components must refer to the same
        observation and risk horizon.

    Notes
    -----
    Supply probabilities and conditional severities as decimal fractions. The product treats the
    supplied conditional LGD and EAD as a joint loss approximation. It does not construct monthly
    survival probabilities or discount future cash flows.

    Examples
    --------
    >>> from polystat.credit.exposure import expected_loss
    >>> round(float(expected_loss(pd=0.02, lgd=0.40, ead=100_000)), 2)
    800.0
    """
    index, (prob, severity, exposure) = _inputs(pd, lgd, ead)
    if ((prob < 0) | (prob > 1)).any():
        raise ValueError("PD must lie in [0, 1].")
    _nonnegative(severity, exposure)
    return _output(prob * severity * exposure, index, "el")
