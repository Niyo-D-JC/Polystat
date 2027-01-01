"""Mature-vintage workout projections and empirical downturn calibration."""
from ..progress import track
import numpy as np
import pandas as pd

from .exposure import workout_lgd
from .ifrs9 import _check_columns


def project_workouts(defaults, flows, *, id_col, default_date_col, ead_col, closed_date_col,
                     date_col, recovery_col, discount_rate, as_of, horizon_days,
                     cost_col=None, flow_id_col=None, segment_col=None, min_reference=5,
                     recovery_haircut=0., cost_uplift=0.):
    """Estimate unobserved recovery and cost tails in default-date present values.

    Match open episodes to mature episodes from the same segment still in workout
    at the same age. Include mature cases with no subsequent cash flow. A closed
    episode or one at the observation horizon retains its actual cash flows.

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
    closed_date_col : str
        Resolution date. Missing or later dates indicate ongoing recovery at the cutoff.
    date_col : str
        Date associated with each record.
    recovery_col : str
        Cash received from recoveries, expressed as a positive amount.
    discount_rate : float or array-like
        Annual effective discount rate as a decimal, applied from the default date.
    as_of : date-like
        Information cutoff. Exclude data that became available after this date.
    horizon_days : int
        Number of days from default defining the projection window.
    cost_col : str, optional
        Collection expenses as positive amounts, deducted from recoveries.
    flow_id_col : str, optional
        Unique cash-flow key used to detect duplicate entries.
    segment_col : str, optional
        Population segment used for separate estimates and comparisons.
    min_reference : int, default=5
        Minimum number of comparable observations needed to estimate remaining cash flows.
    recovery_haircut : float, default=0.0
        Fractional reduction applied to projected collections.
    cost_uplift : float, default=0.0
        Fractional increase applied to projected expenses.

    Returns
    -------
    pandas.DataFrame
        Discounted realized and estimated remaining collections, costs and loss per case.
        Projections are conditional on the supplied reference population.
    """
    if (not isinstance(horizon_days, (int, np.integer)) or horizon_days < 1
            or not isinstance(min_reference, (int, np.integer)) or min_reference < 1
            or not 0 <= recovery_haircut <= 1 or not np.isfinite(cost_uplift) or cost_uplift < 0):
        raise ValueError("Invalid workout horizon, minimum reference count or stress assumption.")
    cols = [id_col, default_date_col, ead_col, closed_date_col]
    if segment_col is not None:
        cols.append(segment_col)
    _check_columns(defaults, cols)
    cutoff = pd.Timestamp(as_of)
    out = workout_lgd(defaults, flows, id_col=id_col, default_date_col=default_date_col,
                      ead_col=ead_col, date_col=date_col, recovery_col=recovery_col,
                      cost_col=cost_col, discount_rate=discount_rate, flow_id_col=flow_id_col,
                      as_of=cutoff).rename(columns={"lgd": "observed_lgd"})
    starts = pd.to_datetime(defaults[default_date_col]).reset_index(drop=True)
    closes = pd.to_datetime(defaults[closed_date_col]).reset_index(drop=True)
    if (closes < starts).any():
        raise ValueError("Closing date precedes default.")
    age = (cutoff - starts).dt.total_seconds().to_numpy() / 86400
    closed = (closes <= cutoff).to_numpy()
    closing_age = (closes - starts).dt.total_seconds().to_numpy() / 86400
    closing_age = np.where(closed, closing_age, np.inf)
    segments = (np.repeat("all", len(out)) if segment_col is None
                else defaults[segment_col].to_numpy())
    if pd.isna(segments).any():
        raise ValueError("Missing recovery segment.")
    rates = (defaults[discount_rate].to_numpy(float) if isinstance(discount_rate, str)
             else np.broadcast_to(np.asarray(discount_rate, float), age.shape))
    times = pd.to_datetime(flows[date_col])
    known = times <= cutoff
    foreign = id_col if flow_id_col is None else flow_id_col
    owner = out.index.get_indexer(flows.loc[known, foreign])
    delay = times[known].reset_index(drop=True) - starts.iloc[owner].reset_index(drop=True)
    day = delay.dt.total_seconds().to_numpy() / 86400
    ead = out.ead.to_numpy()
    discount = (1 + rates[owner]) ** (-day/365) / ead[owner]
    cash = flows.loc[known, recovery_col].to_numpy(float) * discount
    costs = (np.zeros(len(day)) if cost_col is None else
             flows.loc[known, cost_col].to_numpy(float) * discount)
    mature = age >= horizon_days
    status = np.where(closed, "closed", np.where(mature, "horizon", "projected")).astype(object)
    reference_n = np.zeros(len(out), int)
    future_cash = np.zeros(len(out))
    future_cost = np.zeros(len(out))
    # Reuse the same reference set for episodes opened together in a segment.
    open_cases = pd.DataFrame({"segment": segments, "age": age})
    open_cases = open_cases.loc[~closed & ~mature]
    for (segment, days), group in track(open_cases.groupby(["segment", "age"], sort=False), "Recouvrements ouverts"):
        targets = group.index.to_numpy()
        peers = (segments == segment) & mature & (closing_age > days)
        n = peers.sum()
        reference_n[targets] = n
        if n < min_reference:
            status[targets] = "insufficient_history"
            future_cash[targets] = future_cost[targets] = np.nan
            continue
        mask = peers[owner] & (day > days) & (day <= horizon_days)
        future_cash[targets] = ead[targets] * cash[mask].sum() / n * (1 - recovery_haircut)
        future_cost[targets] = ead[targets] * costs[mask].sum() / n * (1 + cost_uplift)
    out["age_days"] = age
    out["status"] = status
    out["reference_n"] = reference_n
    out["future_pv_recoveries"] = future_cash
    out["future_pv_costs"] = future_cost
    out["projected_loss"] = out.loss - future_cash + future_cost
    out["projected_lgd"] = out.projected_loss / out.ead
    return out


def downturn_lgd(data, *, lgd_col, period_col, downturn_periods, segment_col=None,
                 id_col=None, min_defaults=1):
    """Benchmark default-weighted mean losses against explicitly selected adverse windows.

    Supply a mapping of window name to periods. Report each window and the maximum
    supported mean floored at the long-run mean. Missing coverage blocks calibration.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    lgd_col : str
        Loss given default per unit of exposure, expressed as a fraction.
    period_col : str
        Observation period used to define reporting cohorts.
    downturn_periods : sequence
        Period labels identified as adverse before measuring loss severity.
    segment_col : str, optional
        Population segment used for separate estimates and comparisons.
    id_col : str, optional
        Unique observation or entity key used to align records across tables.
    min_defaults : int, default=1
        Minimum default count supporting an estimate.

    Returns
    -------
    pandas.DataFrame
        Observed loss levels and downturn comparisons by segment and reference window.
    """
    columns = [c for c in [lgd_col, period_col, segment_col, id_col] if c is not None]
    _check_columns(data, columns)
    if (not downturn_periods or not isinstance(min_defaults, (int, np.integer))
            or min_defaults < 1 or data[columns].isna().any().any()
            or not np.isfinite(data[lgd_col].to_numpy(float)).all()):
        raise ValueError("Complete default observations and named downturn windows required.")
    if id_col is not None and not data[id_col].is_unique:
        raise ValueError("Use one row per default episode.")
    windows = {name: list(periods) for name, periods in downturn_periods.items()}
    if not all(windows.values()):
        raise ValueError("Empty downturn window.")
    groups = ([("all", data)] if segment_col is None
              else data.groupby(segment_col, observed=True, sort=False))
    rows = []
    for segment, frame in track(groups, "Fenêtres par segment"):
        mean = frame[lgd_col].astype(float).mean()
        observations = []
        for name, periods in windows.items():
            selected = frame[frame[period_col].isin(periods)]
            supported = (len(selected) >= min_defaults
                         and set(periods).issubset(selected[period_col].unique()))
            observations.append(dict(segment=segment, window=name, n_total=len(frame), n=len(selected),
                                     long_run=mean, observed=selected[lgd_col].astype(float).mean(),
                                     supported=supported))
        complete = all(row["supported"] for row in observations)
        target = (max(0., mean, max(row["observed"] for row in observations))
                  if complete else np.nan)
        for row in observations:
            rows.append(dict(**row, downturn_lgd=target, uplift=target - mean,
                             status="ok" if complete else "insufficient_history"))
    return pd.DataFrame(rows).set_index(["segment", "window"])
