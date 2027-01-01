"""Construct default outcomes without turning right-censored loans into non-defaults."""
import numpy as np
import pandas as pd


def default_target(data, *, reference_col, default_date_col, observed_until_col, months=12):
    """Return a nullable default flag on (reference, reference + months].

    An event observed within the window resolves the target even if follow-up ends
    early. A loan already in default at reference is outside the performing cohort.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    reference_col : str
        Date at which a performing exposure enters the cohort.
    default_date_col : str
        Date of entry into default.
    observed_until_col : str
        Last date of reliable follow-up, used to detect right censoring.
    months : int, default=12
        Horizon in whole calendar months.

    Returns
    -------
    pandas.Series
        Nullable binary label. One indicates default within the horizon. An incomplete event-free
        follow-up remains missing.
    """
    if not isinstance(months, (int, np.integer)) or months <= 0:
        raise ValueError("months must be a positive integer.")
    fields = [reference_col, default_date_col, observed_until_col]
    if len(set(fields)) != 3 or not data.columns.is_unique or not set(fields).issubset(data):
        raise ValueError("Reference, event and observation end must be distinct columns.")
    ref, event, last = (pd.to_datetime(data[c], errors="raise") for c in fields)
    if ref.isna().any() or last.isna().any() or (last < ref).any():
        raise ValueError("Incomplete or inconsistent observation dates.")
    horizon = ref + pd.DateOffset(months=int(months))
    outcome = pd.Series(pd.NA, index=data.index, dtype="Int8", name="default")
    outcome.loc[(last >= horizon) & (event.isna() | (event > horizon))] = 0
    outcome.loc[(event > ref) & (event <= horizon) & (event <= last)] = 1
    return outcome


def default_rates(data, *, cohort_col, default_col, segment_col=None, id_col=None):
    """Return cohort rates and their equally weighted and pooled means per segment.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    cohort_col : str
        Entry date or vintage defining the denominator of each default rate.
    default_col : str
        Realized default flag, 1 for default and 0 for no default.
    segment_col : str, optional
        Population segment used for separate estimates and comparisons.
    id_col : str, optional
        Unique observation or entity key used to align records across tables.

    Returns
    -------
    tuple
        Cohort-specific rates and pooled totals with their counts. Compare rates only at matching
        performance horizons.
    """
    fields = [c for c in (cohort_col, default_col, segment_col, id_col) if c is not None]
    if (len(set(fields)) != len(fields) or data.empty or not data.columns.is_unique
            or not set(fields).issubset(data) or data[fields].isna().any().any()
            or not data[default_col].isin([0, 1]).all()):
        raise ValueError("Require complete, distinct cohort fields and binary labels.")
    if id_col is not None and data.duplicated([cohort_col, id_col]).any():
        raise ValueError("More than one row per entity and cohort.")
    frame = pd.DataFrame({"segment": "all" if segment_col is None else data[segment_col],
                          "cohort": data[cohort_col], "event": data[default_col].astype(int)})
    by_period = frame.groupby(["segment", "cohort"], observed=True)["event"].agg(
        n="size", defaults="sum", rate="mean").reset_index()
    totals = by_period.groupby("segment", observed=True).agg(
        cohorts=("rate", "size"), n=("n", "sum"), defaults=("defaults", "sum"),
        mean_rate=("rate", "mean"))
    totals["pooled_rate"] = totals.defaults / totals.n
    return by_period, totals
