"""Point-in-time ESG data, explicit scoring rules and coverage-aware carbon accounting."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _fields(frame, columns):
    """Check that each field required by the ESG mapping is present in the input frame.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    columns : sequence of str
        Names of the variables to use, in design order.
    """
    if (not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique
            or len(set(columns)) != len(columns) or not set(columns).issubset(frame)):
        raise ValueError(f"Expected a populated table with distinct fields {columns}.")


def _numeric(series, *, missing=False, low=None, high=None):
    """Convert a measure to numbers and enforce its missing-value policy and optional lower and upper
    bounds.

    Parameters
    ----------
    series : pandas.Series
        Ordered observations for one variable.
    missing : bool, default=False
        Whether missing indicator values are allowed.
    low : float, optional
        Smallest allowed observation on the original scale.
    high : float, optional
        Largest allowed observation on the original scale.
    """
    v = pd.to_numeric(series, errors="raise").astype(float)
    if (np.isinf(v).any() or (not missing and v.isna().any())
            or (low is not None and (v < low).any()) or (high is not None and (v > high).any())):
        raise ValueError(f"Missing, infinite or out-of-range values for {series.name}.")
    return v


def esg_snapshot(data, *, id_col, period_col, published_col, as_of, max_age_days=None):
    """Select the latest reported period then latest available revision for each issuer.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    id_col : str
        Unique observation or entity key used to align records across tables.
    period_col : str
        Observation period used to define reporting cohorts.
    published_col : str
        First publication date, used to exclude information unavailable at the cutoff.
    as_of : date-like
        Information cutoff. Exclude data that became available after this date.
    max_age_days : int, optional
        Maximum age in calendar days of an eligible observation.

    Returns
    -------
    pandas.DataFrame
        Latest eligible issuer observations available as of the cutoff date, subject to the maximum
        age.
    """
    _fields(data, [id_col, period_col, published_col])
    if data[id_col].isna().any() or {"age_days", "stale"}.intersection(data):
        raise ValueError("Missing issuer or conflict with output fields age_days and stale.")
    if max_age_days is not None and (not np.isfinite(max_age_days) or max_age_days < 0):
        raise ValueError("Invalid staleness limit.")
    cutoff = pd.to_datetime(as_of, utc=True)
    records = data.copy()
    for c in (period_col, published_col):
        records[c] = pd.to_datetime(records[c], utc=True)
    if (pd.isna(cutoff) or records[[period_col, published_col]].isna().any().any()
            or (records[period_col] > records[published_col]).any()):
        raise ValueError("Report periods must end on or before publication.")
    known = records.loc[records[published_col] <= cutoff]
    if known.duplicated([id_col, period_col, published_col]).any():
        raise ValueError("Ambiguous issuer, period and publication time.")
    result = (known.sort_values([period_col, published_col])
             .drop_duplicates(id_col, keep="last").set_index(id_col))
    result["age_days"] = (cutoff - result[period_col]).dt.days
    result["stale"] = False if max_age_days is None else result.age_days > max_age_days
    return result


def esg_coverage(exposures, snapshot, indicators):
    """Reconcile the full book, including absent issuers, against dated disclosures.

    Exposures are positive or zero amounts aggregated by issuer. The four
    amounts are mutually exclusive. Stale records take precedence over gaps.

    Parameters
    ----------
    exposures : pandas.Series
        Position values aligned with the issuer snapshot.
    snapshot : pandas.DataFrame
        Issuer observations available at the requested reporting date.
    indicators : sequence of str
        Fields whose nonmissing exposure coverage is measured.

    Returns
    -------
    pandas.DataFrame
        Coverage by field, including the share of exposure supported by observed data.
    """
    columns = list(indicators)
    if (not isinstance(exposures, pd.Series) or not exposures.index.is_unique or exposures.index.hasnans
            or not isinstance(snapshot, pd.DataFrame) or not snapshot.index.is_unique or snapshot.index.hasnans
            or not snapshot.columns.is_unique or not columns or len(set(columns)) != len(columns)
            or not set(["stale", *columns]).issubset(snapshot) or snapshot.stale.isna().any()
            or not pd.api.types.is_bool_dtype(snapshot.stale)):
        raise ValueError("Provide unique issuer keys, a dated snapshot and indicator names.")
    weights = _numeric(exposures, low=0.)
    if weights.sum() <= 0:
        raise ValueError("Require positive exposure.")
    present = weights.index.isin(snapshot.index)
    aligned = snapshot.reindex(weights.index)
    stale = aligned.stale.eq(True).fillna(False).to_numpy(bool)
    rows = []
    for col in columns:
        known = _numeric(aligned[col], missing=True).notna().to_numpy()
        usable = present & ~stale & known
        rows.append(dict(indicator=col, total=weights.sum(), unreported=weights[~present].sum(),
                         stale=weights[stale].sum(), missing=weights[present & ~stale & ~known].sum(),
                         covered=weights[usable].sum(), coverage=weights[usable].sum()/weights.sum()))
    return pd.DataFrame(rows).set_index("indicator")


@dataclass(frozen=True)
class ESGIndicator:
    """A raw indicator mapped linearly to 0 at bad and 100 at good, clipped outside.

    Attributes
    ----------
    column : str
        Source measure in the issuer data.
    pillar : str
        Environmental, social or governance dimension receiving the score.
    bad : float
        Raw levels mapped to the worst and best score respectively. Their ordering determines the
        preferred direction.
    good : float
        Raw levels mapped to the worst and best score respectively. Their ordering determines the
        preferred direction.
    weight : float, default=1.0
        Relative importance within the pillar.
    """
    column: str
    pillar: str
    bad: float
    good: float
    weight: float = 1.


def esg_scores(data, indicators, *, pillar_weights=None, min_coverage=1.,
               controversy_col=None, exclusion_at=None):
    """Score E, S and G separately, reporting coverage before any renormalisation.

    Controversies use an explicit severity threshold. A missing severity leaves
    eligibility unknown. The exclusion flag is independent of the aggregate score.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    indicators : sequence
        ESGIndicator definitions specifying direction, pillar and relative weight.
    pillar_weights : mapping, optional
        Relative importance of the pillars in the aggregate score.
    min_coverage : float, default=1.0
        Required observed fraction of indicator weight before reporting a score.
    controversy_col : str, optional
        Recorded controversy severity level.
    exclusion_at : float, optional
        Severity threshold used to flag exclusions.

    Returns
    -------
    pandas.DataFrame
        Issuer scores, coverage and exclusion diagnostics. Interpret scores only for observations
        meeting the stated coverage rule.
    """
    rules = list(indicators)
    pillars = ("E", "S", "G")
    weights = dict.fromkeys(pillars, 1.) if pillar_weights is None else dict(pillar_weights)
    if (set(weights) != set(pillars) or set(r.pillar for r in rules) != set(pillars)
            or not 0 < min_coverage <= 1 or any(not np.isfinite(v) or v <= 0 for v in weights.values())):
        raise ValueError("Provide positive weights and rules for all three pillars.")
    if (controversy_col is None) != (exclusion_at is None):
        raise ValueError("Provide both a controversy field and a severity threshold.")
    _fields(data, [r.column for r in rules] + ([] if controversy_col is None else [controversy_col]))
    result = pd.DataFrame(index=data.index)
    for pillar in pillars:
        numer = pd.Series(0., index=data.index)
        denom = numer.copy()
        total = 0.
        for rule in rules:
            if rule.pillar != pillar:
                continue
            if (not np.isfinite([rule.weight, rule.bad, rule.good]).all()
                    or rule.weight <= 0 or rule.bad == rule.good):
                raise ValueError("Indicator bounds must be distinct and weights positive.")
            value = _numeric(data[rule.column], missing=True)
            score = 100 * ((value - rule.bad) / (rule.good - rule.bad)).clip(0, 1)
            numer += score.fillna(0.) * rule.weight
            denom += score.notna() * rule.weight
            total += rule.weight
        coverage = denom / total
        result[pillar + "_coverage"] = coverage
        result[pillar] = (numer / denom.where(denom > 0)).where(coverage >= min_coverage)
    result["esg"] = sum(weights[p] * result[p] for p in pillars) / sum(weights.values())
    if controversy_col is not None:
        if not np.isfinite(exclusion_at) or exclusion_at < 0:
            raise ValueError("Invalid controversy threshold.")
        severity = _numeric(data[controversy_col], low=0, missing=True)
        result["excluded"] = severity.ge(exclusion_at).astype("boolean").where(severity.notna())
    return result


@dataclass
class CarbonFootprint:
    """Store financed-emission measures with the underlying position table and portfolio coverage
    information.

    Attributes
    ----------
    detail : pandas.DataFrame
        Row-level contributions underlying the aggregate results.
    summary : pandas.Series
        Aggregate results across observations.
    by_group : pandas.DataFrame
        Exposure, coverage and footprint statistics by reporting group.
    """
    detail: pd.DataFrame
    summary: pd.Series
    by_group: pd.DataFrame


def _carbon_metrics(tab):
    """Aggregate carbon and coverage metrics from position-level values using their eligible
    denominators.

    Parameters
    ----------
    tab : pandas.DataFrame
        Financed amounts and issuer carbon measures to aggregate.
    """
    w = tab.exposure
    total = w.sum()
    result = {"exposure": total, "issuers": len(tab)}
    for suffix in ("12", "3"):
        intensity = tab["intensity_" + suffix]
        emissions = tab["financed_" + suffix]
        covered = w[intensity.notna()].sum()
        result["waci_" + suffix] = (w * intensity).sum() / covered if covered > 0 else np.nan
        result["waci_coverage_" + suffix] = covered / total if total else np.nan
        result["financed_" + suffix] = emissions.sum(min_count=1)
        result["financed_coverage_" + suffix] = w[emissions.notna()].sum() / total if total else np.nan
    if "quality" in tab:
        covered = w[tab.quality.notna()].sum()
        result["weighted_quality"] = (w * tab.quality).sum() / covered if covered else np.nan
        result["quality_coverage"] = covered / total if total else np.nan
    return pd.Series(result)


def carbon_footprint(data, *, id_col, exposure_col, revenue_col, value_col,
                     scope1_col, scope2_col, scope3_col=None, group_col=None, quality_col=None):
    """Corporate positions, one aggregated amount per issuer, in a common currency.

    Emissions are tonnes of CO2e. WACI is per million revenue, normalized over
    covered positions. The attribution denominator is supplied for each issuer.
    Missing observations never become reported zero emissions.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    id_col : str
        Unique observation or entity key used to align records across tables.
    exposure_col : str
        Exposure used to weight observations or scale rates.
    revenue_col : str
        Annual issuer revenue in the currency used for costs and exposure.
    value_col : str
        Issuer valuation denominator for attributing emissions to financed exposure.
    scope1_col : str
        Direct emissions from controlled sources, in tonnes of CO2 equivalent.
    scope2_col : str
        Indirect emissions from purchased energy, in tonnes of CO2 equivalent.
    scope3_col : str, optional
        Other value-chain emissions, in the same units and period as direct emissions.
    group_col : str, optional
        Sector or portfolio label defining footprint subtotals.
    quality_col : str, optional
        Data-quality indicator describing the underlying emissions estimate.

    Returns
    -------
    CarbonFootprint
        Position-level attributed emissions, aggregate indicators and optional group totals.
        Distinguish absolute financed emissions from intensities.
    """
    fields = [id_col, exposure_col, revenue_col, value_col, scope1_col, scope2_col]
    _fields(data, fields + [c for c in (scope3_col, group_col, quality_col) if c is not None])
    if not data[id_col].is_unique or data[id_col].isna().any():
        raise ValueError("Aggregate to one row per issuer first.")
    frame = data.set_index(id_col)
    amount = _numeric(frame[exposure_col], low=0.)
    if amount.sum() <= 0:
        raise ValueError("Require positive portfolio exposure.")
    rev = _numeric(frame[revenue_col], low=0., missing=True)
    value = _numeric(frame[value_col], low=0., missing=True)
    attribution = amount / value.where(value > 0)
    if (attribution > 1.).any():
        raise ValueError("Attribution above 100%. Check currency, consolidation and denominator.")
    out = pd.DataFrame({"exposure": amount, "attribution": attribution}, index=frame.index)
    out["emissions_12"] = (_numeric(frame[scope1_col], low=0., missing=True)
                           + _numeric(frame[scope2_col], low=0., missing=True))
    out["emissions_3"] = np.nan if scope3_col is None else _numeric(frame[scope3_col], low=0., missing=True)
    for suffix in ("12", "3"):
        out["intensity_" + suffix] = 1e6 * out["emissions_" + suffix] / rev.where(rev > 0)
        out["financed_" + suffix] = attribution * out["emissions_" + suffix]
    if quality_col is not None:
        out["quality"] = _numeric(frame[quality_col], low=1., high=5., missing=True)
    grouped = pd.DataFrame()
    if group_col is not None:
        out["group"] = frame[group_col]
        rows = {name: _carbon_metrics(group)
                for name, group in out.groupby("group", observed=True, dropna=False, sort=False)}
        grouped = pd.DataFrame(rows).T.rename_axis("group")
    return CarbonFootprint(out, _carbon_metrics(out), grouped)
