"""Training-only checks for outcome proxies, missingness and decision-time availability."""
import numpy as np
import pandas as pd

from .data import as_frame


def aligned(value, index, name):
    """Return a positional Series only after checking size, dimensionality and pandas alignment.

    Parameters
    ----------
    value : array-like
        Observation-level inputs to align with the reference index.
    index : pandas.Index
        Row labels used to align values and restore the output order.
    name : str
        Human-readable identifier used in tables and diagnostic messages.

    Returns
    -------
    pandas.Series
        Values on the reference index in the required row order.
    """
    if isinstance(value, pd.Series) and not value.index.equals(index):
        raise ValueError(f"{name} must have the same index and order as X.")
    if np.ndim(value) != 1 or len(value) != len(index):
        raise ValueError(f"Expected one {name} per observation.")
    return pd.Series(np.asarray(value), index=index)


def leakage_audit(X, y, *, availability=None, decision_time=None):
    """Check predictors on training observations only and report reasons independently of field names.

    availability maps features to an operational fraction in [0,1] or aligned dates of
    availability. Dates require decision_time. Missing dates count as unavailable.
    A perfect outcome proxy is a reason to quarantine a feature pending provenance review,
    not proof of when the field was collected.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    availability : mapping, optional
        Availability dates by predictor for comparison with the decision cutoff.
    decision_time : array-like, optional
        Latest information timestamp admissible for each decision.

    Returns
    -------
    pandas.DataFrame
        Potential leakage evidence per predictor. Investigate availability and construction before
        exclusion.
    """
    d = as_frame(X)
    target = aligned(y, d.index, "target")
    availability = {} if availability is None else availability
    if d.empty or target.isna().any() or set(availability)-set(d):
        raise ValueError("Check outcome and availability keys.")
    if decision_time is not None:
        decision_time = aligned(decision_time, d.index, "decision time")
        if decision_time.isna().any():
            raise ValueError("Incomplete decision times.")
    distinct = target.nunique()
    codes = pd.factorize(target)[0]
    numeric_y = pd.to_numeric(target, errors="coerce").to_numpy(float)
    rows = []
    for c, x in d.items():
        reasons = []
        available = availability.get(c)
        late = 0
        if available is None:
            rate = np.nan
        elif np.isscalar(available):
            rate = float(available)
            if not 0 <= rate <= 1:
                raise ValueError("Operational availability must be in [0,1].")
        else:
            if decision_time is None:
                raise ValueError("Dated availability requires decision_time.")
            dates = aligned(available, d.index, "availability")
            late = int((dates > decision_time).sum())
            rate = float((dates.notna() & (dates <= decision_time)).mean())
        if late or rate == 0:
            reasons.append("unavailable")
        mask = x.isna().to_numpy()
        if distinct > 1:
            if x.astype(object).equals(target.astype(object)):
                reasons.append("target_copy")
            elif distinct == 2 and (np.array_equal(mask, codes) or np.array_equal(~mask, codes)):
                reasons.append("missingness_proxy")
            elif not mask.any() and len(x) >= 10:
                if x.nunique() == distinct <= min(20, len(x)//5):
                    if np.array_equal(pd.factorize(x)[0], codes):
                        reasons.append("recoded_target")
                if not reasons and pd.api.types.is_numeric_dtype(x) and np.isfinite(numeric_y).all():
                    v = x.to_numpy(float)
                    if np.isfinite(v).all() and np.ptp(v) and np.ptp(numeric_y):
                        a = (v-v.min())/np.ptp(v)
                        b = (numeric_y-numeric_y.min())/np.ptp(numeric_y)
                        if np.max(abs(a-b)) < 1e-10 or np.max(abs(a+b-1)) < 1e-10:
                            reasons.append("affine_target")
        rows.append(dict(variable=c, leakage=any(r != "unavailable" for r in reasons),
                         blocked=bool(reasons), reason=", ".join(reasons), late=late,
                         availability=rate, missing=float(mask.mean())))
    return pd.DataFrame(rows).set_index("variable")
