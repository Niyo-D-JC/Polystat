"""Fold-local feature engineering for tabular prediction and ordered measurements."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .data import as_frame
from .execution import lazy_option
from .features import FeatureRecipe


def _names(columns):
    """Normalize a single name or ordered collection without splitting strings into characters.

    Parameters
    ----------
    columns : str or iterable
        Unique text labels in the order to preserve.
    """
    names = [columns] if isinstance(columns, str) else list(columns)
    if not names or not all(isinstance(c, str) and c for c in names) or len(set(names)) != len(names):
        raise ValueError("Provide unique, nonempty column names.")
    return names


@lazy_option
def join_lookup(data, lookup, *, keys, columns=None):
    """Attach pre-existing attributes, rejecting ambiguous keys and column overwrites.

    Unmatched rows retain missing attributes. Only join attributes already available
    at prediction time. Use historical as-of features for changing reference data.

    Parameters
    ----------
    data : table
        Observations on the left. Their number, order and pandas index are preserved.
    lookup : table
        Dimension table with one row per key and no missing key components.
    keys : str or list of str
        Shared column names, including every part of a composite key.
    columns : sequence, optional
        Attributes to bring across. By default include every non-key attribute.
    lazy : bool
        Defer reading and joining until collection.
    """
    left, right, keys = as_frame(data), as_frame(lookup), _names(keys)
    fields = [c for c in right if c not in keys] if columns is None else _names(columns)
    if right[keys].isna().any().any() or right.duplicated(keys).any() or set(fields) & set(left):
        raise ValueError("Lookup keys must be complete and unique, with no overlapping attributes.")
    out = left.merge(right[keys + fields], on=keys, how="left", sort=False, validate="m:1")
    out.index = left.index
    return out


def _times(frame, time_col, groups):
    """Check that the time order is defined unambiguously within each entity.

    Parameters
    ----------
    frame : DataFrame
        Observations on which to establish order.
    time_col : str
        Timestamp or ordered numeric measurement index.
    groups : list
        Columns separating independent histories.
    """
    t = frame[time_col]
    if not (pd.api.types.is_numeric_dtype(t) or pd.api.types.is_datetime64_any_dtype(t)):
        raise ValueError("Convert the time field to datetime or a numeric index first.")
    keys = [*groups, time_col]
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Time and group keys must be complete with unique times per group.")


@lazy_option
def ordered_features(data, *, time_col, columns, group_col=None, shifts=(1,), retrospective=False):
    """Compute row offsets and differences within each independent, sorted history.

    Use this on measurements already visible at each decision. For strict validation
    against a frozen training history, use the lag operation of CompetitionFeatures.
    The original row order and index are restored, including repeated index labels.

    Parameters
    ----------
    data : table
        A single observed history or panel. Never include a future response.
    time_col : str
        Unique numeric or datetime order within each group.
    columns : str or sequence
        Numeric measurements known at observation time.
    group_col : str or sequence, optional
        Independent histories. Omit for a single series.
    shifts : sequence of int
        Positive distances in rows to previous observations. Negative distances
        access subsequent observations only in explicitly retrospective analysis.
    retrospective : bool
        Allow future measurements for offline reconstruction only.
    lazy : bool
        Defer materialization and feature construction.
    """
    d = as_frame(data)
    groups = [] if group_col is None else _names(group_col)
    _times(d, time_col, groups)
    fields = _names(columns)
    shifts = tuple(shifts)
    if not shifts or any(type(k) is not int or not k or (k < 0 and retrospective is not True) for k in shifts):
        raise ValueError("Use positive row offsets. Leads require retrospective=True.")
    ordered = d.reset_index(drop=True).sort_values(time_col, kind="stable")
    values = ordered[fields].astype(float)
    source = values.groupby([ordered[g] for g in groups], sort=False, observed=True) if groups else values
    for k in shifts:
        shifted = source.shift(k)
        for c in fields:
            suffix = ("lag" if k > 0 else "lead") + str(abs(k))
            key = f"{c}__{suffix}"
            if key in d or key + "_diff" in d:
                raise ValueError(f"Duplicate feature {key}.")
            d[key] = shifted[c].sort_index().to_numpy()
            d[key + "_diff"] = (values[c] - shifted[c]).sort_index().to_numpy()
    return d


def _bearing(block):
    """Return initial direction clockwise from north, leaving coincident points undefined.

    Parameters
    ----------
    block : DataFrame
        Start latitude, longitude and end latitude, longitude in degrees.
    """
    if block.shape[1] != 4:
        raise ValueError("Bearing needs two latitude/longitude pairs.")
    a, b, c, d = block.to_numpy(dtype=float, na_value=np.nan).T
    if np.any((np.abs(a) > 90) | (np.abs(c) > 90) | (np.abs(b) > 180) | (np.abs(d) > 180)):
        raise ValueError("Coordinates outside the geographic range.")
    a, c, delta = np.radians([a, c, d - b])
    x = np.cos(a) * np.sin(c) - np.sin(a) * np.cos(c) * np.cos(delta)
    y = np.sin(delta) * np.cos(c)
    return np.where(np.hypot(x, y) < 1e-14, np.nan, np.degrees(np.arctan2(y, x)) % 360)


class CompetitionFeatures(TransformerMixin, BaseEstimator):
    """Fit ordered recipes, imputation and a missingness filter on one training fold.

    Each operation has a kind and a unique output name. Operations may refer to
    earlier outputs. Counts and grouped statistics are mapped from training rows
    only. Lag and lag_diff use strictly earlier rows from the fitted history.
    Inspect retained_, dropped_ and fill_ after training.

    Parameters
    ----------
    operations : sequence of dict
        FeatureRecipe operations plus calendar, cross, cyclic, bearing, threshold,
        count, frequency, aggregate, ordinal, lag and lag_diff. See the competition guide.
    fill : mapping, optional
        Column to mean, median, mode or constant. Applied to inputs before operations.
    max_missing : float, optional
        Drop columns missing at least this fraction before filling. None disables filtering.
    drop : sequence
        Raw or derived columns to remove after computing the full recipe.
    """

    def __init__(self, operations=(), *, fill=None, max_missing=None, drop=()):
        """Configure independent, cloneable fold transformations.

        Parameters
        ----------
        operations : sequence
            Ordered dictionaries describing feature definitions.
        fill : mapping, optional
            Training statistics or literal constants by input name.
        max_missing : float, optional
            Inclusive threshold in (0, 1] computed on the training partition.
        drop : sequence
            Intermediate fields excluded from the final design.
        """
        self.operations = operations
        self.fill = fill
        self.max_missing = max_missing
        self.drop = drop

    def fit(self, X, y=None):
        """Learn support, imputation and mappings from predictor columns alone.

        Parameters
        ----------
        X : table
            Training features with unique text column names.
        y : array, optional
            Accepted for sklearn compatibility and ignored.
        """
        self._learn(as_frame(X))
        return self

    def fit_transform(self, X, y=None):
        """Return the fitted training design without repeating recipe evaluation.

        Parameters
        ----------
        X : table
            Training predictors.
        y : array, optional
            Ignored response for pipeline compatibility.
        """
        return self._learn(as_frame(X))

    def _learn(self, x):
        """Store only the fold-specific state needed by future transformations.

        Parameters
        ----------
        x : DataFrame
            Private copy of the training observations.
        """
        if self.max_missing is not None and not 0 < self.max_missing <= 1:
            raise ValueError("max_missing must be in (0, 1].")
        self.input_columns_ = list(x)
        self.dropped_ = [] if self.max_missing is None else list(x.columns[x.isna().mean() >= self.max_missing])
        self.fill_ = {}
        for col, method in (self.fill or {}).items():
            if col not in x:
                raise ValueError(f"Unknown fill column {col}.")
            if method in ("mean", "median", "mode"):
                if not x[col].notna().any():
                    if col in self.dropped_:
                        continue
                    raise ValueError(f"No training data for {col}.")
                method = x[col].mode().iloc[0] if method == "mode" else getattr(x[col], method)()
            self.fill_[col] = method
        self.state_ = {}
        result = self._apply(x, True)
        self.retained_ = list(result)
        return result

    @lazy_option
    def transform(self, X):
        """Apply frozen mappings and return the training column order.

        Parameters
        ----------
        X : table
            Observations with all input fields. Extra columns are ignored.
        lazy : bool
            Return a deferred transformation.
        """
        check_is_fitted(self, "retained_")
        return self._apply(as_frame(X)[self.input_columns_].copy(), False)[self.retained_]

    def _apply(self, x, learning):
        """Evaluate expressions in dependency order without changing caller data.

        Parameters
        ----------
        x : DataFrame
            Working copy with the agreed input schema.
        learning : bool
            Whether to estimate aggregation tables and historical values.
        """
        for c, value in self.fill_.items():
            if isinstance(x[c].dtype, pd.CategoricalDtype) and value not in x[c].cat.categories:
                x[c] = x[c].cat.add_categories([value])
            if pd.api.types.is_integer_dtype(x[c]) and isinstance(value, (float, np.floating)):
                x[c] = x[c].astype(float)
            x[c] = x[c].fillna(value)
        for op in self.operations:
            kind, name = op["kind"], op["name"]
            if name in x:
                raise ValueError(f"Would overwrite {name}.")
            if kind in ("count", "frequency", "aggregate", "ordinal"):
                by = _names(op["by"])
                if learning:
                    group = x.groupby(by, observed=True, dropna=False, sort=False)
                    if kind == "aggregate":
                        stat = op["stat"]
                        if stat not in ("min", "mean", "max", "std", "median", "sum", "nunique"):
                            raise ValueError("Unsupported grouped statistic.")
                        mapping = group[op["a"]].agg(stat)
                    elif kind == "ordinal":
                        mapping = group.size()
                        mapping.iloc[:] = np.arange(len(mapping))
                    else:
                        mapping = group.size()
                        if kind == "frequency":
                            mapping = mapping / len(x)
                    self.state_[name] = mapping
                keys = pd.MultiIndex.from_frame(x[by]) if len(by) > 1 else pd.Index(x[by[0]])
                default = {"ordinal": -1, "aggregate": np.nan}.get(kind, 0)
                x[name] = self.state_[name].reindex(keys, fill_value=default).to_numpy()
            elif kind in ("lag", "lag_diff"):
                t, col, k = op["time"], op["a"], op.get("shift", 1)
                by = _names(op["by"]) if "by" in op else []
                if type(k) is not int or k <= 0 or col in [t, *by]:
                    raise ValueError("Use a positive lag and distinct series keys.")
                if learning:
                    _times(x, t, by)
                    self.state_[name] = x[by + [t, col]].sort_values(t).copy()
                if x[by + [t]].isna().any().any():
                    raise ValueError("Missing time or history key.")
                history = self.state_[name]
                values = history[col].astype(float)
                if k > 1:
                    grouped = values.groupby([history[c] for c in by], observed=True) if by else values
                    values = grouped.shift(k - 1)
                left = x[by + [t]].reset_index(drop=True).sort_values(t)
                right = history[by + [t]].assign(**{name: values.to_numpy()})
                past = pd.merge_asof(left, right, on=t, by=by or None, allow_exact_matches=False)
                lag = pd.Series(past[name].to_numpy(), index=left.index).sort_index().to_numpy()
                x[name] = lag if kind == "lag" else x[col].astype(float) - lag
            elif kind == "calendar":
                ts = pd.to_datetime(x[op["a"]], format=op.get("format"), errors="raise").dt
                part = op["part"]
                if part == "week":
                    x[name] = ts.isocalendar().week.astype(float)
                elif part == "date":
                    x[name] = ts.normalize()
                elif part in ("year", "quarter", "month", "day", "weekday", "hour", "minute"):
                    x[name] = getattr(ts, part)
                else:
                    raise ValueError(f"Unknown calendar part {part}.")
            elif kind == "cyclic":
                period = float(op["period"])
                if not np.isfinite(period) or period <= 0 or name + "_sin" in x or name + "_cos" in x:
                    raise ValueError("Use a positive period and unused sine/cosine names.")
                angle = x[op["a"]].astype(float) * (2 * np.pi / period)
                x[name + "_sin"], x[name + "_cos"] = np.sin(angle), np.cos(angle)
            elif kind == "cross":
                fields = _names(op["columns"])
                x[name] = pd.MultiIndex.from_frame(x[fields].astype("string")).to_flat_index().map(repr)
            elif kind == "bearing":
                x[name] = _bearing(x[op["columns"]])
            elif kind == "threshold":
                a = x[op["a"]]
                x[name] = (a > op["value"]).astype("Float64").where(a.notna())
            else:
                x = FeatureRecipe([op]).transform(x)
        return x.drop(columns=list(dict.fromkeys([*self.drop, *self.dropped_])))
