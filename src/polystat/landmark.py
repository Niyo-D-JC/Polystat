"""Assemble entity, measurement and event tables at a numeric observation time."""
from .progress import track
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from .common import survival_target
from .features import HistoryFeatures, longitudinal_features, _anchors, _columns


def _require(frame, columns, name):
    """Check that a named source table contains every field required to construct the prediction
    snapshot.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    columns : sequence of str
        Names of the variables to use, in design order.
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    """
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError(f"{name} must be a DataFrame with unique columns.")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


class LandmarkFeatures(BaseEstimator):
    """Create one row per entity using only observations through its anchor.

    Pass a numeric anchor or a column containing one cutoff per entity.
    Baseline and measurement values accept lists or {output: source} mappings.
    Each measurement or history key names an output group. Its specification
    can override the source table (table) and foreign key (id_col). All times
    and windows must share the same numeric unit. Baseline fields are assumed
    known at the cutoff. Only target() reads the two outcome columns.

    Parameters
    ----------
    id_col : str
        Unique observation or entity key used to align records across tables.
    anchor : float or str, default=0.0
        Prediction cutoff shared across entities or name of a per-entity cutoff column.
    baseline : sequence of str, default=()
        Baseline fields already known at prediction time, optionally renamed.
    measurements : mapping, optional
        Named specifications of repeated measurements and event histories respectively.
    histories : mapping, optional
        Named specifications of repeated measurements and event histories respectively.
    time_col : str, optional
        Observation timestamp used for chronological ordering.
    event_col : str, optional
        Event indicator paired with the follow-up duration.
    domain_col : str, optional
        Population label identifying the source, site or deployment domain.
    recipe : FeatureRecipe, optional
        Additional operations applied to predictors assembled at the cutoff.

    Attributes
    ----------
    histories_ : mapping
        Fitted history encoders by source.
    train_ids_ : object
        Identifiers seen during construction, used for overlap checks.
    columns_ : sequence
        Fitted input names in the order expected at transformation or prediction time.
    """

    def __init__(self, id_col, *, anchor=0., baseline=(), measurements=None,
                 histories=None, time_col=None, event_col=None, domain_col=None,
                 recipe=None):
        """Configure entity identifiers, availability cutoffs, baseline fields, longitudinal sources,
        outcome roles and an optional feature recipe.

        Parameters
        ----------
        id_col : str
            Unique observation or entity key used to align records across tables.
        anchor : float or str, default=0.0
            Prediction cutoff shared across entities or name of a per-entity cutoff column.
        baseline : sequence of str, default=()
            Baseline fields already known at prediction time, optionally renamed.
        measurements : mapping, optional
            Named specifications of repeated measurements and event histories respectively.
        histories : mapping, optional
            Named specifications of repeated measurements and event histories respectively.
        time_col : str, optional
            Observation timestamp used for chronological ordering.
        event_col : str, optional
            Event indicator paired with the follow-up duration.
        domain_col : str, optional
            Population label identifying the source, site or deployment domain.
        recipe : FeatureRecipe, optional
            Additional operations applied to predictors assembled at the cutoff.
        """
        self.id_col = id_col
        self.anchor = anchor
        self.baseline = baseline
        self.measurements = measurements
        self.histories = histories
        self.time_col = time_col
        self.event_col = event_col
        self.domain_col = domain_col
        self.recipe = recipe

    def _cutoffs(self, base):
        """Resolve one observation cutoff per entity from the configured anchor.

        Parameters
        ----------
        base : pandas.DataFrame
            Master records with one row per entity and any required cutoff fields.
        """
        roles = [self.id_col, self.time_col, self.event_col, self.domain_col]
        required = [self.id_col]
        if isinstance(self.anchor, str):
            required.append(self.anchor)
            roles.append(self.anchor)
        roles = [c for c in roles if c is not None]
        if len(set(roles)) != len(roles):
            raise ValueError("ID, anchor, time, event and domain must be distinct.")
        _require(base, required, "base")
        if base.empty:
            raise ValueError("Nonempty base required.")
        return _anchors(base, self.id_col, self.anchor)

    def domains(self, base):
        """Return the domain labels indexed like the feature matrix.

        Parameters
        ----------
        base : pandas.DataFrame
            Master records with one row per entity and any required cutoff fields.

        Returns
        -------
        pandas.Series
            Population label indexed by entity at the prediction cutoff.
        """
        if self.domain_col is None:
            raise ValueError("Specify domain_col to extract domains.")
        _require(base, [self.domain_col], "base")
        return base[self.domain_col].set_axis(self._cutoffs(base).index)

    def target(self, base):
        """Return positive time from cutoff to outcome or censoring, and 0/1 event.

        Parameters
        ----------
        base : pandas.DataFrame
            Master records with one row per entity and any required cutoff fields.

        Returns
        -------
        pandas.DataFrame
            Follow-up duration and event flag for the eligible landmark population.
        """
        if self.time_col is None or self.event_col is None:
            raise ValueError("Specify time_col and event_col to build a target.")
        cutoffs = self._cutoffs(base)
        _require(base, [self.time_col, self.event_col], "base")
        end = pd.to_numeric(base[self.time_col], errors="raise").to_numpy(float)
        event = pd.to_numeric(base[self.event_col], errors="raise").to_numpy(float)
        duration, observed = survival_target(np.c_[end - cutoffs.to_numpy(), event])
        return pd.DataFrame({"duration": duration, "event": observed.astype(int)},
                            index=cutoffs.index)

    def _table(self, tables, name, key, fields, ids):
        """Select and validate the requested source fields and restrict records to the current entity
        identifiers.

        Parameters
        ----------
        tables : dict
            Named result tables, keyed by diagnostic or report section.
        name : str
            Human-readable identifier used in tables and diagnostic messages.
        key : str
            Join key identifying the entity in the source history.
        fields : sequence of str
            Required measurement or event attributes.
        ids : array-like
            Row identifiers paired with predictions before any submission reordering.
        """
        if name not in tables:
            raise ValueError(f"Missing auxiliary table {name!r}.")
        frame = tables[name]
        sources = [key, *fields]
        if len(set(sources)) != len(sources):
            raise ValueError(f"{name}: distinct ID, time and value columns required.")
        _require(frame, sources, name)
        if frame[key].isna().any() or not frame[key].isin(ids).all():
            raise ValueError(f"{name}: missing or orphan entity IDs.")
        return frame

    def _assemble(self, base, tables, *, fitting, require_new_ids=False):
        """Assemble baseline, measurement and event aggregates as of each cutoff, fitting or reusing
        the historical vocabularies.

        Parameters
        ----------
        base : pandas.DataFrame
            Master records with one row per entity and any required cutoff fields.
        tables : dict
            Named result tables, keyed by diagnostic or report section.
        fitting : bool
            True while learning the transformation, false when reusing the fitted rules.
        require_new_ids : bool, default=False
            Reject overlap with fitted entities when an independent cohort is required.
        """
        cutoffs = self._cutoffs(base)
        if require_new_ids and cutoffs.index.isin(self.train_ids_).any():
            raise ValueError("Entity overlap with training data.")
        names = _columns(self.baseline)
        blocked = {self.id_col, self.time_col, self.event_col, self.domain_col}
        if isinstance(self.anchor, str):
            blocked.add(self.anchor)
        if blocked.intersection(names.values()):
            raise ValueError("Cannot use ID, anchor, outcome or domain as baseline features.")
        _require(base, names.values(), "base")
        static = base.loc[:, list(names.values())].copy()
        static.index = cutoffs.index
        static.columns = list(names)
        parts = [static]
        tables = {} if tables is None else tables
        histories = {} if fitting else self.histories_
        for group, spec in track((self.histories or {}).items(), "Historiques"):
            options = dict(spec)
            name = options.pop("table", group)
            key = options.pop("id_col", self.id_col)
            if options.get("start_col") is None:
                raise ValueError(f"{group}: start_col required.")
            roles = ("start_col", "end_col", "category_col")
            fields = [options[r] for r in roles if options.get(r) is not None]
            frame = self._table(tables, name, key, fields, cutoffs.index)
            if fitting:
                history = HistoryFeatures(key, prefix=group, entity_id_col=self.id_col, **options)
                histories[group] = history.fit(frame, base, self.anchor)
            parts.append(histories[group].transform(frame, base, self.anchor))

        for group, spec in track((self.measurements or {}).items(), "Mesures"):
            options = dict(spec)
            name = options.pop("table", group)
            key = options.pop("id_col", self.id_col)
            values = _columns(options.pop("values", ()))
            if not values or "time_col" not in options:
                raise ValueError(f"{group}: time_col and values required.")
            fields = [options["time_col"], *values.values()]
            frame = self._table(tables, name, key, fields, cutoffs.index)
            if set(options.get("bounds") or {}).difference(values):
                raise ValueError(f"{group}: bounds must use declared output names.")
            parts.append(longitudinal_features(
                frame, base, key, values=values, anchor=self.anchor,
                prefix=group, entity_id_col=self.id_col, **options,
            ))

        features = pd.concat(parts, axis=1, verify_integrity=True)
        if not features.index.equals(cutoffs.index) or not len(features.columns):
            raise ValueError("Expected at least one feature aligned to the entity IDs.")
        features.index = cutoffs.index
        if self.recipe is not None:
            features = self.recipe.transform(features)
        if fitting:
            self.histories_ = histories
            self.train_ids_ = cutoffs.index.copy()
            self.columns_ = list(features.columns)
        return features

    def fit_transform(self, base, tables=None):
        """Learn history levels on past training records and return the training matrix.

        Parameters
        ----------
        base : pandas.DataFrame
            Master records with one row per entity and any required cutoff fields.
        tables : dict, optional
            Named result tables, keyed by diagnostic or report section.

        Returns
        -------
        pandas.DataFrame
            Predictor rows indexed by entity, assembled from information available at each cutoff.
        """
        return self._assemble(base, tables, fitting=True)

    def fit(self, base, tables=None):
        """Learn the as-of schema and category levels on the reference entities and their historical
        tables. Return self for subsequent transformation.

        Parameters
        ----------
        base : pandas.DataFrame
            Master records with one row per entity and any required cutoff fields.
        tables : dict, optional
            Named result tables, keyed by diagnostic or report section.

        Returns
        -------
        LandmarkFeatures
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        self.fit_transform(base, tables)
        return self

    def transform(self, base, tables=None, *, require_new_ids=False):
        """Reuse training columns. Optionally require an independent set of entities.

        Parameters
        ----------
        base : pandas.DataFrame
            Master records with one row per entity and any required cutoff fields.
        tables : dict, optional
            Named result tables, keyed by diagnostic or report section.
        require_new_ids : bool, default=False
            Reject overlap with fitted entities when an independent cohort is required.

        Returns
        -------
        pandas.DataFrame
            Predictor rows indexed by entity, assembled from information available at each cutoff.
        """
        check_is_fitted(self, "columns_")
        features = self._assemble(base, tables, fitting=False, require_new_ids=require_new_ids)
        if list(features.columns) != self.columns_:
            raise ValueError("Feature definitions changed after fit.")
        return features
