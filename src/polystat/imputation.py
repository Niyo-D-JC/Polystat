"""Fold-local mixed-type imputation with explicit temporal and predictor boundaries."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .common import DEFAULT_RANDOM_STATE
from .data import as_frame
from .progress import track

PAST = {"ffill", "rolling_mean", "rolling_median", "ewm", "seasonal"}
PREDICTIVE = {"knn", "predictive", "iterative", "forest"}
STRATEGIES = PAST | PREDICTIVE | {"mean", "median", "mode", "constant", "group_median", "group_mode"}


def _numeric(series):
    """Treat Boolean predictors as labels and real-valued predictors as measurements."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _mode(values):
    """Break ties by occurrence order and return missing for an entirely empty sample."""
    counts = values.dropna().value_counts(sort=False)
    return counts.idxmax() if len(counts) else np.nan


def _time(values):
    """Validate a complete numeric or UTC chronological axis, keeping numeric epochs unchanged."""
    if pd.api.types.is_numeric_dtype(values):
        if not np.isfinite(values.to_numpy(float)).all():
            raise ValueError("Dates numériques non finies.")
        return values
    return pd.to_datetime(values, errors="raise", utc=True)


def imputation_grid(value):
    """Normalize strings, option mappings and candidate lists, using None for the legacy workflow."""
    values = value if isinstance(value, (tuple, list)) else [value]
    if not values:
        raise ValueError("Au moins une stratégie d’imputation est requise.")
    out = {}
    for item in values:
        config = {} if item is None else {"strategy":item} if isinstance(item, str) else dict(item)
        name = config.pop("name", config.get("strategy", "native" if item is None else "median"))
        if not isinstance(name, str) or not name or name in out:
            raise ValueError("Donner un nom distinct à chaque configuration d’imputation.")
        if item is not None:
            allowed = set(DataImputer().get_params())-{"time_col", "group_col", "columns", "exclude"}
            if set(config)-allowed:
                raise ValueError(f"Options d’imputation inconnues {sorted(set(config)-allowed)}.")
            config.setdefault("strategy", "median")
            methods = {config["strategy"], *(config.get("per_column") or {}).values()}
            if not methods <= STRATEGIES:
                raise ValueError(f"Méthodes d’imputation inconnues {sorted(methods-STRATEGIES)}.")
        out[name] = None if item is None else config
    return out


def _roles(config, time_col, group_col):
    """Resolve auxiliary keys consumed by this strategy, never adding them to the feature matrix."""
    methods = {config.get("strategy", "median"), *(config.get("per_column") or {}).values()}
    use_time = bool(methods & PAST)
    use_group = bool(methods & {"group_mode", "group_median"})
    if use_time and not time_col:
        raise ValueError("Une imputation séquentielle nécessite time_col.")
    if use_group and not group_col:
        raise ValueError("Une imputation par groupe nécessite group_col.")
    return time_col if use_time else None, group_col if use_time or use_group else None


def make_imputer(config, columns, time_col=None, group_col=None, seed=DEFAULT_RANDOM_STATE):
    """Create an independent fitted-state boundary for a single fold and imputation candidate."""
    time, group = _roles(config, time_col, group_col)
    return DataImputer(columns=columns, time_col=time, group_col=group,
                       **{"random_state":seed, **config})


class DataImputer(TransformerMixin, BaseEstimator):
    """Complete selected predictor columns without consulting a supervised response.

    Pass an explicit columns list or exclude all labels, identifiers and unavailable
    variables. Only selected columns and optional missing flags are returned.
    Numeric strategies include mean, median, mode and constant. Categorical fields
    use observed mode unless constant or a learned classifier is requested.
    group_median and group_mode use a training-wide fallback for unseen entities.

    ffill, rolling_mean, rolling_median, ewm and seasonal require time_col. Only
    strictly earlier observed dates within group_col are used. Simultaneous values
    are pooled by mean or mode. Empty history uses fill_value or category_value.
    A scoring batch updates its own observed history without mutating training state.

    knn, predictive, forest and iterative predict each field from other selected
    columns. iterative replays max_iter chained passes, forest uses randomized
    trees, predictive uses one linear/logistic pass. covariates can restrict the
    inputs per field. per_column overrides the global strategy. order sets the
    order of predictive updates. These conditional estimates are single imputations.
    """
    def __init__(self, strategy="median", *, columns=None, exclude=(), per_column=None, covariates=None,
                 time_col=None, group_col=None, order=None, n_neighbors=5, max_iter=4, n_estimators=60,
                 window=5, alpha=.3, period=7, fill_value=0., category_value="<missing>",
                 add_indicator=False, random_state=DEFAULT_RANDOM_STATE):
        """Set strategy, structural keys, learning settings, prior fills and optional missing indicators."""
        self.strategy, self.columns, self.exclude = strategy, columns, exclude
        self.per_column, self.covariates, self.order = per_column, covariates, order
        self.time_col, self.group_col = time_col, group_col
        self.n_neighbors, self.max_iter, self.n_estimators = n_neighbors, max_iter, n_estimators
        self.window, self.alpha, self.period = window, alpha, period
        self.fill_value, self.category_value = fill_value, category_value
        self.add_indicator, self.random_state = add_indicator, random_state

    def _frame(self, data):
        """Copy the fitted schema, normalize infinities and attach keys to a positional working index."""
        required = self.columns_+[c for c in (self.time_col, self.group_col) if c]
        if set(required)-set(data):
            raise ValueError(f"Colonnes d’imputation absentes {sorted(set(required)-set(data))}.")
        d = data[required].copy().reset_index(drop=True)
        for key in (self.time_col, self.group_col):
            if key and d[key].isna().any():
                raise ValueError("Clé temporelle ou de groupe incomplète.")
        if self.time_col:
            d[self.time_col] = _time(d[self.time_col])
        for c in self.columns_:
            if self.numeric_[c]:
                d[c] = pd.to_numeric(d[c], errors="raise").astype(float).replace([np.inf, -np.inf], np.nan)
            else:
                d[c] = d[c].astype(object)
        return d

    def _past_fill(self, d, c, method, fitting):
        """Compute strictly lagged summaries by date, never using a future row or a simultaneous peer."""
        time = self.time_col
        result = d[c].copy()
        groups = d.groupby(self.group_col, sort=False, observed=True).indices if self.group_col else {0:np.arange(len(d))}
        numeric = self.numeric_[c]
        for group, ix in groups.items():
            block = d.iloc[ix]
            pooled = block.groupby(time, sort=True, observed=True)[c]
            history = pooled.mean() if numeric else pooled.agg(_mode)
            if fitting:
                self.history_[c][group] = history
            elif len(history) and group in self.history_[c]:
                past = self.history_[c][group]
                prior = past[(past.index < history.index[-1]) & ~past.index.isin(history.index)]
                if len(prior):
                    history = pd.concat([prior, history]).sort_index()
            lag = history.shift(1)
            previous = lag.ffill()
            if method == "seasonal":
                previous = history.shift(self.period).fillna(previous)
            elif numeric and method in ("rolling_mean", "rolling_median"):
                roll = lag.rolling(self.window, min_periods=1)
                previous = (roll.mean() if method == "rolling_mean" else roll.median()).fillna(previous)
            elif numeric and method == "ewm":
                previous = lag.ewm(alpha=self.alpha, adjust=False).mean()
            substitute = block[time].map(previous)
            missing = block[c].isna()
            result.loc[block.index[missing]] = substitute[missing].to_numpy()
        return result.fillna(self.fill_value if numeric else self.category_value)

    def _initial(self, d, fitting):
        """Apply frozen scalar fills, training group statistics or chronological prefix summaries."""
        out = d[self.columns_].copy()
        for c, method in self.methods_.items():
            if method in PAST:
                out[c] = self._past_fill(d, c, method, fitting)
            elif method in ("group_median", "group_mode"):
                out[c] = d[c].fillna(d[self.group_col].map(self.groups_[c])).fillna(self.defaults_[c])
            else:
                out[c] = d[c].fillna(self.defaults_[c])
        return out

    def _fit_predictor(self, c, cols, work, observed):
        """Fit a fold-specific mixed-predictor pipeline and retain original categorical levels."""
        method = self.methods_[c]
        numeric = self.numeric_[c]
        num = [v for v in cols if self.numeric_[v]]
        cat = [v for v in cols if v not in num]
        encode = ColumnTransformer([("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=40), cat)])
        if method == "knn":
            estimator = (KNeighborsRegressor if numeric else KNeighborsClassifier)(
                n_neighbors=min(self.n_neighbors, int(observed.sum())), weights="distance")
        elif method == "forest":
            estimator = (ExtraTreesRegressor if numeric else ExtraTreesClassifier)(
                n_estimators=self.n_estimators, min_samples_leaf=2, random_state=self.random_state)
        else:
            estimator = Ridge(alpha=1., solver="lsqr") if numeric else LogisticRegression(max_iter=500)
        y = work.loc[observed, c].to_numpy()
        levels = None
        if not numeric:
            y, levels = pd.factorize(y)
        frame = work.loc[observed, cols].copy()
        for v in cat:
            frame[v] = frame[v].astype(str)
        fitted = make_pipeline(encode, estimator).fit(frame, y)
        return c, cols, cat, fitted, levels

    @staticmethod
    def _update(work, missing, step):
        """Predict only the originally missing cells and preserve observed measurements exactly."""
        c, cols, cat, model, levels = step
        ix = missing[c]
        if not ix.any():
            return
        frame = work.loc[ix, cols].copy()
        for v in cat:
            frame[v] = frame[v].astype(str)
        values = model.predict(frame)
        if levels is not None:
            values = np.asarray(levels)[values.astype(int)]
        work.loc[ix, c] = values

    def fit(self, X, y=None):
        """Fit training-only statistics and a reusable prediction chain. Ignore y and return self."""
        self.__dict__.pop("audit_", None)
        data = as_frame(X)
        if (data.empty or isinstance(self.columns, str) or isinstance(self.exclude, str)
                or any(type(n) is not int or n < 1 for n in
                       [self.window, self.period, self.n_neighbors, self.max_iter, self.n_estimators])
                or not 0 < self.alpha <= 1 or not np.isfinite(self.fill_value) or pd.isna(self.category_value)):
            raise ValueError("Vérifier observations, paramètres d’imputation et valeurs de départ.")
        protected = {self.time_col, self.group_col, *self.exclude}
        self.columns_ = [c for c in data if c not in protected] if self.columns is None else list(self.columns)
        if (not self.columns_ or len(set(self.columns_)) != len(self.columns_) or set(self.columns_)-set(data)
                or set(self.columns_) & protected or self.time_col and self.time_col == self.group_col):
            raise ValueError("Colonnes à imputer invalides ou réutilisation d’une clé.")
        overrides, predictors = self.per_column or {}, self.covariates or {}
        if (set(overrides) | set(predictors))-set(self.columns_):
            raise ValueError("Champ inconnu dans les réglages par variable.")
        self.methods_ = {c:overrides.get(c, self.strategy) for c in self.columns_}
        if set(self.methods_.values())-STRATEGIES or self.strategy not in STRATEGIES:
            raise ValueError("Stratégie d’imputation inconnue.")
        _roles(dict(strategy=self.strategy, per_column=overrides), self.time_col, self.group_col)
        self.numeric_ = {c:_numeric(data[c]) for c in self.columns_}
        d = self._frame(data)
        self.defaults_, self.groups_, self.history_ = {}, {}, {}
        missing = d[self.columns_].isna()
        learned = []
        for c, method in self.methods_.items():
            v, numeric = d[c].dropna(), self.numeric_[c]
            if method in PAST:
                self.history_[c] = {}
            elif method == "constant" or v.empty:
                self.defaults_[c] = self.fill_value if numeric else self.category_value
            elif not numeric or method in ("mode", "group_mode"):
                self.defaults_[c] = _mode(v)
            else:
                self.defaults_[c] = v.mean() if method == "mean" else v.median()
            if method in ("group_median", "group_mode"):
                grouped = d.groupby(self.group_col, observed=True)[c]
                self.groups_[c] = grouped.median() if numeric and method == "group_median" else grouped.agg(_mode)
            if method in PREDICTIVE:
                learned.append(c)
        if set(predictors)-set(learned) or any(isinstance(v, str) for v in predictors.values()):
            raise ValueError("Renseigner une liste de covariables par variable prédite.")
        order = sorted(learned, key=lambda c: missing[c].sum()) if self.order is None else list(self.order)
        if set(order) != set(learned) or len(order) != len(learned):
            raise ValueError("order doit énumérer chaque variable à prédire exactement une fois.")
        work = self._initial(d, True)
        self.chain_ = []
        iterations = self.max_iter if "iterative" in self.methods_.values() else 1
        for iteration in track(range(iterations), "Imputation conditionnelle"):
            for c in order:
                if iteration and self.methods_[c] != "iterative":
                    continue
                cols = list(predictors.get(c, [v for v in self.columns_ if v != c]))
                if c in cols or len(set(cols)) != len(cols) or set(cols)-set(self.columns_):
                    raise ValueError("Les covariables doivent être distinctes, autorisées et exclure la variable imputée.")
                observed = ~missing[c]
                if not cols or observed.sum() < 3 or d[c].nunique() < 2:
                    continue
                step = self._fit_predictor(c, cols, work, observed)
                self.chain_.append(step)
                self._update(work, missing, step)
        fitted = {step[0] for step in self.chain_}
        self.audit_ = pd.DataFrame([dict(feature=c, method=self.methods_[c], observed=int(d[c].count()),
            missing_rate=missing[c].mean(), predictive_fit=c in fitted,
            fallback_only=self.methods_[c] in PREDICTIVE and c not in fitted,
            all_missing=d[c].isna().all()) for c in self.columns_]).set_index("feature")
        self.indicators_ = [c for c in self.columns_ if self.add_indicator and missing[c].any()]
        if set(self.columns_) & {str(c)+"__missing" for c in self.indicators_}:
            raise ValueError("Collision entre variables et indicateurs de valeurs manquantes.")
        return self

    def transform(self, X):
        """Replay learned steps without refitting and return a DataFrame in the input row order."""
        check_is_fitted(self, "audit_")
        data = as_frame(X)
        d = self._frame(data)
        work = self._initial(d, False)
        missing = d[self.columns_].isna()
        for step in self.chain_:
            self._update(work, missing, step)
        for c in self.indicators_:
            work[str(c)+"__missing"] = missing[c].astype(int)
        work.index = data.index
        return work

    def get_feature_names_out(self, input_features=None):
        """Return ordered predictor names followed by any training-supported missingness flags."""
        check_is_fitted(self, "audit_")
        return np.asarray(self.columns_+[str(c)+"__missing" for c in self.indicators_], object)


def impute(data, strategy="median", **options):
    """Fit and complete one reference table. For held-out data reuse DataImputer.transform instead."""
    return DataImputer(strategy, **options).fit_transform(data)


@dataclass
class ImputationStudy:
    """Keep fold-level reconstruction errors, aggregate ranking and the refitted winning imputer."""
    leaderboard: pd.DataFrame
    details: pd.DataFrame
    best: str
    imputer: DataImputer


def compare_imputations(data, strategies=("median", "knn", "iterative"), *, columns=None,
                        exclude=(), time_col=None, group_col=None, folds=3, gap=0, mask_rate=.15,
                        repeats=2, random_state=DEFAULT_RANDOM_STATE, history_col=None, mask="random",
                        split_by_group=False):
    """Compare imputers by hiding the same observed validation cells in every candidate.

    Split distinct dates forward in time, keep entities together when group_col
    is provided, otherwise use shuffled folds. Set history_col for within-entity
    histories without purging that entity from earlier dates. Use mask='block'
    to simulate consecutive gaps in validation, or 'random' for scattered gaps.
    For independent sequences with their own internal clock, split_by_group
    holds out entire groups and uses time_col only to order observations.
    Numeric loss is MAE divided by
    training standard deviation, categorical loss the fraction misclassified.
    Average equally over fields and folds. The artificial masking design tests
    random omissions, not all mechanisms of missingness. Exclude target columns.
    For a supervised decision prefer AutoCompetition's downstream metric.
    """
    from .benchmarking import validation_folds
    d = as_frame(data).copy()
    if not 0 < mask_rate < 1 or type(repeats) is not int or repeats < 1:
        raise ValueError("Taux de masquage dans ]0,1[ et répétitions positives requis.")
    if mask not in ("random", "block") or (mask == "block" and not time_col):
        raise ValueError("Choisir random ou block avec une colonne de temps.")
    if history_col and (history_col not in d or history_col == time_col or d[history_col].isna().any()):
        raise ValueError("Clé d’historique incomplète ou invalide.")
    if time_col:
        d[time_col] = _time(d[time_col])
    keys = {group_col, time_col, history_col, *exclude}
    cols = list(columns) if columns is not None else [c for c in d if c not in keys]
    if set(cols) & keys or not cols or set(cols)-set(d):
        raise ValueError("Colonnes à masquer invalides ou protégées.")
    grid = imputation_grid(strategies)
    if None in grid.values():
        raise ValueError("Préciser des méthodes d’imputation explicites.")
    if split_by_group and (not group_col or gap):
        raise ValueError("Le découpage par séquences exige group_col et aucun embargo temporel.")
    splits = validation_folds(d, time_col=None if split_by_group else time_col, group_col=group_col, gap=gap,
                              folds=folds, random_state=random_state)
    rng = np.random.default_rng(random_state)
    rows = []
    for fold in track(splits, "Validation de l’imputation"):
        a = d.iloc[fold.train].reset_index(drop=True)
        b = d.iloc[fold.test].reset_index(drop=True)
        if mask == "block":
            b = b.sort_values(time_col, kind="stable").reset_index(drop=True)
        models = {k:make_imputer(cfg, cols, time_col, history_col or group_col, random_state).fit(a)
                  for k,cfg in grid.items()}
        for repeat in range(repeats):
            masked = b.copy()
            hidden = {}
            for c in cols:
                available = b[c].notna()
                if _numeric(b[c]):
                    available &= np.isfinite(b[c].astype(float))
                ix = np.flatnonzero(available)
                if not len(ix):
                    continue
                size = max(1, round(len(ix)*mask_rate))
                if mask == "block":
                    start = rng.integers(len(ix)-size+1)
                    chosen = ix[start:start+size]
                else:
                    chosen = rng.choice(ix, size, replace=False)
                masked[c] = masked[c].astype(float if _numeric(b[c]) else object)
                masked.loc[chosen, c] = np.nan
                hidden[c] = chosen
            for name, model in models.items():
                estimated = model.transform(masked)
                for c, ix in hidden.items():
                    actual, pred = b[c].iloc[ix], estimated[c].iloc[ix]
                    numeric = _numeric(b[c])
                    if numeric:
                        scale = a[c].astype(float).replace([np.inf,-np.inf],np.nan).std(ddof=0)
                        error = np.mean(abs(actual.to_numpy(float)-pred.to_numpy(float)))
                        loss = error/scale if np.isfinite(scale) and scale > 0 else error
                    else:
                        loss = error = (actual.to_numpy()!=pred.to_numpy()).mean()
                    rows.append(dict(strategy=name, feature=c, fold=fold.name, repeat=repeat,
                                     n=len(ix), metric="mae" if numeric else "error_rate", error=error, loss=loss))
    detail = pd.DataFrame(rows)
    if detail.empty or not np.isfinite(detail.loss).all():
        raise ValueError("Aucune comparaison valide. Vérifier les observations disponibles.")
    by_fold = detail.groupby(["strategy","fold"], sort=False).loss.mean()
    table = by_fold.groupby(level=0, sort=False).agg(["mean","std","max"]).sort_values("mean", kind="stable")
    best = table.index[0]
    return ImputationStudy(table, detail, best,
                           make_imputer(grid[best], cols, time_col, history_col or group_col, random_state).fit(d))
