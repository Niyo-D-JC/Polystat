"""Cross-fitted ensembles with segment experts, reproducible folds and untouched test data."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

from ._competition_blend import _weights
from ._competition_features import _names
from .common import DEFAULT_RANDOM_STATE
from .data import as_frame
from .execution import lazy_option
from .features import RobustPreprocessor
from .progress import progress as show_progress, track


def _defaults(task, seed):
    """Provide one linear and one nonlinear reference without optional libraries.

    Parameters
    ----------
    task : str
        Regression or classification objective.
    seed : int
        Random state for randomized candidates.
    """
    if task == "regression":
        return {"linear": Ridge(), "trees": ExtraTreesRegressor(n_estimators=60, random_state=seed)}
    return {"linear": LogisticRegression(max_iter=1000, random_state=seed),
            "trees": ExtraTreesClassifier(n_estimators=60, random_state=seed)}


def _matrix(predictions):
    """Flatten model and class axes in the original estimator order.

    Parameters
    ----------
    predictions : mapping
        Each array has the same number of rows and one or more scores per row.
    """
    return np.column_stack(list(predictions.values()))


def _bounds(clip, y):
    """Resolve regression bounds using only the supplied training response.

    Parameters
    ----------
    clip : tuple, str or None
        Two application limits, 'train' for observed extremes, or no clipping.
    y : array
        Responses from the current training partition.
    """
    if clip is None:
        return None
    if isinstance(clip, str) and clip == "train":
        return y.min(), y.max()
    limits = np.asarray(clip, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] > limits[1]:
        raise ValueError("Provide two ordered finite bounds, 'train' or None.")
    return tuple(limits)


class CompetitionPipeline(BaseEstimator):
    """Cross-fit tabular predictors and combine predictions of the retained folds.

    fit stores folds_, fold_info_, segment_info_, scores_, oof_ and covered_.
    Each oof_ array is in input row order. A chronological warm-up has no honest
    prediction and stays NaN. Only covered rows train the optional second level.
    Use evaluate on a separate holdout to measure the final stack.

    Parameters
    ----------
    target : str
        Response column, excluded from every training design.
    features : sequence
        Explicit predictor allowlist. Omit IDs, unavailable fields and outcomes.
    task : str
        'binary', 'multiclass' or 'regression'. Binary scores target classes_[1].
    models : mapping, optional
        Names to cloneable estimators. Classifiers must provide predict_proba.
    recipe : transformer, optional
        Fold-fitted DataFrame transformer such as CompetitionFeatures.
    preprocessor : transformer or str
        'auto' fits RobustPreprocessor. 'passthrough' delegates encoding to models.
    weights : mapping, optional
        Nonnegative model weights for a fixed mixture, incompatible with meta_models.
    meta_models : mapping, optional
        Estimators fitted on out-of-fold predictions. Their outputs are averaged.
    folds : int
        Number of splits before any domain exclusions.
    fold_col : str, optional
        Existing validation assignments, one held-out label per row. Overrides folds.
        May be paired with group_col to check that no entity spans folds.
    stratify_col : str, optional
        Balance an auxiliary stratum instead of the default classification target.
    group_col : str, optional
        Keep a source entity outside its own validation fold.
    time_col : str, optional
        Expanding, forward-only validation by distinct timestamps.
    domain_col : str, optional
        Hold out entire domains instead of balancing them within folds.
    available_col : str, optional
        Date at which each training label became observable.
    gap : int
        Number of time levels embargoed before each test block.
    segment_col : str, optional
        Fit local experts per segment, with global predictions for unsupported levels.
    min_segment : int
        Minimum local training rows. All classes must also be present.
    clip : tuple or str, optional
        Regression limits or 'train' for limits fitted independently in each fold.
    threshold : float
        Positive class decision threshold used by predict_labels and binary accuracy.
    rounds : mapping, optional
        Model name to (iteration parameter, increasing budgets). Select a budget
        on the last inner split of each training fold before refitting that fold.
    patience : int
        Consecutive non-improving inner scores before stopping the budget search.
    random_state : int
        Controls splits and default estimators. Seed custom estimators separately.
    """

    def __init__(self, target, *, features, task="binary", models=None, recipe=None,
                 preprocessor="auto", weights=None, meta_models=None, folds=5, fold_col=None,
                 stratify_col=None, group_col=None, time_col=None, domain_col=None,
                 available_col=None, gap=0, segment_col=None, min_segment=30,
                 clip=None, threshold=0.5, rounds=None, patience=2, random_state=DEFAULT_RANDOM_STATE):
        """Specify the training design and validation protocol.

        Parameters
        ----------
        target : str
            Observed response.
        features : sequence
            Named predictor inputs to the recipe.
        task : str
            Binary, multiclass or regression objective.
        models : mapping, optional
            First-level estimators indexed by unique names.
        recipe : transformer, optional
            Feature engineering cloned within each training partition.
        preprocessor : transformer or str
            Numeric design builder, 'auto' or 'passthrough'.
        weights : mapping, optional
            Relative coefficients for fixed averaging.
        meta_models : mapping, optional
            Second-level predictors trained on held-out scores only.
        folds : int
            Validation fold count.
        fold_col : str, optional
            Column naming existing disjoint validation blocks shared by all learners.
        stratify_col : str, optional
            Alternative allocation stratum.
        group_col : str, optional
            Entity excluded simultaneously from training and validation overlap.
        time_col : str, optional
            Numeric or datetime decision time.
        domain_col : str, optional
            Domain to exclude in turn.
        available_col : str, optional
            Observation time of the target.
        gap : int
            Extra embargo in unique decision times.
        segment_col : str, optional
            Routing key for segment specialists.
        min_segment : int
            Smallest candidate specialist partition.
        clip : tuple or str, optional
            Fixed or training-derived regression range.
        threshold : float
            Decision cutoff in [0, 1].
        rounds : mapping, optional
            Search budgets for selected estimators, for instance {'tree': ('max_iter', [10, 30])}.
        patience : int
            Number of stale checkpoints allowed before halting.
        random_state : int
            Seed for default fits and randomized splits.
        """
        self.target, self.features, self.task = target, features, task
        self.models, self.recipe, self.preprocessor = models, recipe, preprocessor
        self.weights, self.meta_models, self.folds = weights, meta_models, folds
        self.fold_col = fold_col
        self.stratify_col, self.group_col = stratify_col, group_col
        self.time_col, self.domain_col, self.available_col = time_col, domain_col, available_col
        self.gap, self.segment_col, self.min_segment = gap, segment_col, min_segment
        self.clip, self.threshold, self.random_state = clip, threshold, random_state
        self.rounds, self.patience = rounds, patience

    def _splits(self, data, y):
        """Apply the shared split engine or an explicitly stratified group partition.

        Parameters
        ----------
        data : DataFrame
            Training rows with any keys required by the validation design.
        y : array
            Encoded response used for default stratification.
        """
        from .benchmarking import StudyFold, validation_folds

        if self.fold_col is not None:
            if self.time_col or self.domain_col or self.stratify_col or self.available_col or self.gap:
                raise ValueError("Fixed folds cannot replace temporal, domain or stratum constraints.")
            labels = data[self.fold_col]
            if labels.isna().any() or labels.nunique() < 2:
                raise ValueError("Provide at least two complete fixed folds.")
            if self.group_col:
                groups = data[self.group_col]
                if groups.isna().any() or labels.groupby(groups, observed=True).nunique().gt(1).any():
                    raise ValueError("The fixed fold assignments must keep each complete group together.")
            return [StudyFold(label, np.flatnonzero(labels.ne(label)), np.flatnonzero(labels.eq(label)))
                    for label in pd.unique(labels)]
        strata = None if self.task == "regression" else y
        if self.stratify_col:
            if self.time_col or self.domain_col:
                raise ValueError("Stratification cannot replace time or domain exclusions.")
            strata = data[self.stratify_col]
            if strata.isna().any():
                raise ValueError("Missing validation stratum.")
            if self.group_col:
                if self.gap or self.available_col or data[self.group_col].isna().any():
                    raise ValueError("Check grouping, embargo and availability keys.")
                splitter = StratifiedGroupKFold(self.folds, shuffle=True, random_state=self.random_state)
                return [StudyFold(str(i), a, b) for i, (a, b) in enumerate(
                    splitter.split(data, strata, data[self.group_col]), 1)]
        return validation_folds(data, folds=self.folds, stratify=strata, time_col=self.time_col,
                                domain_col=self.domain_col, group_col=self.group_col,
                                available_col=self.available_col, gap=self.gap, random_state=self.random_state)

    def _fit_block(self, x, y, models):
        """Share a fitted design across estimators within the same training block.

        Parameters
        ----------
        x : DataFrame
            Training predictors without target or administrative fields.
        y : array
            Aligned encoded response.
        models : mapping
            Fold-specific prototypes after any internal budget selection.
        """
        steps = [] if self.recipe is None else [clone(self.recipe)]
        if self.preprocessor == "auto":
            steps.append(RobustPreprocessor(gaussian=False, min_support=0.002))
        elif self.preprocessor != "passthrough":
            steps.append(clone(self.preprocessor))
        design = make_pipeline(*steps) if steps else None
        z = design.fit_transform(x, y) if design is not None else x
        fitted = {name: clone(model).fit(z, y) for name, model in models.items()}
        return design, fitted

    def _select_rounds(self, training, y, fold):
        """Stop a sequence of cloned fits using one inner holdout and restore the best budget.

        Parameters
        ----------
        training : DataFrame
            Outer training rows, including structural split keys.
        y : array
            Encoded response from these rows only.
        fold : str
            Outer split name for the checkpoint history.
        """
        models = self.models_.copy()
        if not self.rounds:
            return models, []
        if not set(self.rounds) <= set(models) or type(self.patience) is not int or self.patience < 1:
            raise ValueError("Check model names and use a positive stopping patience.")
        inner = self._splits(training, y)[-1]
        a, b = inner.train, inner.test
        if self.task != "regression" and len(np.unique(y[a])) != len(self.classes_):
            raise ValueError("Inner training split lacks a class. Review the split or disable rounds.")
        x = training[self.features_]
        history = []
        for name, (parameter, budgets) in self.rounds.items():
            if (not len(budgets) or any(type(n) is not int or n < 1 for n in budgets)
                    or any(v <= u for u, v in zip(budgets, budgets[1:]))):
                raise ValueError("Iteration budgets must be increasing positive integers.")
            best, stale = -np.inf, 0
            for n in budgets:
                candidate = clone(self.models_[name]).set_params(**{parameter: n})
                block = self._fit_block(x.iloc[a], y[a], {name: candidate})
                p = self._score_block(block, x.iloc[b])[name]
                metric = self._metrics(y[b], p)["score"]
                if metric > best:
                    best, stale, models[name] = metric, 0, candidate
                else:
                    stale += 1
                history.append(dict(fold=fold, model=name, parameter=parameter, budget=n,
                                    score=metric, best=models[name].get_params()[parameter],
                                    train=len(a), validation=len(b)))
                if stale >= self.patience:
                    break
        return models, history

    def _score_block(self, block, x):
        """Produce one checked prediction array per base learner.

        Parameters
        ----------
        block : tuple
            Frozen preprocessing pipeline and fitted estimators.
        x : DataFrame
            Predictor rows in the selected order.
        """
        from .benchmarking import _predict

        design, models = block
        z = design.transform(x) if design is not None else x
        return {name: _predict(model, z, self.task) for name, model in models.items()}

    def _route(self, fold, data):
        """Replace global predictions only where a supported local model exists.

        Parameters
        ----------
        fold : tuple
            Global model, local experts and regression bounds from a single split.
        data : DataFrame
            Scoring rows with predictor and routing fields.
        """
        base, local, bounds = fold
        x = data[self.features_]
        scores = self._score_block(base, x)
        if self.segment_col:
            for key, rows in data.groupby(self.segment_col, observed=True, sort=False).indices.items():
                if key in local:
                    for name, p in self._score_block(local[key], x.iloc[rows]).items():
                        scores[name][rows] = p
        if bounds is not None:
            scores = {name: np.clip(p, *bounds) for name, p in scores.items()}
        return scores

    def _metrics(self, y, p):
        """Report natural-scale validation metrics alongside the common maximized score.

        Parameters
        ----------
        y : array
            Held-out response encoded with the fitted label mapping.
        p : array
            Aligned class probabilities or continuous forecasts.
        """
        from .benchmarking import _metrics

        labels = None if self.task == "regression" else np.arange(len(self.classes_))
        result = _metrics(self.task, y, p, labels)
        if self.task == "binary":
            result.update(accuracy=np.mean((p >= self.threshold) == y), brier=-result["score"])
        elif self.task == "regression":
            result["rmse"] = -result["score"]
        else:
            result["log_loss"] = -result["score"]
        return result

    @lazy_option
    def fit(self, data, *, progress=None):
        """Train fold models, record held-out predictions and optionally fit a stack.

        Parameters
        ----------
        data : table
            Labeled observations, in the order to use for oof_ and covered_.
        progress : bool, optional
            Override the surrounding progress context for cross-validation.
        lazy : bool
            Return a deferred training plan.
        """
        self.__dict__.pop("covered_", None)
        d = as_frame(data).reset_index(drop=True)
        self.features_ = _names(self.features)
        roles = {self.segment_col, self.group_col, self.time_col, self.domain_col,
                 self.available_col, self.stratify_col, self.fold_col}
        if (self.target in roles or self.target in self.features_ or self.available_col in self.features_
                or self.group_col in self.features_ or self.fold_col in self.features_):
            raise ValueError("Exclude the response, availability, fold ID and entity ID from predictors.")
        if self.task not in ("binary", "multiclass", "regression") or d[self.target].isna().any():
            raise ValueError("Choose a supported task and provide complete labels.")
        if not 0 <= self.threshold <= 1 or not isinstance(self.min_segment, int) or self.min_segment < 2:
            raise ValueError("Check decision threshold and minimum segment size.")
        if self.weights is not None and self.meta_models is not None:
            raise ValueError("Choose fixed weights or a fitted stack.")
        if self.task == "regression":
            y = d[self.target].to_numpy(dtype=float)
            if not np.isfinite(y).all():
                raise ValueError("Nonfinite regression response.")
        else:
            self.encoder_ = LabelEncoder().fit(d[self.target])
            self.classes_ = self.encoder_.classes_
            y = self.encoder_.transform(d[self.target])
            if self.clip is not None or len(self.classes_) < 2 or (self.task == "binary" and len(self.classes_) != 2):
                raise ValueError("Check class count. Clipping is for regression only.")
        self.models_ = _defaults(self.task, self.random_state) if self.models is None else dict(self.models)
        names = _names(self.models_)
        self.weights_ = _weights(names, self.weights)
        if self.meta_models is not None:
            _names(self.meta_models)
        self.folds_ = self._splits(d, y)
        shape = (len(d), len(self.classes_)) if self.task == "multiclass" else (len(d),)
        self.oof_ = {name: np.full(shape, np.nan) for name in names}
        self.fold_models_ = []
        self.fold_ids_ = np.full(len(d), -1, dtype=int)
        segments, rows, info, history = [], [], [], []
        with show_progress(progress):
            for i, split in enumerate(track(self.folds_, "Cross-fitting")):
                a, b = split.train, split.test
                if not len(a) or not len(b) or (self.fold_ids_[b] >= 0).any():
                    raise ValueError("Require disjoint nonempty validation folds.")
                if self.task != "regression" and len(np.unique(y[a])) != len(self.classes_):
                    raise ValueError(f"Missing training class in fold {split.name}. Reduce folds or review groups.")
                x = d.iloc[a][self.features_]
                prototypes, checkpoints = self._select_rounds(d.iloc[a], y[a], split.name)
                history.extend(checkpoints)
                base = self._fit_block(x, y[a], prototypes)
                local = {}
                if self.segment_col:
                    for key, ix in d.iloc[a].groupby(self.segment_col, observed=True, sort=False).indices.items():
                        reason = "local"
                        if len(ix) < self.min_segment:
                            reason = "small"
                        elif self.task != "regression" and len(np.unique(y[a[ix]])) != len(self.classes_):
                            reason = "missing_class"
                        else:
                            try:
                                local[key] = self._fit_block(x.iloc[ix], y[a[ix]], prototypes)
                            except ValueError as exc:
                                if str(exc) != "No supported feature.":
                                    raise
                                reason = "constant"
                        segments.append(dict(fold=split.name, segment=key, n=len(ix), route=reason))
                fitted = (base, local, _bounds(self.clip, y[a]))
                self.fold_models_.append(fitted)
                self.fold_ids_[b] = i
                info.append(dict(fold=split.name, train=len(a), validation=len(b), experts=len(local)))
                for name, p in self._route(fitted, d.iloc[b]).items():
                    self.oof_[name][b] = p
                    rows.append(dict(fold=split.name, model=name, n=len(b), **self._metrics(y[b], p)))
        self.scores_ = pd.DataFrame(rows)
        self.round_history_ = pd.DataFrame(history, columns=[
            "fold", "model", "parameter", "budget", "score", "best", "train", "validation"])
        self.fold_info_ = pd.DataFrame(info)
        self.segment_info_ = pd.DataFrame(segments, columns=["fold", "segment", "n", "route"])
        valid = self.fold_ids_ >= 0
        self.meta_models_ = {}
        self.bounds_ = _bounds(self.clip, y)
        if self.meta_models is not None:
            z = _matrix(self.oof_)[valid]
            if self.task != "regression" and len(np.unique(y[valid])) != len(self.classes_):
                raise ValueError("A class is missing from the out-of-fold training rows.")
            self.meta_models_ = {k: clone(m).fit(z, y[valid]) for k, m in self.meta_models.items()}
        self.covered_ = valid
        return self

    def oof_frame(self):
        """Return held-out rows with positional keys, fold names and per-model scores.

        Multiclass columns p0, p1, ... follow classes_. Warm-up rows are omitted.
        Join row positions to an immutable original ID before exchanging predictions.
        """
        check_is_fitted(self, "covered_")
        ix = np.flatnonzero(self.covered_)
        labels = [self.folds_[i].name for i in self.fold_ids_[ix]]
        blocks = []
        for name, scores in self.oof_.items():
            frame = pd.DataFrame(dict(row=ix, fold=labels, model=name))
            if self.task == "multiclass":
                frame[[f"p{i}" for i in range(len(self.classes_))]] = scores[ix]
            else:
                frame["prediction"] = scores[ix]
            blocks.append(frame)
        return pd.concat(blocks, ignore_index=True)

    def plot_scores(self, metric="score"):
        """Compare held-out metrics on the same folds with interactive hover labels.

        Parameters
        ----------
        metric : str
            Numeric score field, for example auc, accuracy, rmse or log_loss.
            The default score always favors larger values.
        """
        import plotly.express as px

        check_is_fitted(self, "covered_")
        if metric not in self.scores_ or metric in ("model", "fold", "n"):
            raise ValueError("Choose a metric available in scores_.")
        return px.bar(self.scores_, x="fold", y=metric, color="model", barmode="group",
                      hover_data=["n"], title="Held-out performance by fold", template="plotly_white")

    @lazy_option
    def predict_models(self, data):
        """Return each model's arithmetic mean across retained folds.

        Parameters
        ----------
        data : table
            Deployment predictors and any segment routing key.
        lazy : bool
            Defer scoring until collection.
        """
        check_is_fitted(self, "covered_")
        d = as_frame(data)
        totals = {}
        for fold in track(self.fold_models_, "Scoring folds"):
            for name, p in self._route(fold, d).items():
                totals[name] = totals.get(name, 0) + p / len(self.fold_models_)
        return totals

    @lazy_option
    def predict(self, data):
        """Return positive probabilities, class distributions or continuous predictions.

        Parameters
        ----------
        data : table
            Unseen observations. Multiclass columns follow classes_.
        lazy : bool
            Defer first- and second-level predictions.
        """
        from .benchmarking import _predict

        predictions = self.predict_models(data)
        if not self.meta_models_:
            return np.average(list(predictions.values()), axis=0, weights=self.weights_)
        z = _matrix(predictions)
        p = np.mean([_predict(m, z, self.task) for m in self.meta_models_.values()], axis=0)
        return np.clip(p, *self.bounds_) if self.bounds_ is not None else p

    @lazy_option
    def predict_labels(self, data):
        """Restore original category labels after thresholding or maximum probability.

        Parameters
        ----------
        data : table
            Rows to classify.
        lazy : bool
            Delay label conversion until collection.
        """
        if self.task == "regression":
            raise ValueError("Use predict for regression.")
        p = self.predict(data)
        return self.classes_[(p >= self.threshold).astype(int) if self.task == "binary" else p.argmax(axis=1)]

    @lazy_option
    def evaluate(self, data):
        """Score the final combination on a separate labeled holdout supplied by the caller.

        Parameters
        ----------
        data : table
            Independent labeled observations never used to fit or tune this model.
        lazy : bool
            Defer holdout evaluation.
        """
        d = as_frame(data)
        p = self.predict(d)
        y = d[self.target].to_numpy()
        if self.task != "regression":
            y = self.encoder_.transform(y)
        elif not np.isfinite(y.astype(float)).all():
            raise ValueError("Invalid holdout target.")
        else:
            y = y.astype(float)
        return pd.Series(self._metrics(y, p))
