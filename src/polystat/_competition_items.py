"""Leave-one-item-out recommendation, grouped cross-fitting and candidate stacking."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from ._competition_blend import _weights
from ._competition_features import _names
from ._competition_pipeline import CompetitionPipeline
from .common import DEFAULT_RANDOM_STATE
from .data import as_frame
from .execution import lazy_option


def _check_items(d, items, id_col):
    """Validate a one-row-per-entity basket and return its binary indicator matrix.

    Parameters
    ----------
    d : DataFrame
        Source observations with known holdings.
    items : list
        Ordered item indicator names.
    id_col : str
        Nonmissing and unique original entity key.
    """
    if len(items) < 2 or id_col in items or d[id_col].isna().any() or d[id_col].duplicated().any():
        raise ValueError("Provide at least two items and one row per unique, nonmissing entity.")
    matrix = d[items]
    if matrix.isna().any().any() or not matrix.isin([0, 1]).all().all():
        raise ValueError("Item indicators must be complete and binary.")
    return matrix.to_numpy(dtype=np.int8)


def _limit(size, max_rows):
    """Stop potentially multiplicative expansion before constructing feature copies.

    Parameters
    ----------
    size : int
        Number of rows or candidate positions to allocate.
    max_rows : int
        Local materialization budget enforced by the modeling interface.
    """
    if type(max_rows) is not int or not 1 <= max_rows <= 250_000 or size > max_rows:
        raise ValueError(f"Expansion would require {size} rows. Use smaller batches or fewer items.")


@lazy_option
def masked_item_examples(data, *, items, id_col, mode="multiclass", training=True,
                         query_col="query", candidate_col="candidate", target_col="label",
                         max_rows=250_000):
    """Hide each observed positive in turn or expand deployment baskets without a label.

    The output keeps original entity IDs for grouped validation. In multiclass
    mode each query has one hidden item name as its target. In binary mode each
    eligible item receives a separate row and an indicator of the hidden choice.
    The input is copied. Pass only predictors, identifiers and holdings.

    Parameters
    ----------
    data : table
        One row per entity with complete 0/1 indicators for observed items.
    items : sequence
        Item column names in the desired catalog order.
    id_col : str
        Source entity key, never a predictor.
    mode : str
        'multiclass' for one masked basket or 'binary' for candidate pairs.
    training : bool
        If false, do not hide items or create a label. All-zero training rows
        generate no examples, while all-one deployment baskets have no candidates.
    query_col : str
        New integer identifier for each masked basket within this call.
    candidate_col : str
        New candidate field for binary classification.
    target_col : str
        New training response field.
    max_rows : int
        Maximum expanded row count, up to 250,000.
    lazy : bool
        Defer expansion until collection.
    """
    d, items = as_frame(data), _names(items)
    extra = _names([query_col, candidate_col, target_col])
    if set(extra) & set(d) or mode not in ("binary", "multiclass"):
        raise ValueError("Use distinct output names and a binary or multiclass design.")
    observed = _check_items(d, items, id_col)
    counts = observed.sum(axis=1)
    repeats = counts if training else np.ones(len(d), dtype=int)
    width = len(items) - counts + int(training) if mode == "binary" else 1
    _limit(int((repeats * width).sum()), max_rows)
    if training:
        source, hidden = np.nonzero(observed)
        masked = observed[source].copy()
        masked[np.arange(len(hidden)), hidden] = 0
    else:
        source = np.arange(len(d))
        masked = observed
    q = np.arange(len(source))
    catalog = np.asarray(items, dtype=object)
    if mode == "binary":
        q, candidates = np.nonzero(masked == 0)
    out = d.iloc[source[q]].reset_index(drop=True)
    out[items] = masked[q]
    out[query_col] = q
    if mode == "binary":
        out[candidate_col] = catalog[candidates]
    if training:
        out[target_col] = (hidden[q] == candidates).astype(int) if mode == "binary" else catalog[hidden]
    return out


class CandidateStacker(BaseEstimator):
    """Stack out-of-fold candidate scores either by pair or across the whole catalog.

    A row means that the candidate is eligible. Missing rows indicate known or
    ineligible items, not missing predictions. Scores for every eligible pair
    must be supplied by every model. Only use cross-fitted training scores.

    Parameters
    ----------
    models : mapping
        Named classifiers. Their probabilities are averaged after class alignment.
    scores : sequence
        Base score columns, fixed in this order at both fit and prediction.
    query_col : str
        Query identifier. Multiple simulated baskets of one person need distinct IDs.
    candidate_col : str
        Candidate name within the query.
    target_col : str
        Binary indicator of the observed choice, with one positive per query.
    mode : str
        'binary' fits on individual scores. 'multiclass' uses all item-by-model
        scores and a separate eligibility matrix, then normalizes over eligible items.
    max_rows : int
        Maximum query × catalog grid size for the wide design.
    """

    def __init__(self, models, *, scores, query_col="query", candidate_col="candidate",
                 target_col="label", mode="multiclass", max_rows=250_000):
        """Declare the second-level model and the prediction table schema.

        Parameters
        ----------
        models : mapping
            Named cloneable probability estimators.
        scores : sequence
            Numeric out-of-fold predictor columns.
        query_col : str
            Masked basket key.
        candidate_col : str
            Alternative within a basket.
        target_col : str
            Binary selection flag for training.
        mode : str
            Binary pair or multiclass choice model.
        max_rows : int
            Maximum number of wide candidate positions.
        """
        self.models, self.scores = models, scores
        self.query_col, self.candidate_col = query_col, candidate_col
        self.target_col, self.mode, self.max_rows = target_col, mode, max_rows

    def _design(self, d):
        """Map eligible pairs to a fixed model-by-catalog order independent of row sorting.

        Parameters
        ----------
        d : DataFrame
            Long score table for fitting or prediction.
        """
        keys = [self.query_col, self.candidate_col]
        if d[keys].isna().any().any() or d.duplicated(keys).any():
            raise ValueError("Expected complete and unique query/candidate pairs.")
        values = d[self.scores_].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Missing or nonfinite base scores.")
        q, queries = pd.factorize(d[self.query_col], sort=False)
        item = self.catalog_.get_indexer(d[self.candidate_col])
        if (item < 0).any():
            raise ValueError("Unknown candidate outside the fitted catalog.")
        if self.mode == "binary":
            return values, q, item
        _limit(len(queries) * len(self.catalog_), self.max_rows)
        wide = np.zeros((len(queries), len(self.catalog_), len(self.scores_) + 1))
        wide[q, item, :-1] = values
        wide[q, item, -1] = 1
        return wide.reshape(len(queries), -1), q, item

    @lazy_option
    def fit(self, data):
        """Learn the stack from aligned out-of-fold scores and binary choice flags.

        Parameters
        ----------
        data : table
            Eligible pairs with no in-sample base predictions.
        lazy : bool
            Return a deferred training plan.
        """
        self.__dict__.pop("fitted_", None)
        d = as_frame(data)
        self.scores_ = _names(self.scores)
        _names([self.query_col, self.candidate_col, self.target_col, *self.scores_])
        _names(self.models)
        if self.mode not in ("binary", "multiclass") or d.empty:
            raise ValueError("Expected a nonempty binary or multiclass candidate design.")
        self.catalog_ = pd.Index(pd.unique(d[self.candidate_col]))
        x, q, item = self._design(d)
        flags = d[self.target_col]
        if flags.isna().any() or not flags.isin([0, 1]).all():
            raise ValueError("Expected binary choice labels.")
        y = flags.to_numpy(dtype=int)
        if not (np.bincount(q, weights=y) == 1).all():
            raise ValueError("Require exactly one chosen item per query.")
        if self.mode == "multiclass":
            chosen = np.empty(len(x), dtype=int)
            chosen[q[y == 1]] = item[y == 1]
            y = chosen
            if len(np.unique(y)) != len(self.catalog_):
                raise ValueError("Every multiclass candidate needs a positive training example.")
        if len(np.unique(y)) < 2:
            raise ValueError("Need at least two training classes.")
        self.fitted_ = {name: clone(model).fit(x, y) for name, model in self.models.items()}
        return self

    @lazy_option
    def predict(self, data):
        """Return probabilities in the original long table order.

        Parameters
        ----------
        data : table
            Candidate rows with the same base score schema as in training.
        lazy : bool
            Delay scoring until collection.
        """
        from .benchmarking import _predict

        check_is_fitted(self, "fitted_")
        d = as_frame(data)
        x, q, item = self._design(d)
        p = np.mean([_predict(m, x, self.mode) for m in self.fitted_.values()], axis=0)
        if self.mode == "binary":
            return p
        selected = p[q, item]
        total = np.bincount(q, weights=selected)[q]
        if (total <= 0).any():
            raise ValueError("Model assigned zero mass to every eligible item in a query.")
        return selected / total


class MaskedItemRecommender(BaseEstimator):
    """Fit a missing-item predictor with entity-disjoint validation and optional stacking.

    The first level may predict the hidden class or score each candidate separately.
    The second level may independently use either representation. base_ exposes
    the fitted competition and candidate_oof_ holds the long stacking design.

    Parameters
    ----------
    items : sequence
        Binary holding columns, also defining deterministic tie order.
    id_col : str
        Unique entity identifier.
    features : sequence
        Additional known attributes. Never include a duplicate of an item or the ID.
    mode : str
        'multiclass' for choice prediction or 'binary' for pair scoring.
    models : mapping, optional
        First-level probability estimators.
    meta_models : mapping, optional
        Second-level classifiers trained on out-of-fold candidate scores.
    stack_mode : str
        CandidateStacker representation, independent of mode.
    weights : mapping, optional
        Named fixed mixture instead of meta_models.
    folds : int
        Number of entity-disjoint folds.
    fold_col : str, optional
        Existing fold label per original entity, copied to all hidden variants.
    recipe : transformer, optional
        Feature transformations on masked predictors within each fold.
    max_rows : int
        Budget for expanded designs, capped at 250,000 rows.
    random_state : int
        Seed used by default estimators.
    """

    def __init__(self, items, *, id_col, features=(), mode="multiclass", models=None,
                 meta_models=None, stack_mode="multiclass", weights=None, folds=5, fold_col=None,
                 recipe=None, max_rows=250_000, random_state=DEFAULT_RANDOM_STATE):
        """Configure estimator families and the entity, context and catalog roles.

        Parameters
        ----------
        items : sequence
            Catalog of indicator columns.
        id_col : str
            Source grouping and submission key.
        features : sequence
            Optional non-item covariates.
        mode : str
            First-level representation.
        models : mapping, optional
            Named base classifiers.
        meta_models : mapping, optional
            Named stacking classifiers.
        stack_mode : str
            Second-level binary or multiclass representation.
        weights : mapping, optional
            Relative first-level weights for averaging.
        folds : int
            Entity-level validation fold count.
        fold_col : str, optional
            Column of preassigned entity folds in the training table only.
        recipe : transformer, optional
            Optional cloned feature builder.
        max_rows : int
            Maximum expanded row budget.
        random_state : int
            Default seed.
        """
        self.items, self.id_col, self.features = items, id_col, features
        self.mode, self.models = mode, models
        self.meta_models, self.stack_mode, self.weights = meta_models, stack_mode, weights
        self.folds, self.recipe = folds, recipe
        self.fold_col = fold_col
        self.max_rows, self.random_state = max_rows, random_state

    def _examples(self, d, training):
        """Expand only authorized predictors, avoiding collisions with internal roles.

        Parameters
        ----------
        d : DataFrame
            Original baskets.
        training : bool
            Whether to generate a hidden target.
        """
        return masked_item_examples(d[self.inputs_], items=self.items_, id_col=self.id_col,
                                    mode=self.mode, training=training, max_rows=self.max_rows,
                                    query_col=self.q_, candidate_col=self.c_, target_col=self.y_)

    def _long(self, examples, scores, training):
        """Align pair and class scores on query and candidate before combining models.

        Parameters
        ----------
        examples : DataFrame
            Expanded training or prediction design.
        scores : mapping
            Model names to arrays with one row per example.
        training : bool
            Whether the chosen alternative is known.
        """
        if self.mode == "binary":
            ix = np.arange(len(examples))
            items = examples[self.c_].to_numpy()
            columns = dict(scores)
        else:
            eligible = examples[self.items_].to_numpy() == 0
            _limit(int(eligible.sum()), self.max_rows)
            ix, j = np.nonzero(eligible)
            items = np.asarray(self.items_)[j]
            codes = pd.Index(self.base_.classes_).get_indexer(items)
            columns = {k: a[ix, codes] for k, a in scores.items()}
        out = pd.DataFrame({self.q_: examples[self.q_].to_numpy()[ix], self.c_: items, **columns})
        if training:
            target = examples[self.y_].to_numpy()[ix]
            out[self.y_] = target if self.mode == "binary" else (items == target).astype(int)
        return out

    @lazy_option
    def fit(self, data, *, progress=None):
        """Group every masked version of an entity into one validation partition.

        Parameters
        ----------
        data : table
            Complete training baskets. Every catalog item needs positive support.
        progress : bool, optional
            Enable or suppress fold progress reporting.
        lazy : bool
            Defer training until collection.
        """
        self.__dict__.pop("stacker_", None)
        d = as_frame(data)
        self.items_ = _names(self.items)
        context = _names(self.features) if len(self.features) else []
        self.inputs_ = _names([self.id_col, *context, *self.items_])
        if self.weights is not None and self.meta_models is not None:
            raise ValueError("Choose a fixed blend or a stack.")
        prefix = "_"
        while any(c.startswith(prefix) for c in [*d.columns, *(self.models or {})]):
            prefix += "_"
        self.q_, self.c_, self.y_ = [prefix + k for k in ("query", "candidate", "target")]
        observed = _check_items(d, self.items_, self.id_col)
        if not observed.any(axis=0).all():
            raise ValueError("Every modeled item must occur in the training baskets.")
        counts = observed.sum(axis=1)
        _limit(int((counts * (len(self.items_) - counts + 1)).sum()), self.max_rows)
        examples = self._examples(d, True)
        if self.fold_col is not None:
            if self.fold_col in self.inputs_:
                raise ValueError("Keep the fold column separate from features, identity and items.")
            examples[self.fold_col] = examples[self.id_col].map(d.set_index(self.id_col)[self.fold_col])
        fields = [*context, *self.items_] + ([self.c_] if self.mode == "binary" else [])
        self.base_ = CompetitionPipeline(
            self.y_, features=fields, task=self.mode, group_col=self.id_col, folds=self.folds,
            fold_col=self.fold_col, models=self.models, recipe=self.recipe, random_state=self.random_state,
        ).fit(examples, progress=progress)
        self.names_ = list(self.base_.oof_)
        self.weights_ = _weights(self.names_, self.weights)
        self.candidate_oof_ = self._long(examples, self.base_.oof_, True)
        self.groups_ = examples[self.id_col].to_numpy()
        self.query_info_ = pd.DataFrame({
            self.q_: examples[self.q_], "entity": self.groups_,
            "fold": [self.base_.folds_[i].name for i in self.base_.fold_ids_],
        }).drop_duplicates().reset_index(drop=True)
        self.entities_ = pd.Index(d[self.id_col])
        if self.meta_models is None:
            self.stacker_ = None
        else:
            self.stacker_ = CandidateStacker(
                self.meta_models, scores=self.names_, query_col=self.q_, candidate_col=self.c_,
                target_col=self.y_, mode=self.stack_mode, max_rows=self.max_rows,
            ).fit(self.candidate_oof_)
        return self

    @lazy_option
    def predict(self, data, *, known="exclude", top_k=None, item_col="item", score_col="score"):
        """Return a long submission table with explicit treatment of known items.

        Parameters
        ----------
        data : table
            Current holdings and context. Predictions preserve entity order.
        known : str
            'exclude' returns only eligible candidates. 'zero' or 'one' restores
            known items with a fixed score for submission formats requiring them.
        top_k : int, optional
            Return this many highest scores per entity, excluding known items.
        item_col : str
            Output candidate column name.
        score_col : str
            Output score column. Binary scores are independent probabilities.
        lazy : bool
            Defer candidate expansion and inference.
        """
        check_is_fitted(self, "stacker_")
        _names([self.id_col, item_col, score_col])
        if known not in ("exclude", "one", "zero") or (top_k is not None and
                (known != "exclude" or type(top_k) is not int or top_k <= 0)):
            raise ValueError("Choose a valid known policy. Top-k requires excluded holdings.")
        d = as_frame(data)
        flags = _check_items(d, self.items_, self.id_col)
        _limit(flags.size, self.max_rows)
        result = np.full(flags.shape, float(known == "one"))
        if (flags == 0).any():
            examples = self._examples(d, False)
            rows = self._long(examples, self.base_.predict_models(examples), False)
            q = rows[self.q_].to_numpy()
            j = pd.Index(self.items_).get_indexer(rows[self.c_])
            if self.stacker_ is None:
                p = rows[self.names_].to_numpy() @ self.weights_
                if self.mode == "multiclass":
                    mass = np.bincount(q, weights=p)[q]
                    if (mass <= 0).any():
                        raise ValueError("Zero probability mass across eligible items.")
                    p = p / mass
            else:
                p = self.stacker_.predict(rows)
            result[q, j] = p
        i, j = np.nonzero(flags == 0 if known == "exclude" else np.ones_like(flags))
        if top_k is not None:
            order = np.lexsort((j, -result[i, j], i))
            i, j = i[order], j[order]
            take = pd.Series(i).groupby(i, sort=False).cumcount().to_numpy() < top_k
            i, j = i[take], j[take]
        return pd.DataFrame({self.id_col: d[self.id_col].to_numpy()[i],
                             item_col: np.asarray(self.items_)[j], score_col: result[i, j]})

    @lazy_option
    def evaluate(self, data, *, k=3):
        """Measure held-out retrieval after hiding each positive of previously unseen entities.

        Reports hit rate at k and mean reciprocal rank per query and per entity.
        Entities with no positives have no evaluable query and are counted separately.
        A fully observed basket yields only one eligible item after masking and
        is counted in single_candidate to flag trivially easy reconstructions.

        Parameters
        ----------
        data : table
            Complete baskets whose entity identifiers are disjoint from training.
        k : int
            Number of leading suggestions counted as a retrieval hit.
        lazy : bool
            Defer expansion, scoring and retrieval metrics.
        """
        check_is_fitted(self, "stacker_")
        d = as_frame(data)
        if type(k) is not int or k <= 0 or d[self.id_col].isin(self.entities_).any():
            raise ValueError("Use a positive k and independent evaluation entities.")
        observed = _check_items(d, self.items_, self.id_col)
        _limit(int(observed.sum()) * len(self.items_), self.max_rows)
        masked = masked_item_examples(d[self.inputs_], items=self.items_, id_col=self.id_col,
                                      query_col=self.q_, candidate_col=self.c_, target_col=self.y_,
                                      max_rows=self.max_rows)
        if masked.empty:
            raise ValueError("No observed items to evaluate.")
        entities = masked[self.id_col].copy()
        masked[self.id_col] = masked[self.q_]
        ranked = self.predict(masked, top_k=len(self.items_), item_col=self.c_, score_col=self.y_)
        ranks = ranked.groupby(self.id_col, sort=False).cumcount() + 1
        correct = ranked[self.c_].eq(ranked[self.id_col].map(masked[self.y_]))
        position = ranks[correct].to_numpy()
        values = pd.DataFrame({"hit": position <= k, "rr": 1.0 / position})
        macro = values.groupby(entities, observed=True).mean().mean()
        return pd.Series(dict(queries=len(masked), entities=entities.nunique(), k=k,
                              empty_baskets=int((observed.sum(axis=1) == 0).sum()),
                              single_candidate=int((masked[self.items_].sum(axis=1) == len(self.items_)-1).sum()),
                              hit_rate=values.hit.mean(), mrr=values.rr.mean(),
                              entity_hit_rate=macro.hit, entity_mrr=macro.rr))
