"""Structure-aware competition for tabular and censored outcomes."""
from .execution import lazy_option
from .progress import track
from dataclasses import dataclass
from inspect import signature
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, log_loss, average_precision_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline

from .common import DEFAULT_RANDOM_STATE, finite, survival_target
from .competition import StressScenario
from .data import as_frame
from .features import RobustPreprocessor
from .imputation import imputation_grid, make_imputer
from .leakage import leakage_audit
from .strategy import structure, complexity, compare_strategies
from .discretization.design import BinnedDesign, contrast_table
from .interpretation import recommend_methods
from .monitoring import adversarial_validation
from .survival import concordance, WeightedCox, PairwiseRanker, MartingaleForest
from .uncertainty import bootstrap_interval


@dataclass
class StudyFold:
    """Store the split label and disjoint positional train and test indices for one validation
    scenario.

    Attributes
    ----------
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    train : numpy.ndarray
        Development rows used to estimate parameters and transformations.
    test : numpy.ndarray
        Separate observations reserved for evaluation or scoring.
    """
    name: str
    train: np.ndarray
    test: np.ndarray


def validation_folds(data, *, folds=3, time_col=None, domain_col=None, group_col=None,
                     available_col=None, gap=0, stratify=None, random_state=DEFAULT_RANDOM_STATE):
    """Split distinct dates, purge immature labels and overlapping entities, hold out domains.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    folds : int, default=3
        Number of validation splits used to estimate performance outside the fitting sample.
    time_col : str, optional
        Observation timestamp used for chronological ordering.
    domain_col : str, optional
        Population label identifying the source, site or deployment domain.
    group_col : str, optional
        Entity identifier linking repeated observations that belong together.
    available_col : str, optional
        Date when the outcome becomes observable. Later labels must stay outside the training
        window.
    gap : int, default=0
        Number of time levels left between training and validation.
    stratify : array-like, optional
        Class labels to balance across compatible splits.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    list
        StudyFold objects with positional training and validation indices. Apply them with iloc to
        the same input order.
    """
    x = as_frame(data)
    if (not isinstance(folds, int) or folds < 2 or not isinstance(gap, int) or gap < 0
            or time_col is None and (gap or available_col is not None)):
        raise ValueError("Check fold count, time key and embargo.")
    roles = [c for c in (time_col, domain_col, group_col, available_col) if c is not None]
    if x[roles].isna().any().any():
        raise ValueError("Split keys cannot be missing.")
    idx = np.arange(len(x))
    if time_col is not None:
        times = x[time_col]
        if not (pd.api.types.is_numeric_dtype(times) or pd.api.types.is_datetime64_any_dtype(times)):
            raise ValueError("Convert the time field to a number or datetime first.")
        if available_col is not None and (x[available_col] < times).any():
            raise ValueError("Outcome availability precedes observation.")
        levels = np.sort(times.unique())
        blocks = [(idx[times.isin(levels[i])], idx[times.isin(levels[j])])
                  for i, j in TimeSeriesSplit(folds, gap=gap).split(levels)]
    elif domain_col is not None:
        blocks = [(idx, idx)]
    elif group_col is not None:
        blocks = list(GroupKFold(folds).split(idx, groups=x[group_col]))
    elif stratify is not None:
        blocks = list(StratifiedKFold(folds, shuffle=True, random_state=random_state).split(idx, stratify))
    else:
        blocks = list(KFold(folds, shuffle=True, random_state=random_state).split(idx))
    result = []
    for k, (train, test) in enumerate(blocks):
        if available_col is not None:
            train = train[(x[available_col].iloc[train] < x[time_col].iloc[test].min()).to_numpy()]
        domains = pd.unique(x[domain_col].iloc[test]) if domain_col is not None else [None]
        for domain in domains:
            a, b = train, test
            if domain_col is not None:
                a = a[x[domain_col].iloc[a].ne(domain).to_numpy()]
                b = b[x[domain_col].iloc[b].eq(domain).to_numpy()]
            if group_col is not None:
                a = a[~x[group_col].iloc[a].isin(x[group_col].iloc[b]).to_numpy()]
            if not len(a) or not len(b) or np.intersect1d(a, b).size:
                raise ValueError("No independent fold after purging. Review repeated entities, dates and domains.")
            result.append(StudyFold(f"{k+1}" if domain is None else f"{k+1} / {domain}", a, b))
    return result


def _target(data, target, task):
    """Extract a numeric, categorical or duration/event response and check the task-specific value
    constraints.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    target : str or pair of str
        Response field or ordered pair of duration and event fields for censored observations.
    task : str
        Use binary, multiclass, regression or survival. Auto detection uses the supplied response.
    """
    if task == "survival":
        y = data[list(target)].to_numpy(float)
        survival_target(y)
        return y
    raw = data[target]
    if raw.isna().any():
        raise ValueError("Incomplete target.")
    if task == "multiclass":
        return raw.to_numpy()
    y = finite(raw, 1)
    if task == "binary" and not np.isin(y, [0, 1]).all():
        raise ValueError("Binary response must be coded 0/1.")
    return y


def _metrics(task, y, p, labels=None):
    """Return the maximized selection score and task diagnostics, respecting the fitted class order.

    Parameters
    ----------
    task : str
        Use binary, multiclass, regression or survival. Auto detection uses the supplied response.
    y : object
        Outcomes in fitting order, with duration and event columns for survival analysis.
    p : array-like
        Predicted response, probabilities or risk scores in the corresponding task format.
    labels : sequence, optional
        Fitted class order used to align probability columns.
    """
    if not np.isfinite(p).all():
        raise ValueError("Invalid prediction.")
    if task == "survival":
        return dict(score=concordance(y, p))
    if task == "binary":
        if ((p < 0) | (p > 1)).any():
            raise ValueError("Probabilities required.")
        return dict(score=-np.mean((y-p)**2), bias=np.mean(p-y),
                    auc=roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
                    average_precision=average_precision_score(y, p) if y.sum() else np.nan)
    if task == "multiclass":
        if not np.isin(y, labels).all():
            raise ValueError("New class outside the training domain.")
        return dict(score=-log_loss(y, p, labels=labels), accuracy=np.mean(labels[p.argmax(axis=1)] == y))
    return dict(score=-np.sqrt(np.mean((y-p)**2)), mae=np.abs(y-p).mean(), bias=(p-y).mean())


def _predict(model, x, task):
    """Validate predictions and arrange class probabilities in label order. Binary output is the
    event probability.

    Parameters
    ----------
    model : estimator
        Model used to compute predictions for the requested sample.
    x : pandas.DataFrame
        Rows to train or score with all required predictor fields.
    task : str
        Use binary, multiclass, regression or survival. Auto detection uses the supplied response.
    """
    if task in ("binary", "multiclass"):
        proba = np.asarray(model.predict_proba(x), float)
        classes = np.asarray(model.classes_)
        if (proba.shape != (len(x), len(classes)) or not np.isfinite(proba).all()
                or (proba < 0).any() or (proba > 1).any() or not np.allclose(proba.sum(axis=1), 1.)):
            raise ValueError("The classifier must return one probability distribution per observation.")
        proba = proba[:, np.argsort(classes)]
        return proba[:, 1] if task == "binary" else proba
    values = finite(model.predict(x), 1)
    if len(values) != len(x):
        raise ValueError("Expected one score per observation.")
    return values


def _models(task, n, d, imbalance, seed):
    """Choose seeded candidate estimators using the task, training size, dimension and smallest class
    share.

    Parameters
    ----------
    task : str
        Use binary, multiclass, regression or survival. Auto detection uses the supplied response.
    n : int
        Number of observations.
    d : int
        Number of candidate predictors.
    imbalance : float
        Frequency of the least represented class in the training population.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.
    """
    if task == "survival":
        return dict(cox=WeightedCox(), pair=PairwiseRanker(random_state=seed, max_pairs=40000),
                    forest=MartingaleForest(n_estimators=60, random_state=seed))
    tree_params = dict(n_estimators=80, min_samples_leaf=max(3, min(30, n//100)), random_state=seed)
    classification = task != "regression"
    regularization = {"alpha": 5.} if "alpha" in signature(LogisticRegression).parameters else {"C": .2}
    base = (LogisticRegression(max_iter=1000, **(regularization if d > n//3 else {}))
            if classification else Ridge(alpha=5.))
    forest = RandomForestClassifier if classification else RandomForestRegressor
    extra = ExtraTreesClassifier if classification else ExtraTreesRegressor
    catalogue = dict(linear=base, forest=forest(**tree_params), extra=extra(**tree_params))
    if classification and imbalance < .15:
        catalogue["balanced"] = clone(base).set_params(class_weight="balanced")
    return catalogue


class AutoCompetition:
    """Compare candidates on identical, fold-local stresses. Higher score is better.

    Selection uses development data only. With adapt=True, add importance-weighted
    challengers using each validation batch's *features* and a separate deployment
    population. evaluate() never changes the selected candidate.

    Parameters
    ----------
    target : str or pair of str
        Response field or ordered pair of duration and event fields for censored observations.
    task : str, default='auto'
        Use binary, multiclass, regression or survival. Auto detection uses the supplied response.
    features : sequence of str, optional
        Names of the variables to use, in design order.
    exclude : sequence of str, default=()
        Columns to keep out of the predictor set, including post-decision information.
    time_col : str, optional
        Observation timestamp used for chronological ordering.
    domain_col : str, optional
        Population label identifying the source, site or deployment domain.
    group_col : str, optional
        Entity identifier linking repeated observations that belong together.
    available_col : str, optional
        Date when the outcome becomes observable. Later labels must stay outside the training
        window.
    folds : int, default=3
        Number of validation splits used to estimate performance outside the fitting sample.
    gap : int, default=0
        Number of time levels left between training and validation.
    models : mapping, optional
        Candidate estimator instances keyed by name. When omitted, the candidate set depends on task
        and sample structure.
    scenarios : sequence, optional
        StressScenario objects applied to held-out predictors. Labels and split keys remain separate
        from the perturbed fields.
    repeats : int, default=2
        Number of independent repetitions used to average random perturbations.
    adapt : bool, default=False
        Estimate guarded source weights from unlabeled deployment predictors.
    stability_penalty : float, default=0.1
        Weight given to score dispersion when ranking candidates.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    imputation : str or mapping, optional
        Candidate imputation rule or alternatives. Each strategy is fitted independently on the
        training rows of each split.
    history_col : str, optional
        Entity key for retrieving earlier observations of the same unit.
    discretization : bool, str, mapping or Discretizer, default=False
        Binning switch or configuration. Learn cut points and references only on the fitting sample.
    selection : str, default='objective'
        Use objective for penalized performance or pareto for multicriteria selection.
    pareto_weights : mapping, optional
        Relative priority of each Pareto selection criterion.
    selector : StableFeatureSelector, optional
        Unfitted selection procedure cloned independently inside the fitting folds.

    Attributes
    ----------
    leakage_ : pandas.DataFrame
        Evidence of possible label leakage identified before fitting.
    feature_plan_ : pandas.DataFrame
        Initial eligibility checks and proposed treatment by variable.
    features_ : object
        Predictors retained by the fitted procedure.
    scenarios_ : sequence
        Perturbations shared across candidates within each fold.
    task_ : str
        Resolved prediction task after checking the response.
    response_ : str or sequence
        Name of the response or the paired duration and event fields for a censored target.
    labels_ : sequence
        Class order of the predicted probability columns when applicable.
    splits_ : sequence
        Training and validation row positions for each comparison.
    candidate_features_ : sequence of str
        Eligible model inputs before fold-specific feature selection.
    diagnostics_ : object
        Structural checks on the sample and modeling task.
    recommendations_ : pandas.DataFrame
        Candidate methods and checks suggested by the data structure.
    imputation_grid_ : mapping
        Candidate missing-value policies keyed by configuration name.
    scores_ : pandas.DataFrame
        Validation scores by candidate, fold and stress scenario. Higher scores are preferable,
        including negated losses.
    gates_ : pandas.DataFrame
        Checks governing whether population adjustment was used.
    fold_info_ : pandas.DataFrame
        Membership and size diagnostics for the independent splits.
    oof_ : pandas.DataFrame
        Held-out predictions from models trained without the corresponding rows.
    leaderboard_ : pandas.DataFrame
        Candidate performance and selection criteria across the common folds.
    fold_selection_ : object
        Features retained inside each validation split.
    selector_ : StableFeatureSelector
        Final feature selection rule when enabled.
    champion_ : str
        Selected candidate identifier. Use this key to locate its validation results.
    imputation_results_ : pandas.DataFrame
        Comparative evidence across the tested completion strategies.
    metric_ : str
        Maximized criterion used for the resolved task.
    domain_ : object
        Deployment shift assessment for the final fit.
    best_imputation_ : object
        Completion strategy selected from development evidence.
    input_columns_ : sequence
        Fitted input names in the order expected at transformation or prediction time.
    model_ : estimator
        Estimator fitted to the transformed training inputs.
    imputer_ : DataImputer
        Fitted missing-value rules when imputation is enabled.
    fold_bins_ : object
        Training-only discretization rules retained by split.
    discretizer_ : Discretizer
        Training-derived cut points and references when binning is active.

    Notes
    -----
    A larger selection score is preferred. The binary, regression and multiclass objectives negate
    Brier loss, RMSE and log loss respectively. Survival uses concordance directly. Compare
    leaderboard_ with fold_info_ and scores_ to check whether the apparent gain is concentrated in
    one population. Use nested_evaluate or a separate untouched period to assess selection
    performance.
    """
    def __init__(self, target, *, task="auto", features=None, exclude=(), time_col=None,
                 domain_col=None, group_col=None, available_col=None, folds=3, gap=0,
                 models=None, scenarios=None, repeats=2, adapt=False, stability_penalty=.1,
                 random_state=DEFAULT_RANDOM_STATE, imputation=None, history_col=None, discretization=False,
                 selection="objective", pareto_weights=None, selector=None):
        """Configure response fields, protected split keys, candidate estimators and stress settings.
        adapt enables importance-weighted challengers and requires a separate deployment
        population during fit. imputation may be a strategy name, an option
        mapping, or a list of candidates. Each model and imputation combination
        is estimated within every training fold and scored on identical stresses.
        None preserves the original estimator-specific preprocessing.
        history_col groups imputation histories without group_col's entity
        purge. Use it for future observations of already known entities.
        For binary or regression tasks, discretization=True learns all
        predictor bins and reference dummies separately inside every fold.
        A method or mapping configures the partition. Any explicitly selected
        imputation runs before discretization.
        selection="pareto" minimizes normalized maximum regret among nondominated models.
        pareto_weights selects the active criteria and their relative importance.
        selector accepts a StableFeatureSelector fitted once per training fold before imputation.

        Parameters
        ----------
        target : str or pair of str
            Response field or ordered pair of duration and event fields for censored observations.
        task : str, default='auto'
            Use binary, multiclass, regression or survival. Auto detection uses the supplied
            response.
        features : sequence of str, optional
            Names of the variables to use, in design order.
        exclude : sequence of str, default=()
            Columns to keep out of the predictor set, including post-decision information.
        time_col : str, optional
            Observation timestamp used for chronological ordering.
        domain_col : str, optional
            Population label identifying the source, site or deployment domain.
        group_col : str, optional
            Entity identifier linking repeated observations that belong together.
        available_col : str, optional
            Date when the outcome becomes observable. Later labels must stay outside the training
            window.
        folds : int, default=3
            Number of validation splits used to estimate performance outside the fitting sample.
        gap : int, default=0
            Number of time levels left between training and validation.
        models : mapping, optional
            Candidate estimator instances keyed by name. When omitted, the candidate set depends on
            task and sample structure.
        scenarios : sequence, optional
            StressScenario objects applied to held-out predictors. Labels and split keys remain
            separate from the perturbed fields.
        repeats : int, default=2
            Number of independent repetitions used to average random perturbations.
        adapt : bool, default=False
            Estimate guarded source weights from unlabeled deployment predictors.
        stability_penalty : float, default=0.1
            Weight given to score dispersion when ranking candidates.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        imputation : str or mapping, optional
            Candidate imputation rule or alternatives. Each strategy is fitted independently on the
            training rows of each split.
        history_col : str, optional
            Entity key for retrieving earlier observations of the same unit.
        discretization : bool, str, mapping or Discretizer, default=False
            Binning switch or configuration. Learn cut points and references only on the fitting
            sample.
        selection : str, default='objective'
            Use objective for penalized performance or pareto for multicriteria selection.
        pareto_weights : mapping, optional
            Relative priority of each Pareto selection criterion.
        selector : StableFeatureSelector, optional
            Unfitted selection procedure cloned independently inside the fitting folds.
        """
        self.target, self.task, self.features, self.exclude = target, task, features, exclude
        self.time_col, self.domain_col, self.group_col = time_col, domain_col, group_col
        self.available_col, self.folds, self.gap = available_col, folds, gap
        self.models, self.scenarios, self.repeats = models, scenarios, repeats
        self.adapt, self.stability_penalty, self.random_state = adapt, stability_penalty, random_state
        self.imputation = imputation
        self.history_col = history_col
        self.discretization = discretization
        self.selection, self.pareto_weights = selection, pareto_weights
        self.selector = selector

    def _plan(self, data, columns):
        """Assess predictor support and suspected leakage on the first fitting block, then specify
        the common perturbations.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        columns : sequence of str
            Names of the variables to use, in design order.
        """
        rows = []
        targets = self.response_ if isinstance(self.response_, list) else [self.response_]
        self.leakage_ = pd.concat({t: leakage_audit(data[columns], data[t]) for t in targets},
                                  names=["target", "variable"])
        for c in columns:
            x = data[c]
            count = x.nunique()
            numeric = pd.api.types.is_numeric_dtype(x)
            audit = self.leakage_.xs(c, level="variable")
            if audit.reason.eq("target_copy").any() or self.features is not None and (
                    audit.blocked & ~audit.reason.eq("affine_target")).any():
                raise ValueError(f"Possible target copy in {c}. Exclude it and verify its origin.")
            if self.features is not None and audit.reason.eq("affine_target").any():
                import warnings
                warnings.warn(f"{c} is an exact affine predictor. Verify its availability.",stacklevel=2)
            rationale = ("outcome_proxy" if audit.blocked.any() else
                         "constant" if count < 2 else "date" if pd.api.types.is_datetime64_any_dtype(x)
                         else "rare_coverage" if x.notna().mean() < .1 else
                         "likely_identifier" if not numeric and count > .9*len(data)
                         else "ordinal_identifier" if numeric and count == len(data) and
                         (x.is_monotonic_increasing or x.is_monotonic_decreasing) else "candidate")
            rows.append(dict(feature=c, distinct=count, missing=x.isna().mean(), rationale=rationale,
                             retained=rationale == "candidate" or self.features is not None))
        self.feature_plan_ = pd.DataFrame(rows)
        self.features_ = self.feature_plan_.loc[self.feature_plan_.retained, "feature"].tolist()
        if not self.features_:
            raise ValueError("No usable predictor. Specify features explicitly if appropriate.")
        x = data[self.features_]
        numeric = [c for c in x if pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c])]
        scenarios = [StressScenario("missing", "missing", fraction=.2),
                     StressScenario("outage", "outage", columns=(x.isna().mean().idxmax(),))]
        if numeric:
            scenarios += [StressScenario("measurement", "marginal", columns=tuple(numeric)),
                          StressScenario("population", "case_mix", case_mix_column=numeric[0]),
                          StressScenario("selective_missing", "selective_missing",
                                         case_mix_column=numeric[0], columns=tuple(numeric))]
        self.scenarios_ = list(self.scenarios) if self.scenarios is not None else scenarios
        names = [s.name for s in self.scenarios_]
        if (len(set(names)) != len(names) or "clean" in names or any(
                set(s.columns)-set(self.features_) or s.case_mix_column is not None
                and s.case_mix_column not in x for s in self.scenarios_)):
            raise ValueError("Scenarios need unique names and valid features.")

    def _fit_selector(self, data, y):
        """Learn a raw-feature subset within a fitting split, carrying over its structural constraints.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        y : object
            Outcomes in fitting order, with duration and event columns for survival analysis.
        """
        if self.selector is None:
            return self.features_,None
        from .selection import StableFeatureSelector
        if (not isinstance(self.selector,StableFeatureSelector) or self.task_ not in ("binary","regression")
                or (self.selector.objective in ("binary","pd"))!=(self.task_=="binary")):
            raise ValueError("Supply a selector with the same binary or regression objective.")
        instance = clone(self.selector)
        settings = {}
        for key in ("time_col","domain_col","group_col","available_col"):
            role = getattr(self,key)
            if getattr(instance,key) not in (None,role):
                raise ValueError(f"Declare the selector role {key} on the competition as well.")
            if role is not None:
                settings[key] = role
        extra = [c for c in (instance.availability or {}).values() if isinstance(c,str)]
        if set(extra)&(set(self.features_)|{self.response_}):
            raise ValueError("Exclude availability dates from the candidate features.")
        cols = list(dict.fromkeys([*self.features_,*settings.values(),*extra]))
        instance.set_params(**settings).fit(data[cols],y)
        if not instance.selected_features_:
            raise ValueError("The selector retained no predictor on a training fold. Review the policy.")
        return instance.selected_features_,instance

    def _fit_one(self, prototype, x, y, weights, config, selected):
        """Clone and fit one candidate with fold-specific preprocessing and optional observation
        weights.

        Parameters
        ----------
        prototype : estimator
            Candidate cloned before training this fold.
        x : pandas.DataFrame
            Rows to train or score with all required predictor fields.
        y : object
            Outcomes in fitting order, with duration and event columns for survival analysis.
        weights : array-like
            Nonnegative observation weights. Larger values give an observation more influence.
        config : str or mapping
            Preprocessing settings being compared for the current candidate.
        selected : sequence of str
            Raw predictors retained by the fold-specific selection.
        """
        model = clone(prototype)
        if self.task_ == "survival" and config is None:
            return model.fit(x, y, **({} if weights is None else {"sample_weight": weights}))
        steps = []
        if config is not None:
            steps.append(make_imputer(config, selected, self.time_col, self.history_col or self.group_col,
                                      self.random_state))
        if self.discretization is not False:
            target = "binary" if self.task_ == "binary" else "continuous"
            steps.append(BinnedDesign(target,self.discretization,random_state=self.random_state))
        elif self.task_ != "survival":
            steps.append(RobustPreprocessor(gaussian=False, min_support=.002))
        pipeline = make_pipeline(*steps, model)
        kwargs = {} if weights is None else {pipeline.steps[-1][0]+"__sample_weight": weights}
        return pipeline.fit(x, y, **kwargs)

    @lazy_option
    def fit(self, data, *, deployment=None):
        """Compare candidates over independent folds and stresses, then refit the selected procedure.
        Optional unlabeled deployment features provide shift diagnostics and are required
        when adapt=True. Return self with leaderboard_, diagnostics_, frontier_ and model_.

        Parameters
        ----------
        data : pandas.DataFrame
            Labeled development observations with response, predictor and any structural time,
            domain and group fields.
        deployment : pandas.DataFrame, optional
            Unlabeled deployment predictors for population diagnostics and optional weighting.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.

        Returns
        -------
        AutoCompetition
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        d = as_frame(data).reset_index(drop=True)
        if (not isinstance(self.repeats, int) or self.repeats < 1 or not np.isfinite(self.stability_penalty)
                or self.stability_penalty < 0 or self.adapt and deployment is None
                or self.selection not in ("objective","pareto")):
            raise ValueError("Check repeats, selection, penalty and deployment features for adaptation.")
        response = [self.target] if isinstance(self.target, str) else list(self.target)
        if len(response) not in (1, 2) or len(response) != len(set(response)):
            raise ValueError("Specify a target or a duration/event pair.")
        self.task_ = self.task
        if self.task == "auto":
            s = d[response[0]]
            self.task_ = ("survival" if len(response) == 2 else "binary" if set(s.dropna()) <= {0, 1}
                          else "multiclass" if not pd.api.types.is_numeric_dtype(s) else "regression")
        if (self.task_ not in ("binary", "regression", "multiclass", "survival")
                or (self.task_ == "survival") != (len(response) == 2)):
            raise ValueError("Check task and label fields.")
        self.response_ = response if len(response) == 2 else response[0]
        if self.discretization is not False and self.task_ not in ("binary","regression"):
            raise ValueError("Discrétisation supervisée disponible pour les tâches binaires et continues.")
        y = _target(d, self.response_, self.task_)
        is_class = self.task_ in ("binary", "multiclass")
        self.labels_ = np.unique(y) if is_class else None
        if is_class and len(self.labels_) < 2:
            raise ValueError("At least two outcome classes required.")
        strata = y if is_class else y[:, 1] if self.task_ == "survival" else None
        self.splits_ = validation_folds(d, folds=self.folds, time_col=self.time_col, group_col=self.group_col,
            domain_col=self.domain_col, available_col=self.available_col, gap=self.gap,
            stratify=strata, random_state=self.random_state)
        roles = {self.time_col, self.domain_col, self.group_col, self.available_col, self.history_col}
        if self.history_col and (self.history_col not in d or self.history_col == self.time_col
                                 or d[self.history_col].isna().any()):
            raise ValueError("Clé d’historique incomplète ou invalide.")
        if roles.intersection(response):
            raise ValueError("Target fields cannot be split keys.")
        excluded = set(response) | set(self.exclude) | roles
        columns = [c for c in d if c not in excluded] if self.features is None else list(self.features)
        if not columns or set(columns) & excluded or len(columns) != len(set(columns)):
            raise ValueError("Use unique pre-outcome predictors only.")
        first = self.splits_[0].train
        self._plan(d.iloc[first], columns)
        self.candidate_features_ = self.features_.copy()
        self.diagnostics_ = structure(d.iloc[first],self.features_,self.task_,y[first],time=self.time_col,
                                      group=self.group_col,domain=self.domain_col,history=self.history_col)
        self.recommendations_ = recommend_methods(d.iloc[first], target=self.response_,
            features=self.features_, time_col=self.time_col, group_col=self.group_col, domain_col=self.domain_col)
        x = d[self.features_]
        ratio = pd.Series(y[first]).value_counts(normalize=True).min() if is_class else 1.
        models = (_models(self.task_, len(first), x.shape[1], ratio, self.random_state)
                  if self.models is None else dict(self.models))
        if self.models is None and self.task_!="survival":
            models["prior"] = DummyClassifier(strategy="prior") if is_class else DummyRegressor()
            if not is_class and self.diagnostics_["extreme_fraction"]>.01:
                models["robust"] = HuberRegressor(max_iter=500)
        if not models or any(not isinstance(n, str) or not n or n.endswith("+iw") for n in models):
            raise ValueError("Supply named candidates. The +iw suffix is reserved.")
        candidates = {name: (prototype, False) for name, prototype in models.items()}
        if self.adapt:
            candidates.update({name+"+iw": (model, True) for name, model in models.items()
                               if "sample_weight" in signature(model.fit).parameters})
        grid = imputation_grid(self.imputation)
        candidates = {(name if len(grid) == 1 else f"{name} [{label}]"):(model, adapted, label, name)
                      for name,(model,adapted) in candidates.items() for label in grid}
        self.imputation_grid_ = grid
        inputs = {}
        for label, config in grid.items():
            imp = None if config is None else make_imputer(config, self.features_, self.time_col,
                                                           self.history_col or self.group_col, self.random_state)
            keys = [] if imp is None else [c for c in (imp.time_col, imp.group_col) if c]
            inputs[label] = keys
        def bind(frame, label, selected):
            """Restore protected structural keys after stressing predictors, never perturbing the keys.

            Parameters
            ----------
            frame : pandas.DataFrame
                Rows under analysis, indexed in observation order.
            label : str
                Human-readable identifier used in tables and diagnostic messages.
            selected : sequence of str
                Raw predictors retained by the fold-specific selection.
            """
            keys = inputs[label]
            if not keys:
                return frame[selected]
            return pd.concat([frame[selected], d.loc[frame.index, keys]], axis=1)
        rows, gates, held, fold_info = [], [], [], []
        partitions, resources, decisions = [], [], []
        for k, split in enumerate(track(self.splits_, "Validation des candidats")):
            i, j = split.train, split.test
            if is_class and not np.array_equal(np.unique(y[i]), self.labels_):
                raise ValueError(f"Missing training class in {split.name}.")
            train, test = x.iloc[i], x.iloc[j]
            selected,selector = self._fit_selector(d.iloc[i],y[i])
            if selector is not None:
                decisions.append(selector.audit_.reset_index().assign(fold=split.name,train_n=len(i)))
            fold_info.append(dict(fold=split.name, train=len(i), validation=len(j),
                                  train_end=d[self.time_col].iloc[i].max() if self.time_col else None,
                                  validation_start=d[self.time_col].iloc[j].min() if self.time_col else None))
            weights = None
            if self.adapt:
                gate = adversarial_validation(d.iloc[i], d.iloc[j], columns=selected,
                                              group_col=self.group_col, folds=min(4, len(j), len(i)),
                                              random_state=self.random_state+k)
                gates.append(dict(fold=split.name, auc=gate.auc, ess=gate.effective_n, reason=gate.reason))
                weights = gate.weights.to_numpy() if gate.used else None
            batches = [("clean", 0, test, y[j])]
            for h, s in enumerate(self.scenarios_):
                for r in range(self.repeats):
                    z, sub = s.apply(test, train, self.random_state+100000*k+1000*h+r)
                    batches.append((s.name, r, z, y[j][sub]))
            for name, (prototype, adapted, label, base) in candidates.items():
                start = perf_counter()
                model = self._fit_one(prototype, bind(train,label,selected), y[i],
                                      weights if adapted else None,grid[label],selected)
                elapsed = perf_counter()-start
                size, clarity = complexity(model,len(selected))
                resources.append(dict(model=name,complexity=size,interpretability=clarity,seconds=elapsed))
                if self.discretization is not False:
                    disc = model.named_steps["binneddesign"].discretizer_
                    for c,spec in disc.specs_.items():
                        partitions.append(dict(fold=split.name,model=name,variable=c,train_n=sum(spec["counts"]),
                            reference=spec["reference"],cuts=tuple(spec["cuts"]),groups=spec["groups"]))
                for scenario, repeat, batch, target in batches:
                    p = _predict(model, bind(batch,label,selected), self.task_)
                    metrics = _metrics(self.task_, target, p, self.labels_)
                    rows.append(dict(fold=split.name, scenario=scenario, repeat=repeat, model=name,
                                     imputation=label, estimator=base, n=len(batch), **metrics))
                    if scenario == "clean":
                        block = pd.DataFrame(dict(row=j, model=name, fold=split.name))
                        if self.task_ == "multiclass":
                            for h in range(len(self.labels_)):
                                block[f"p{h}"] = p[:, h]
                        else:
                            block["prediction"] = p
                        held.append(block)
        scores = pd.DataFrame(rows)
        if not np.isfinite(scores.score).all():
            raise ValueError("Unscorable fold. Check comparable pairs and stress support.")
        self.scores_, self.gates_, self.fold_info_ = scores, pd.DataFrame(gates), pd.DataFrame(fold_info)
        self.oof_ = pd.concat(held, ignore_index=True)
        means = scores.groupby(["model", "fold", "scenario"], sort=False).score.mean().unstack()
        baseline = means.clean
        stresses = means.drop(columns="clean")
        if stresses.empty:
            stresses = means
        per_fold = pd.DataFrame(dict(clean=baseline, stressed=stresses.mean(axis=1), worst=stresses.min(axis=1)))
        rank = per_fold.groupby(level=0, sort=False).mean()
        rank["dispersion"] = baseline.groupby(level=0).std(ddof=0)
        rank["objective"] = (.45*rank.clean + .35*rank.stressed + .20*rank.worst
                             - self.stability_penalty*rank.dispersion)
        self.leaderboard_ = rank.sort_values("objective", ascending=False, kind="stable")
        self.fold_selection_ = pd.concat(decisions,ignore_index=True) if decisions else pd.DataFrame()
        self.features_,self.selector_ = self._fit_selector(d,y)
        self.champion_ = compare_strategies(self,resources,deployment,d)
        self.imputation_results_ = self.leaderboard_.join(
            scores.drop_duplicates("model").set_index("model")[["estimator", "imputation"]])
        self.metric_ = dict(binary="negative_brier", regression="negative_rmse",
                            multiclass="negative_log_loss", survival="concordance")[self.task_]
        self.domain_ = None
        if self.adapt:
            destination = as_frame(deployment)
            self.domain_ = adversarial_validation(d, destination, group_col=self.group_col,
                                                   columns=self.features_, random_state=self.random_state)
        prototype, adapted, label, _ = candidates[self.champion_]
        self.best_imputation_, self.input_columns_ = label, self.features_+inputs[label]
        self.model_ = self._fit_one(prototype, bind(x,label,self.features_), y,
                                    self.domain_.weights.to_numpy() if adapted and self.domain_.used else None,
                                    grid[label],self.features_)
        self.imputer_ = self.model_.steps[0][1] if grid[label] is not None else None
        self.fold_bins_ = pd.DataFrame(partitions)
        self.discretizer_ = (None if self.discretization is False else
                             self.model_.named_steps["binneddesign"].discretizer_)
        return self

    def binning_inputs(self, data):
        """Return the exact input to the champion's frozen bins after any upstream imputation.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.

        Returns
        -------
        pandas.DataFrame
            Champion inputs after any imputation and before applying the fitted discretization.
        """
        if getattr(self,"discretizer_",None) is None:
            raise ValueError("Activer la discrétisation avant de contrôler les classes.")
        values = as_frame(data)[self.input_columns_]
        return self.imputer_.transform(values) if self.imputer_ is not None else values

    def contrasts(self):
        """Report reference-relative coefficients of a linear champion with binned predictors.

        Returns
        -------
        pandas.DataFrame
            Effects relative to the omitted bin for each selected predictor.
        """
        if getattr(self,"discretizer_",None) is None:
            raise ValueError("Le modèle retenu ne comporte pas de discrétisation.")
        return contrast_table(self.model_.named_steps["binneddesign"],self.model_.steps[-1][1],self.task_=="binary")

    @lazy_option
    def predict(self, data):
        """Score rows in input order with the fitted champion. Return event probabilities, class
        probability rows, numeric predictions or relative survival risks according to task.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.

        Returns
        -------
        array-like
            One prediction per input row. Binary outputs are event probabilities, multiclass columns
            follow labels_, survival outputs rank risk and regression outputs retain target units.
        """
        return _predict(self.model_, as_frame(data)[getattr(self, "input_columns_", self.features_)], self.task_)

    def decision(self):
        """Explain the selection in French without inferring out-of-sample guarantees.

        Returns
        -------
        str
            Explanation of the selection based on development evidence.
        """
        z = self.leaderboard_
        best = z.loc[self.champion_]
        clean = z.clean.idxmax()
        tests = self.scores_[self.scores_.model == self.champion_]
        stress = tests[tests.scenario != "clean"].groupby("scenario").score.mean()
        lines = [f"{self.champion_} maximise l’objectif de développement ({best.objective:.4f}).",
                 f"Le meilleur score sans choc revient à {clean} ({z.loc[clean, 'clean']:.4f})."]
        if self.selection=="pareto":
            regret = self.frontier_.loc[self.champion_,"max_regret"]
            lines[0] = (f"{self.champion_} minimise le regret maximal pondéré ({regret:.4f}) "
                        f"parmi {len(self.frontier_)} solutions non dominées.")
        if not stress.empty:
            lines.append(f"Le scénario le plus défavorable en moyenne est {stress.idxmin()} "
                         f"({stress.min():.4f}, variation de {stress.min()-best.clean:+.4f}).")
        if self.adapt:
            estimator = tests.estimator.iloc[0] if "estimator" in tests else self.champion_
            applied = estimator.endswith("+iw") and self.domain_.used
            lines.append("Pondération de déploiement " + ("activée." if applied else "inactive."))
        lines.append("Les scores de sélection nécessitent une confirmation sur une population indépendante.")
        return " ".join(lines)

    def plot_frontier(self):
        """Compare candidate performance with estimated model complexity.

        Returns
        -------
        plotly.graph_objects.Figure
            Each point represents a fitted candidate. The horizontal axis measures
            complexity and the vertical axis shows its unperturbed validation score.
            Color identifies the Pareto frontier. Inspect the hover details for
            stressed performance and uncertainty before choosing a candidate.
        """
        import plotly.express as px
        frame = self.strategies_.rename_axis("model").reset_index()
        return px.scatter(frame,x="complexity",y="clean",color="pareto",text="model",
                          hover_data=["stressed","worst","uncertainty","interpretability","seconds"],
                          title="Performance, complexité et frontière de Pareto")

    def nested_evaluate(self, data, *, outer_folds=3):
        """Repeat the entire competition inside outer splits. Never use outer outcomes for selection.

        Time, maturity, group and domain exclusions also apply in the inner competition.
        For transductive adaptation only unlabeled outer features are provided to the inner fit.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        outer_folds : int, default=3
            Number of held-out splits used to assess the entire selection procedure.

        Returns
        -------
        pandas.DataFrame
            Outer validation metrics from rerunning the complete selection rule inside each outer
            training set.
        """
        from copy import deepcopy
        d = as_frame(data).reset_index(drop=True)
        fields = [self.target] if isinstance(self.target,str) else list(self.target)
        labels = d[fields[-1]]
        strata = labels if (self.task in ("binary","multiclass","survival") or
                  self.task=="auto" and (labels.nunique()<=2 or not pd.api.types.is_numeric_dtype(labels))) else None
        splits = validation_folds(d,folds=outer_folds,time_col=self.time_col,group_col=self.group_col,
            domain_col=self.domain_col,available_col=self.available_col,gap=self.gap,stratify=strata,
            random_state=self.random_state)
        records = []
        for split in track(splits,"Validation imbriquée"):
            train,test = d.iloc[split.train],d.iloc[split.test]
            config = {k:deepcopy(getattr(self,k)) for k in signature(type(self)).parameters}
            study = type(self)(**config).fit(train,deployment=test.drop(columns=fields) if self.adapt else None)
            records.append(dict(fold=split.name,champion=study.champion_,train=len(train),test=len(test),
                                **study.evaluate(test).to_dict()))
        return pd.DataFrame(records)

    def evaluate(self, data):
        """Return a Series of metrics on a labeled independent table without changing fitted models
        or the selection score.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.

        Returns
        -------
        pandas.Series
            Metrics computed without updating the chosen estimator or its preprocessing rules.
        """
        d = as_frame(data)
        return pd.Series(_metrics(self.task_, _target(d, self.response_, self.task_), self.predict(d), self.labels_))

    def compare(self, challenger, *, n_resamples=500):
        """Paired uncertainty over fold scores, descriptive when training sets overlap.

        Parameters
        ----------
        challenger : str
            Name of the fitted candidate to compare with the champion on paired folds.
        n_resamples : int, default=500
            Number of bootstrap samples drawn with replacement.

        Returns
        -------
        BootstrapResult
            Paired uncertainty for the champion score minus challenger score. Positive values favor
            the champion.
        """
        pivot = self.scores_.query("scenario == 'clean'").pivot(index="fold", columns="model", values="score")
        return bootstrap_interval(lambda a, b: np.mean(a-b), pivot[self.champion_], pivot[challenger],
                                  n_resamples=n_resamples, random_state=self.random_state)

    def explain(self, data, *, repeats=5):
        """Held-out permutation importance, including negative drops and uncertainty.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        repeats : int, default=5
            Number of independent repetitions used to average random perturbations.

        Returns
        -------
        pandas.DataFrame
            Mean score decrease on permutation and its dispersion by feature. A negative decrease
            indicates better scores after shuffling.
        """
        d = as_frame(data)
        if repeats < 1:
            raise ValueError("At least one permutation.")
        x = d[getattr(self, "input_columns_", self.features_)].copy()
        y = _target(d, self.response_, self.task_)
        def score(z):
            """Evaluate the frozen candidate on a perturbed predictor table against the same
            validation outcomes.

            Parameters
            ----------
            z : pandas.DataFrame
                Rows to train or score with all required predictor fields.
            """
            return _metrics(self.task_, y, _predict(self.model_, z, self.task_), self.labels_)["score"]
        baseline = score(x)
        rng = np.random.default_rng(self.random_state)
        rows = []
        for c in track(self.features_, "Importance par permutation"):
            perturbed = x.copy()
            drops = []
            for _ in range(repeats):
                perturbed[c] = rng.permutation(x[c].to_numpy())
                drops.append(baseline-score(perturbed))
            rows.append(dict(feature=c, mean_drop=np.mean(drops), sd=np.std(drops),
                             positive_fraction=np.mean(np.array(drops) > 0)))
        return pd.DataFrame(rows).sort_values("mean_drop", ascending=False, ignore_index=True)
