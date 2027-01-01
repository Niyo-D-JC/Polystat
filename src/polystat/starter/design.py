"""Dataset inspection and explicit contracts for reusable analyst notebooks."""
from ..execution import lazy_option
from dataclasses import dataclass, field
from pathlib import Path
import csv
import re
import unicodedata

import numpy as np
import pandas as pd

from ..common import DEFAULT_RANDOM_STATE
from ..data import as_frame
from ..tasks.catalog import ALIASES, TASKS
from ..tasks.core import configure
from ..imputation import imputation_grid, _roles, PAST


def _name(value):
    """Normalize case, accents and separators before matching a column to common role names.

    Parameters
    ----------
    value : str
        Candidate column name to normalize for matching.
    """
    ascii_name = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub("[^a-z0-9]+", "_", ascii_name.lower()).strip("_")


_CREDIT = {
    "pd": {"default", "default_flag", "defaulted", "defaut", "ind_defaut", "flag_defaut", "is_default"},
    "lgd": {"lgd", "realized_lgd", "lgd_observed", "lgd_realisee"},
    "ead": {"ead", "realized_ead", "ead_observed", "ead_realisee"},
    "ccf": {"ccf", "realized_ccf", "ccf_observed", "ccf_realise"},
}
_BARS = {"open": {"open", "ouverture"}, "high": {"high", "haut", "plus_haut"},
         "low": {"low", "bas", "plus_bas"}, "close": {"close", "cloture", "closing_price"},
         "volume": {"volume", "volumes"}}
_ID = {"id", "identifier", "identifiant", "row_id", "record_id", "index", "key", "cle"}
_DATES = {"date", "datetime", "timestamp", "year", "annee", "period", "periode", "as_of", "as_of_date"}
_RESPONSE = {"target", "cible", "label", "y", "outcome", "response", "reponse"}
_FUTURE = {"future", "realized", "realised", "postdefault", "recovery", "recoveries", "recouvrement",
           "submission", "prediction", "outcome", "target", "label", "future_return", "maturity_date"}


def _one(columns, options):
    """Return a matching column only if the set of aliases resolves unambiguously.

    Parameters
    ----------
    columns : sequence of str
        Names of the variables to use, in design order.
    options : sequence
        Alternative names for the same column role.
    """
    selected = [c for c in columns if _name(c) in options]
    return selected[0] if len(selected) == 1 else None


def _id_value(s):
    """Read a CSV identifier as text, preserving leading zeros and treating blank keys as missing.

    Parameters
    ----------
    s : pandas.Series
        Candidate identifier values to check for completeness and uniqueness.
    """
    return s if s.strip() else None


@lazy_option
def read_starter_data(source, *, id_col=None, sep=None, max_rows=250000):
    """Read a local CSV/TSV, Parquet, pandas table JSON, or a supported in-memory source.

    Parameters
    ----------
    source : object
        Local input file or supported data backend providing observations.
    id_col : str, optional
        Unique observation or entity key used to align records across tables.
    sep : str, optional
        Delimiter for text input. Override when the separator differs from the file convention.
    max_rows : int, default=250000
        Hard limit on the locally collected result. Exceeding it raises an error instead of
        sampling.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.

    Returns
    -------
    pandas.DataFrame
        Local observation table with a fresh positional index and the declared identifier preserved
        for matching.
    """
    if isinstance(source, (str, Path)):
        file = Path(source)
        suffix = file.suffix.lower()
        if suffix in (".csv", ".tsv", ".txt"):
            if sep is None:
                with file.open("r", encoding="utf-8-sig", newline="") as stream:
                    line = stream.readline()
                try:
                    sep = csv.Sniffer().sniff(line, delimiters=",;\t|").delimiter
                except csv.Error:
                    sep = ","
            with file.open("r", encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream, delimiter=sep), [])
            if len(set(header)) != len(header) or not header:
                raise ValueError("En-tête absent ou colonnes CSV en double.")
            keys = {c: _id_value for c in header if c == id_col or _name(c) in _ID or _name(c).endswith("_id")}
            source = pd.read_csv(file, sep=sep, converters=keys, encoding="utf-8-sig", nrows=max_rows+1)
        elif suffix in (".parquet", ".pq"):
            import pyarrow.parquet as pq
            parquet = pq.ParquetFile(file)
            if parquet.metadata.num_rows > max_rows:
                raise ValueError("Filtrer le fichier Parquet avant la collecte.")
            source = parquet.read().to_pandas()
        elif suffix == ".json":
            source = pd.read_json(file, orient="table", precise_float=True)
        else:
            raise ValueError("Formats locaux acceptés : CSV, TSV, Parquet ou JSON orienté table.")
    frame = as_frame(source, max_rows=max_rows)
    if frame.empty:
        raise ValueError("Jeu de données vide.")
    if isinstance(frame.index, pd.DatetimeIndex):
        key = frame.index.name or "date"
        if key not in frame:
            frame = frame.rename_axis(key).reset_index()
    elif frame.index.name and frame.index.name not in frame and (
            frame.index.name == id_col or _name(str(frame.index.name)) in _ID):
        frame = frame.reset_index()
    return frame.reset_index(drop=True)


@dataclass
class StarterPlan:
    """Record an editable analysis design with task, field roles, exclusions, split rules,
    uncertainty settings and specialized options. Inspect schema before fitting.

    Attributes
    ----------
    task : str
        Statistical problem determining the response format, fitting procedure and metrics.
    domain : str
        Application context controlling additional checks, for example credit or market.
    target : str | list | None
        Response field or ordered duration and event pair. Omit for target-free tasks.
    features : list
        Names of the variables to use, in design order.
    id_col : str | None, optional
        Unique observation or entity key used to align records across tables.
    time_col : str | None, optional
        Observation timestamp used for chronological ordering.
    group_col : str | None, optional
        Entity identifier linking repeated observations that belong together.
    domain_col : str | None, optional
        Population label identifying the source, site or deployment domain.
    available_col : str | None, optional
        Date when the outcome becomes observable. Later labels must stay outside the training
        window.
    exposure_col : str | None, optional
        Exposure used to weight observations or scale rates.
    segment_col : str | None, optional
        Population segment used for separate estimates and comparisons.
    default_col : str | None, optional
        Realized default flag, 1 for default and 0 for no default.
    closed_col : str | None, optional
        Indicator identifying resolved workouts with a final observed loss.
    parameter : str | None, optional
        Risk measure under review, such as pd for default probability or lgd for loss severity.
    bars : dict
        Market data roles mapped to the source date, price and volume fields.
    calendar : str, default='sessions'
        Use sessions for traded days or 24/7 for continuous daily observations.
    symbol : str, default='Série'
        Instrument identifier used for the series and display labels.
    rigorous : bool, default=True
        Request the stricter validation workflow for the chosen problem.
    stability : bool, default=True
        Include population-shift and missingness diagnostics in the proposed analysis.
    max_psi : float, default=0.2
        Review threshold on the population stability index relative to development.
    max_missing_change : float, default=0.1
        Maximum absolute change in the missing fraction. A value of 0.05 allows five percentage
        points.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    n_resamples : int, default=200
        Number of bootstrap samples drawn with replacement.
    folds : int, default=3
        Number of validation splits used to estimate performance outside the fitting sample.
    gap : int, default=0
        Number of time levels left between training and validation.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    notes : list
        Interpretation notes and limitations to show with the estimates.
    excluded : dict
        Source field names mapped to their reason for exclusion.
    task_options : dict
        Task-specific role and estimator settings, as listed in task_catalog.
    imputation : str | dict | list | None, optional
        Missing-value strategy or configuration fitted on training observations only.
    history_col : str | None, optional
        Entity key for retrieving earlier observations of the same unit.
    discretization : str | dict | bool, default=False
        Binning switch or configuration. Learn cut points and references only on the fitting sample.
    """
    task: str
    domain: str
    target: str | list | None
    features: list
    id_col: str | None = None
    time_col: str | None = None
    group_col: str | None = None
    domain_col: str | None = None
    available_col: str | None = None
    exposure_col: str | None = None
    segment_col: str | None = None
    default_col: str | None = None
    closed_col: str | None = None
    parameter: str | None = None
    bars: dict = field(default_factory=dict)
    calendar: str = "sessions"
    symbol: str = "Série"
    rigorous: bool = True
    stability: bool = True
    max_psi: float = .20
    max_missing_change: float = .10
    confidence: float = .95
    n_resamples: int = 200
    folds: int = 3
    gap: int = 0
    random_state: int = DEFAULT_RANDOM_STATE
    notes: list = field(default_factory=list)
    excluded: dict = field(default_factory=dict)
    task_options: dict = field(default_factory=dict)
    imputation: str | dict | list | None = None
    history_col: str | None = None
    discretization: str | dict | bool = False

    @property
    def outcomes(self):
        """Return target columns as a list, preserving duration/event or multilabel response order.

        Returns
        -------
        list
            Response field names to withhold from predictors, empty for an analysis without a
            target.
        """
        if self.target is None:
            return []
        return [self.target] if isinstance(self.target, str) else list(self.target)

    def schema(self, data):
        """Return the type, analytical role, missing fraction and distinct count of each input
        column.

        Parameters
        ----------
        data : object
            Local source path, in-memory table or supported backend inspected to build the plan.

        Returns
        -------
        pandas.DataFrame
            Availability and role of each expected field in the supplied table.
        """
        rows = []
        roles = {getattr(self, attr): attr for attr in ("id_col", "time_col", "group_col", "domain_col", "history_col",
                  "available_col", "segment_col", "exposure_col", "default_col", "closed_col")}
        roles.update({value: key for key, value in self.task_options.items() if key.endswith("_col")})
        for c in data:
            role = ("cible" if c in self.outcomes else "prédicteur" if c in self.features
                    else roles.get(c, self.excluded.get(c, "hors modèle")))
            rows.append(dict(variable=c, type=str(data[c].dtype), role=role, missing=data[c].isna().mean(),
                             distinct=data[c].nunique()))
        return pd.DataFrame(rows)


@lazy_option
def inspect_dataset(data, *, target=None, task="auto", domain="auto", parameter=None,
                    features=None, exclude=(), id_col=None, time_col=None, group_col=None,
                    domain_col=None, available_col=None, segment_col=None, exposure_col=None, default_col=None,
                    closed_col=None, bars=None, symbol="Série", calendar="sessions", rigorous=True,
                    stability=True, max_psi=.20, max_missing_change=.10, confidence=.95,
                    n_resamples=200, folds=3, gap=0, random_state=DEFAULT_RANDOM_STATE, sep=None,
                    task_options=None, imputation=None, history_col=None, discretization=None, **settings):
    """Inspect one table and return an editable StarterPlan without fitting models.

    Set target to a response name, a duration/event pair for survival, or a list
    of binary fields for multilabel. Specify id_col for row identity, group_col
    for repeated units, time_col for chronological splits and available_col for
    delayed outcomes. gap counts distinct observation times. Use features to
    restrict pre-outcome inputs and exclude for additional protected fields.
    imputation accepts one strategy, a named configuration or a candidate
    list. Selection is nested inside training partitions. For time series,
    target_fill is a separate past-only setting for missing historical outcomes.
    history_col groups imputation within entities without excluding earlier
    observations of those entities from training as group_col would.
    Credit starters discretize all model features by default. Use False
    to disable this step or a configuration with columns to restrict it.

    The automatic route keeps ambiguous targets exploratory. Specialized tasks
    require explicit selection from task_catalog(). Pass their roles and settings
    as named arguments or one task_options mapping. Credit parameters and daily
    market analyses retain mandatory statistical and stability diagnostics.

    Parameters
    ----------
    data : object
        Local source path, in-memory table or supported backend inspected to build the plan.
    target : str or pair of str, optional
        Response field or ordered duration and event pair. Omit for target-free tasks.
    task : str, default='auto'
        Statistical problem determining the response format, fitting procedure and metrics.
    domain : str, default='auto'
        Application context controlling additional checks, for example credit or market.
    parameter : str, optional
        Risk measure under review, such as pd for default probability or lgd for loss severity.
    features : sequence of str, optional
        Names of the variables to use, in design order.
    exclude : sequence of str, default=()
        Columns to keep out of the predictor set, including post-decision information.
    id_col : str, optional
        Unique observation or entity key used to align records across tables.
    time_col : str, optional
        Observation timestamp used for chronological ordering.
    group_col : str, optional
        Entity identifier linking repeated observations that belong together.
    domain_col : str, optional
        Population label identifying the source, site or deployment domain.
    available_col : str, optional
        Date when the outcome becomes observable. Later labels must stay outside the training
        window.
    segment_col : str, optional
        Population segment used for separate estimates and comparisons.
    exposure_col : str, optional
        Exposure used to weight observations or scale rates.
    default_col : str, optional
        Realized default flag, 1 for default and 0 for no default.
    closed_col : str, optional
        Indicator identifying resolved workouts with a final observed loss.
    bars : mapping, optional
        Market data roles mapped to the source date, price and volume fields.
    symbol : str, default='Série'
        Instrument identifier used for the series and display labels.
    calendar : str, default='sessions'
        Use sessions for traded days or 24/7 for continuous daily observations.
    rigorous : bool, default=True
        Request the stricter validation workflow for the chosen problem.
    stability : bool, default=True
        Include population-shift and missingness diagnostics in the proposed analysis.
    max_psi : float, default=0.2
        Review threshold on the population stability index relative to development.
    max_missing_change : float, default=0.1
        Maximum absolute change in the missing fraction. A value of 0.05 allows five percentage
        points.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    n_resamples : int, default=200
        Number of bootstrap samples drawn with replacement.
    folds : int, default=3
        Number of validation splits used to estimate performance outside the fitting sample.
    gap : int, default=0
        Number of time levels left between training and validation.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    sep : str, optional
        Delimiter for text input. Override when the separator differs from the file convention.
    task_options : dict, optional
        Task-specific role and estimator settings, as listed in task_catalog.
    imputation : str or mapping, optional
        Missing-value strategy or configuration fitted on training observations only.
    history_col : str, optional
        Entity key for retrieving earlier observations of the same unit.
    discretization : bool, str, mapping or Discretizer, optional
        Binning switch or configuration. Learn cut points and references only on the fitting sample.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.
    **settings : dict
        Task-specific role and estimator settings, as listed in task_catalog.

    Returns
    -------
    StarterPlan
        Proposed task, predictor list, reserved roles, validation settings and review notes. Check
        these choices before training.
    """
    d = read_starter_data(data, id_col=id_col, sep=sep)
    task = ALIASES.get(task, task)
    allowed = {"auto", "binary", "multiclass", "regression", "survival", "market", "exploration", *TASKS}
    if task_options:
        if settings.keys() & task_options.keys():
            raise ValueError("Options répétées.")
        settings = {**task_options, **settings}
    if settings and task not in TASKS:
        raise ValueError(f"Options non reconnues pour cette tâche {sorted(settings)}.")
    if (task not in allowed or domain not in ("auto", "general", "credit", "market")
            or parameter not in (None, *_CREDIT) or calendar not in ("sessions", "24/7")
            or not isinstance(folds, int) or folds < 2 or not isinstance(gap, int) or gap < 0
            or not isinstance(random_state, int) or random_state < 0):
        raise ValueError("Vérifier tâche, domaine, paramètre, calendrier, plis et graine.")
    cols, notes = list(d), []
    if (not np.isfinite([max_psi, max_missing_change, confidence]).all() or max_psi < 0
            or not 0 <= max_missing_change <= 1 or not 0 < confidence < 1
            or not isinstance(n_resamples, int) or n_resamples < 20):
        raise ValueError("Vérifier seuils de stabilité, niveau de confiance et nombre de tirages (au moins 20).")
    inference = dict(max_psi=float(max_psi), max_missing_change=float(max_missing_change),
                     confidence=float(confidence), n_resamples=n_resamples, imputation=imputation,
                     history_col=history_col)
    if isinstance(features, str) or isinstance(exclude, str) or set(exclude)-set(cols):
        raise ValueError("Indiquer les listes de variables à utiliser ou exclure avec leurs noms exacts.")
    explicit = set([target] if isinstance(target, str) else target or ())
    explicit.update(c for c in (group_col, available_col, segment_col, exposure_col, domain_col, history_col,
                                 default_col, closed_col) if c)
    explicit.update(c for k, c in settings.items() if k.endswith("_col") and isinstance(c, str))
    remaining = [c for c in cols if c not in explicit]
    requested_group, requested_time = group_col, time_col
    inferred_id = id_col is None
    if time_col is None:
        time_col = _one(remaining, _DATES)
        if time_col is None:
            dates = [c for c in remaining if pd.api.types.is_datetime64_any_dtype(d[c])]
            time_col = dates[0] if len(dates) == 1 else None
    if id_col is None:
        id_col = _one(remaining, _ID)
        if id_col is None:
            ids = [c for c in remaining if _name(c).endswith("_id")]
            id_col = ids[0] if len(ids) == 1 else None
    if inferred_id and id_col in cols and not d[id_col].is_unique and group_col is None:
        group_col, id_col = id_col, None
        notes.append("La clé répétée est traitée comme un groupe. Les lignes ont un identifiant positionnel.")
    if time_col is None and (gap or available_col is not None):
        raise ValueError("Embargo et disponibilité exigent une colonne de temps.")
    if history_col and (history_col not in cols or d[history_col].isna().any() or imputation is None):
        raise ValueError("history_col exige une clé complète et une imputation explicite.")
    if imputation is not None:
        for config in imputation_grid(imputation).values():
            if config is not None:
                _roles(config, time_col, history_col or group_col)
    if task in TASKS:
        spec = TASKS[task]
        if discretization is not None and discretization is not False:
            raise ValueError("Configurer la discrétisation dans un parcours binaire ou continu.")
        if imputation is not None and None in imputation_grid(imputation).values():
            raise ValueError("Choisir des stratégies explicites pour cette tâche spécialisée.")
        if parameter is not None or domain == "market":
            raise ValueError("Utiliser le parcours crédit ou marché dédié pour ces réglages.")
        if domain == "credit":
            stability, rigorous = True, True
        if domain_col or segment_col or closed_col or default_col:
            raise ValueError("Filtrer les données ou utiliser le parcours supervisé avec ces axes de validation.")
        if task not in ("sequence", "ranking", "segmentation", "count", "ordinal", "multilabel", "uncertainty", "causal") and not (spec.predictors and imputation is not None):
            if requested_group:
                raise ValueError("Rôle group_col non applicable à cette tâche.")
            group_col = None
        if task not in ("sequence", "time_series", "recommendation", "count", "ordinal", "multilabel", "uncertainty") and not (spec.predictors and imputation is not None):
            if requested_time:
                raise ValueError("Rôle time_col non applicable à cette tâche.")
            time_col = None
        if (gap or available_col) and task not in ("count", "ordinal", "uncertainty", "multilabel"):
            raise ValueError("Délai de disponibilité non applicable à cette tâche.")
        if target is None and "target" in spec.roles.split():
            target = _one(cols, _RESPONSE)
        if isinstance(target, (tuple, list)):
            target = list(target)
            if task != "multilabel":
                raise ValueError("Une seule cible est attendue.")
        plan = StarterPlan(task, "general" if domain == "auto" else domain, target, [], id_col=id_col,
                           time_col=time_col, group_col=group_col, exposure_col=exposure_col,
                           available_col=available_col, folds=folds, random_state=random_state, gap=gap,
                           rigorous=rigorous, stability=stability, notes=[spec.method, spec.alternative], **inference)
        fields = configure(d, plan, settings)
        roles = fields+plan.outcomes+[c for c in (id_col, group_col, history_col, time_col, available_col, exposure_col) if c]
        if set(roles)-set(cols) or len(roles) != len(set(roles)):
            raise ValueError("Rôles absents ou colonnes réutilisées.")
        if task == "time_series":
            if history_col:
                raise ValueError("L’étude temporelle attend une seule série. Filtrer chaque entité au préalable.")
            if settings.get("target_fill") is not None and settings["target_fill"] not in PAST:
                raise ValueError("target_fill doit utiliser exclusivement le passé.")
            if not features and imputation is not None:
                if isinstance(imputation, str) and imputation in PAST and "target_fill" not in settings:
                    plan.task_options["target_fill"] = imputation
                    plan.imputation = None
                else:
                    raise ValueError("Utiliser target_fill pour la série et imputation pour les covariables explicites.")
        elif not spec.predictors and (features is not None or imputation is not None):
            raise ValueError("Ce parcours utilise uniquement les colonnes de rôles.")
        reserved = set(roles) | set(exclude)
        blocked = _ID | _DATES | _FUTURE | _RESPONSE | set.union(*_CREDIT.values())
        if not plan.outcomes and domain != "credit":
            blocked.discard("y")
        candidates = [c for c in d if c not in reserved and _name(c) not in blocked and not _name(c).endswith("_id")
                      and not pd.api.types.is_datetime64_any_dtype(d[c])]
        plan.features = (candidates if features is None else list(features)) if spec.predictors else []
        if task == "time_series" and features is not None:
            plan.features = list(features)
        if (spec.predictors and not plan.features or set(plan.features)-set(cols)
                or set(plan.features) & reserved or len(set(plan.features)) != len(plan.features)):
            raise ValueError("Vérifier la liste de prédicteurs avant résultat.")
        if domain == "credit" and any(_name(c) in _FUTURE | set.union(*_CREDIT.values()) for c in plan.features):
            raise ValueError("Vérifier les variables de crédit postérieures à la décision.")
        plan.excluded = {c:"rôle ou variable écartée" for c in cols if c not in plan.features}
        return plan
    bar_fields = ({k: _one(cols, v) for k, v in _BARS.items()} if bars is None else dict(bars))
    bar_fields = {k: v for k, v in bar_fields.items() if v is not None}
    if set(bar_fields)-set(_BARS) or len(set(bar_fields.values())) != len(bar_fields):
        raise ValueError("Correspondance de cours ambiguë.")
    if task == "market" or domain == "market" or (
            domain == task == "auto" and target is None and time_col and "close" in bar_fields
            and not any(_name(c) in _RESPONSE | _CREDIT["pd"] for c in cols) and parameter is None):
        if discretization is not None and discretization is not False:
            raise ValueError("Le parcours des cotations ne discrétise pas les prix.")
        if imputation is not None:
            raise ValueError("Pas de cotations inventées. Utiliser time_series pour modéliser une série incomplète.")
        if (target is not None or parameter is not None or not time_col or "close" not in bar_fields
                or task not in ("market", "auto") or domain not in ("market", "auto")):
            raise ValueError("Le parcours marché attend des clôtures datées, sans cible future imposée.")
        if set(bar_fields.values())-set(d) or time_col not in d or time_col in bar_fields.values():
            raise ValueError("Les champs de cours et la date doivent exister et être distincts.")
        if set(bar_fields).intersection({"open", "high", "low"}) and not {"open", "high", "low"}.issubset(bar_fields):
            raise ValueError("Bougies partielles. Préciser bars={'close': ...} pour la clôture seule.")
        return StarterPlan("market", "market", None, list(bar_fields.values()), time_col=time_col,
                           bars=bar_fields, calendar=calendar, symbol=str(symbol), rigorous=True, stability=True,
                           random_state=random_state, **inference,
                           notes=["Clôtures journalières d’un seul actif, ordonnées avant tout calcul."])
    if task == "exploration":
        target = None
    elif target is None:
        if parameter is not None:
            target = default_col if parameter == "pd" and default_col else _one(cols, _CREDIT[parameter])
        else:
            duration = _one(cols, {"duration", "duree", "survival_time"})
            event = _one(cols, {"event", "evenement", "event_observed"})
            choices = [c for c in cols if _name(c) in _RESPONSE | _CREDIT["pd"]]
            if duration and event and not choices:
                target = [duration, event]
            elif len(choices) == 1 and not (duration and event):
                target = choices[0]
            elif not choices and domain != "general" and not duration and not event:
                target = _one(cols, _CREDIT["lgd"] | _CREDIT["ead"] | _CREDIT["ccf"])
    if target is None:
        if task not in ("auto", "exploration") or parameter is not None:
            raise ValueError("Préciser target pour identifier la variable à modéliser.")
        task = "exploration"
        if imputation is not None and None in imputation_grid(imputation).values():
            raise ValueError("Choisir des stratégies explicites pour l’exploration.")
        notes.append("Objectif à préciser. Aucun score ni fichier de soumission ne sera fabriqué.")
    elif isinstance(target, (tuple, list)):
        if len(target) != 2 or len(set(target)) != 2 or task not in ("auto", "survival"):
            raise ValueError("Renseigner une paire (durée, événement) distincte.")
        task, target = "survival", list(target)
    else:
        if not isinstance(target, str) or target not in d or task == "survival":
            raise ValueError("Renseigner la cible ou la paire de survie.")
        if domain != "general" and parameter is None:
            parameter = next((k for k, names in _CREDIT.items() if _name(target) in names), None)
        y = d[target].dropna()
        if task == "auto":
            task = ("binary" if parameter == "pd" or parameter is None and set(y.unique()) <= {0, 1}
                    else "regression" if parameter or pd.api.types.is_numeric_dtype(y) else "multiclass")
            if task == "regression" and not parameter and y.nunique() <= 10:
                notes.append("Peu de valeurs numériques distinctes. Vérifier si une classification convient mieux.")
    if parameter is not None:
        if domain == "general" or task != ("binary" if parameter == "pd" else "regression"):
            raise ValueError("Paramètre de crédit et tâche incompatibles.")
        domain = "credit"
    if domain == "credit" and task != "exploration":
        if parameter is None and task == "binary":
            parameter = "pd"
        if parameter is None:
            raise ValueError("Préciser parameter parmi pd, lgd, ead et ccf.")
        if parameter != "pd":
            default_col = default_col or _one(cols, _CREDIT["pd"])
            if not default_col:
                notes.append("Population supposée déjà limitée aux défauts éligibles. Vérifier ce périmètre.")
        if parameter == "lgd":
            closed_col = closed_col or _one(cols, {"closed", "resolved", "workout_closed", "cloture"})
            if not closed_col:
                notes.append("Seuls les recouvrements achevés doivent figurer dans cette analyse.")
        if time_col is None:
            notes.append("Pas de date exploitable. La séparation interne ne démontre aucune stabilité temporelle.")
        if available_col is None:
            notes.append("Disponibilité des cibles non renseignée. Confirmer leur maturité avant toute utilisation.")
        rigorous, stability = True, True
    if domain == "auto":
        domain = "general"
    if task != "exploration" and not time_col and stability:
        notes.append("La stabilité sera évaluée entre les plis disponibles, sans validation hors période.")
    if task != "exploration" and not id_col:
        notes.append("Sans clé de ligne, la soumission utilise les positions d’origine, numérotées à partir de zéro.")
    targets = [] if target is None else [target] if isinstance(target, str) else target
    if (default_col and parameter not in ("lgd", "ead", "ccf") and default_col != target
            or closed_col and parameter != "lgd"):
        raise ValueError("Les filtres de défaut et de clôture sont réservés aux paramètres conditionnels.")
    roles = [c for c in (id_col, time_col, group_col, domain_col, available_col, exposure_col, history_col,
                         default_col, closed_col) if c]
    if default_col == target and parameter == "pd":
        roles.remove(default_col)
        default_col = None
    if exposure_col and task not in ("regression", "binary"):
        raise ValueError("La pondération de validation concerne les tâches binaires et de régression.")
    if (not set(roles+targets+([segment_col] if segment_col else [])).issubset(d)
            or len(roles+targets) != len(set(roles+targets)) or segment_col in targets):
        raise ValueError("Rôles inexistants ou incompatibles dans le schéma.")
    hard = set(roles+targets) | set(exclude)
    blocked = _RESPONSE | _FUTURE | set.union(*_CREDIT.values()) | {"closed", "resolved", "event", "duration"}
    dropped = {}
    for c in cols:
        name = _name(c)
        if c in hard:
            dropped[c] = "réservé"
        elif name in blocked or re.search(r"(^|_)(future|after|post_default|target|realized|realised|recoveries|recovery|recouvrement|workout_closed)(_|$)", name):
            dropped[c] = "résultat potentiel"
        elif name in _ID or name.endswith("_id") or name in _DATES or c == segment_col:
            dropped[c] = "clé ou axe de contrôle"
        elif pd.api.types.is_datetime64_any_dtype(d[c]):
            dropped[c] = "date à transformer"
    predictors = [c for c in d if c not in dropped] if features is None else list(features)
    if (set(predictors)-set(d) or len(set(predictors)) != len(predictors) or set(predictors) & hard
            or domain == "credit" and any(dropped.get(c) == "résultat potentiel" for c in predictors)):
        raise ValueError("Variables manquantes, réservées ou susceptibles de contenir une cible de crédit.")
    if task != "exploration" and not predictors:
        raise ValueError("Aucun prédicteur disponible avant observation de la cible.")
    if discretization is None:
        discretization = domain == "credit" and task in ("binary","regression")
    if discretization is not False:
        from ..discretization.design import configured
        if task not in ("binary","regression"):
            raise ValueError("Discrétisation réservée à une cible binaire ou continue.")
        disc = configured(discretization,"pd" if task == "binary" else "continuous",random_state,"onehot")
        selected = predictors if disc.columns is None else list(disc.columns)
        if not selected or set(selected)-set(predictors):
            raise ValueError("Choisir les variables à discrétiser parmi les prédicteurs.")
        for c in selected:
            disc._options(c)
        if imputation is not None:
            notes.append("L’imputation précède la discrétisation. Omettre imputation pour conserver une classe manquante brute.")
    return StarterPlan(task, domain, target, predictors, id_col=id_col, time_col=time_col,
        group_col=group_col, domain_col=domain_col, available_col=available_col, segment_col=segment_col,
        default_col=default_col, closed_col=closed_col, exposure_col=exposure_col,
        parameter=parameter, folds=folds, gap=gap,
        rigorous=rigorous, stability=stability, random_state=random_state, notes=notes, excluded=dropped,
        discretization=discretization, **inference)
