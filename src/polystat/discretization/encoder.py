"""Scikit-learn transformer for supervised and unsupervised predictor discretization."""
from ..execution import lazy_option
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ..common import DEFAULT_RANDOM_STATE
from ..data import as_frame
from ..progress import track
from . import reports
from .rules import assign, choose_reference, fingerprint, learn, response, scalar, vector


class Discretizer(TransformerMixin, BaseEstimator):
    """Learn a frozen partition of every predictor or only the named columns.

    target accepts pd or binary, lgd, ccf, ead and continuous. Features must be
    uniquely named. Exclude outcomes and structural identifiers before fitting.
    method accepts uniform, quantile, kmeans, expert, tree, ctree, chimerge,
    mdlp, optimal and merge. per_column maps features to methods or overrides,
    including cuts, fixed_splits, groups, categorical and special_values.

    min_size is a fraction of all training rows or an integer count. Support,
    monotonicity and mean separation apply to ordinary classes. Exceptional
    codes are separate. Numeric bins include the left edge. Automatic references
    exclude exceptional groups when an ordinary group has observations.
    reference can be lowest, highest, first, auto, or manual with a complete
    references mapping. An explicit reference is a bin code or {"value": x}.

    encoding='bins' emits class codes. 'onehot' drops precisely the reference
    of each selected feature. 'woe' and 'mean' emit training statistics.
    Unselected features pass through unchanged. Use in a sklearn Pipeline to
    learn cuts and references independently in every training fold.

    Parameters
    ----------
    target : str, default='pd'
        Response family, one of pd, binary, lgd, ccf, ead or continuous.
    method : str, default='quantile'
        Use uniform, quantile, kmeans or expert without labels. With outcomes use tree, ctree,
        chimerge, mdlp, optimal or merge subject to target compatibility.
    columns : sequence of str, optional
        Predictors to discretize. None selects every supplied predictor. Nonselected columns pass
        through unchanged.
    per_column : mapping, optional
        Overrides keyed by original predictor name, applied over the shared settings.
    max_bins : int, default=5
        Maximum number of regular groups before dedicated missing or special groups.
    min_size : float or array-like, default=0.05
        Minimum regular-bin support. A float is a share of all training rows and an integer is a
        count.
    min_events : int, default=0
        Minimum number of observed events required for a group.
    min_non_events : int, default=0
        Minimum nondefault count in each ordinary binary-response bin.
    monotonic : str, optional
        Require increasing or decreasing fitted means, let auto choose the direction, or pass None
        for no constraint.
    min_gap : float, default=0.0
        Minimum separation of adjacent group means, in response units.
    fixed_splits : mapping, optional
        Variable names mapped to compulsory thresholds that cannot be removed by merging.
    cuts : mapping, optional
        Variable names mapped to analyst-defined thresholds for expert binning.
    groups : str or mapping, optional
        Explicit collections of categorical values to pool within a bin.
    special_values : str or mapping, optional
        Values reserved for dedicated groups outside regular numeric or categorical pooling.
    rare_fraction : float, default=0.01
        Share of training observations below which a category is treated as rare.
    criterion : str, optional
        Split impurity used for tree-based partitioning, conditional on the target family.
    test : str, default='mannwhitney'
        Adjacent-group test for continuous outcomes, mannwhitney for rank separation or ks for
        distributional differences.
    alpha : float, default=0.05
        Test size as a fraction. Smaller values require stronger evidence against the null.
    prebins : int, default=30
        Initial number of candidate intervals before pooling or selecting cut points.
    permutations : int, default=199
        Number of random permutations used to approximate the statistic.
    reference : str, default='auto'
        Use lowest or highest for the smallest or largest training mean, first for group order or
        manual for explicit references. Auto selects lowest with outcomes and first without them.
    references : mapping, optional
        Variable-specific reference codes or value selectors. In manual mode provide one per binned
        variable.
    encoding : str, default='bins'
        Use bins for codes, onehot for nonreference indicators, woe for binary evidence or mean for
        the fitted group mean.
    smoothing : float, default=0.5
        Pseudo-count added to avoid unstable estimates in sparse cells.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Attributes
    ----------
    feature_names_in_ : sequence
        Fitted input names in the order expected at transformation or prediction time.
    n_features_in_ : int
        Number of input columns seen during fitting.
    columns_ : sequence
        Fitted input names in the order expected at transformation or prediction time.
    specs_ : mapping
        Learned groups, cut points, exceptional values, support and references by feature.
    revision_ : int
        Version of the fitted rules used to detect manual changes after fitting.
    cutpoints_ : object
        Frozen boundaries learned from development observations.
    groups_ : mapping
        Categorical levels grouped together for each qualitative predictor.
    references_ : mapping
        Omitted code per predictor in one-hot contrasts. Changing a reference changes coefficient
        interpretation.
    tables_ : dict
        Bin-level training counts, descriptions and target means. Binary models also report weight
        of evidence and information value.
    reference_table_ : pandas.DataFrame
        Chosen baseline code, label, count and observed mean for each binned predictor.

    Notes
    -----
    With WOE encoding, positive weight of evidence means the bin is proportionally more frequent
    among nonevents than among events. Sum the iv column of a fitted table for the variable’s
    information value. For one-hot encoding, compare each coefficient with the omitted group in
    reference_table_. A change in that baseline requires refitting any downstream estimator.
    """
    def __init__(self, target="pd", *, method="quantile", columns=None, per_column=None, max_bins=5,
                 min_size=.05, min_events=0, min_non_events=0, monotonic=None, min_gap=0.,
                 fixed_splits=None, cuts=None, groups=None, special_values=None, rare_fraction=.01,
                 criterion=None, test="mannwhitney", alpha=.05, prebins=30, permutations=199,
                 reference="auto", references=None, encoding="bins", smoothing=.5,
                 random_state=DEFAULT_RANDOM_STATE):
        """Configure global defaults and per-feature overrides. Fitting never changes these arguments.

        Parameters
        ----------
        target : str, default='pd'
            Response family, one of pd, binary, lgd, ccf, ead or continuous.
        method : str, default='quantile'
            Use uniform, quantile, kmeans or expert without labels. With outcomes use tree, ctree,
            chimerge, mdlp, optimal or merge subject to target compatibility.
        columns : sequence of str, optional
            Predictors to discretize. None selects every supplied predictor. Nonselected columns
            pass through unchanged.
        per_column : mapping, optional
            Overrides keyed by original predictor name, applied over the shared settings.
        max_bins : int, default=5
            Maximum number of regular groups before dedicated missing or special groups.
        min_size : float or array-like, default=0.05
            Minimum regular-bin support. A float is a share of all training rows and an integer is a
            count.
        min_events : int, default=0
            Minimum number of observed events required for a group.
        min_non_events : int, default=0
            Minimum nondefault count in each ordinary binary-response bin.
        monotonic : str, optional
            Require increasing or decreasing fitted means, let auto choose the direction, or pass
            None for no constraint.
        min_gap : float, default=0.0
            Minimum separation of adjacent group means, in response units.
        fixed_splits : mapping, optional
            Variable names mapped to compulsory thresholds that cannot be removed by merging.
        cuts : mapping, optional
            Variable names mapped to analyst-defined thresholds for expert binning.
        groups : str or mapping, optional
            Explicit collections of categorical values to pool within a bin.
        special_values : str or mapping, optional
            Values reserved for dedicated groups outside regular numeric or categorical pooling.
        rare_fraction : float, default=0.01
            Share of training observations below which a category is treated as rare.
        criterion : str, optional
            Split impurity used for tree-based partitioning, conditional on the target family.
        test : str, default='mannwhitney'
            Adjacent-group test for continuous outcomes, mannwhitney for rank separation or ks for
            distributional differences.
        alpha : float, default=0.05
            Test size as a fraction. Smaller values require stronger evidence against the null.
        prebins : int, default=30
            Initial number of candidate intervals before pooling or selecting cut points.
        permutations : int, default=199
            Number of random permutations used to approximate the statistic.
        reference : str, default='auto'
            Use lowest or highest for the smallest or largest training mean, first for group order
            or manual for explicit references. Auto selects lowest with outcomes and first without
            them.
        references : mapping, optional
            Variable-specific reference codes or value selectors. In manual mode provide one per
            binned variable.
        encoding : str, default='bins'
            Use bins for codes, onehot for nonreference indicators, woe for binary evidence or mean
            for the fitted group mean.
        smoothing : float, default=0.5
            Pseudo-count added to avoid unstable estimates in sparse cells.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        """
        self.target, self.method, self.columns, self.per_column = target, method, columns, per_column
        self.max_bins, self.min_size, self.min_events = max_bins, min_size, min_events
        self.min_non_events, self.monotonic, self.min_gap = min_non_events, monotonic, min_gap
        self.fixed_splits, self.cuts, self.groups = fixed_splits, cuts, groups
        self.special_values, self.rare_fraction = special_values, rare_fraction
        self.criterion, self.test, self.alpha = criterion, test, alpha
        self.prebins, self.permutations = prebins, permutations
        self.reference, self.references, self.encoding = reference, references, encoding
        self.smoothing, self.random_state = smoothing, random_state

    def _options(self, name):
        """Resolve scalar defaults, variable-keyed mappings and individual method options.

        Parameters
        ----------
        name : str
            Human-readable identifier used in tables and diagnostic messages.
        """
        keys = ("method","max_bins","min_size","min_events","min_non_events","monotonic",
                "min_gap","criterion","test","alpha","prebins","permutations","rare_fraction")
        cfg = {key:getattr(self,key) for key in keys}
        cfg["categorical"] = None
        for key in ("cuts","fixed_splits","special_values","groups"):
            value = getattr(self,key)
            cfg[key] = value.get(name) if isinstance(value,dict) else value
        custom = (self.per_column or {}).get(name,{})
        custom = {"method":custom} if isinstance(custom,str) else dict(custom)
        if set(custom)-set(cfg)-{"reference"}:
            raise ValueError(f"Options de discrétisation inconnues pour {name}.")
        choice = (self.references or {}).get(name,custom.pop("reference",self.reference))
        cfg.update(custom)
        for key in ("fixed_splits","special_values"):
            if cfg[key] is None:
                cfg[key] = []
        self._check_reference(name,choice)
        return cfg,choice

    def _check_reference(self, name, choice):
        """Enforce the manual reference contract on both initial assignments and later edits.

        Parameters
        ----------
        name : str
            Human-readable identifier used in tables and diagnostic messages.
        choice : str or mapping
            Requested reference mode, explicit bin code or selector containing a raw value.
        """
        if self.reference == "manual" and not (isinstance(choice,dict) and set(choice) == {"value"} or
                isinstance(choice,str) and choice not in ("manual","lowest","highest","first","auto")):
            raise ValueError(f"Référence explicite requise pour {name}.")

    @lazy_option
    def fit(self, X, y=None):
        """Learn cuts, level maps, references and statistics from aligned training pairs only.

        With no outcome, only unsupervised estimators and support constraints
        are available. Automatic reference selection then uses the first class.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.
        y : array-like, optional
            Training outcome only. Use binary 0/1 for PD or observed quantitative outcomes for loss
            and exposure. Omit only when the rule and constraints do not require a response.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.

        Returns
        -------
        Discretizer
            This instance with the updated state, suitable for chaining subsequent calls.

        Raises
        ------
        ValueError
            If predictor names are duplicated, target values are incompatible, or the requested
            constraints cannot be met.

        Examples
        --------
        >>> import pandas as pd
        >>> from polystat.discretization.encoder import Discretizer
        >>> frame = pd.DataFrame({"use": [0.10, 0.20, 0.70, 0.90]})
        >>> bins = Discretizer(method="expert", cuts={"use": [0.5]}, reference="lowest")
        >>> fitted = bins.fit(frame, [0, 0, 0, 1])
        >>> fitted.transform_bins(frame)["use"].nunique()
        2
        """
        self.__dict__.pop("specs_",None)
        d = as_frame(X)
        if d.empty or isinstance(self.columns,str) or self.target not in ("pd","binary","lgd","ccf","ead","continuous"):
            raise ValueError("Vérifier la table, la liste des variables et le type de cible.")
        selected = list(d) if self.columns is None else list(self.columns)
        if not selected or len(set(selected)) != len(selected) or set(selected)-set(d):
            raise ValueError("Fournir des noms de variables uniques et présents dans X.")
        for options in (self.per_column,self.references,self.cuts,self.groups,self.special_values,self.fixed_splits):
            if isinstance(options,dict) and set(options)-set(selected):
                raise ValueError(f"Options pour des variables non discrétisées {set(options)-set(selected)}.")
        if self.reference not in ("auto","lowest","highest","first","manual"):
            raise ValueError("Choisir auto, lowest, highest, first ou manual pour la référence.")
        if self.encoding not in ("bins","onehot","woe","mean") or not np.isfinite(self.smoothing) or self.smoothing <= 0:
            raise ValueError("Vérifier le codage et le lissage.")
        binary = self.target in ("pd","binary")
        if (self.encoding == "woe" and not binary) or (self.encoding in ("woe","mean") and y is None):
            raise ValueError("Le codage demandé est incompatible avec la cible.")
        z = None if y is None else response(y,d.index,self.target,True)
        if isinstance(y,pd.Series) and y.name in d and d[y.name].astype(object).equals(y.astype(object)):
            raise ValueError("Retirer la colonne cible des covariables avant l’apprentissage.")
        specs = {}
        for name in track(selected,"Discrétisation des covariables"):
            cfg,choice = self._options(name)
            try:
                specs[name] = learn(d[name],z,cfg,binary,self.smoothing,self.random_state,choice)
            except ValueError as exc:
                raise ValueError(f"{name} — {exc}") from exc
        self.feature_names_in_ = np.asarray(list(d),object)
        self.n_features_in_, self.columns_, self.specs_ = len(d.columns), selected, specs
        self.revision_ = getattr(self,"revision_",0)+1
        self._refresh()
        return self

    def _refresh(self):
        """Rebuild derived interfaces from the fitted, serializable membership rules."""
        self.cutpoints_ = {c:list(s["cuts"]) for c,s in self.specs_.items() if not s["categorical"]}
        self.groups_ = {c:deepcopy(s["groups"]) for c,s in self.specs_.items() if s["categorical"]}
        self.references_ = {c:s["reference"] for c,s in self.specs_.items()}
        self.tables_ = {c:reports.table(s) for c,s in self.specs_.items()}
        self.reference_table_ = pd.DataFrame([dict(variable=c,bin=r,
            description=self.tables_[c].loc[r,"description"], n=self.tables_[c].loc[r,"n"],
            target_mean=self.tables_[c].loc[r,"target_mean"],method=self.specs_[c]["method"],
            direction=self.specs_[c]["direction"], status=self.specs_[c]["status"])
            for c,r in self.references_.items()]).set_index("variable")
        names = self.get_feature_names_out()
        if len(set(names)) != len(names):
            raise ValueError("Noms de colonnes ambigus après codage.")

    def _frame(self, X):
        """Select the fitted schema and discard any extra columns, including evaluation labels.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.
        """
        check_is_fitted(self,"specs_")
        d = as_frame(X)
        if set(self.feature_names_in_)-set(d):
            raise ValueError(f"Variables absentes {set(self.feature_names_in_)-set(d)}.")
        return d[list(self.feature_names_in_)]

    def _bins(self, d):
        """Assign only discretized columns in original row order.

        Parameters
        ----------
        d : pandas.DataFrame
            Rows under analysis, indexed in observation order.
        """
        return pd.DataFrame({c:assign(d[c],s) for c,s in self.specs_.items()},index=d.index)

    def transform_bins(self, X):
        """Return the frozen class identifiers of selected columns, irrespective of output encoding.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.

        Returns
        -------
        pandas.DataFrame
            Learned group identifiers by selected field, aligned to the input rows.
        """
        return self._bins(self._frame(X))

    @lazy_option
    def transform(self, X):
        """Encode with training statistics and pass all other fitted features through unchanged.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.

        Returns
        -------
        pandas.DataFrame
            Frozen bin encoding and unselected fields. A reference category has no active indicator
            in its one-hot block.
        """
        d = self._frame(X)
        bins = self._bins(d)
        out = {}
        for c in d:
            if c not in self.specs_:
                out[c] = d[c]
            elif self.encoding == "bins":
                out[c] = bins[c]
            elif self.encoding == "onehot":
                for label in self.specs_[c]["labels"]:
                    if label != self.references_[c]:
                        out[f"{c}__{label}"] = bins[c].eq(label).astype(float)
            elif self.encoding in ("mean","woe"):
                key = "target_mean" if self.encoding == "mean" else "woe"
                values = self.tables_[c][key]
                default = values[self.references_[c]] if self.encoding == "mean" else 0.
                out[c] = bins[c].map(values).fillna(default).astype(float)
            else:
                raise ValueError("Codage inconnu.")
        return pd.DataFrame(out,index=d.index)

    def get_feature_names_out(self, input_features=None):
        """Return output names in fitted order, omitting only the declared dummy references.

        Parameters
        ----------
        input_features : sequence of str, optional
            Original fitted field names, used to check correspondence with the transformed columns.

        Returns
        -------
        array-like
            Output column labels after reference removal and any indicator expansion.
        """
        check_is_fitted(self,"specs_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("Schéma d’entrée incompatible.")
        names = []
        for c in self.feature_names_in_:
            if self.encoding == "onehot" and c in self.specs_:
                names.extend(f"{c}__{b}" for b in self.specs_[c]["labels"] if b != self.references_[c])
            else:
                names.append(c)
        return np.asarray(names,object)

    def set_reference(self, variable, reference):
        """Change one fitted contrast by code, anchor or direction. Refit any downstream estimator.

        Parameters
        ----------
        variable : str
            Original feature name whose learned rules are inspected or edited.
        reference : str or mapping
            New reference choice for the specified feature. Check reference_table_ again before
            interpreting refitted coefficients.

        Returns
        -------
        Discretizer
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        check_is_fitted(self,"specs_")
        spec = self.specs_[variable]
        self._check_reference(variable,reference)
        spec["reference"] = choose_reference(spec,reference)
        self.references = {**(self.references or {}),variable:deepcopy(reference)}
        self.revision_ += 1
        self._refresh()
        return self

    def set_cutpoints(self, variable, cuts, X, y=None, *, reference=None):
        """Replace numeric boundaries and recompute training statistics, keeping all imposed cuts.

        Supply the same ordered training column and labels as in fit. A failed
        edit leaves the previous partition unchanged. Refit downstream models.

        Parameters
        ----------
        variable : str
            Original feature name whose learned rules are inspected or edited.
        cuts : array-like
            Increasing replacement cut points for this numeric predictor. Mandatory boundaries
            remain protected.
        X : pandas.DataFrame
            Original training predictors in fitted row order. The selected values and outcomes are
            checked against the stored fingerprint.
        y : array-like, optional
            Original training response in its fitted order, when used in the initial partition.
        reference : str or mapping, optional
            Confirm the reference after an edit if an explicit group was selected. A group code can
            acquire new bounds.

        Returns
        -------
        Discretizer
            This instance with the updated state, suitable for chaining subsequent calls.

        Notes
        -----
        The stored training fingerprint guards against introducing information from a later sample
        during a manual edit. Review the refreshed reference_table_, then retrain downstream models
        using the revised feature design.
        """
        d = self._frame(X)
        spec = self.specs_[variable]
        z = None if y is None else response(y,d.index,self.target,True)
        if spec["categorical"] or fingerprint(d[variable],z) != spec["signature"]:
            raise ValueError("Révision réservée à la variable numérique et aux données d’apprentissage initiales.")
        cfg,choice = self._options(variable)
        if reference is not None:
            self._check_reference(variable,reference)
            choice = reference
        elif self.reference == "manual" or isinstance(choice,dict) or choice not in ("auto","first","lowest","highest"):
            raise ValueError("Confirmer explicitement la référence après changement des bornes.")
        cfg.update(method="expert",cuts=list(cuts),fixed_splits=spec["fixed"])
        updated = learn(d[variable],z,cfg,self.target in ("pd","binary"),self.smoothing,self.random_state,choice)
        self.specs_[variable] = updated
        original = (self.per_column or {}).get(variable,{})
        settings = {} if isinstance(original,str) else dict(original)
        settings.update(method="expert",cuts=updated["cuts"].copy())
        self.per_column = {**(self.per_column or {}),variable:settings}
        if reference is not None:
            self.references = {**(self.references or {}),variable:deepcopy(reference)}
        self.revision_ += 1
        self._refresh()
        return self

    def validate(self, X, y, *, subgroup=None, alpha=.05):
        """Test separation across ordinary classes and homogeneity within each frozen class.

        Supply an independent outcome and optional subgroup vector. The default
        within-bin split uses the midpoint of distinct numeric ranks or original
        categories. Adjusted p-values are computed separately by test family.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.
        y : array-like
            Response in the same row order as X. Exclude it from the predictors.
        subgroup : array-like, optional
            Aligned comparison labels for testing residual heterogeneity inside each bin.
        alpha : float, default=0.05
            Test size as a fraction. Smaller values require stronger evidence against the null.

        Returns
        -------
        BinValidation
            Tests across all classes, adjacent classes and within-class subgroups. Review group
            support alongside adjusted p-values.
        """
        d = self._frame(X)
        if d.empty or not 0 < alpha < 1:
            raise ValueError("Validation vide ou seuil invalide.")
        z = response(y,d.index,self.target)
        groups = None if subgroup is None else vector(subgroup,d.index,"Le segment")
        return reports.validate(self.specs_,d,self._bins(d),z,self.target in ("binary","pd"),groups,alpha)

    def stability(self, X, y=None, *, period=None, epsilon=1e-6):
        """Compare every supplied period to the frozen training population, with optional observed outcomes.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor matrix with one row per observation. At scoring time keep the fitted column
            names and units.
        y : array-like, optional
            Response in the same row order as X. Exclude it from the predictors.
        period : array-like, optional
            Date or reporting-period label per scoring row. Use a common reporting frequency for
            comparison.
        epsilon : float, default=1e-06
            Positive floor used to stabilize logarithms for cells with zero frequency.

        Returns
        -------
        BinStability
            Population stability indices and per-bin frequency and outcome changes relative to the
            original training groups.
        """
        d = self._frame(X)
        if d.empty or not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Population de suivi vide ou lissage invalide.")
        z = np.full(len(d),np.nan) if y is None else response(y,d.index,self.target)
        dates = np.repeat("current",len(d)) if period is None else vector(period,d.index,"La période")
        return reports.stability(self.tables_,self._bins(d),z,dates,epsilon)

    def plot(self, variable, monitoring=None):
        """Return an interactive Plotly class profile or a period-by-period stability figure.

        Parameters
        ----------
        variable : str
            Original feature name whose learned rules are inspected or edited.
        monitoring : BinStability, optional
            Out-of-sample class proportions and response means returned by stability.

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive figure ready for notebook display or export as HTML.
        """
        check_is_fitted(self,"specs_")
        return reports.plot(self.tables_,variable,monitoring)

    def to_json(self, path=None):
        """Return a versioned UTF-8 JSON string, optionally writing it to a file without individual rows.

        Parameters
        ----------
        path : str or Path, optional
            Local file location, resolved from the working directory when relative.

        Returns
        -------
        str
            Serialized rules, also written to path when a destination is supplied.
        """
        check_is_fitted(self,"specs_")
        payload = dict(version=1,params=self.get_params(deep=False),features=list(self.feature_names_in_),
                       rules=self.specs_)
        content = json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False,default=_json_value)
        if path is not None:
            Path(path).write_text(content,encoding="utf-8")
        return content

    @classmethod
    def from_json(cls, source):
        """Load a frozen transformer from a JSON string or local path without refitting or importing a solver.

        Parameters
        ----------
        source : object
            Saved JSON representation or local file containing the fitted rules.

        Returns
        -------
        Discretizer
            Restored transformer with fixed group definitions and references, usable without
            refitting.
        """
        data = source if isinstance(source,str) and source.lstrip().startswith("{") else Path(source).read_text(encoding="utf-8")
        payload = json.loads(data)
        if payload.get("version") != 1:
            raise ValueError("Version du format de discrétisation inconnue.")
        obj = cls(**payload["params"])
        obj.revision_ = 1
        obj.feature_names_in_ = np.asarray(payload["features"],object)
        obj.n_features_in_ = len(obj.feature_names_in_)
        obj.specs_, obj.columns_ = payload["rules"],list(payload["rules"])
        for c,s in obj.specs_.items():
            if (c not in obj.feature_names_in_ or s["reference"] not in s["labels"]
                    or s["cuts"] != sorted(set(s["cuts"])) or not set(s["fixed"]) <= set(s["cuts"])
                    or not np.isfinite(s["cuts"]).all() or len(s["counts"]) != len(s["labels"])):
                raise ValueError("Règles de discrétisation invalides.")
        obj._refresh()
        return obj


def _json_value(value):
    """Convert NumPy scalar settings or sequences without serializing estimator internals.

    Parameters
    ----------
    value : object
        Scalar to convert to a JSON-compatible value.
    """
    return value.tolist() if isinstance(value,(np.ndarray,pd.Index)) else scalar(value)
