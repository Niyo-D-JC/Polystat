"""Configurable feature engineering with explicit temporal cutoffs."""
from .progress import track
from collections.abc import Mapping
import numpy as np
import pandas as pd
from scipy.stats import norm, theilslopes
from sklearn.base import BaseEstimator, TransformerMixin

def safe_ratio(a,b,zero="missing"):
    """Divide elementwise with an explicit convention for zero denominators, defaulting to missing
    values.

    Parameters
    ----------
    a : float or array-like
        Numerator and denominator respectively, aligned element by element.
    b : float or array-like
        Numerator and denominator respectively, aligned element by element.
    zero : str, default='missing'
        Use missing for undefined divisions or infinite to retain signed infinities.

    Returns
    -------
    object
        Elementwise quotient with the selected policy applied at zero denominators.
    """
    a=pd.to_numeric(a,errors="coerce"); b=pd.to_numeric(b,errors="coerce")
    if zero not in ("missing","infinite"): raise ValueError("Unknown zero policy.")
    with np.errstate(divide="ignore",invalid="ignore"):
        z=a/b
    return z.replace([np.inf,-np.inf],np.nan) if zero=="missing" else z

class FeatureRecipe(BaseEstimator,TransformerMixin):
    """Declarative recipes ordered by dependency; no global date or target.

    Parameters
    ----------
    operations : sequence, default=()
        Ordered transformations and their source fields.

    Attributes
    ----------
    input_columns_ : sequence
        Fitted input names in the order expected at transformation or prediction time.
    """
    def __init__(self,operations=()):
        """Register the ordered feature operations to replay on future and perturbed data.

        Parameters
        ----------
        operations : sequence, default=()
            Ordered transformations and their source fields.
        """
        self.operations=operations
    def fit(self,X,y=None):
        """Check the feature recipe against input columns without using response information and
        return self.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : object, optional
            Ignored for compatibility with estimator pipelines. Keep outcomes out of the predictor
            table.

        Returns
        -------
        FeatureRecipe
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        self.input_columns_=list(X.columns); self.transform(X); return self
    def transform(self,X):
        """Recompute the declared derived fields in recipe order on a copy of the input frame.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        pandas.DataFrame
            Predictor table after replaying the feature operations in dependency order.
        """
        out=X.copy()
        for op in self.operations:
            kind=op["kind"]; name=op["name"]
            if name in out: raise ValueError(f"Would overwrite feature: {name}")
            if kind in ("sum", "count_known"):
                block = out.loc[:, op["columns"]].apply(pd.to_numeric, errors="coerce")
                out[name] = block.sum(axis=1, min_count=1) if kind == "sum" else block.count(axis=1)
                continue
            a=out[op["a"]]; b=out[op["b"]] if "b" in op else None
            if kind=="ratio": out[name]=safe_ratio(a,b,op.get("zero","missing"))
            elif kind=="difference": out[name]=pd.to_numeric(a,errors="coerce")-pd.to_numeric(b,errors="coerce")
            elif kind=="relative_change": out[name]=safe_ratio(pd.to_numeric(a,errors="coerce")-pd.to_numeric(b,errors="coerce"),b)
            elif kind=="date_difference": out[name]=(pd.to_datetime(a,errors="coerce",format=op.get("format_a"))-pd.to_datetime(b,errors="coerce",format=op.get("format_b"))).dt.total_seconds()/86400
            elif kind=="quarter": out[name]=pd.to_datetime(a,errors="coerce").dt.quarter
            elif kind=="nonzero":
                x=pd.to_numeric(a,errors="coerce"); out[name]=(x!=0).astype(float).where(x.notna())
            elif kind=="prefix": out[name]=a.astype("string").str[:op.get("length",1)]
            elif kind=="product": out[name]=pd.to_numeric(a,errors="coerce")*pd.to_numeric(b,errors="coerce")
            elif kind=="structural_zero":
                x = pd.to_numeric(a, errors="coerce")
                empty = pd.to_numeric(b, errors="coerce").eq(0).fillna(False)
                out[name] = x.mask(x.isna() & empty, 0.)
            elif kind=="recency":
                tau = float(op["tau"])
                if not np.isfinite(tau) or tau <= 0:
                    raise ValueError("Recency scale must be finite and positive.")
                age = pd.to_numeric(a, errors="coerce")
                out[name] = 1 / (1 + age.where(age >= 0) / tau)
            else: raise ValueError(f"Unknown operation: {kind}")
        return out

def _anchors(entities, id_col, anchor):
    """Resolve a common or entity-specific prediction cutoff indexed by entity identifier.

    Parameters
    ----------
    entities : pandas.DataFrame
        One row per entity supplying its identifier and prediction cutoff.
    id_col : str
        Unique observation or entity key used to align records across tables.
    anchor : float or str
        Cutoff in event-time units or the field holding each entity’s cutoff.
    """
    if isinstance(entities, pd.DataFrame):
        ids = pd.Index(entities[id_col])
    else:
        ids = pd.Index(entities, name=id_col)
    if ids.hasnans or not ids.is_unique:
        raise ValueError("Entity IDs must be unique and complete.")
    if isinstance(anchor, str):
        if not isinstance(entities, pd.DataFrame):
            raise ValueError("Anchor column needs entity DataFrame.")
        times = pd.to_numeric(entities[anchor], errors="raise").to_numpy(float)
    else:
        times = float(anchor)
    if not np.isfinite(times).all():
        raise ValueError("A finite anchor is required for every entity.")
    return pd.Series(times, index=ids)


def _relative_time(table, id_col, time_col, cutoffs):
    """Express observation times relative to the appropriate entity cutoff for historical filtering.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    id_col : str
        Unique observation or entity key used to align records across tables.
    time_col : str
        Observation timestamp used for chronological ordering.
    cutoffs : array-like
        Entity-specific upper time limits for retaining past records.
    """
    times = pd.to_numeric(table[time_col], errors="coerce")
    return times - table[id_col].map(cutoffs).astype(float)


def as_of(table, entities, id_col, time_col, anchor=0., *, entity_id_col=None):
    """Filter records before computing derived features, including the cutoff itself.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    entities : pandas.DataFrame
        One row per entity supplying its identifier and prediction cutoff.
    id_col : str
        Unique observation or entity key used to align records across tables.
    time_col : str
        Observation timestamp used for chronological ordering.
    anchor : float or str, default=0.0
        Cutoff in event-time units or the field holding each entity’s cutoff.
    entity_id_col : str, optional
        Key in the entity table when different from the key in the event table.

    Returns
    -------
    pandas.DataFrame
        Records observed at or before each entity’s cutoff, excluding missing times.
    """
    key = id_col if entity_id_col is None else entity_id_col
    cutoffs = _anchors(entities, key, anchor)
    if not table[id_col].isin(cutoffs.index).all():
        raise ValueError("Missing or orphan entity IDs.")
    relative = _relative_time(table, id_col, time_col, cutoffs)
    return table.loc[np.isfinite(relative) & (relative <= 0)].copy()

def _columns(names):
    """Output names map to source names. A list keeps the original names.

    Parameters
    ----------
    names : sequence of str
        Input fields or output-to-source aliases.
    """
    if isinstance(names, Mapping):
        return dict(names)
    if isinstance(names, str):
        names = [names]
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate feature names.")
    return {name: name for name in names}

def longitudinal_features(table, entities, id_col, time_col, values, anchor=0.,
                          baseline_window=(-30, 0), late_window=(-30, 0), scale=30.,
                          bounds=None, prefix="visit", baseline_reference=0., *, entity_id_col=None):
    """Use numeric times through each anchor. Values are names or {output: source}.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    entities : pandas.DataFrame
        One row per entity supplying its identifier and prediction cutoff.
    id_col : str
        Unique observation or entity key used to align records across tables.
    time_col : str
        Observation timestamp used for chronological ordering.
    values : sequence of str
        Repeated measures to summarize, optionally renamed through a mapping.
    anchor : float or str, default=0.0
        Cutoff in event-time units or the field holding each entity’s cutoff.
    baseline_window : pair, default=(-30, 0)
        Time limits for the baseline and later measurement windows respectively.
    late_window : pair, default=(-30, 0)
        Time limits for the baseline and later measurement windows respectively.
    scale : float, default=30.0
        Time scale used when expressing changes in the longitudinal measurements.
    bounds : mapping, optional
        Admissible measurement limits by field.
    prefix : str, default='visit'
        Prefix distinguishing the derived features from other sources.
    baseline_reference : float, default=0.0
        Time used to select the closest eligible baseline reading.
    entity_id_col : str, optional
        Key in the entity table when different from the key in the event table.

    Returns
    -------
    pandas.DataFrame
        One row of historical summaries per entity using eligible events only.
    """
    a = _anchors(entities, id_col if entity_id_col is None else entity_id_col, anchor)
    bounds = bounds or {}
    if any(w[0]>w[1] or w[1]>0 for w in (baseline_window,late_window)): raise ValueError("Windows must end at or before the landmark.")
    relative = _relative_time(table, id_col, time_col, a)
    past = np.isfinite(relative) & (relative <= 0)
    d = pd.DataFrame({"entity": table.loc[past, id_col], "_relative": relative[past]}).reset_index(drop=True)
    result={}
    labels=["baseline","late","delta","pct","slope","mean","median","min","max","std","first","last","n","span","last_time"]
    for v, source in track(_columns(values).items(), "Historiques"):
        z = pd.to_numeric(table.loc[past, source], errors="coerce").reset_index(drop=True)
        z = z.replace([np.inf, -np.inf], np.nan)
        if v in bounds: z=z.where(z.between(*bounds[v]))
        frame=d.assign(_value=z).dropna(subset=["_value"]).groupby(["entity","_relative"],as_index=False,observed=True)["_value"].median()
        out=pd.DataFrame(np.nan,index=a.index,columns=labels); out["n"]=0.
        for key,g in frame.groupby("entity",sort=False,observed=True):
            g=g.sort_values("_relative"); t=g["_relative"].to_numpy(); x=g["_value"].to_numpy()
            ii=np.flatnonzero((t>=baseline_window[0])&(t<=baseline_window[1])); jj=np.flatnonzero((t>=late_window[0])&(t<=late_window[1]))
            base=x[ii[np.lexsort((t[ii],abs(t[ii]-baseline_reference)))[0]]] if len(ii) else np.nan
            late=x[jj[-1]] if len(jj) else np.nan
            slope=theilslopes(x,t).slope*scale if len(x)>1 else np.nan
            out.loc[key]=[base,late,late-base,(late-base)/abs(base) if np.isfinite(base) and base!=0 else np.nan,slope,x.mean(),np.median(x),x.min(),x.max(),x.std(ddof=1) if len(x)>1 else np.nan,x[0],x[-1],len(x),t[-1]-t[0],t[-1]]
        for k in labels: result[f"{prefix}__{v}__{k}"]=out[k]
    return pd.DataFrame(result,index=a.index)

class HistoryFeatures(BaseEstimator):
    """Event history clipped as of anchor. Only fit learns category levels.

    Parameters
    ----------
    id_col : str
        Unique observation or entity key used to align records across tables.
    start_col : str
        Start and end time fields for a historical episode.
    end_col : str, optional
        Start and end time fields for a historical episode.
    category_col : str, optional
        Episode type used to count and summarize separate histories.
    taus : sequence, default=(30.0, 180.0, 365.0)
        Positive time constants for recency weighting, in event-time units.
    prefix : str, default='history'
        Prefix distinguishing the derived features from other sources.
    levels : sequence, optional
        Ordered set of category labels in the analysis.
    entity_id_col : str, optional
        Key in the entity table when different from the key in the event table.

    Attributes
    ----------
    levels_ : sequence
        Categories represented explicitly in the learned history features.
    """

    def __init__(self, id_col, start_col, end_col=None, category_col=None,
                 taus=(30., 180., 365.), prefix="history", levels=None, *, entity_id_col=None):
        """Configure event identity, start and optional end, category vocabulary, recency scales and
        output prefix.

        Parameters
        ----------
        id_col : str
            Unique observation or entity key used to align records across tables.
        start_col : str
            Start and end time fields for a historical episode.
        end_col : str, optional
            Start and end time fields for a historical episode.
        category_col : str, optional
            Episode type used to count and summarize separate histories.
        taus : sequence, default=(30.0, 180.0, 365.0)
            Positive time constants for recency weighting, in event-time units.
        prefix : str, default='history'
            Prefix distinguishing the derived features from other sources.
        levels : sequence, optional
            Ordered set of category labels in the analysis.
        entity_id_col : str, optional
            Key in the entity table when different from the key in the event table.
        """
        self.id_col = id_col
        self.start_col = start_col
        self.end_col = end_col
        self.category_col = category_col
        self.taus = taus
        self.prefix = prefix
        self.levels = levels
        self.entity_id_col = entity_id_col

    def _past(self, table, entities, anchor):
        """Match events to entities and retain only records available by their prediction cutoff.

        Parameters
        ----------
        table : pandas.DataFrame
            Input table with the labels used to locate columns.
        entities : pandas.DataFrame
            One row per entity supplying its identifier and prediction cutoff.
        anchor : float or str
            Cutoff in event-time units or the field holding each entity’s cutoff.
        """
        key = self.id_col if self.entity_id_col is None else self.entity_id_col
        cutoffs = _anchors(entities, key, anchor)
        start = _relative_time(table, self.id_col, self.start_col, cutoffs)
        past = np.isfinite(start) & (start <= 0)
        # Work in a separate frame so source labels can have any name.
        d = pd.DataFrame({"entity": table.loc[past, self.id_col], "start": start[past]})
        if self.end_col is not None:
            end = _relative_time(table.loc[past], self.id_col, self.end_col, cutoffs)
            d["end"] = end.where((end <= 0) & (end >= d["start"]))
            d["duration"] = d["end"] - d["start"]
        if self.category_col is not None:
            d["category"] = table.loc[past, self.category_col].astype("string")
        return d.reset_index(drop=True), cutoffs.index

    def fit(self, table, entities, anchor=0.):
        """Learn historical category levels using only eligible events in the training population and
        return self.

        Parameters
        ----------
        table : pandas.DataFrame
            Input table with the labels used to locate columns.
        entities : pandas.DataFrame
            One row per entity supplying its identifier and prediction cutoff.
        anchor : float or str, default=0.0
            Cutoff in event-time units or the field holding each entity’s cutoff.

        Returns
        -------
        HistoryFeatures
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        d, _ = self._past(table, entities, anchor)
        self.levels_ = []
        if self.category_col is not None:
            self.levels_ = (sorted(d["category"].dropna().unique()) if self.levels is None
                            else [str(value) for value in self.levels])
        return self

    def transform(self, table, entities, anchor=0.):
        """Aggregate historical counts, timing and recency-weighted measures per entity with the
        fitted vocabulary.

        Parameters
        ----------
        table : pandas.DataFrame
            Input table with the labels used to locate columns.
        entities : pandas.DataFrame
            One row per entity supplying its identifier and prediction cutoff.
        anchor : float or str, default=0.0
            Cutoff in event-time units or the field holding each entity’s cutoff.

        Returns
        -------
        pandas.DataFrame
            One row of historical summaries per entity using eligible events only.
        """
        d, ids = self._past(table, entities, anchor)
        grouped = d.groupby("entity", observed=True, sort=False)
        last = grouped["start"].max()
        cols = {
            "n": grouped.size().reindex(ids, fill_value=0),
            "last_recency": -last.reindex(ids),
            "span": (last - grouped["start"].min()).reindex(ids),
        }
        for tau in self.taus:
            if not np.isfinite(tau) or tau <= 0:
                raise ValueError("Recency scale must be finite and positive.")
            cols[f"recency_{tau:g}"] = np.exp(-cols["last_recency"] / tau)
        if self.end_col is not None:
            cols["completed"] = grouped["end"].count().reindex(ids, fill_value=0)
            cols["duration_mean"] = grouped["duration"].mean().reindex(ids)
        if self.category_col is not None:
            labels = d["category"]
            for level in self.levels_:
                sub = d[labels == level].groupby("entity", observed=True, sort=False)
                cols[f"cat_{level}_n"] = sub.size().reindex(ids, fill_value=0)
                cols[f"cat_{level}_recency"] = -sub["start"].max().reindex(ids)
            unknown = d[~labels.isin(self.levels_)].groupby("entity", observed=True, sort=False)
            cols["unknown_category_n"] = unknown.size().reindex(ids, fill_value=0)
            # Equal-time categories have no identifiable ordering.
            ordered = d[labels.notna()].drop_duplicates(["entity", "start"], keep=False)
            ordered = ordered.sort_values("start")
            previous = ordered.groupby("entity", observed=True, sort=False)["category"].shift()
            switches = ordered[previous.notna() & (previous != ordered["category"])]
            counts = switches.groupby("entity", observed=True, sort=False).size()
            cols["switches"] = counts.reindex(ids, fill_value=0)
        return pd.DataFrame({f"{self.prefix}__{k}": v for k, v in cols.items()}, index=ids)

class RobustPreprocessor(BaseEstimator,TransformerMixin):
    """Fold-local imputation, support filtering, winsorization, rank transform and categorical one-hot.

    Set imputation to a strategy or configuration. To tune directly in a
    scikit-learn grid, put alternatives in the parameter grid for imputation.
    Structural date and entity keys are never emitted as features.

    Parameters
    ----------
    columns : sequence of str, optional
        Names of the variables to use, in design order.
    prefixes : sequence, optional
        Retain predictors whose names start with one of these prefixes.
    min_nonmissing : float, default=0.1
        Minimum observed share of training rows for a usable feature.
    min_support : float, default=0.01
        Minimum share supporting a level or variation away from the mode.
    quantiles : pair, default=(0.01, 0.99)
        Lower and upper training quantiles for winsorizing numeric predictors.
    gaussian : bool, default=True
        Map empirical ranks to normal scores using the training distribution.
    missing_flags : bool, default=True
        Include indicators for originally missing values.
    max_categories : int, default=30
        Maximum number of retained levels per categorical field.
    imputation : str or mapping, optional
        Missing-value strategy or configuration fitted on training observations only.
    time_col : str, optional
        Observation timestamp used for chronological ordering.
    group_col : str, optional
        Entity identifier linking repeated observations that belong together.

    Attributes
    ----------
    specs_ : dict
        Frozen preprocessing rules per retained field.
    feature_names_ : sequence of str
        Ordered names of output columns after expansion.
    groups_ : mapping
        Output positions grouped by original feature family.
    imputer_ : DataImputer
        Fitted missing-value rules when imputation is enabled.
    """
    def __init__(self,columns=None,prefixes=None,min_nonmissing=.1,min_support=.01,quantiles=(.01,.99),gaussian=True,missing_flags=True,max_categories=30,imputation=None,time_col=None,group_col=None):
        """Select predictors by name or prefix and configure minimum coverage, support, quantile
        clipping, Gaussian ranks, missing flags and category limits.

        Parameters
        ----------
        columns : sequence of str, optional
            Names of the variables to use, in design order.
        prefixes : sequence, optional
            Retain predictors whose names start with one of these prefixes.
        min_nonmissing : float, default=0.1
            Minimum observed share of training rows for a usable feature.
        min_support : float, default=0.01
            Minimum share supporting a level or variation away from the mode.
        quantiles : pair, default=(0.01, 0.99)
            Lower and upper training quantiles for winsorizing numeric predictors.
        gaussian : bool, default=True
            Map empirical ranks to normal scores using the training distribution.
        missing_flags : bool, default=True
            Include indicators for originally missing values.
        max_categories : int, default=30
            Maximum number of retained levels per categorical field.
        imputation : str or mapping, optional
            Missing-value strategy or configuration fitted on training observations only.
        time_col : str, optional
            Observation timestamp used for chronological ordering.
        group_col : str, optional
            Entity identifier linking repeated observations that belong together.
        """
        self.columns=columns; self.prefixes=prefixes; self.min_nonmissing=min_nonmissing; self.min_support=min_support
        self.imputation=imputation; self.time_col=time_col; self.group_col=group_col
        self.quantiles=quantiles; self.gaussian=gaussian; self.missing_flags=missing_flags; self.max_categories=max_categories
    def fit(self,X,y=None):
        """Learn support filters, numerical clipping and imputation, scaling and categorical levels
        from X alone. Store the output schema in feature_names_ and return self.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : object, optional
            Ignored for compatibility with estimator pipelines. Keep outcomes out of the predictor
            table.

        Returns
        -------
        RobustPreprocessor
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        if not isinstance(X,pd.DataFrame) or not X.columns.is_unique: raise ValueError("Unique DataFrame columns required.")
        if not 0<=self.min_nonmissing<=1 or not 0<=self.min_support<1 or not 0<=self.quantiles[0]<self.quantiles[1]<=1 or self.max_categories<1: raise ValueError("Invalid preprocessing configuration.")
        self.specs_={}; self.feature_names_=[]; self.groups_={}
        cols=self.columns if self.columns is not None else [c for c in X if c not in (self.time_col,self.group_col)]
        if self.time_col in cols or self.group_col in cols:
            raise ValueError("Structural keys cannot be predictors.")
        raw=X
        self.imputer_=None
        if self.imputation is not None:
            from .imputation import imputation_grid, make_imputer
            grid=imputation_grid(self.imputation)
            if len(grid)!=1 or None in grid.values():
                raise ValueError("Use a parameter grid or AutoCompetition to compare imputers.")
            selected=[c for c in cols if not self.prefixes or str(c).startswith(tuple(self.prefixes))]
            self.imputer_=make_imputer(next(iter(grid.values())),selected,self.time_col,self.group_col)
            X=self.imputer_.fit_transform(X)
            cols=list(X)
        for c in cols:
            if c not in X: raise ValueError(f"Missing column {c}")
            if self.prefixes and not str(c).startswith(tuple(self.prefixes)): continue
            s=X[c]
            original=raw[c] if c in raw else s
            if original.notna().mean()<self.min_nonmissing: continue
            if pd.api.types.is_numeric_dtype(s):
                a=pd.to_numeric(s,errors="coerce").astype(float).replace([np.inf,-np.inf],np.nan); v=a.dropna()
                if len(v)<max(2,self.min_nonmissing*len(X)) or v.nunique()<2 or len(v)-v.value_counts().max()<max(1,self.min_support*len(X)): continue
                q=v.quantile(list(self.quantiles)).to_numpy(); m=v.median()
                clipped=np.clip(v.to_numpy(),*q); levels=np.sort(clipped) if self.gaussian and v.nunique()>10 else None
                spec={"kind":"num","lo":q[0],"hi":q[1],"med":m,"levels":levels,"flag":self.missing_flags and (a.isna().any() or original.isna().any()) and str(c)+"__missing" not in X}
                z=self._numeric(a,spec); spec["mu"]=z.mean(); spec["sd"]=max(z.std(),1e-8)
                names=[str(c)]+([str(c)+"__missing"] if spec["flag"] else [])
            else:
                a=s.astype("string"); counts=a.value_counts()
                if len(counts)<2 or a.notna().mean()<self.min_nonmissing: continue
                levels=[str(k) for k,v in counts.items() if v>=max(1,self.min_support*len(X))][:self.max_categories]
                if not levels: continue
                spec={"kind":"cat","levels":levels}; names=[f"{c}={v}" for v in levels]+[f"{c}=<OTHER_OR_MISSING>"]
            self.specs_[c]=spec; start=len(self.feature_names_); self.feature_names_.extend(names)
            self.groups_.setdefault(str(c).split("__")[0],[]).extend(range(start,start+len(names)))
        if not self.feature_names_: raise ValueError("No supported feature.")
        return self
    @staticmethod
    def _numeric(s,spec):
        """Impute and clip one feature with its fitted specification and optionally apply the
        empirical normal-score transformation.

        Parameters
        ----------
        s : pandas.Series
            Raw predictor in scoring order.
        spec : mapping
            Training-derived limits, location and transformation settings.
        """
        z=np.clip(s.fillna(spec["med"]).to_numpy(float),spec["lo"],spec["hi"])
        levels=spec["levels"]
        if levels is not None:
            r=.5*(np.searchsorted(levels,z,"left")+np.searchsorted(levels,z,"right"))
            z=norm.ppf(np.clip((r+.5)/(len(levels)+1),.002,.998))
        return z
    def transform(self,X):
        """Apply frozen numeric transformations and categorical indicators in fitted order. Missing
        predictors follow the stored missing-value policy.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.

        Returns
        -------
        2D array-like
            Numeric design with fitted clipping, imputation and category rules in fixed column
            order.
        """
        raw=X
        if getattr(self,"imputer_",None) is not None:
            X=self.imputer_.transform(X)
        blocks=[]
        for c,spec in self.specs_.items():
            s=X[c] if c in X else pd.Series(np.nan,index=X.index)
            if spec["kind"]=="num":
                s=pd.to_numeric(s,errors="coerce").astype(float).replace([np.inf,-np.inf],np.nan)
                blocks.append(np.clip((self._numeric(s,spec)-spec["mu"])/spec["sd"],-8,8)[:,None])
                if spec["flag"]:
                    original=pd.to_numeric(raw[c],errors="coerce").replace([np.inf,-np.inf],np.nan) if c in raw else s
                    blocks.append(original.isna().to_numpy(float)[:,None])
            else:
                a=s.astype("string"); b=np.column_stack([(a==v).fillna(False).to_numpy(float) for v in spec["levels"]])
                blocks.append(np.c_[b,1-b.sum(axis=1)])
        return np.column_stack(blocks)
    def get_feature_names_out(self):
        """Return the ordered names corresponding to columns of the transformed numeric matrix.

        Returns
        -------
        array-like
            Column names corresponding to the transformed numeric design.
        """
        return np.asarray(self.feature_names_,object)

def historical_count(events,observations,id_col,event_time,observation_time,include_anchor=False):
    """Count past entity records at each observation; no future full-sample client count.
    Event and observation time axes must be comparable (numbers or uniform timestamps).

    Parameters
    ----------
    events : pandas.DataFrame
        Historical records with entity keys and occurrence times.
    observations : pandas.DataFrame
        Decision rows at which past events should be counted.
    id_col : str
        Unique observation or entity key used to align records across tables.
    event_time : str
        Occurrence timestamp in the event history.
    observation_time : str
        Decision timestamp in the observation table.
    include_anchor : bool, default=False
        Count events at exactly the decision time as well as earlier events.

    Returns
    -------
    pandas.Series
        Event counts at the supplied cutoffs, aligned with the observation table.
    """
    if events[event_time].isna().any() or observations[observation_time].isna().any(): raise ValueError("Missing time.")
    index={k:np.sort(g[event_time].to_numpy()) for k,g in events.groupby(id_col)}
    return pd.Series([np.searchsorted(index[k],v,side="right" if include_anchor else "left") if k in index else 0 for k,v in zip(observations[id_col],observations[observation_time])],index=observations.index,name="past_count")
