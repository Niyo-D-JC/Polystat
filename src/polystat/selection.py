"""Interpretable selection of raw predictors for binary risk and continuous outcomes."""
from .execution import lazy_option
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from . import _screening as screen
from .common import DEFAULT_RANDOM_STATE
from .data import as_frame
from .leakage import aligned, leakage_audit
from .monitoring import population_stability_index
from .progress import track
from .uncertainty import _indices


def _drift(x, key, temporal):
    """Compare each observed population against the earliest period or the other domains.

    Parameters
    ----------
    x : pandas.DataFrame
        Predictors to compare across partitions.
    key : array-like
        Time or domain labels defining the comparison samples.
    temporal : bool
        Compare periods chronologically when true, populations otherwise.
    """
    if key is None:
        return np.nan
    levels = sorted(key.unique()) if temporal else key.unique()
    if len(levels)<2:
        return np.nan
    return max(population_stability_index(x[key==levels[0]] if temporal else x[key!=value], x[key==value])
               for value in (levels[1:] if temporal else levels))


def _cross_check(x, y, splits, binary, rng, missing, scenarios):
    """Out-of-fold changes in Brier or MSE for joint permutation, removal, outages and scenarios.

    Parameters
    ----------
    x : pandas.DataFrame
        Predictors to compare across partitions.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    splits : sequence
        Pairs of development and validation row positions.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    rng : numpy.random.Generator
        Random stream advanced by this operation.
    missing : bool
        Include perturbations that deliberately mask predictor values.
    scenarios : sequence
        Alternative conditions under which to evaluate the same observations.
    """
    rows = []
    for fold in track(splits,"Validation des effets conditionnels"):
        train, test = x.iloc[fold.train],x.iloc[fold.test]
        yt, yv = y[fold.train],y[fold.test]
        a,b,blocks,_ = screen.design(train,test)
        predict,_ = screen.regular(a,yt,binary)
        base = predict(b)
        loss = np.mean((base-yv)**2)
        perturbed_batches = [(s,s.apply(test,train,int(rng.integers(2**30)))) for s in scenarios]
        for c,idx in blocks.items():
            keep = np.delete(np.arange(a.shape[1]),idx)
            reduced,_ = screen.regular(a[:,keep],yt,binary)
            z = b.copy()
            z[:,idx] = b[rng.permutation(len(b))][:,idx]
            row = dict(fold=fold.name,variable=c,loss=loss,
                       permutation=np.mean((predict(z)-yv)**2)-loss,
                       conditional_gain=np.mean((reduced(b[:,keep])-yv)**2)-loss)
            if missing:
                masked = test.copy()
                masked[c] = masked[c].mask(np.ones(len(masked),bool))
                row["outage"] = np.mean((predict(screen.design(train,masked)[1])-yv)**2)-loss
            for scenario,(perturbed,ix) in perturbed_batches:
                changed = test.iloc[ix].copy()
                changed[c] = perturbed[c].to_numpy()
                stressed = predict(screen.design(train,changed)[1])
                row["stress_"+scenario.name] = np.mean((stressed-yv[ix])**2)-loss
            rows.append(row)
    return pd.DataFrame(rows)


class StableFeatureSelector(TransformerMixin,BaseEstimator):
    """Select predictors on development rows with fold-local importance and resampling.

    Pass structural fields through time_col, domain_col, group_col and available_col.
    They never enter the fitted design. Explicit domains are held out in validation.
    availability maps predictor names to fractions or to date column names relative to time_col.
    expected_signs maps numerical predictors to +1 or -1. costs are in caller-defined units.
    feature_groups maps predictors to a common group Lasso penalty. scenarios accepts StressScenario
    objects. The selector should itself be fitted inside each outer training fold.

    Parameters
    ----------
    objective : str, default='pd'
        Use pd or binary for default flags, lgd, ccf, ead, continuous or regression for numerical
        responses.
    discrimination : bool, default=True
        Include information and discrimination evidence in the review.
    temporal_stability : bool, default=True
        Check distribution changes across observation periods.
    domain_stability : bool, default=True
        Check distribution changes across populations.
    multicollinearity : bool, default=True
        Examine inflation of variance and redundant predictors.
    missing_robustness : bool, default=True
        Measure sensitivity to missing inputs in held-out samples.
    economic_consistency : bool, default=True
        Compare empirical coefficient signs with specified economic expectations.
    bootstrap : int, default=100
        Number of refits for selection, sign and effect stability. Zero disables resampling.
    boruta_rounds : int, default=12
        Number of rounds comparing predictors with shuffled shadows. Zero disables this check.
    folds : int, default=3
        Number of validation splits used to estimate performance outside the fitting sample.
    time_col : str, optional
        Observation date used to test temporal stability, validate chronologically and compare
        feature release dates.
    domain_col : str, optional
        Population label identifying the source, site or deployment domain.
    group_col : str, optional
        Entity identifier linking repeated observations that belong together.
    available_col : str, optional
        Date when the outcome becomes observable. Later labels must stay outside the training
        window.
    availability : mapping, optional
        Predictor names mapped to availability fractions or publication-date fields compared with
        time_col.
    costs : mapping, optional
        Acquisition cost per predictor, measured in the same units as max_cost.
    max_cost : float, optional
        Highest acceptable collection cost for an individual predictor.
    expected_signs : mapping, optional
        Expected numerical effects by feature, +1 increasing risk and -1 decreasing risk.
    feature_groups : mapping, optional
        Feature-to-group assignment for the joint group Lasso penalty.
    scenarios : sequence, default=()
        Alternative conditions under which to evaluate the same observations.
    block_size : int, optional
        Length of contiguous blocks sampled together to preserve local time dependence.
    strength : float, default=0.025
        Regularization level for the sparse selection procedures.
    min_frequency : float, default=0.5
        Minimum acceptable share of resamples in which a predictor is selected.
    max_psi : float, default=0.25
        Review threshold on the population stability index relative to development.
    max_redundancy : float, default=0.9
        Threshold for identifying excessive association between candidate predictors.
    min_availability : float, default=0.9
        Minimum usable fraction of observations at the decision date.
    max_stress_increase : float, optional
        Largest tolerated deterioration of prediction loss under stress.
    min_relative_gain : float, optional
        Minimum improvement over the reference loss, expressed as a fraction.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Attributes
    ----------
    n_features_in_ : int
        Number of input columns seen during fitting.
    feature_names_in_ : sequence
        Fitted input names in the order expected at transformation or prediction time.
    audit_ : pandas.DataFrame
        Predictor-level metrics and flags before summarization.
    pairs_ : pandas.DataFrame
        Pairwise association evidence identifying competing redundant fields.
    fold_details_ : pandas.DataFrame
        Out-of-sample importance and stress diagnostics by split.
    bootstrap_ : pandas.DataFrame
        Selection, coefficient and marginal-effect evidence across refits.
    selected_features_ : sequence of str
        Ordered features retained for transform.
    decision_table_ : pandas.DataFrame
        Per-variable decision and rationale. Review flags identify evidence to investigate before
        production use.
    """
    def __init__(self, objective="pd", *, discrimination=True, temporal_stability=True,
                 domain_stability=True, multicollinearity=True, missing_robustness=True,
                 economic_consistency=True, bootstrap=100, boruta_rounds=12, folds=3,
                 time_col=None, domain_col=None, group_col=None, available_col=None,
                 availability=None, costs=None, max_cost=None, expected_signs=None,
                 feature_groups=None, scenarios=(), block_size=None, strength=.025,
                 min_frequency=.5, max_psi=.25, max_redundancy=.90, min_availability=.9,
                 max_stress_increase=None, min_relative_gain=None, random_state=DEFAULT_RANDOM_STATE):
        """Set evidence sources and review thresholds. Zero bootstrap or Boruta rounds disable that step.

        Parameters
        ----------
        objective : str, default='pd'
            Use pd or binary for default flags, lgd, ccf, ead, continuous or regression for
            numerical responses.
        discrimination : bool, default=True
            Include information and discrimination evidence in the review.
        temporal_stability : bool, default=True
            Check distribution changes across observation periods.
        domain_stability : bool, default=True
            Check distribution changes across populations.
        multicollinearity : bool, default=True
            Examine inflation of variance and redundant predictors.
        missing_robustness : bool, default=True
            Measure sensitivity to missing inputs in held-out samples.
        economic_consistency : bool, default=True
            Compare empirical coefficient signs with specified economic expectations.
        bootstrap : int, default=100
            Number of refits for selection, sign and effect stability. Zero disables resampling.
        boruta_rounds : int, default=12
            Number of rounds comparing predictors with shuffled shadows. Zero disables this check.
        folds : int, default=3
            Number of validation splits used to estimate performance outside the fitting sample.
        time_col : str, optional
            Observation date used to test temporal stability, validate chronologically and compare
            feature release dates.
        domain_col : str, optional
            Population label identifying the source, site or deployment domain.
        group_col : str, optional
            Entity identifier linking repeated observations that belong together.
        available_col : str, optional
            Date when the outcome becomes observable. Later labels must stay outside the training
            window.
        availability : mapping, optional
            Predictor names mapped to availability fractions or publication-date fields compared
            with time_col.
        costs : mapping, optional
            Acquisition cost per predictor, measured in the same units as max_cost.
        max_cost : float, optional
            Highest acceptable collection cost for an individual predictor.
        expected_signs : mapping, optional
            Expected numerical effects by feature, +1 increasing risk and -1 decreasing risk.
        feature_groups : mapping, optional
            Feature-to-group assignment for the joint group Lasso penalty.
        scenarios : sequence, default=()
            Alternative conditions under which to evaluate the same observations.
        block_size : int, optional
            Length of contiguous blocks sampled together to preserve local time dependence.
        strength : float, default=0.025
            Regularization level for the sparse selection procedures.
        min_frequency : float, default=0.5
            Minimum acceptable share of resamples in which a predictor is selected.
        max_psi : float, default=0.25
            Review threshold on the population stability index relative to development.
        max_redundancy : float, default=0.9
            Threshold for identifying excessive association between candidate predictors.
        min_availability : float, default=0.9
            Minimum usable fraction of observations at the decision date.
        max_stress_increase : float, optional
            Largest tolerated deterioration of prediction loss under stress.
        min_relative_gain : float, optional
            Minimum improvement over the reference loss, expressed as a fraction.
        random_state : int, default=102
            Seed for reproducible random draws with unchanged data and settings.
        """
        self.objective = objective
        self.discrimination, self.temporal_stability = discrimination, temporal_stability
        self.domain_stability, self.multicollinearity = domain_stability, multicollinearity
        self.missing_robustness, self.economic_consistency = missing_robustness, economic_consistency
        self.bootstrap, self.boruta_rounds, self.folds = bootstrap, boruta_rounds, folds
        self.time_col, self.domain_col, self.group_col = time_col, domain_col, group_col
        self.available_col, self.availability = available_col, availability
        self.costs, self.max_cost, self.expected_signs = costs, max_cost, expected_signs
        self.feature_groups, self.scenarios, self.block_size = feature_groups, scenarios, block_size
        self.strength, self.min_frequency, self.max_psi = strength,min_frequency,max_psi
        self.max_redundancy, self.min_availability = max_redundancy,min_availability
        self.max_stress_increase = max_stress_increase
        self.min_relative_gain = min_relative_gain
        self.random_state = random_state

    @lazy_option
    def fit(self,X,y):
        """Estimate selection evidence, quarantine unavailable fields and resolve redundancy by priority.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : array-like
            Response in the same row order as X. Exclude it from the predictors.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.

        Returns
        -------
        StableFeatureSelector
            This instance with the updated state, suitable for chaining subsequent calls.

        Notes
        -----
        Only fit on development rows. The selection step itself uses outcome information, including
        supervised discrimination and coefficient signs. When validating a predictive pipeline, fit
        a fresh selector inside each outer training split and call transform on that split’s
        held-out rows. Review decision_table_ together with pairs_ to distinguish poor individual
        evidence from exclusion for redundancy.
        """
        from .benchmarking import validation_folds
        self.__dict__.pop("selected_features_",None)
        d = as_frame(X)
        target = aligned(y,d.index,"target").to_numpy(float)
        binary = self.objective in ("pd","binary")
        if (self.objective not in ("pd","binary","lgd","ccf","ead","continuous","regression")
                or not len(target) or not np.isfinite(target).all() or not np.ptp(target)
                or binary and set(target)!={0,1}):
            raise ValueError("Check objective and finite, nonconstant target.")
        if (any(not isinstance(n,int) or n<0 for n in (self.bootstrap,self.boruta_rounds))
                or self.bootstrap==1 or not 0<self.strength<np.inf or not 0<=self.max_psi<np.inf
                or any(not 0<=v<=1 for v in (self.min_frequency,self.max_redundancy,self.min_availability))
                or self.max_cost is not None and not 0<=self.max_cost<np.inf
                or self.max_stress_increase is not None and not 0<=self.max_stress_increase<np.inf
                or self.min_relative_gain is not None and not 0<=self.min_relative_gain<np.inf
                or len({s.name for s in self.scenarios}) != len(self.scenarios)):
            raise ValueError("Invalid resampling or decision policy.")
        d = d.reset_index(drop=True)
        availability = {c:d[v] if isinstance(v,str) else v for c,v in (self.availability or {}).items()}
        roles = [self.time_col,self.domain_col,self.group_col,self.available_col]
        roles += [v for v in (self.availability or {}).values() if isinstance(v,str)]
        x = d.drop(columns=[c for c in roles if c is not None])
        if (any(set(mapping or {})-set(x) for mapping in (self.costs,self.expected_signs,self.feature_groups))
                or any(s not in (-1,1) for s in (self.expected_signs or {}).values())
                or any(not 0<=v<np.inf for v in (self.costs or {}).values())):
            raise ValueError("Check predictor names, costs and expected signs.")
        self.n_features_in_, self.feature_names_in_ = len(d.columns),d.columns.to_numpy()
        time = d[self.time_col] if self.time_col is not None else None
        domain = d[self.domain_col] if self.domain_col is not None else None
        t = leakage_audit(x,target,availability=availability,decision_time=time)
        t["cost"] = [(self.costs or {}).get(c,0.) for c in x]
        t["constant"] = x.nunique(dropna=False)<2
        t["blocked"] |= t.constant
        t.loc[t.constant,"reason"] = "constant"
        if self.max_cost is not None:
            over = t.cost>self.max_cost
            t.loc[over,"blocked"] = True
            t.loc[over,"reason"] += " cost"
        x = x.loc[:,~t.blocked]
        if x.empty:
            self.audit_ = t
            raise ValueError("No predictors remain after availability, leakage and cost checks.")
        splits = validation_folds(d,folds=self.folds,time_col=self.time_col,group_col=self.group_col,
                                  domain_col=self.domain_col,available_col=self.available_col,
                                  stratify=target if binary else None,random_state=self.random_state)
        if binary and any(len(np.unique(target[s.train]))!=2 for s in splits):
            raise ValueError("Both classes are needed in each training fold.")
        bootstrap_seed,shadow_seed,stress_seed = np.random.SeedSequence(self.random_state).spawn(3)
        rng = np.random.default_rng(bootstrap_seed)
        sample = _indices(len(d),rng,d[self.group_col] if self.group_col else None,self.block_size,
                          time if self.block_size else None)
        metrics,self.pairs_ = screen.associations(x,target,binary,self.discrimination,self.multicollinearity)
        a,_,blocks,_ = screen.design(x)
        grouped = {}
        for c,indices in blocks.items():
            grouped.setdefault((self.feature_groups or {}).get(c,c),[]).extend(indices)
        groups = [np.array(ix) for ix in grouped.values()]
        z = target if binary else (target-target.mean())/target.std()
        for key,ratio,penalty in (("lasso",1.,None),("elastic_net",.7,None),("group_lasso",1.,groups)):
            coef = screen.sparse_fit(a,z,binary,self.strength,ratio,penalty)
            metrics[key] = [np.linalg.norm(coef[ix]) for ix in blocks.values()]
        metrics = metrics.join(screen.boruta(x,target,blocks,binary,self.boruta_rounds,
                                             np.random.default_rng(shadow_seed),splits))
        self.fold_details_ = _cross_check(x,target,splits,binary,np.random.default_rng(stress_seed),
                                         self.missing_robustness,self.scenarios)
        metrics = metrics.join(self.fold_details_.groupby("variable").mean(numeric_only=True))
        self.bootstrap_ = screen.draws(x,target,binary,self.strength,sample,self.bootstrap)
        if self.bootstrap and self.bootstrap_.draw.nunique()<2:
            raise ValueError("Insufficient valid bootstrap samples.")
        for c in x:
            row = self.bootstrap_.loc[self.bootstrap_.variable==c]
            metrics.loc[c,"selection_frequency"] = row.selected.mean() if len(row) else np.nan
            metrics.loc[c,"valid_draws"] = len(row)
            metrics.loc[c,"temporal_psi"] = _drift(x[c],time,True) if self.temporal_stability else np.nan
            metrics.loc[c,"domain_psi"] = _drift(x[c],domain,False) if self.domain_stability else np.nan
            slope = row.slope.dropna().astype(float)
            effect = row.effect.dropna().astype(float)
            if len(slope):
                metrics.loc[c,"sign_stability"] = max((slope>0).mean(),(slope<0).mean())
                metrics.loc[c,"mean_effect"] = effect.mean()
                metrics.loc[c,"effect_sd"] = effect.std()
                metrics.loc[c,"effect_low"] = effect.quantile(.025)
                metrics.loc[c,"effect_high"] = effect.quantile(.975)
        self._decide(t.join(metrics))
        return self

    def _decide(self,t):
        """Select supported signals in order of conditional gain, permutation gain and collection cost.

        Parameters
        ----------
        t : pandas.DataFrame
            Predictor-level evidence table before applying selection rules.
        """
        t["decision"],t["redundant_with"],t["redundancy"] = "Exclure","",np.nan
        priority = t.loc[~t.blocked].sort_values(["conditional_gain","permutation","cost"],
                                                 ascending=[False,False,True])
        retained = []
        for c,r in priority.iterrows():
            reasons = []
            pairs = self.pairs_
            matches = pairs[((pairs.left==c)&pairs.right.isin(retained)) |
                            ((pairs.right==c)&pairs.left.isin(retained))]
            if len(matches):
                other = matches.loc[matches.redundancy.idxmax()]
                t.loc[c,"redundancy"] = other.redundancy
                if other.redundancy>=self.max_redundancy:
                    t.loc[c,"redundant_with"] = other.right if other.left==c else other.left
                    reasons.append("redondance")
            if max(r.temporal_psi if pd.notna(r.temporal_psi) else 0,
                   r.domain_psi if pd.notna(r.domain_psi) else 0)>self.max_psi:
                reasons.append("dérive")
            if r.availability<self.min_availability:
                reasons.append("disponibilité")
            if r.selection_frequency<self.min_frequency and r.boruta!="confirmed":
                reasons.append("sélection instable")
            if r.conditional_gain<=0 and r.permutation<=0 and r.boruta!="confirmed":
                reasons.append("gain non démontré")
            elif self.min_relative_gain is not None and r.conditional_gain < self.min_relative_gain*r.loss:
                reasons.append("gain inférieur au seuil")
            limit = np.inf if self.max_stress_increase is None else self.max_stress_increase
            if self.missing_robustness and r.outage>limit:
                reasons.append("fort impact d’une panne")
            if any(r[k]>limit for k in t if k.startswith("stress_")):
                reasons.append("fort impact sous stress")
            sign = (self.expected_signs or {}).get(c)
            if self.economic_consistency and sign is not None:
                if not (sign*r.get("mean_effect",np.nan)>0 and r.get("sign_stability",0)>=.8):
                    reasons.append("signe économique à vérifier")
            t.loc[c,"decision"] = "Réexaminer" if reasons else "Conserver"
            t.loc[c,"reason"] = ", ".join(reasons)
            if not reasons:
                retained.append(c)
        self.audit_ = t
        self.selected_features_ = [c for c in t.index if c in retained]
        self.decision_table_ = t[["decision","reason","conditional_gain","permutation","selection_frequency",
                                  "temporal_psi","domain_psi","redundant_with","availability","cost"]].copy()

    def summary(self):
        """Return a short French decision matrix. Gain is relative to held-out Brier or MSE.

        Returns
        -------
        pandas.DataFrame
            Analyst-facing evidence and decision by variable. Review the underlying audit_ before
            treating marginal cases as eligible.
        """
        check_is_fitted(self,"audit_")
        t = self.audit_
        gain = t.conditional_gain/t.loss.replace(0,np.nan)
        shift = t[["temporal_psi","domain_psi"]].max(axis=1)
        stability = np.select([shift>self.max_psi,t.selection_frequency<self.min_frequency,
                               (shift<=self.max_psi)&(t.selection_frequency>=self.min_frequency),
                               shift.notna()|t.selection_frequency.notna()],
                              ["Dérive","Sélection instable","Bonne","Partielle"],default="Non mesurée")
        labels = pd.DataFrame({
            "Gain conditionnel":np.select([gain>=.10,gain>=.01,gain>0,gain.notna()],
                                          ["Fort","Modéré","Faible","Non démontré"],default="—"),
            "Stabilité":stability,
            "Redondance":np.select([t.redundancy>=self.max_redundancy,t.redundancy>=.5,t.redundancy.notna()],
                                   ["Forte","Moyenne","Faible"],default="—"),
            "Disponibilité":np.select([(t.late>0)|(t.availability==0),t.availability<self.min_availability,
                                       t.availability.notna()],["Incompatible","Partielle","Bonne"],default="Non renseignée"),
            "Décision":t.decision,"Motif":t.reason},index=t.index)
        labels["Motif"] = labels["Motif"].replace({"missingness_proxy":"Absence révélant la cible",
            "target_copy":"Copie de la cible","recoded_target":"Cible recodée","affine_target":"Cible transformée",
            "unavailable":"Indisponible à la décision","constant":"Constante"," cost":"Coût excessif"})
        return labels.rename_axis("Variable")

    def get_support(self,indices=False):
        """Return boolean support or original column positions, excluding structural fields.

        Parameters
        ----------
        indices : bool, default=False
            Return integer column positions instead of a Boolean support mask.

        Returns
        -------
        array-like
            Mask aligned to the original input columns, or retained integer positions when
            indices=True.
        """
        check_is_fitted(self,"selected_features_")
        support = np.isin(self.feature_names_in_,self.selected_features_)
        return np.flatnonzero(support) if indices else support

    def get_feature_names_out(self,input_features=None):
        """List retained predictor names in training order.

        Parameters
        ----------
        input_features : sequence of str, optional
            Accepted for estimator compatibility. Output names are taken from the fitted state,
            regardless of this argument.

        Returns
        -------
        array-like
            Retained variable names in the order produced by transform.
        """
        check_is_fitted(self,"selected_features_")
        return np.array(self.selected_features_,dtype=object)

    @lazy_option
    def transform(self,X):
        """Return the retained raw predictors in training order, requiring no targets or dates.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        lazy : bool, default=False
            Pass True to return a deferred plan. Call collect() to execute it and obtain the result
            described below.

        Returns
        -------
        pandas.DataFrame
            Copy of the retained raw predictors in training order, excluding structural columns.
        """
        check_is_fitted(self,"selected_features_")
        if not self.selected_features_:
            raise ValueError("No confirmed predictor. Inspect decision_table_ before fitting a model.")
        return as_frame(X)[self.selected_features_].copy()

    def plot(self):
        """Plot held-out conditional gain and permutation sensitivity with interactive decision details.

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive figure ready for notebook display or export as HTML.
        """
        import plotly.express as px
        d = self.audit_.reset_index()
        return px.scatter(d,x="conditional_gain",y="permutation",color="decision",
                          hover_name="variable",hover_data=["reason","selection_frequency","cost"],
                          title="Sélection des variables sur les plis de développement")
