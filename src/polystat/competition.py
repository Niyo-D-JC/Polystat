"""Cross-fitted tabular ensembles, masked recommendations and robust survival selection."""
from ._competition_features import CompetitionFeatures, join_lookup, ordered_features
from ._competition_blend import align_predictions, blend_predictions
from ._competition_pipeline import CompetitionPipeline
from ._competition_items import CandidateStacker, MaskedItemRecommender, masked_item_examples
from .acceleration.kernels import rank_plan, rank_score
from .acceleration.runtime import accelerated
from .progress import track
from dataclasses import dataclass,field
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import KFold,StratifiedKFold,GroupKFold,TimeSeriesSplit
from sklearn.base import clone
from .common import DEFAULT_RANDOM_STATE,rng,survival_target,finite,StatisticalSummary
from .survival import ComparablePairs,WeightedCox,PairwiseRanker,StableCox,KernelRanker,DiscreteHazard,MartingaleForest

def empirical_percentile(reference,pred):
    """Locate predicted risks on an empirical reference distribution for comparable ranking across
    batches.

    Parameters
    ----------
    reference : array-like
        Training scores defining the empirical cumulative distribution.
    pred : array-like
        Values to locate in the empirical reference distribution.

    Returns
    -------
    array-like
        Empirical positions in the reference sample, bounded away from zero and one.
    """
    a=np.sort(finite(reference,1)); z=finite(pred,1)
    if not len(a): raise ValueError("Reference scores required.")
    r=.5*(np.searchsorted(a,z,"left")+np.searchsorted(a,z,"right"))
    return np.clip((r+.5)/(len(a)+1),1e-6,1-1e-6)
def transform_rank(p,method):
    """Convert raw model scores to the selected scale before combining model ranks.

    Parameters
    ----------
    p : array-like
        Percentile ranks rescaled to the unit interval.
    method : str
        Rank scale used for blending, including probit for standard normal quantiles.

    Returns
    -------
    array-like
        Rank-transformed scores in the same row order as the original probabilities.
    """
    if method=="rank": return p
    if method=="probit": return norm.ppf(np.clip(p,1e-6,1-1e-6))
    raise ValueError("Unknown rank transform.")

@dataclass(frozen=True)
class StressScenario:
    """Describe a reproducible perturbation of predictors or population composition with optional
    feature recomputation.

    Attributes
    ----------
    name : str
        Human-readable identifier used in tables and diagnostic messages.
    kind : str
        Use missing for random masking, outage for complete removal, selective_missing for
        conditional gaps, marginal for a distribution shift or case_mix to change population
        composition.
    columns : tuple, default=()
        Names of the variables to use, in design order.
    fraction : float, default=0.25
        Share of observations targeted by the perturbation.
    scale : float, default=0.4
        Size of the marginal shift relative to the reference dispersion.
    case_mix_column : str | None, optional
        Predictor used to define a change in population composition.
    higher_probability : bool, default=True
        Target values above the reference cutoff when true, below it otherwise.
    recipe : object, optional
        Feature definitions replayed after disturbing source fields to keep derived values
        consistent.
    """
    name:str
    kind:str
    columns:tuple=()
    fraction:float=.25
    scale:float=.4
    case_mix_column:str|None=None
    higher_probability:bool=True
    # Recompute derived features after perturbation with a user-supplied FeatureRecipe.
    recipe:object=None
    def apply(self,X,reference,seed=DEFAULT_RANDOM_STATE):
        """Return a perturbed copy of X and selected row positions. Reference data alone define
        distribution thresholds. Apply the feature recipe after perturbing primitive fields.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        reference : pandas.DataFrame
            Unperturbed training predictors used as a distributional reference.
        seed : int, default=102
            Seed for reproducible random draws with unchanged data and settings.

        Returns
        -------
        tuple
            Stressed predictor table and source row positions. Use the same positions to realign
            outcomes after changes in case mix.
        """
        gen=rng(seed); out=X.copy(); ix=np.arange(len(X))
        if not 0<=self.fraction<1 or self.scale<0: raise ValueError("Invalid scenario parameters.")
        cols=list(self.columns) if self.columns else list(X.columns)
        if self.kind in ("missing", "outage", "selective_missing"):
            probability = self.fraction
            if self.kind == "outage":
                probability = 1.
            if self.kind == "selective_missing":
                if self.case_mix_column is None:
                    raise ValueError("Supply a missingness driver.")
                x = pd.to_numeric(X[self.case_mix_column], errors="coerce")
                cutoff = pd.to_numeric(reference[self.case_mix_column], errors="coerce").median()
                high = x.ge(cutoff) if self.higher_probability else x.le(cutoff)
                probability = np.minimum(1., self.fraction*np.where(high.fillna(False), 1.8, .2))
            rows = gen.random(len(X)) < probability
            for c in cols:
                out[c] = out[c].mask(rows)
        elif self.kind=="marginal":
            for c in cols:
                if not pd.api.types.is_numeric_dtype(out[c]): continue
                a=pd.to_numeric(reference[c],errors="coerce"); sd=a.std(); center=a.median()
                if not np.isfinite(sd) or sd<=0: continue
                factor=np.exp(gen.normal(0,self.scale/2)); shift=gen.choice([-1,1])*self.scale*sd
                out[c]=center+factor*(out[c]-center)+shift
        elif self.kind=="case_mix":
            col=self.case_mix_column
            if col is None: raise ValueError("case_mix_column required.")
            a=pd.to_numeric(X[col],errors="coerce"); cutoff=pd.to_numeric(reference[col],errors="coerce").median()
            selected=a>=cutoff if self.higher_probability else a<=cutoff
            w=np.where(a.isna(),1.,np.where(selected,2.,.5)); n=max(2,int((1-self.fraction)*len(X))); n=min(n,len(X))
            ix=np.sort(gen.choice(len(X),n,replace=False,p=w/w.sum())); out=out.iloc[ix].copy()
        else: raise ValueError("Unknown stress type.")
        if self.recipe is not None:
            # Drop generated columns before recomputing; no dependence on held-out targets.
            generated=[op["name"] for op in self.recipe.operations]
            out=self.recipe.transform(out.drop(columns=generated,errors="ignore"))
        return out,ix

def survival_folds(y,n_splits=4,random_state=DEFAULT_RANDOM_STATE,groups=None,ordered=False):
    """Yield training and validation positions for survival outcomes, honoring either repeated
    subjects or temporal order when specified.

    Parameters
    ----------
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    n_splits : int, default=4
        Number of disjoint validation folds.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    groups : array-like, optional
        Group identifier for each row, keeping dependent observations together.
    ordered : bool, default=False
        Use expanding chronological splits on already ordered rows.

    Returns
    -------
    list
        Training and validation position pairs for indexing features and outcomes together.
    """
    t,e=survival_target(y); x=np.zeros(len(t))
    if groups is not None and ordered: raise ValueError("Combined temporal-group CV not implemented; provide a suitable outer study design instead.")
    if groups is not None: return list(GroupKFold(n_splits).split(x,e,groups))
    if ordered: return list(TimeSeriesSplit(n_splits).split(x))
    q=np.unique(np.quantile(t,[.25,.5,.75])); labels=e.astype(int)*4+np.searchsorted(q,t,side="right")
    for label in (labels,e):
        if np.unique(label,return_counts=True)[1].min()>=n_splits:
            return list(StratifiedKFold(n_splits,shuffle=True,random_state=random_state).split(x,label))
    return list(KFold(n_splits,shuffle=True,random_state=random_state).split(x))

@accelerated
def paired_bootstrap(folds,n_resamples=200,random_state=DEFAULT_RANDOM_STATE,confidence=.95,baseline=None):
    """Fixed held-out predictions; resample entities within each fold, not pairs.
    Paired deltas preserve the same entity resampling across models.

    Parameters
    ----------
    folds : pandas.DataFrame
        Paired validation scores with the same held-out units for each procedure.
    n_resamples : int, default=200
        Number of bootstrap samples drawn with replacement.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.
    baseline : str, optional
        Reference procedure used to form paired score differences.

    Returns
    -------
    pandas.DataFrame
        Point performance and paired uncertainty by procedure, with comparisons against the common
        baseline.
    """
    if not folds or n_resamples<1 or not 0<confidence<1: raise ValueError("Invalid bootstrap request.")
    gen=rng(random_state); names=list(folds[0][1]); rows=[]
    engines = []
    for y, pred in folds:
        pairs = ComparablePairs(y)
        plans = []
        for name in names:
            scores = finite(pred[name], 1)
            if len(scores) != pairs.n:
                raise ValueError("Invalid prediction length.")
            plans.append(rank_plan(-pairs.t, scores, pairs.e))
        engines.append((pairs.n, plans))
    for _ in track(range(n_resamples), "Bootstrap apparié"):
        values=[]
        for size, plans in engines:
            w = np.bincount(gen.integers(0,size,size), minlength=size)
            values.append([rank_score(plan,w) for plan in plans])
        a=np.array(values); valid=np.isfinite(a).all(axis=1)
        if valid.any(): rows.append(a[valid].mean(axis=0))
    if not rows: raise ValueError("No bootstrap resamples with comparable pairs.")
    samples=pd.DataFrame(rows,columns=names); q=[(1-confidence)/2,(1+confidence)/2]
    base=baseline or names[0]; point=np.array([[rank_score(plan,np.ones(size)) for plan in plans] for size,plans in engines])
    delta=samples.subtract(samples[base],axis=0)
    return pd.DataFrame({"score":np.nanmean(point,axis=0),"CI_lower":samples.quantile(q[0]),"CI_upper":samples.quantile(q[1]),"delta_vs_"+base:np.nanmean(point,axis=0)-np.nanmean(point[:,names.index(base)]),"delta_CI_lower":delta.quantile(q[0]),"delta_CI_upper":delta.quantile(q[1]),"valid_replicates":len(samples)},index=names)

# Compatibility with previous releases.
paired_patient_bootstrap = paired_bootstrap


def prediction_frame(ids, scores, *, id_col="id", prediction_col="risk", template=None):
    """Pair scores with IDs in input order or match a template by its unique ID column.

    Parameters
    ----------
    ids : array-like
        Row identifiers paired with predictions before any submission reordering.
    scores : array-like
        Model outputs in the order of the corresponding observations.
    id_col : str, default='id'
        Unique observation or entity key used to align records across tables.
    prediction_col : str, default='risk'
        Destination field for one prediction or risk score.
    template : pandas.DataFrame, optional
        Required submission layout. Match identifiers before assigning prediction values.

    Returns
    -------
    pandas.DataFrame
        Identifiers and predictions in the requested template order.
    """
    keys = pd.Index(ids, name=id_col)
    values = finite(scores, 1)
    if id_col == prediction_col or keys.hasnans or not keys.is_unique or len(keys) != len(values):
        raise ValueError("Distinct column names and one score per unique, nonmissing ID required.")
    out = pd.DataFrame({id_col: keys, prediction_col: values})
    if template is None:
        return out
    if id_col not in template or not template.columns.is_unique:
        raise ValueError("Template must contain a unique ID column.")
    order = pd.Index(template[id_col])
    if not order.is_unique or len(order) != len(keys) or not order.isin(keys).all():
        raise ValueError("Template IDs must match prediction IDs exactly.")
    return out.set_index(id_col).loc[order].reset_index()


@dataclass
class SurvivalConfig:
    """Configure nested survival validation, model combination, perturbation repeats and
    reproducibility.

    Attributes
    ----------
    outer_folds : int, default=4
        Number of held-out splits used to assess the entire selection procedure.
    inner_folds : int, default=3
        Number of folds within training data used to choose the ensemble.
    stress_repeats : int, default=2
        Number of replicated perturbations per stress scenario.
    mode : str, default='robust'
        Selection profile determining how clean and perturbed scores are combined.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.
    clean_weight : float, default=0.45
        Relative contribution of performance on unperturbed observations.
    mean_stress_weight : float, default=0.4
        Relative contribution of average stressed performance.
    worst_stress_weight : float, default=0.15
        Relative contribution of the lowest stress score.
    tolerance : float, default=0.002
        Largest absolute discrepancy accepted on the original measurement scale.
    shrink : float, default=0.55
        Mixing coefficient controlling the strength of the adjustment.
    temperature : float, default=0.025
        Smoothing scale for converting relative performance into ensemble weights.
    bag_weight : float, default=0.5
        Share assigned to the ensemble of fold-specific predictors.
    """
    outer_folds:int=4
    inner_folds:int=3
    stress_repeats:int=2
    mode:str="robust"
    random_state:int=DEFAULT_RANDOM_STATE
    clean_weight:float=.45
    mean_stress_weight:float=.40
    worst_stress_weight:float=.15
    tolerance:float=.002
    shrink:float=.55
    temperature:float=.025
    bag_weight:float=.5

class RobustSurvivalExperiment:
    """Nested validation of the whole ensemble selection procedure.
    Models receive only train X,y. Scenario generation uses held-out X (never held-out y).
    Prediction ranks use the training distribution, not the current batch.

    Parameters
    ----------
    config : SurvivalConfig, optional
        Validation, perturbation and aggregation settings.
    models : mapping, optional
        Candidate survival estimators identified by name.
    scenarios : sequence, default=()
        Alternative conditions under which to evaluate the same observations.
    profiles : sequence, default=('clean', 'robust')
        Selection strategies to train, using clean or robust.
    profile_models : mapping, optional
        Candidate subset or model preferences for each profile.

    Attributes
    ----------
    catalogue_ : mapping
        Base estimators used for the comparison.
    oof_ : pandas.DataFrame
        Out-of-fold risk scores. Higher values predict earlier events.
    bootstrap_folds_ : object
        Paired fold results used to estimate uncertainty in performance differences.
    outer_models_ : object
        Model fits retained from external validation folds.
    fold_scores_ : pandas.DataFrame
        Concordance by outer fold, candidate and evaluation condition.
    choices_ : object
        Selection decisions made without the corresponding outer outcomes.
    bags_ : object
        Final inner-fold estimators used for bagged scoring.
    recipes_ : mapping
        Selected rank transformation and ensemble weights per profile.
    models_ : object
        Component estimators fitted on their respective training samples.
    features_ : object
        Predictors retained by the fitted procedure.
    train_y_ : 2D array-like
        Training follow-up durations and observed event indicators.
    split_ : DataPartitions
        Partitions supplied through fit_split, retained for scoring by role.
    """
    def __init__(self,config=None,models=None,scenarios=(),profiles=("clean","robust"),profile_models=None):
        """Declare the model catalog, scenarios and selection profiles for a nested survival
        comparison.

        Parameters
        ----------
        config : SurvivalConfig, optional
            Validation, perturbation and aggregation settings.
        models : mapping, optional
            Candidate survival estimators identified by name.
        scenarios : sequence, default=()
            Alternative conditions under which to evaluate the same observations.
        profiles : sequence, default=('clean', 'robust')
            Selection strategies to train, using clean or robust.
        profile_models : mapping, optional
            Candidate subset or model preferences for each profile.
        """
        self.config=config or SurvivalConfig(); self.models=models; self.scenarios=tuple(scenarios); self.profiles=tuple(profiles); self.profile_models=profile_models
    def _catalogue(self):
        """Construct named survival estimators from the configuration or supplied model prototypes."""
        s=self.config.random_state
        return self.models if self.models is not None else {"cox":WeightedCox(),"pair_ipcw":PairwiseRanker(random_state=s),"discrete":DiscreteHazard(random_state=s),"martingale":MartingaleForest(n_estimators=80,random_state=s),"stable":StableCox(repeats=5,random_state=s)}
    def _fit(self,X,y):
        """Fit independent copies of all candidate models to the provided predictor and survival
        outcome block.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).
        """
        result={}
        for name,est in self.catalogue_.items():
            m=clone(est)
            m.fit(X,y); ref=finite(m.predict(X),1)
            result[name]=(m,ref)
        return result
    def _predict(self,models,X,bags=()):
        """Build the candidate risk table for X, including any requested fitted bags.

        Parameters
        ----------
        models : mapping
            Candidate survival estimators identified by name.
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        bags : object, default=()
            Predictors fitted on resampled or split training samples.
        """
        out={}
        for n,(m,ref) in models.items():
            p=empirical_percentile(ref,m.predict(X))
            if bags:
                bp=[empirical_percentile(b[n][1],b[n][0].predict(X)) for b in bags]
                p=(1-self.config.bag_weight)*p+self.config.bag_weight*np.mean(bp,axis=0)
            out[n]=p
        return out
    def _scenario_records(self,models,X,y,ref,seed,bags=()):
        """Collect clean and stressed predictions, matching perturbed row positions to their original
        outcomes.

        Parameters
        ----------
        models : mapping
            Candidate survival estimators identified by name.
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).
        ref : pandas.DataFrame
            Unperturbed training predictors used as a distributional reference.
        seed : int
            Seed for reproducible random draws with unchanged data and settings.
        bags : object, default=()
            Predictors fitted on resampled or split training samples.
        """
        records={"clean":[(ComparablePairs(y),self._predict(models,X,bags))]}
        for k,scenario in enumerate(self.scenarios):
            records[scenario.name]=[]
            for r in range(self.config.stress_repeats):
                z,ix=scenario.apply(X,ref,seed+100*k+r)
                records[scenario.name].append((ComparablePairs(y[ix]),self._predict(models,z,bags)))
        return records
    def _scores(self,records,weights,method):
        """Compute concordance under each scenario for one set of ensemble weights and rank
        transformation.

        Parameters
        ----------
        records : sequence
            Predictions and stress outcomes retained across validation splits.
        weights : array-like
            Relative contributions of the candidate survival predictors.
        method : str
            Transformation applied to empirical prediction ranks before averaging.
        """
        out={}
        for s,rs in records.items():
            val=[p.score(sum(w*transform_rank(pred[n],method) for n,w in weights.items())) for p,pred in rs]
            v=[x for x in val if np.isfinite(x)]; out[s]=float(np.mean(v)) if v else np.nan
        return out
    def _objective(self,scores,profile):
        """Reduce scenario concordances to the requested clean or robustness selection objective.

        Parameters
        ----------
        scores : array-like
            Model outputs in the order of the corresponding observations.
        profile : str
            Name of the fitted aggregation profile to use.
        """
        if not np.isfinite(scores["clean"]): return np.nan
        if profile=="clean": return scores["clean"]
        stress=[v for k,v in scores.items() if k!="clean" and np.isfinite(v)]
        if not stress: return scores["clean"]
        c=self.config
        return c.clean_weight*scores["clean"]+c.mean_stress_weight*np.mean(stress)+c.worst_stress_weight*min(stress)
    def _select(self,records,profile):
        """Select the profile's transformation and ensemble weights from the inner validation
        records.

        Parameters
        ----------
        records : sequence
            Predictions and stress outcomes retained across validation splits.
        profile : str
            Name of the fitted aggregation profile to use.
        """
        names=list((self.profile_models or {}).get(profile,self.catalogue_))
        if not names or not set(names).issubset(self.catalogue_): raise ValueError("Unknown/empty profile model set.")
        means={n:np.nanmean([self._objective(self._scores(r,{n:1.},"rank"),profile) for r in records]) for n in names}
        if not np.isfinite(list(means.values())).all(): raise ValueError("Missing validation comparables.")
        order=sorted(names,key=means.get,reverse=True); vals=np.array([means[n] for n in names]); p=np.exp((vals-vals.max())/self.config.temperature); p/=p.sum()
        shrink=self.config.shrink/len(names)+(1-self.config.shrink)*p
        candidates={"equal":dict.fromkeys(names,1/len(names)),"shrink":dict(zip(names,shrink)),"top4":dict.fromkeys(order[:4],1/min(4,len(names))),"single":{order[0]:1.}}
        rows=[]
        for kind,w in candidates.items():
            for method in ("rank","probit"):
                objective=np.nanmean([self._objective(self._scores(r,w,method),profile) for r in records]); rows.append({"objective":float(objective),"recipe":kind,"method":method,"weights":w})
        maximum=max(r["objective"] for r in rows); priority={"shrink":3,"equal":2,"top4":1,"single":0}
        choice=max((r for r in rows if r["objective"]>=maximum-self.config.tolerance),key=lambda r:(priority[r["recipe"]],r["objective"],r["method"]=="rank"))
        return {**choice,"individual":means}
    def _inner(self,X,y,groups,ordered,seed):
        """Generate inner out-of-fold records from the current outer training sample and select
        recipes by profile.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).
        groups : array-like
            Group identifier for each row, keeping dependent observations together.
        ordered : bool
            Use expanding chronological splits on already ordered rows.
        seed : int
            Seed for reproducible random draws with unchanged data and settings.
        """
        records=[]; bags=[]
        for k,(a,b) in enumerate(track(survival_folds(y,self.config.inner_folds,seed,groups,ordered), "Sélection interne")):
            models=self._fit(X.iloc[a],y[a]); bags.append(models)
            rec=self._scenario_records(models,X.iloc[b],y[b],X.iloc[a],seed+1000+k)
            records.append(rec)
        return records,bags
    def fit(self,X,y,groups=None,time=None):
        """Fit nested validation and final recipes for positive durations and event flags. Groups or
        time constrain splits. Keep out-of-fold risks and selections for paired evaluation.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).
        groups : array-like, optional
            Group identifier for each row, keeping dependent observations together.
        time : array-like, optional
            Observation timestamps defining the temporal split order.

        Returns
        -------
        RobustSurvivalExperiment
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        if not isinstance(X,pd.DataFrame): raise ValueError("Use a DataFrame for feature groups.")
        c=self.config; t,e=survival_target(y); y=np.c_[t,e]
        if len(X)!=len(y) or c.outer_folds<2 or c.inner_folds<2 or c.stress_repeats<1 or not 0<=c.bag_weight<=1 or not 0<=c.shrink<=1 or c.temperature<=0: raise ValueError("Invalid experiment config.")
        if not np.isclose(c.clean_weight+c.mean_stress_weight+c.worst_stress_weight,1) or min(c.clean_weight,c.mean_stress_weight,c.worst_stress_weight)<0: raise ValueError("Robust objective weights must be nonnegative and sum to 1.")
        if not self.profiles or len(set(self.profiles))!=len(self.profiles) or not set(self.profiles).issubset({"clean","robust"}): raise ValueError("Profiles must be distinct clean/robust.")
        if len({s.name for s in self.scenarios})!=len(self.scenarios) or any(s.name=="clean" for s in self.scenarios): raise ValueError("Distinct stress scenario names required.")
        groups=np.asarray(groups) if groups is not None else None
        ordered=time is not None
        if ordered:
            dates=pd.Series(time)
            if dates.isna().any() or not dates.is_monotonic_increasing or not dates.is_unique: raise ValueError("Temporal CV requires unique ascending timestamps.")
        self.catalogue_=self._catalogue()
        if not self.catalogue_: raise ValueError("No models.")
        self.oof_=pd.DataFrame(np.nan,index=np.arange(len(X)),columns=[*self.catalogue_,*["ensemble_"+p for p in self.profiles]])
        rows=[]; choices=[]; self.bootstrap_folds_=[]; self.outer_models_=[]
        for k,(a,b) in enumerate(track(survival_folds(y,c.outer_folds,c.random_state,groups,ordered), "Validation externe")):
            g=groups[a] if groups is not None else None; records,bags=self._inner(X.iloc[a],y[a],g,ordered,c.random_state+100*k)
            selected={p:self._select(records,p) for p in self.profiles}; fitted=self._fit(X.iloc[a],y[a])
            rec=self._scenario_records(fitted,X.iloc[b],y[b],X.iloc[a],c.random_state+2000+k,bags)
            clean=rec["clean"][0][1]; pred={n:clean[n] for n in self.catalogue_}
            for p,choice in selected.items():
                label="ensemble_"+p; pred[label]=sum(w*transform_rank(clean[n],choice["method"]) for n,w in choice["weights"].items())
                choices.append({"fold":k,"profile":p,"recipe":choice["recipe"],"method":choice["method"],"inner_objective":choice["objective"],"weights":choice["weights"]})
                rows.append({"fold":k,"model":label,**self._scores(rec,choice["weights"],choice["method"])})
            for n in self.catalogue_: rows.append({"fold":k,"model":n,**self._scores(rec,{n:1.},"rank")})
            for n,z in pred.items(): self.oof_.loc[b,n]=z
            self.bootstrap_folds_.append((y[b],pred)); self.outer_models_.append((a,b,fitted,bags,selected))
        self.fold_scores_=pd.DataFrame(rows); self.choices_=pd.DataFrame(choices)
        records,self.bags_=self._inner(X,y,groups,ordered,c.random_state+9000)
        self.recipes_={p:self._select(records,p) for p in self.profiles}; self.models_=self._fit(X,y); self.features_=list(X.columns); self.train_y_=y
        return self
    def fit_split(self,split,groups=None,time=None):
        """Train from the development partition and retain the split for later independent prediction
        and evaluation by role.

        Parameters
        ----------
        split : DataPartitions
            Named training and evaluation samples with their column roles.
        groups : array-like, optional
            Group identifier for each row, keeping dependent observations together.
        time : array-like, optional
            Observation timestamps defining the temporal split order.

        Returns
        -------
        RobustSurvivalExperiment
            Fitted study retaining the supplied partitions for role-based evaluation.
        """
        X,y=split.xy("train"); self.split_=split
        if groups is None and time is None and getattr(split,"time_col",None): time=split.train[split.time_col]
        return self.fit(X,y,groups,time)
    def predict(self,X=None,profile="robust",role="test"):
        """Predict relative risk for a frame or saved partition using a fitted profile. Larger scores
        denote earlier expected events.

        Parameters
        ----------
        X : pandas.DataFrame, optional
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        profile : str, default='robust'
            Name of the fitted aggregation profile to use.
        role : str, default='test'
            Name of the partition to access.

        Returns
        -------
        array-like
            Relative risk scores. Higher values rank subjects as more likely to experience the event
            earlier.
        """
        if X is None: X,_=self.split_.xy(role)
        choice=self.recipes_[profile]; predictions=self._predict(self.models_,X,self.bags_)
        return sum(w*transform_rank(predictions[n],choice["method"]) for n,w in choice["weights"].items())
    def predict_by_domain(self, X, domains, profiles, *, rank_within=False):
        """Select a fitted profile by domain, preserving row order.

        A Series must share X's index. Arrays are positional. Within-domain
        percentiles explicitly depend on the composition of the scoring batch.

        Parameters
        ----------
        X : pandas.DataFrame
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        domains : array-like
            Domain label for each observation.
        profiles : mapping
            Domain labels mapped to fitted aggregation profiles.
        rank_within : bool, default=False
            Recompute ranks separately inside each deployment population.

        Returns
        -------
        array-like
            Relative risk scores. Higher values rank subjects as more likely to experience the event
            earlier.
        """
        if isinstance(domains, pd.Series) and not domains.index.equals(X.index):
            raise ValueError("Domain index must match X in the same order.")
        labels = np.asarray(domains, dtype=object)
        if labels.shape != (len(X),) or pd.isna(labels).any():
            raise ValueError("Supply one nonmissing domain per row.")
        if not set(profiles.values()).issubset(self.recipes_):
            raise ValueError("Unknown fitted profile.")
        result = np.empty(len(X), dtype=float)
        for domain, indices in pd.Series(labels).groupby(labels, sort=False).indices.items():
            if domain not in profiles:
                raise ValueError(f"No profile configured for domain {domain!r}.")
            scores = self.predict(X.iloc[indices], profile=profiles[domain])
            result[indices] = empirical_percentile(scores, scores) if rank_within else scores
        return result

    def evaluate(self,X=None,y=None,profile="robust",role="test",domain=None):
        """Return independent concordance and optionally domain-level and macro concordance for the
        selected profile.

        Parameters
        ----------
        X : pandas.DataFrame, optional
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        y : 2D array-like, optional
            Two columns in order, positive follow-up duration and event flag (1 observed, 0
            right-censored).
        profile : str, default='robust'
            Name of the fitted aggregation profile to use.
        role : str, default='test'
            Name of the partition to access.
        domain : array-like, optional
            Domain label for each observation.

        Returns
        -------
        object
            Overall concordance and, when requested, scores computed separately within each domain.
        """
        if X is None: X,y=self.split_.xy(role)
        if y is None: raise ValueError("Independent target required.")
        pred=self.predict(X,profile)
        result={"C-index":ComparablePairs(y).score(pred)}
        if domain is not None:
            from .survival import stratified_concordance
            result["domain_C"]=stratified_concordance(y,pred,domain,True); result["macro_C"]=stratified_concordance(y,pred,domain)
        return result
    def bootstrap(self,n_resamples=200,baseline=None):
        """Resample paired outer-fold predictions to quantify concordance uncertainty and optional
        differences against a named baseline.

        Parameters
        ----------
        n_resamples : int, default=200
            Number of bootstrap samples drawn with replacement.
        baseline : str, optional
            Reference procedure used to form paired score differences.

        Returns
        -------
        pandas.DataFrame
            Resampled uncertainty in performance relative to the named baseline.
        """
        return paired_bootstrap(self.bootstrap_folds_,n_resamples,self.config.random_state,baseline=baseline)
    def summary(self):
        """Return a StatisticalSummary of nested selection, out-of-fold coverage and scenario
        concordance by model.

        Returns
        -------
        StatisticalSummary
            Outer validation diagnostics by model and selection profile.
        """
        tab=self.fold_scores_.groupby("model").mean(numeric_only=True).drop(columns="fold").sort_values("clean",ascending=False)
        return StatisticalSummary(
            "Nested survival model selection",
            {"Outer folds": self.config.outer_folds, "Inner folds": self.config.inner_folds,
             "OOF coverage": float(self.oof_.notna().all(axis=1).mean()), "Seed": self.config.random_state},
            {"Mean outer-fold C-index": tab, "Selected inner recipes": self.choices_},
            ["Outer scores estimate the selected procedure.",
             "Fixed-prediction bootstrap conditions on fitted models and excludes training uncertainty.",
             "Stress scenarios cannot establish performance in a new domain."],
        )
    def submit(self,path,X=None,ids=None,profile="robust",id_col="id",prediction_col="risk",role="test",template=None):
        """Export selected risk scores to CSV using explicit or partition identifiers. If provided,
        the template sets key and column order.

        Parameters
        ----------
        path : str or Path
            Local file location, resolved from the working directory when relative.
        X : pandas.DataFrame, optional
            Predictor rows in outcome order. Preserve field names and units across fitting,
            validation and scoring.
        ids : array-like, optional
            Row identifiers paired with predictions before any submission reordering.
        profile : str, default='robust'
            Name of the fitted aggregation profile to use.
        id_col : str, default='id'
            Unique observation or entity key used to align records across tables.
        prediction_col : str, default='risk'
            Destination field for one prediction or risk score.
        role : str, default='test'
            Name of the partition to access.
        template : pandas.DataFrame, optional
            Required submission layout. Match identifiers before assigning prediction values.

        Returns
        -------
        pandas.DataFrame
            Submission rows written to the CSV file, in the same order as the requested identifiers.
        """
        if X is None:
            X,_=self.split_.xy(role)
            frame=getattr(self.split_,role)
            if ids is None: ids=frame[id_col].to_numpy()
        if ids is None: raise ValueError("Provide identifiers.")
        df = prediction_frame(ids, self.predict(X, profile), id_col=id_col,
                              prediction_col=prediction_col, template=template)
        df.to_csv(path, index=False)
        return df
