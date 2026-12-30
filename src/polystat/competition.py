"""Nested, stress-aware survival model selection and conditional entity bootstrap."""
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
    """
    a=np.sort(finite(reference,1)); z=finite(pred,1)
    if not len(a): raise ValueError("Reference scores required.")
    r=.5*(np.searchsorted(a,z,"left")+np.searchsorted(a,z,"right"))
    return np.clip((r+.5)/(len(a)+1),1e-6,1-1e-6)
def transform_rank(p,method):
    """Convert raw model scores to the selected scale before combining model ranks."""
    if method=="rank": return p
    if method=="probit": return norm.ppf(np.clip(p,1e-6,1-1e-6))
    raise ValueError("Unknown rank transform.")

@dataclass(frozen=True)
class StressScenario:
    """Describe a reproducible perturbation of predictors or population composition with optional
    feature recomputation.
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

def paired_bootstrap(folds,n_resamples=200,random_state=DEFAULT_RANDOM_STATE,confidence=.95,baseline=None):
    """Fixed held-out predictions; resample entities within each fold, not pairs.
    Paired deltas preserve the same entity resampling across models.
    """
    if not folds or n_resamples<1 or not 0<confidence<1: raise ValueError("Invalid bootstrap request.")
    gen=rng(random_state); names=list(folds[0][1]); rows=[]
    engines=[(ComparablePairs(y),pred) for y,pred in folds]
    for _ in track(range(n_resamples), "Bootstrap apparié"):
        values=[]
        for engine,pred in engines:
            w=np.bincount(gen.integers(0,engine.n,engine.n),minlength=engine.n)
            values.append([engine.score(pred[n],w) for n in names])
        a=np.array(values); valid=np.isfinite(a).all(axis=1)
        if valid.any(): rows.append(a[valid].mean(axis=0))
    if not rows: raise ValueError("No bootstrap resamples with comparable pairs.")
    samples=pd.DataFrame(rows,columns=names); q=[(1-confidence)/2,(1+confidence)/2]
    base=baseline or names[0]; point=np.array([[eng.score(pr[n]) for n in names] for eng,pr in engines])
    delta=samples.subtract(samples[base],axis=0)
    return pd.DataFrame({"score":np.nanmean(point,axis=0),"CI_lower":samples.quantile(q[0]),"CI_upper":samples.quantile(q[1]),"delta_vs_"+base:np.nanmean(point,axis=0)-np.nanmean(point[:,names.index(base)]),"delta_CI_lower":delta.quantile(q[0]),"delta_CI_upper":delta.quantile(q[1]),"valid_replicates":len(samples)},index=names)

# Compatibility with previous releases.
paired_patient_bootstrap = paired_bootstrap


def prediction_frame(ids, scores, *, id_col="id", prediction_col="risk", template=None):
    """Pair scores with IDs in input order or match a template by its unique ID column."""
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
    """
    def __init__(self,config=None,models=None,scenarios=(),profiles=("clean","robust"),profile_models=None):
        """Declare the model catalog, scenarios and selection profiles for a nested survival
        comparison.
        """
        self.config=config or SurvivalConfig(); self.models=models; self.scenarios=tuple(scenarios); self.profiles=tuple(profiles); self.profile_models=profile_models
    def _catalogue(self):
        """Construct named survival estimators from the configuration or supplied model prototypes."""
        s=self.config.random_state
        return self.models if self.models is not None else {"cox":WeightedCox(),"pair_ipcw":PairwiseRanker(random_state=s),"discrete":DiscreteHazard(random_state=s),"martingale":MartingaleForest(n_estimators=80,random_state=s),"stable":StableCox(repeats=5,random_state=s)}
    def _fit(self,X,y):
        """Fit independent copies of all candidate models to the provided predictor and survival
        outcome block.
        """
        result={}
        for name,est in self.catalogue_.items():
            m=clone(est)
            m.fit(X,y); ref=finite(m.predict(X),1)
            result[name]=(m,ref)
        return result
    def _predict(self,models,X,bags=()):
        """Build the candidate risk table for X, including any requested fitted bags."""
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
        """
        out={}
        for s,rs in records.items():
            val=[p.score(sum(w*transform_rank(pred[n],method) for n,w in weights.items())) for p,pred in rs]
            v=[x for x in val if np.isfinite(x)]; out[s]=float(np.mean(v)) if v else np.nan
        return out
    def _objective(self,scores,profile):
        """Reduce scenario concordances to the requested clean or robustness selection objective."""
        if not np.isfinite(scores["clean"]): return np.nan
        if profile=="clean": return scores["clean"]
        stress=[v for k,v in scores.items() if k!="clean" and np.isfinite(v)]
        if not stress: return scores["clean"]
        c=self.config
        return c.clean_weight*scores["clean"]+c.mean_stress_weight*np.mean(stress)+c.worst_stress_weight*min(stress)
    def _select(self,records,profile):
        """Select the profile's transformation and ensemble weights from the inner validation
        records.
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
        """
        X,y=split.xy("train"); self.split_=split
        if groups is None and time is None and getattr(split,"time_col",None): time=split.train[split.time_col]
        return self.fit(X,y,groups,time)
    def predict(self,X=None,profile="robust",role="test"):
        """Predict relative risk for a frame or saved partition using a fitted profile. Larger scores
        denote earlier expected events.
        """
        if X is None: X,_=self.split_.xy(role)
        choice=self.recipes_[profile]; predictions=self._predict(self.models_,X,self.bags_)
        return sum(w*transform_rank(predictions[n],choice["method"]) for n,w in choice["weights"].items())
    def predict_by_domain(self, X, domains, profiles, *, rank_within=False):
        """Select a fitted profile by domain, preserving row order.

        A Series must share X's index. Arrays are positional. Within-domain
        percentiles explicitly depend on the composition of the scoring batch.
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
        """
        return paired_bootstrap(self.bootstrap_folds_,n_resamples,self.config.random_state,baseline=baseline)
    def summary(self):
        """Return a StatisticalSummary of nested selection, out-of-fold coverage and scenario
        concordance by model.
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
