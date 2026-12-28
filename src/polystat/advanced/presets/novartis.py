"""Preset based on the user's supplied Novartis notebooks, not on hidden labels.
Generic algorithms live outside this adapter. No dataset discovery or network fetch.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from ..features import longitudinal_features,HistoryFeatures,safe_ratio
from ..survival import WeightedCox,PairwiseRanker,KernelRanker,DiscreteHazard,MartingaleForest,StableCox,BoostedSurvival
from ..competition import SurvivalConfig,StressScenario,RobustSurvivalExperiment,empirical_percentile
from ..common import DEFAULT_RANDOM_STATE,rng
from ..domain import domain_audit

ID="USUBJID"
BASELINE=["ETHNIC","MENOSTAT","AGEGROUP","STAGEINIT","STAGEBSL","STAGEINITDAY","META","LOC",*[f"METALOC{k}" for k in range(1,7)],*[f"RECSTATUS{k}" for k in range(1,4)],"HISTGRAD","AEACNRIB",*[f"THERAPY{k}" for k in range(1,5)]]
LEVELS={"PTMEDNAM":range(1,7),"PTMEDSET":range(1,4),"PTMEDBRESP":range(1,6),"PTMEDREAS":range(1,4),"RADIOSET":range(1,4),"RADIOLOC":range(1,7),"SURGERYRESIDIS":[0,1,98,99]}
TOTALS=["SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT"]
SPARSE={"SAESOC_":"SAECOUNT","SAEHLG_":"SAECOUNT","CTCSOC_":"CTCCOUNT","CTCHLG_":"CTCCOUNT","MHSOC_":"MHCOUNT","MHHLG_":"MHCOUNT","CMATC_":"CMCOUNT"}
VISITS={
"VS":("VSTESTDAY",["HRTRATE","DIABP","SYSBP","WEIGHT","HEIGHT"]),
"ECOG":("ECOGDAY",["ECOG"]),
"ECG":("ECGDAY",["QTCFTIME","QTINTERV","QTINTERCAT","QRSINTERV","PRINTERV","RRINTERV","EGHEARTRAT"]),
"QS1":("QSDAY",["SCORE1","SCORE2","SCORE3"]),
"QS2":("QSDAY",["SCORE4","SCORE5"])}
HISTORY={
"PriorMED":("PTMEDSTARTDAY","PTMEDENDDAY",["PTMEDNAM","PTMEDSET","PTMEDBRESP","PTMEDREAS"]),
"PriorRAD":("RADIOSTARTDAY","RADIOENDDAY",["RADIOSET","RADIOLOC"]),
"PriorSUR":("SURGERYDAY",None,["SURGERYRESIDIS"])}
def _num(df,c):
    return pd.to_numeric(df[c],errors="coerce").replace([np.inf,-np.inf],np.nan) if c in df else pd.Series(np.nan,index=df.index)
def read_split(root,role):
    root=Path(root); base=pd.read_csv(root/f"{role}.csv",dtype={ID:str}); raw={}
    for name in [*VISITS,*HISTORY]:
        path=root/role/f"{name}.csv"
        if path.exists(): raw[name]=pd.read_csv(path,dtype={ID:str})
    return base,raw

class NovartisFeatureBuilder:
    def __init__(self,landmark=99.,strict_schema=True): self.landmark=landmark; self.strict_schema=strict_schema
    def _validate(self,base,raw):
        if ID not in base or base[ID].isna().any() or not base[ID].is_unique: raise ValueError("Unique patient IDs required.")
        for name,tab in raw.items():
            if ID not in tab or tab[ID].isna().any() or not tab[ID].isin(base[ID]).all(): raise ValueError(f"{name}: orphan/missing patient IDs.")
    def _table(self,raw,name,columns):
        if name not in raw:
            if self.strict_schema: raise FileNotFoundError(f"Missing expected table {name}")
            return pd.DataFrame(columns=[ID,*columns])
        tab=raw[name]
        if self.strict_schema and not set(columns).issubset(tab.columns): raise ValueError(f"{name}: missing columns {set(columns)-set(tab.columns)}")
        return tab.reindex(columns=[ID,*columns]).copy()
    def fit(self,base,raw):
        self._validate(base,raw); self.histories_={}
        for name,(start,end,cat) in HISTORY.items():
            tab=self._table(raw,name,[start,*([end] if end else []),*cat])
            for c in cat:
                h=HistoryFeatures(ID,start,end,c,taus=(180,365,1095,1825),prefix=f"H__{name}_{c}",levels=LEVELS[c])
                self.histories_[name,c]=h.fit(tab,base,self.landmark)
        X=self._features(base,raw); self.columns_=list(X.columns); return self
    def _features(self,base,raw):
        self._validate(base,raw); b=base.set_index(ID); data={}
        # Keep masked nominal codes categorical, rather than inventing clinical meanings.
        nominal={"ETHNIC","MENOSTAT","META","LOC","AEACNRIB",*[f"RECSTATUS{k}" for k in range(1,4)]}
        for c in BASELINE:
            v=_num(b,c)
            if c=="HISTGRAD": v=v.replace(99,np.nan)
            data["B__"+c]=v.astype("string") if c in nominal else v
        days=(-_num(b,"STAGEINITDAY")).clip(lower=0); data["B__dx_days"]=days; data["B__dx_log"]=np.log1p(days)
        for tau in (365,1095,1825): data[f"B__dx_recency_{tau}"]=1/(1+days/tau)
        data["B__stage_change"]=_num(b,"STAGEBSL")-_num(b,"STAGEINIT")
        sites=pd.concat([_num(b,f"METALOC{k}") for k in range(1,7)],axis=1); data["B__met_sites"]=sites.sum(axis=1,min_count=1); data["B__met_known"]=sites.notna().sum(axis=1)
        data["B__grade_x_sites"]=data["B__HISTGRAD"]*data["B__met_sites"]
        B=pd.DataFrame(data,index=b.index); H=[]
        for name,(start,end,cat) in HISTORY.items():
            tab=self._table(raw,name,[start,*([end] if end else []),*cat])
            for c in cat:
                v=pd.to_numeric(tab[c],errors="coerce"); tab[c]=v.where(v.mod(1).eq(0)).astype("Int64").astype("string")
                H.append(self.histories_[name,c].transform(tab,base,self.landmark))
        blocks=[]
        for name,(day,values) in VISITS.items():
            tab=self._table(raw,name,[day,*values])
            # Derivations use only observations available by the landmark.
            tab=tab[pd.to_numeric(tab[day],errors="coerce")<=self.landmark].copy()
            for c in values: tab[c]=_num(tab,c)
            if name=="VS":
                h=tab[ID].map(tab.groupby(ID).HEIGHT.median()).where(lambda x:x>0); tab["BMI"]=safe_ratio(tab.WEIGHT,(h/100)**2)
                tab["BSA"]=np.sqrt((h*tab.WEIGHT).where(lambda x:x>=0)/3600); tab["PULSE_PRESSURE"]=tab.SYSBP-tab.DIABP
                tab["MAP"]=tab.DIABP+tab.PULSE_PRESSURE/3; tab["HR_SYS_RATIO"]=safe_ratio(tab.HRTRATE,tab.SYSBP)
                values=[*values,"BMI","BSA","PULSE_PRESSURE","MAP","HR_SYS_RATIO"]
            elif name=="ECG":
                rr=tab.RRINTERV.where(tab.RRINTERV>0)/1000; rr=rr.fillna(60/tab.EGHEARTRAT.where(tab.EGHEARTRAT>0)); tab["QTCF"]=tab.QTCFTIME.fillna(tab.QTINTERV/rr.pow(1/3)); tab["RR"]=rr*1000; values=[*values,"QTCF","RR"]
            bounds={"ECOG":(0,4),"WEIGHT":(1,400),"BMI":(5,100),"HRTRATE":(1,300),"EGHEARTRAT":(1,300),"SYSBP":(1,350),"DIABP":(1,250),**{f"SCORE{k}":(0,100) for k in range(1,6)}}
            V=longitudinal_features(tab,base,ID,day,values,anchor=self.landmark,baseline_window=(-self.landmark-30,-self.landmark+14),late_window=(56-self.landmark,0),baseline_reference=-self.landmark,bounds=bounds,prefix=f"V__{name}")
            # Shared compact view versus schedule/availability-heavy wide view.
            V=V.rename(columns={c:"W"+c[1:] for c in V if c.rsplit("__",1)[-1] not in {"baseline","late","delta","slope","median"}}); blocks.append(V)
        ad={}
        for c in TOTALS: ad["A__"+c]=_num(b,c)
        for prefix,total in SPARSE.items():
            for c in sorted(x for x in b.columns if x.startswith(prefix)):
                x=_num(b,c); ad["A__"+c]=x.mask(x.isna()&(_num(b,total)==0),0.)
        X=pd.concat([B,*H,*blocks,pd.DataFrame(ad,index=b.index)],axis=1)
        ecog=X["V__ECOG__ECOG__baseline"]
        X["B__met_x_ecog"]=B["B__met_sites"]*ecog; X["B__grade_x_ecog"]=B["B__HISTGRAD"]*ecog
        if not X.index.equals(b.index) or not X.columns.is_unique: raise RuntimeError("Feature alignment error.")
        return X
    def transform(self,base,raw): return self._features(base,raw).reindex(columns=self.columns_)
    def target(self,base):
        t=_num(base,"PROGRESSDAY")-self.landmark; e=_num(base,"PROGRESS")
        if t.isna().any() or (t<=0).any() or not e.isin([0,1]).all(): raise ValueError("Invalid post-landmark duration/event.")
        return pd.DataFrame({"duration":t.to_numpy(),"event":e.to_numpy(int)},index=base[ID])

class NovartisCompetition:
    """Short Kaggle entry point. User supplies actual root; no implicit network access."""
    def __init__(self,config=None,landmark=99.,include_kernel=False,include_boost=False,strict_schema=True):
        self.config=config or SurvivalConfig(); self.landmark=landmark; self.include_kernel=include_kernel; self.include_boost=include_boost; self.strict_schema=strict_schema
    def fit(self,base,raw):
        if "STUDYTYPE" not in base or not (base.STUDYTYPE==2).all(): raise ValueError("Expected labeled registry training domain (STUDYTYPE=2).")
        self.builder_=NovartisFeatureBuilder(self.landmark,self.strict_schema).fit(base,raw); X=self.builder_.transform(base,raw); y=self.builder_.target(base); self.train_ids_=set(base[ID]); self.X_=X
        common=[c for c in X if c.startswith(("B__","H__","V__")) and c not in {"B__ETHNIC","B__AEACNRIB","B__met_known"}]; history=[c for c in common if c.startswith(("B__","H__"))]; s=self.config.random_state
        models={"cox_history":WeightedCox(columns=history,alpha=.65),"cox_common":WeightedCox(columns=common,alpha=.65),"cox_wide":WeightedCox(alpha=1.3),"pair_ipcw":PairwiseRanker(columns=common,random_state=s),"discrete":DiscreteHazard(columns=common,random_state=s),"martingale":MartingaleForest(columns=common,n_estimators=80,random_state=s),"stable":StableCox(columns=common,repeats=5,random_state=s)}
        if self.include_kernel: models["mkl"]=KernelRanker(columns=common,weights={"B":.34,"H":.40,"V":.26},random_state=s)
        if self.include_boost:
            models.update({"xgb_cox":BoostedSurvival("xgboost_cox",columns=common,random_state=s),"cat_aft":BoostedSurvival("catboost_aft",columns=common,random_state=s)})
        measurement=tuple(c for c in X if c.startswith(("V__QS","W__QS","V__ECG","W__ECG","V__ECOG","W__ECOG")) or c.endswith("_x_ecog"))
        timing=tuple(c for c in X if c.startswith("W__") or c.endswith(("__late","__delta","__slope")))
        hist=tuple(c for c in X if c.startswith("H__"))
        # Distortion applied to coherent measurements via missingness blocks, not to arbitrary coded categories.
        scenarios=[StressScenario("missing","missing",measurement,.24),StressScenario("timing","missing",timing,.30),StressScenario("history","missing",hist,.18),StressScenario("case_mix","case_mix",fraction=.3,case_mix_column="V__ECOG__ECOG__baseline",higher_probability=False)]
        self.experiment_=RobustSurvivalExperiment(self.config,models,scenarios,profile_models={"robust":[n for n in models if n!="cox_wide"]}).fit(X,y); return self
    def fit_directory(self,root):
        self.root_=Path(root); return self.fit(*read_split(root,"train"))
    def predict(self,base,raw):
        if self.train_ids_.intersection(base[ID]): raise ValueError("Train/test patient overlap.")
        if "STUDYTYPE" not in base or not base.STUDYTYPE.isin([1,2]).all(): raise ValueError("Invalid STUDYTYPE.")
        X=self.builder_.transform(base,raw); scores=np.zeros(len(X))
        for study,profile in ((1,"robust"),(2,"clean")):
            ix=np.flatnonzero(base.STUDYTYPE.to_numpy()==study)
            if len(ix):
                p=self.experiment_.predict(X.iloc[ix],profile); scores[ix]=empirical_percentile(p,p)
        return pd.DataFrame({ID:base[ID].to_numpy(),"prediction":scores})
    def submit(self,root=None,path="submission.csv"):
        root=Path(root) if root is not None else self.root_; base,raw=read_split(root,"test"); out=self.predict(base,raw)
        sample=pd.read_csv(root/"sample_submission.csv",dtype={ID:str})
        if not sample[ID].is_unique or set(sample[ID])!=set(out[ID]): raise ValueError("Submission ID mismatch.")
        out=sample[[ID]].merge(out,on=ID,how="left",validate="one_to_one"); out.to_csv(path,index=False); return out
    def summary(self): return self.experiment_.summary()

def synthetic_novartis(n=80,test=False,random_state=DEFAULT_RANDOM_STATE):
    """Smoke fixture using only schema and synthetic random values, not real patient data."""
    g=rng(random_state); ids=[f"{'T' if test else 'R'}{i:05d}" for i in range(n)]; latent=g.normal(size=n)
    base=pd.DataFrame({ID:ids,"STUDYTYPE":np.where(np.arange(n)%2==0,1,2) if test else 2})
    for c in BASELINE: base[c]=g.integers(0,3,n)
    base["STAGEINITDAY"]=-g.integers(100,3000,n); base["AGEGROUP"]=g.integers(1,6,n); base["HISTGRAD"]=np.clip(np.round(2+latent),1,4)
    for c in TOTALS: base[c]=g.poisson(1.5,n)
    if not test:
        a=g.exponential(250*np.exp(-.6*latent))+1; b=g.uniform(100,600,n); base["PROGRESSDAY"]=99+np.minimum(a,b); base["PROGRESS"]=(a<=b).astype(int)
    raw={}
    for name,(day,values) in VISITS.items():
        rows=[]
        for i,k in enumerate(ids):
            for d in (-4,35,83):
                if g.random()<.1: continue
                v={c:g.normal(50,5) for c in values}
                if name=="VS": v.update(HRTRATE=75+5*latent[i],DIABP=75+g.normal(),SYSBP=120+g.normal(),WEIGHT=65+g.normal(),HEIGHT=168+g.normal())
                if name=="ECOG": v["ECOG"]=np.clip(np.round(1+latent[i]+g.normal(0,.3)),0,4)
                if name=="ECG": v.update(QTCFTIME=425+g.normal(0,10),QTINTERV=400,RRINTERV=850+g.normal(0,10),EGHEARTRAT=70,QTINTERCAT=1)
                rows.append({ID:k,day:d,**v})
        raw[name]=pd.DataFrame(rows,columns=[ID,day,*values])
    for name,(start,end,cat) in HISTORY.items():
        rows=[]
        for k in ids:
            for j in range(g.integers(0,3)):
                a=-int(g.integers(30,2000)); v={start:a,**{c:int(g.integers(1,4)) for c in cat}}
                if end: v[end]=min(99,a+int(g.integers(15,100)))
                rows.append({ID:k,**v})
        raw[name]=pd.DataFrame(rows,columns=[ID,start,*([end] if end else []),*cat])
    return base,raw
