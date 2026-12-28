"""Local Kaggle example. All column names, code lists and study rules live here."""
from pathlib import Path

import numpy as np
import pandas as pd

import polystat as ps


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


def _table(raw, name, columns, strict):
    if name not in raw:
        if strict:
            raise FileNotFoundError(f"Missing expected table {name}")
        return pd.DataFrame(columns=[ID, *columns])
    tab = raw[name]
    missing = set(columns).difference(tab)
    if ID not in tab or (strict and missing):
        raise ValueError(f"{name}: expected {ID} and columns {columns}.")
    return tab.reindex(columns=[ID, *columns]).copy()


def _prepare(base, raw, sparse, landmark, strict):
    # Interpret masked nominal codes only in this example.
    b = base.copy()
    nominal = {"ETHNIC", "MENOSTAT", "META", "LOC", "AEACNRIB",
               *[f"RECSTATUS{k}" for k in range(1, 4)]}
    for c in BASELINE:
        v = _num(base, c)
        if c == "HISTGRAD":
            v = v.replace(99, np.nan)
        b[c] = v.astype("string") if c in nominal else v
    b["dx_days"] = (-b["STAGEINITDAY"]).clip(lower=0)
    b["dx_log"] = np.log1p(b["dx_days"])
    for c in [*TOTALS, *sparse]:
        b[c] = _num(base, c)
    if sparse:
        operations = [{"kind": "structural_zero", "name": "A__" + c, "a": c, "b": total}
                      for c, total in sparse.items()]
        b = ps.FeatureRecipe(operations).transform(b)

    tables = {}
    for name, (start, end, codes) in HISTORY.items():
        tab = _table(raw, name, [start, *([end] if end else []), *codes], strict)
        for c in codes:
            v = pd.to_numeric(tab[c], errors="coerce")
            tab[c] = v.where(v.mod(1).eq(0)).astype("Int64").astype("string")
        tables[name] = tab

    for name, (day, values) in VISITS.items():
        tab = _table(raw, name, [day, *values], strict)
        # A future height must never influence the earlier derived measurements.
        tab = ps.as_of(tab, base, ID, day, anchor=landmark)
        for c in values:
            tab[c] = _num(tab, c)
        if name == "VS":
            h = tab.groupby(ID)["HEIGHT"].transform("median").where(lambda x: x > 0)
            tab["BMI"] = ps.safe_ratio(tab.WEIGHT, (h / 100) ** 2)
            tab["BSA"] = np.sqrt((h * tab.WEIGHT).where(lambda x: x >= 0) / 3600)
            tab["PULSE_PRESSURE"] = tab.SYSBP - tab.DIABP
            tab["MAP"] = tab.DIABP + tab.PULSE_PRESSURE / 3
            tab["HR_SYS_RATIO"] = ps.safe_ratio(tab.HRTRATE, tab.SYSBP)
        elif name == "ECG":
            rr = tab.RRINTERV.where(tab.RRINTERV > 0) / 1000
            rr = rr.fillna(60 / tab.EGHEARTRAT.where(tab.EGHEARTRAT > 0))
            tab["QTCF"] = tab.QTCFTIME.fillna(tab.QTINTERV / rr.pow(1/3))
            tab["RR"] = rr * 1000
        tables[name] = tab
    return b, tables


def _builder(sparse, landmark):
    baseline = {"B__" + c: c for c in [*BASELINE, "dx_days", "dx_log"]}
    baseline.update({"A__" + c: c for c in TOTALS})
    baseline.update({"A__" + c: "A__" + c for c in sparse})
    histories = {
        f"H__{name}_{c}": dict(table=name, start_col=start, end_col=end,
                                category_col=c, taus=(180, 365, 1095, 1825), levels=LEVELS[c])
        for name, (start, end, codes) in HISTORY.items() for c in codes
    }
    extra = {"VS": ["BMI", "BSA", "PULSE_PRESSURE", "MAP", "HR_SYS_RATIO"],
             "ECG": ["QTCF", "RR"]}
    bounds = {"ECOG": (0, 4), "WEIGHT": (1, 400), "BMI": (5, 100),
              "HRTRATE": (1, 300), "EGHEARTRAT": (1, 300), "SYSBP": (1, 350),
              "DIABP": (1, 250), **{f"SCORE{k}": (0, 100) for k in range(1, 6)}}
    measurements = {}
    for name, (day, original) in VISITS.items():
        values = [*original, *extra.get(name, [])]
        measurements[f"V__{name}"] = dict(
            table=name, time_col=day, values=values,
            baseline_window=(-landmark-30, -landmark+14), late_window=(56-landmark, 0),
            baseline_reference=-landmark, bounds={k: bounds[k] for k in values if k in bounds},
        )
    sites = [f"B__METALOC{k}" for k in range(1, 7)]
    ecog = "V__ECOG__ECOG__baseline"
    recipe = ps.FeatureRecipe([
        *[dict(kind="recency", name=f"B__dx_recency_{tau}", a="B__dx_days", tau=tau)
          for tau in (365, 1095, 1825)],
        dict(kind="difference", name="B__stage_change", a="B__STAGEBSL", b="B__STAGEINIT"),
        dict(kind="sum", name="B__met_sites", columns=sites),
        dict(kind="count_known", name="B__met_known", columns=sites),
        dict(kind="product", name="B__grade_x_sites", a="B__HISTGRAD", b="B__met_sites"),
        dict(kind="product", name="B__met_x_ecog", a="B__met_sites", b=ecog),
        dict(kind="product", name="B__grade_x_ecog", a="B__HISTGRAD", b=ecog),
    ])
    return ps.LandmarkFeatures(
        ID, anchor=landmark, time_col="PROGRESSDAY", event_col="PROGRESS",
        domain_col="STUDYTYPE", baseline=baseline, histories=histories,
        measurements=measurements, recipe=recipe,
    )


def _views(X):
    # Reserve schedule and availability indicators for the wide model.
    compact = {"baseline", "late", "delta", "slope", "median"}
    return X.rename(columns={c: "W" + c[1:] for c in X
                             if c.startswith("V__") and c.rsplit("__", 1)[-1] not in compact})


class NovartisCompetition:
    """Example configuration for one competition, using only the public API."""

    def __init__(self, config=None, landmark=99., include_kernel=False,
                 include_boost=False, strict_schema=True):
        self.config = config or ps.SurvivalConfig()
        self.landmark = landmark
        self.include_kernel = include_kernel
        self.include_boost = include_boost
        self.strict_schema = strict_schema

    def fit(self, base, raw):
        if "STUDYTYPE" not in base or not base.STUDYTYPE.isin([2]).all():
            raise ValueError("Expected the labeled registry training domain.")
        self.sparse_ = {c: total for prefix, total in SPARSE.items()
                        for c in sorted(base) if c.startswith(prefix)}
        self.builder_ = _builder(self.sparse_, self.landmark)
        prepared = _prepare(base, raw, self.sparse_, self.landmark, self.strict_schema)
        X = self.X_ = _views(self.builder_.fit_transform(*prepared))
        y = self.builder_.target(base)

        excluded = {"B__ETHNIC", "B__AEACNRIB", "B__met_known"}
        common = [c for c in X if c.startswith(("B__", "H__", "V__")) and c not in excluded]
        history = [c for c in common if c.startswith(("B__", "H__"))]
        seed = self.config.random_state
        models = {
            "cox_history": ps.WeightedCox(columns=history, alpha=.65),
            "cox_common": ps.WeightedCox(columns=common, alpha=.65),
            "cox_wide": ps.WeightedCox(alpha=1.3),
            "pair_ipcw": ps.PairwiseRanker(columns=common, random_state=seed),
            "discrete": ps.DiscreteHazard(columns=common, random_state=seed),
            "martingale": ps.MartingaleForest(columns=common, n_estimators=80, random_state=seed),
            "stable": ps.StableCox(columns=common, repeats=5, random_state=seed),
        }
        if self.include_kernel:
            models["mkl"] = ps.KernelRanker(columns=common, weights={"B": .34, "H": .40, "V": .26},
                                            random_state=seed)
        if self.include_boost:
            models["xgb_cox"] = ps.BoostedSurvival("xgboost_cox", columns=common, random_state=seed)
            models["cat_aft"] = ps.BoostedSurvival("catboost_aft", columns=common, random_state=seed)

        prefixes = ("V__QS", "W__QS", "V__ECG", "W__ECG", "V__ECOG", "W__ECOG")
        measurements = tuple(c for c in X if c.startswith(prefixes) or c.endswith("_x_ecog"))
        timing = tuple(c for c in X if c.startswith("W__") or c.endswith(("__late", "__delta", "__slope")))
        scenarios = [
            ps.StressScenario("missing", "missing", measurements, .24),
            ps.StressScenario("timing", "missing", timing, .30),
            ps.StressScenario("history", "missing", tuple(c for c in X if c.startswith("H__")), .18),
            ps.StressScenario("case_mix", "case_mix", fraction=.3,
                              case_mix_column="V__ECOG__ECOG__baseline", higher_probability=False),
        ]
        self.experiment_ = ps.RobustSurvivalExperiment(
            self.config, models, scenarios,
            profile_models={"robust": [n for n in models if n != "cox_wide"]},
        ).fit(X, y)
        return self

    def fit_directory(self, root):
        self.root_ = Path(root)
        return self.fit(*read_split(root, "train"))

    def predict(self, base, raw, template=None):
        prepared = _prepare(base, raw, self.sparse_, self.landmark, self.strict_schema)
        X = _views(self.builder_.transform(*prepared, require_new_ids=True))
        scores = self.experiment_.predict_by_domain(
            X, self.builder_.domains(base), {1: "robust", 2: "clean"}, rank_within=True,
        )
        return ps.prediction_frame(X.index, scores, id_col=ID, prediction_col="prediction",
                                   template=template)

    def submit(self, root=None, path="submission.csv"):
        root = Path(root) if root is not None else self.root_
        sample = pd.read_csv(root / "sample_submission.csv", dtype={ID: str})
        out = self.predict(*read_split(root, "test"), template=sample)
        out.to_csv(path, index=False)
        return out

    def summary(self):
        return self.experiment_.summary()


def synthetic_novartis(n=80,test=False,random_state=ps.DEFAULT_RANDOM_STATE):
    """Smoke fixture using only schema and synthetic random values, not real patient data."""
    g=np.random.default_rng(random_state); ids=[f"{'T' if test else 'R'}{i:05d}" for i in range(n)]; latent=g.normal(size=n)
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
