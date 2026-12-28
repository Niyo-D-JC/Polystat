"""Generate and execute compact notebooks, with portable recorded outputs."""
from pathlib import Path
import json,io,contextlib,sys
from plotly.graph_objects import Figure
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
def md(s): return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}
def code(s): return {"cell_type":"code","metadata":{},"source":s.splitlines(keepends=True),"execution_count":None,"outputs":[]}
BOOT="""from pathlib import Path
import sys
ROOT = Path.cwd()
if not (ROOT/'src'/'polystat').exists(): ROOT=ROOT.parent
sys.path.insert(0,str(ROOT/'src'))
from polystat import DEFAULT_RANDOM_STATE
print('Seed:',DEFAULT_RANDOM_STATE)"""
def create(name,title,description,cells):
    doc={"cells":[md("# "+title+"\n\n"+description),code(BOOT)],"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10"}},"nbformat":4,"nbformat_minor":4}
    for prompt,source in cells: doc["cells"] += [md(prompt),code(source)]
    path=ROOT/"notebooks"/name
    figures=[]
    namespace={"__name__":"__main__","display":figures.append}; n=0
    for cell in doc["cells"]:
        if cell["cell_type"]!="code": continue
        n+=1; out=io.StringIO()
        with contextlib.redirect_stdout(out): exec(compile("".join(cell["source"]),f"{name}:{n}","exec"),namespace)
        outputs=[]
        if out.getvalue(): outputs.append({"output_type":"stream","name":"stdout","text":out.getvalue().splitlines(keepends=True)})
        for fig in figures:
            if not isinstance(fig, Figure): raise TypeError("Expected a Plotly figure")
            outputs.append({"output_type":"display_data","data":{"application/vnd.plotly.v1+json":json.loads(fig.to_json()),"text/plain":[fig.layout.title.text]},"metadata":{}})
        figures.clear()
        cell["execution_count"]=n; cell["outputs"]=outputs
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding="utf-8"); print(f"PASS {name} ({n} cells)")
create("09_credit_scorecard.ipynb","Scoring credit en quelques appels","Données entièrement synthétiques. ChiMerge, WOE, score PDO et grades appris uniquement sur train. Test et OOT séparés.",[
("## 1. Partitions, ajustement et validation", """from polystat import DataPartitions,Scorecard
import pandas as pd
split=DataPartitions.from_csv(ROOT/'data/credit_train.csv',ROOT/'data/credit_test.csv',ROOT/'data/credit_oot.csv',target='default',id_cols=('id',),time_col='date')
card=Scorecard().fit_split(split)
print(card.summary())
print(pd.DataFrame({r:card.evaluate_split(r) for r in ('train','test','oot')}))"""),
("## 2. Grade, stabilité et explication locale", """from polystat import visuals as viz
X,y=split.xy('oot')
grade=card.grade_report(X,y)
print(grade.to_string(index=False))
print(card.stability(X))
print(card.explain(X).head(3).to_string(index=False))
display(viz.bin_plot(grade,'grade'))"""),
("## 3. MDA réelle sur OOT", """from polystat import grouped_permutation,ale
from sklearn.metrics import roc_auc_score
importance=grouped_permutation(card.predict,X,y,roc_auc_score,repeats=5)
print(importance)
display(viz.importance_plot(importance))
display(viz.ale_plot(ale(card.predict,X,'debt_ratio'),'debt_ratio'))""")])
create("10_robust_survival_competition.ipynb","Compétition survie robuste","Validation externe imbriquée et sélection de recettes sur validation interne. Données synthétiques, aucune utilisation de labels externes.",[
("## 1. Modèles et stress configurables", """from polystat import *
import pandas as pd
split=DataPartitions.from_csv(ROOT/'data/survival_train.csv',ROOT/'data/survival_test.csv',target=('duration','event'),id_cols=('id',))
models={'Cox':WeightedCox(),'Pair IPCW':PairwiseRanker(),'Discrete':DiscreteHazard(),'Martingale':MartingaleForest(n_estimators=60)}
stress=(StressScenario('missing','missing',('measure__marker',)),StressScenario('marginal','marginal',('measure__marker',)),StressScenario('case_mix','case_mix',case_mix_column='patient__age'))
exp=RobustSurvivalExperiment(SurvivalConfig(outer_folds=3,inner_folds=2,stress_repeats=1),models,stress).fit_split(split)
print(exp.summary())
print('Test:',exp.evaluate(role='test'))"""),
("## 2. Incertitude et robustesse", """from polystat import visuals as viz
boot=exp.bootstrap(80,baseline='Cox')
print(boot)
display(viz.survival_bootstrap_plot(boot))
display(viz.stress_heatmap(exp.summary().tables['Mean outer-fold C-index']))"""),
("## 3. Courbes descriptives sur holdout", """X,y=split.xy('test')
display(viz.km_by_risk(y,exp.predict(X)))""")])
create("11_statistical_outputs.ipynb","Sorties statistiques et diagnostics","R-like : estimations, erreurs standards, statistiques de test, p-values, intervalles, AIC/BIC, résidus. Modèles non pénalisés pour l'inférence.",[
("## 1. Audit et sélection statistique", """import pandas as pd
from polystat import DataDiagnostics,InferenceRegression,CoxInference
train=pd.read_csv(ROOT/'data/credit_train.csv').drop(columns=['id','date'])
diagnostics=DataDiagnostics(train,'default')
print(diagnostics.summary())"""),
("## 2. Logistique et Cox non pénalisés", """cols=['debt_ratio','delinquencies','tenure_years']
logit=InferenceRegression(family='binomial').fit(train[cols],train.default)
print(logit.summary())
from polystat import visuals as viz
display(viz.coefficient_plot(logit.coefficients_,odds=True))
surv=pd.read_csv(ROOT/'data/survival_train.csv')
cox=CoxInference().fit(surv[['patient__age','history__episodes','measure__baseline']],surv[['duration','event']])
print(cox.summary())"""),
("## 3. Longitudinal as-of", """from polystat import longitudinal_features
entities=pd.read_csv(ROOT/'data/entities.csv')
visits=pd.read_csv(ROOT/'data/visits.csv')
z=longitudinal_features(visits,entities,'id','day',['value'],anchor='landmark',baseline_window=(-100,-85),late_window=(-43,0),baseline_reference=-99)
print(z.head().round(3).to_string())""")])
create("12_novartis_short.ipynb","Novartis PFS — notebook court","Préréglage isolé. Le mode démo exécute la procédure sur des patients artificiels. Les vraies données Kaggle ne sont pas incluses. Aucun score de compétition réel.",[
("## 1. Fixture synthétique et modèle complet", """from polystat.presets import NovartisCompetition,synthetic_novartis
from polystat import SurvivalConfig
train,history=synthetic_novartis(90)
test,test_history=synthetic_novartis(14,test=True,random_state=103)
model=NovartisCompetition(SurvivalConfig(outer_folds=2,inner_folds=2,stress_repeats=1)).fit(train,history)
print(model.summary())
print(model.predict(test,test_history).head())"""),
("## 2. Utilisation Kaggle réelle (à activer avec vos fichiers)", """# root = Path('/kaggle/input/<dataset>')
# model = NovartisCompetition(include_kernel=False,include_boost=False).fit_directory(root)
# print(model.summary())
# model.submit(root,'/kaggle/working/submission.csv')
print('Activate only when the real dataset is attached in your own environment.')""")])
create("13_marches.ipynb", "Marchés et prévisions",
       "Cours artificiels. Orientations purement statistiques, sans conseil en investissement.", [
("## 1. Bougies, volumes et indicateurs", """import polystat as ps
from polystat.demo_data import market_demo
data = market_demo()
result = ps.analyze_market(data, "Démo synthétique")
print(result.disclaimer)
print(*result.observations, sep="\\n")
display(ps.market_plot(data))"""),
("## 2. Scénarios et incertitude sur trois horizons", """print(result.forecasts.to_string(index=False))
display(ps.forecast_plot(result))"""),
("## 3. Comparaison chronologique et formes des bougies", """print(result.backtest.round(4).to_string(index=False))
print(result.patterns.to_string(index=False))"""),
("## 4. Données externes facultatives", """# snapshot = ps.fetch_market("BTC/EUR", interval=15)
# print(snapshot.analysis)
# display(ps.market_plot(snapshot.chart))
# ps.market_dashboard(snapshot, "instantane.html")
# ps.serve_market("BTC/EUR")  # bloque le noyau jusqu’à interruption""")])
