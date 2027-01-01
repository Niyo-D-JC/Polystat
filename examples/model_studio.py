"""Produce a complete self-contained interactive report on synthetic holdouts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from polystat import (Scorecard,DataDiagnostics,InferenceRegression,RobustSurvivalExperiment,
    SurvivalConfig,StressScenario,WeightedCox,PairwiseRanker,DiscreteHazard,MartingaleForest,
    grouped_permutation,ale,bin_performance,Dashboard,concordance,CoxInference)
from polystat.demo_data import credit_demo,survival_demo
from polystat import visuals as viz
from polystat import static
from polystat import add_market_section, analyze_market
from polystat.demo_data import market_demo

def build(path):
    """Assemble credit scoring, survival analysis and market diagnostics on simulated inputs.

    Parameters
    ----------
    path : str or Path
        Destination file. Use a new name to preserve an earlier report or submission.

    Returns
    -------
    str or Path
        Exported HTML dashboard. Selected static charts are also saved to its sibling preview
        directory.
    """
    X,y,dates=credit_demo(); Xtr,Xte,Xoot=X.iloc[:720],X.iloc[720:960],X.iloc[960:]
    ytr,yte,yoot=y.iloc[:720],y.iloc[720:960],y.iloc[960:]
    credit=Scorecard().fit(Xtr,ytr)
    cv=pd.DataFrame({"Train (apparent)":credit.evaluate(Xtr,ytr),"Test":credit.evaluate(Xte,yte),"OOT":credit.evaluate(Xoot,yoot)}).T
    importance=grouped_permutation(credit.predict,Xoot,yoot,roc_auc_score,repeats=8)
    grade=credit.grade_report(Xoot,yoot)
    # Variante pour examiner le score et ses contributions sur quelques dossiers hors période.
    # print(credit.explain(Xoot.head(5)))
    # print(credit.stability(Xoot))
    score_frame=pd.DataFrame({"grade":credit.grade(Xoot),"event":yoot.to_numpy(),"date":dates[960:]})
    trends=bin_performance(score_frame,"grade","event","date")
    d=DataDiagnostics(Xtr.assign(default=ytr),target="default")
    cols=["debt_ratio","delinquencies","tenure_years"]; inference=InferenceRegression(family="binomial").fit(Xtr[cols],ytr)
    figs={"ROC and precision–recall · OOT":viz.roc_pr_plot(yoot,credit.predict(Xoot)),"Grade calibration · OOT":viz.bin_plot(grade,"grade"),"Permutation importance · OOT":viz.importance_plot(importance),"Coefficient confidence intervals · train":viz.coefficient_plot(inference.coefficients_,odds=True),"Grade event-rate monitoring · OOT":viz.stability_plot(trends,"grade"),"ALE · debt ratio":viz.ale_plot(ale(credit.predict,Xoot,"debt_ratio"),"debt_ratio")}
    studio=Dashboard("Polystat | Model studio","Synthetic demonstrations · reproducible seed 102")
    studio.add("Credit risk","Train: 720 · Test: 240 · OOT: 240. Scorecard trained on train only.",
        {"OOT AUC":f"{cv.loc['OOT','AUC']:.3f}","OOT Gini":f"{cv.loc['OOT','Gini']:.1%}","OOT KS":f"{cv.loc['OOT','KS']:.1%}","OOT Brier":f"{cv.loc['OOT','Brier']:.3f}"},
        charts=figs,tables={"Discrimination and calibration":cv,"Grade detail with Wilson intervals":grade,"Logistic MLE — coefficients":inference.coefficients_,"WOE information value":credit.summary().tables["Coefficients and information value"],"OOT permutation importance":importance,"Score stability (PSI)":credit.stability(Xoot),"OOT additive score contributions":credit.explain(Xoot).head(30)},interactive=cv)
    sx,sy=survival_demo(320); models={"Cox":WeightedCox(),"Pair IPCW":PairwiseRanker(),"Discrete":DiscreteHazard(),"Martingale forest":MartingaleForest(n_estimators=60)}
    scenarios=(StressScenario("Missing block","missing",("measure__marker","measure__baseline"),.22),StressScenario("Measurement shift","marginal",("measure__marker",),scale=.5),StressScenario("Case mix","case_mix",fraction=.25,case_mix_column="patient__age"))
    e=RobustSurvivalExperiment(SurvivalConfig(outer_folds=3,inner_folds=2,stress_repeats=2),models,scenarios).fit(sx.iloc[:240],sy.iloc[:240])
    tab=e.summary().tables["Mean outer-fold C-index"]; boot=e.bootstrap(120,baseline="Cox"); pred=e.predict(sx.iloc[240:]); c=e.evaluate(sx.iloc[240:],sy.iloc[240:])["C-index"]
    inf=CoxInference().fit(sx.iloc[:240][["patient__age","history__episodes","measure__baseline"]],sy.iloc[:240])
    block_imp=grouped_permutation(e.predict,sx.iloc[240:],sy.iloc[240:],concordance,groups={"Patient":["patient__age","patient__treatment"],"History":["history__episodes"],"Measures":["measure__baseline","measure__marker"]},repeats=8)
    figs2={"Stress matrix · outer-fold validation":viz.stress_heatmap(tab),"Patient-paired conditional intervals":viz.survival_bootstrap_plot(boot),"KM risk groups · holdout":viz.km_by_risk(sy.iloc[240:],pred),"Grouped permutation · holdout":viz.importance_plot(block_imp)}
    studio.add("Survival robustness","Nested CV of ensemble selection · stress proxies · independent synthetic holdout.",
        {"Holdout C-index":f"{c:.3f}","Outer CV robust C":f"{tab.loc['ensemble_robust','clean']:.3f}","Outer folds":"3","Bootstrap replicates":"120"},
        charts=figs2,tables={"Outer-fold mean scores":tab,"Paired conditional intervals":boot,"Selected inner recipes":e.choices_,"Cox MLE — coefficients":inf.coefficients_,"Grouped permutation":block_imp},interactive=tab)
    studio.add("Data diagnostics","Training-data exploration and statistical association tests with FDR correction.",
        {"Train rows":len(Xtr),"Features":Xtr.shape[1],"Target event rate":f"{ytr.mean():.1%}"},
        charts={"Missing and invalid values":viz.missingness(d.profile(),top=8)},
        tables=d.summary().tables)
    add_market_section(studio, analyze_market(market_demo(), "Démo synthétique"))
    # Variante à utiliser à la place de la série simulée, sur des séances clôturées uniquement.
    # source = Path(__file__).resolve().parents[1] / "data" / "starter_market.csv"
    # barres = pd.read_csv(source, parse_dates=["date"]).sort_values("date")
    # add_market_section(studio, analyze_market(barres, "Série locale", calendar="sessions"))
    path=studio.export(path)
    # Separate PNG previews to enable visual QA.
    preview=Path(path).parent/"preview"; preview.mkdir(exist_ok=True)
    for name,fig in [("credit_grade",static.bin_plot(grade,"grade")),("credit_roc",static.roc_pr_plot(yoot,credit.predict(Xoot))),("survival_stress",static.stress_heatmap(tab))]:
        fig.savefig(preview/f"{name}.png",dpi=140,bbox_inches="tight")
    plt.close("all")
    return path
if __name__=="__main__":
    print(build(Path(__file__).resolve().parents[1]/"reports"/"Polystat_Model_Studio.html"))
