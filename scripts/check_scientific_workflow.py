"""Generate and execute the scientific review notebook on synthetic cohorts only."""
from pathlib import Path
import os

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]


def build():
    """Create the reproducible development, validation and uncertainty walkthrough.

    Returns
    -------
    nbformat.NotebookNode
        Unexecuted demonstration containing the authored Markdown and Python cells.
    """
    book = nbformat.v4.new_notebook()
    def section(title, text, source):
        """Add a French explanation and code cell with stable identifiers.

        Parameters
        ----------
        title : str
            Displayed title of the study or section.
        text : str
            Explanation of the assumptions and expected interpretation.
        source : str
            Trusted Python example to be evaluated later by the notebook kernel.
        """
        book.cells.extend([nbformat.v4.new_markdown_cell(title+"\n\n"+text),
                           nbformat.v4.new_code_cell(source.strip())])
    section("# De la sélection des variables à la validation indépendante",
        "Les données sont simulées. Les années 2018 à 2021 servent au développement, "
        "2022 à la calibration et 2023 à l’évaluation finale. Les sous-périodes artificielles "
        "servent à illustrer les découpages. Les événements sont supposés connus sans délai dans cet exercice.",
        """
from pathlib import Path
import numpy as np
import pandas as pd
import polystat as ps
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUT = ROOT / "notebooks" / "26_revue_scientifique_outputs"
OUT.mkdir(exist_ok=True, parents=True)
d = ps.credit_risk_demo(3600).assign(id=np.arange(3600))
d["period"] = 4*(d.year-2018) + d.id % 4
d = d.sort_values("period", kind="stable").reset_index(drop=True)
train, cal, test = d[d.year<2022], d[d.year==2022], d[d.year==2023]
features = ["usage","overdue","coverage","segment"]
# Variante pour contrôler la stabilité des variables entre développement et calibration.
# display(ps.covariate_shift(train, cal, columns=features, bins=5))
display(d.groupby("year").default.agg(["size","sum","mean"]))
""")
    section("## 1 · Détecter les fuites et mesurer les signaux",
        "Le champ a1 est une perte connue uniquement après défaut. Le champ montant sera reçu trop tard. "
        "L’analyse compare les variables disponibles et mesure la stabilité des signes sur des blocs de deux périodes.",
        """
x = train[features+["period"]].assign(a1=train.lgd, montant=train.drawn, recu=train.period+1)
screen = ps.StableFeatureSelector(
    time_col="period", availability={"montant":"recu","usage":.99}, costs={"usage":1.5},
    expected_signs={"usage":1,"overdue":1}, max_psi=.5, strength=.01, min_relative_gain=.01,
    bootstrap=30, block_size=2, boruta_rounds=12,
    scenarios=[ps.StressScenario("mesure","marginal",columns=("usage",))],
).fit(x,train.default)
assert screen.audit_.loc[["a1","montant"],"blocked"].all()
display(screen.summary())
display(screen.audit_.loc[features,["iv","mutual_information","boruta","vif","sign_stability","effect_low","effect_high"]])
display(screen.plot())
screen.audit_.to_csv(OUT/"selection.csv")
""")
    section("## 2 · Comparer des stratégies sur les mêmes plis",
        "La sélection est réestimée dans chaque pli. Le nombre de tirages de cet exercice est volontairement réduit. "
        "Le temps mesuré est présenté séparément pour garder une décision reproductible. Les poids sont illustratifs.",
        """
policy = ps.StableFeatureSelector(bootstrap=8, boruta_rounds=0, folds=2, max_psi=1., strength=.01)
study = ps.AutoCompetition("default", features=features, time_col="period", folds=3,
    selector=policy, selection="pareto", repeats=1,
    pareto_weights={"clean":1,"worst":.65,"dispersion":.25,"complexity":.15,"interpretability":.15},
    models={"Taux":DummyClassifier(strategy="prior"),"Logit":LogisticRegression(max_iter=500),
            "Forêt":RandomForestClassifier(n_estimators=50,min_samples_leaf=15,random_state=102)}
).fit(train,deployment=cal[features])
display(study.diagnostics_.to_frame(),study.fold_selection_[["fold","variable","decision","reason"]])
display(study.strategies_,study.plot_frontier())
print(study.decision())
study.strategies_.to_csv(OUT/"pareto.csv")
""")
    section("## 3 · Contrôler un modèle externe figé",
        "Le modèle externe est une régression logistique ajustée une seule fois sur le développement. "
        "Deux variantes déjà ajustées mesurent la sensibilité à la régularisation. Le rapprochement "
        "porte sur une copie de scores volontairement réordonnée. Un score est modifié pour tester l’alerte.",
        """
cols = ["usage","overdue","coverage"]
external = LogisticRegression().fit(train[cols],train.default)
alternatives = {f"C={v}":LogisticRegression(C=v).fit(train[cols],train.default) for v in (.01,10.)}
other = test[["id"]].assign(score=external.predict_proba(test[cols])[:,1]).iloc[::-1].copy()
other.iloc[0,1] *= .98
review = ps.IndependentValidation(parameter="pd",observed="default",predicted="score",
    period="period",segment="segment",features=cols,thresholds={"max_bias":.02})
result = review.run(test,model=external,reference=cal,n_resamples=40,
    design={"purpose":"PD synthétique","method":"Logit","assumptions":"Log-cotes linéaires",
            "limitations":"Exercice sur données simulées"},
    id_col="id",implementations={"Copie":other},protected=["segment"],decision_threshold=.12,
    variants=alternatives,benchmarks={"Compétition":pd.Series(study.predict(test),index=test.index)},
    scenarios=[ps.StressScenario("Choc","marginal",columns=("usage",))],max_break=.04,
    actions={"Écart · Copie":{"owner":"Équipe de validation","disposition":"en analyse"}})
assert result.tables["Réconciliation"].mismatches.sum()==1
display(result.tables["Incertitude"],result.tables["Écarts entre populations"],result.findings())
display(result.tables["Plan de remédiation"])
""")
    section("## 4 · Examiner la stabilité des seuils et du WoE",
        "Les intervalles des coupures sont conditionnels au nombre de seuils. Le WoE est évalué sur des valeurs "
        "d’ancrage communes. La colonne valid indique le nombre de tirages exploitables.",
        """
bins = ps.binning_uncertainty(ps.Discretizer(max_bins=4),train[["usage","overdue"]],train.default,
                              n_resamples=30,periods=train.period,block_size=2)
display(bins.summary)
bins.summary.to_csv(OUT/"intervals.csv")
""")
    section("## 5 · Propager l’incertitude jusqu’à la perte du portefeuille",
        "Chaque réplication réestime les composantes sur le même tirage. Le multiplicateur de sévérité "
        "est une hypothèse illustrative. La colonne estimate décrit le portefeuille initial.",
        """
portfolio = ps.CreditRiskModel(cols,default_col="default",lgd_col="lgd",ead_col="ead",
    lgd_model=ps.LGDModel("ridge"),ead_model=ps.EADModel("ridge"))
draws = pd.DataFrame({"factor":np.random.default_rng(102).uniform(.9,1.1,20)})
risk = ps.credit_uncertainty(portfolio,train,test,n_resamples=20,periods=train.period,block_size=2,
    scenario_draws=draws,scenario=lambda book,param:book.assign(lgd=book.lgd*param.factor))
display(risk.summary)
risk.samples.to_csv(OUT/"portfolio_draws.csv",index=False)
""")
    section("## 6 · Combiner les imputations et examiner la distribution prédictive",
        "L’imputation est appliquée à une mesure numérique masquée artificiellement. "
        "L’estimation combinée concerne la moyenne de cette mesure. Les régressions suivantes "
        "portent séparément sur les pertes observées après défaut.",
        """
incomplete = train[cols].copy()
incomplete.loc[incomplete.index%6==0,"usage"] = np.nan
completed = ps.MultipleImputer(m=5,iterations=4).fit_transform(incomplete)
display(ps.pool_imputations([v.usage.mean() for v in completed],
                             [v.usage.var()/len(v) for v in completed]))
a,b = train.dropna(subset=["lgd"]), test.dropna(subset=["lgd"])
bayes = ps.BayesianRegression().fit(a[cols],a.lgd)
quantiles = ps.QuantileRegression().fit(a[cols],a.lgd)
display(bayes.interval(b[cols]).head(),quantiles.predict_quantiles(b[cols]).head())
""")
    section("## 7 · Calibrer des ensembles de prédiction et suivre les erreurs",
        "Le premier calcul conditionne la couverture sur des segments fixés en amont. Le second actualise "
        "le rayon à réception d’un résultat mature. Les observations sont ici révélées une par une.",
        """
pc = external.predict_proba(cal[cols])[:,1]
pt = external.predict_proba(test[cols])[:,1]
cond = ps.ConditionalConformal("binary").fit(cal.default,pc,cal.segment)
sets = cond.predict(pd.Series(pt,index=test.index),test.segment)
display(sets.groupby(test.segment)[["include_0","include_1","radius"]].mean())
display(cond.evaluate(test.default,pt,test.segment))
adaptive = ps.AdaptiveConformal("binary").fit(cal.default,pc)
for y,p in zip(test.default,pt):
    issued = adaptive.predict([p]).iloc[0]
    adaptive.update(y,p,radius=issued.radius)
print("Couverture séquentielle observée",1-pd.DataFrame(adaptive.history_).miss.mean())
""")
    section("## 8 · Exporter le dossier de revue",
        "Les résultats détaillés et les visualisations sont consultables hors connexion. "
        "Toute modification guidée par la validation finale exige une nouvelle période indépendante.",
        """
report = ps.RiskReport.from_validation(result,title="Polystat | Revue scientifique sur cohortes simulées")
report.add_competition(study,evaluation=test)
report.add("Sélection","Les champs futurs sont exclus avant estimation.",
    tables={"Décisions":screen.summary(),"Critères":screen.audit_,"Dépendances":screen.pairs_},
    charts={"Effets conditionnels":screen.plot()},display=screen.summary().reset_index().iloc[:,[0,1,2,4,5,6]])
report.add("Incertitude","Les intervalles décrivent les hypothèses simulées et la variabilité de réestimation.",
    tables={"Portefeuille":risk.summary,"Partitions":bins.summary.reset_index()},
    display=risk.summary.reset_index()[["index","estimate","lower","upper","valid"]])
report.export(ROOT / "reports" / "Polystat_Revue_Scientifique.html")
print("Rapport et tableaux enregistrés.")
""")
    for idx,cell in enumerate(book.cells):
        cell.id = f"review-{idx:02d}"
    return book


def main():
    """Execute every cell in an isolated kernel, validate and save the rendered notebook."""
    os.environ["PYTHONPATH"] = str(ROOT/"src")+os.pathsep+os.getenv("PYTHONPATH","")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    path = ROOT/"notebooks"/"26_revue_scientifique.ipynb"
    book = build()
    (ROOT/"reports").mkdir(exist_ok=True)
    NotebookClient(book,timeout=420,kernel_name="python3",record_timing=False,
                   resources={"metadata":{"path":str(path.parent)}}).execute()
    nbformat.validate(book)
    path.write_text(nbformat.writes(book)+"\n",encoding="utf-8",newline="\n")
    log = ROOT/"notebook-results.txt"
    previous = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    lines = [line for line in previous if not line.startswith("PASS 26_")]
    lines.append(f"PASS {path.name} ({len(book.cells)} cells, 3600 synthetic observations)")
    log.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    print("PASS",path.name,len(book.cells))


if __name__=="__main__":
    main()
