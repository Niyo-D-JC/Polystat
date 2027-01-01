"""Generate and execute compact notebooks, with portable recorded outputs."""
from pathlib import Path
import json,io,contextlib,sys
from plotly.graph_objects import Figure
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
def md(s):
    """Format the explanatory text as a Markdown notebook cell.

    Parameters
    ----------
    s : str
        Cell source as a single string with its original line breaks.

    Returns
    -------
    dict
        Cell record containing the source as an ordered list of lines.
    """
    return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}
def code(s):
    """Prepare a Python cell with no prior execution count or outputs.

    Parameters
    ----------
    s : str
        Cell source as a single string with its original line breaks.

    Returns
    -------
    dict
        Cell record containing the source as an ordered list of lines.
    """
    return {"cell_type":"code","metadata":{},"source":s.splitlines(keepends=True),"execution_count":None,"outputs":[]}
BOOT="""from pathlib import Path
import sys
ROOT = Path.cwd()
if not (ROOT/'src'/'polystat').exists(): ROOT=ROOT.parent
sys.path.insert(0,str(ROOT/'src'))
from polystat import DEFAULT_RANDOM_STATE
print('Seed:',DEFAULT_RANDOM_STATE)"""
def create(name,title,description,cells):
    """Execute the authored demonstration in one shared namespace and save its notebook.

    Parameters
    ----------
    name : str
        Output filename including its extension.
    title : str
        Displayed title of the study or section.
    description : str
        Introduction displayed below the notebook title.
    cells : sequence
        Ordered pairs of Markdown instructions and executable Python source. Only supply trusted
        examples.
    """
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
# Variante Excel avec trois feuilles déjà séparées dans le temps.
# feuilles = pd.read_excel(ROOT / "data/credit.xlsx", sheet_name=["train", "test", "oot"],
#                         dtype={"id": "string"}, parse_dates=["date"], engine="openpyxl")
# split = DataPartitions(**feuilles, target="default", id_cols=("id",), time_col="date")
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
# Variante Parquet. Conserver la durée et l’indicateur de censure séparés.
# train = pd.read_parquet(ROOT / "data/survie_train.parquet")
# test = pd.read_parquet(ROOT / "data/survie_test.parquet")
# split = DataPartitions(train, test, target=("duration", "event"), id_cols=("id",))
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
# Variante CSV français avec décimales à virgule.
# train = pd.read_csv(ROOT / "data/credit_fr.csv", sep=";", decimal=",", encoding="utf-8-sig")
# train = train.drop(columns=["id", "date"])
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
("## 3. Mesures par entité et date de coupure", """import polystat as ps
entities=pd.read_csv(ROOT/'data/entities.csv')
visits=pd.read_csv(ROOT/'data/visits.csv')
features = ps.LandmarkFeatures(
    id_col='id', anchor='landmark',
    measurements={'capteur': dict(table='visits', time_col='day', values={'signal': 'value'},
                                  baseline_window=(-100, -85), late_window=(-43, 0), baseline_reference=-99)}
)
z = features.fit_transform(entities, {'visits': visits})
print(z.head().round(3).to_string())""")])
create("12_novartis_short.ipynb","Novartis PFS - exemple de compétition","Le fichier local `examples/novartis.py` décrit les colonnes, les codes et les règles de la compétition. Il utilise l’API publique de Polystat. Cet exemple repose sur des données synthétiques.",[
("## 1. Tester Polystat sur des données synthétiques", """sys.path.insert(0, str(ROOT / 'examples'))
from novartis import NovartisCompetition, synthetic_novartis
from polystat import SurvivalConfig
train,history=synthetic_novartis(90)
test,test_history=synthetic_novartis(14,test=True,random_state=103)
# Variante avec les tables locales de la compétition et leurs historiques.
# from novartis import read_split
# train, history = read_split(ROOT / "data/competition", "train")
# test, test_history = read_split(ROOT / "data/competition", "test")
model=NovartisCompetition(SurvivalConfig(outer_folds=2,inner_folds=2,stress_repeats=1)).fit(train,history)
print(model.summary())
predictions = model.predict(test, test_history)
assert predictions.shape == (len(test), 2)
assert predictions.prediction.between(0, 1).all()
print(predictions.head())"""),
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
# Variante hors ligne avec le CSV fourni. Une seule série de séances clôturées, en ordre chronologique.
# import pandas as pd
# data = pd.read_csv(ROOT / "data/starter_market.csv", parse_dates=["date"]).sort_values("date")
# Variante Excel avec les mêmes colonnes date, open, high, low, close et volume.
# import pandas as pd
# data = pd.read_excel(ROOT / "data/marche.xlsx", sheet_name="Cours", parse_dates=["date"]).sort_values("date")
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
create("14_pricing.ipynb", "Pricing des options et des produits de taux",
       "Marché synthétique. Les taux sont en décimales et les durées en années. Ces valorisations dépendent des hypothèses des modèles.", [
("## 1. Options européennes et américaines", """import numpy as np
import polystat as ps
args = (100., 100., 1., .03, .20)  # S, K, T, r, sigma
print(ps.greeks(*args, option_type="put", q=.01))
print("Put américain", ps.binomial_price(*args, option_type="put", q=.01, american=True))
print("Butterfly", ps.butterfly_spread(100, 90, 100, 110, 1, .03, .20))
display(ps.option_plot(np.linspace(60, 140, 161), 100, 1, .03, .20, "put", q=.01))"""),
("## 2. Cotations, volatilité implicite et interpolation", """quotes = ps.option_demo()
# Variante locale avec les colonnes S, K, T, C et P. T est en années.
# import pandas as pd
# quotes = pd.read_excel(ROOT / "data/cotations.xlsx", sheet_name="Options")
# Avec l'option yahoo, remplacer la ligne précédente par
# quotes = ps.option_chain("AAPL", max_expiries=3)
table = ps.Pricing(data=quotes).calculate_greeks(r=.03)
print(table.iv_status.value_counts())
print(table[["K","T","IV","option_type","Delta","Rho"]].head())
surface = ps.VolatilitySurface(table)
print("Prix et volatilité", surface.price(100, 102, .75, .03))
display(ps.volatility_plot(table))"""),
("## 3. Simulation et réduction de variance", """for control in (False, True):
    estimate = ps.monte_carlo(*args, product="asian", window=.5, control_variate=control)
    print(estimate)
print(ps.monte_carlo(*args, product="barrier", barrier=120, barrier_type="up-and-out"))
print(ps.finite_greeks(ps.monte_carlo, *args, product="asian", window=.5, control_variate=True))"""),
("## 4. Taux zéro-coupon, obligations et swaps", """times = [.25, .5, 1, 2, 3, 5, 7, 10]
rates = [.025, .026, .027, .029, .03, .032, .033, .034]
curve = ps.ZeroCurve(times, rates, method="nelson_siegel")
print(curve.bond_cashflows(5, .04, interval=.5))
print(curve.bond_metrics(5, .04, interval=.5))
print("FRA", curve.forward_rate(1, 1.5))
k = curve.swap_rate(5, interval=.5)
print("Taux fixe et valeur initiale", k, curve.swap_value(k, 5))
display(ps.curve_plot(curve))""")])
create("15_asset_management.ipynb", "Allocation et réplication d’indice",
       "Exemples synthétiques à visée statistique. Les résultats ne constituent pas des conseils en investissement.", [
("## 1. Prix synchronisés et estimation", """import polystat as ps
import pandas as pd
prices, benchmark = ps.portfolio_demo()
# Variante CSV avec une colonne de prix par actif et une série d’indice aux mêmes dates.
# cours = pd.read_csv(ROOT / "data/portefeuille.csv", index_col="date", parse_dates=["date"]).sort_index()
# benchmark = cours.pop("indice")
# prices = cours
portfolio = ps.Portfolio.from_prices(prices, covariance="ledoit_wolf")
print(portfolio.mu)
print(portfolio.cov)"""),
("## 2. Comparer les allocations statiques", """methods = ["min_variance", "max_sharpe", "risk_parity", "min_cvar"]
allocations = {m:portfolio.optimize(m, risk_free=.01) for m in methods}
for name, allocation in allocations.items():
    print(name, ps.historical_risk(portfolio.returns @ allocation.weights))
print(pd.DataFrame({m:a.weights for m,a in allocations.items()}))
display(ps.frontier_plot(portfolio.efficient_frontier(25), allocations))"""),
("## 3. Réplication chronologique avec coûts", """result = ps.backtest_replication(prices, benchmark, freq="week", lookback=52,
                                 rebalance="month", max_assets=3, cost_bps=5)
print(result.summary)
print(result.trades.head())
print(result.weights.tail())
display(ps.backtest_plot(result))"""),
("## 4. Comparer à une règle de gestion", """equal = ps.backtest_portfolio(prices, benchmark, method="equal", lookback=52, cost_bps=5)
print(pd.DataFrame({"Réplication":result.summary, "Équipondéré":equal.summary}))
print(result.disclaimer)""")])

create("16_credit_risk.ipynb", "Risque de crédit à 12 mois",
       "Cohortes synthétiques. Les modèles et les marges illustrent une analyse statistique. Aucune validation réglementaire.", [
("## 1. Estimer les paramètres sur des périodes distinctes", """import pandas as pd
import polystat as ps
data = ps.credit_risk_demo()
# Variante Parquet avec les mêmes champs, dont year, default, lgd, ead, drawn et limit.
# data = ps.scan(ROOT / "data/risque.parquet").filter(ps.col("year") <= 2023).collect()
train = data[data.year < 2022]
cal = data[data.year == 2022]
test = data[data.year == 2023]
features = {"pd": ["segment", "usage", "overdue"],
            "lgd": ["coverage", "overdue"], "ccf": ["usage", "overdue"]}
model = ps.CreditRiskModel(
    features, default_col="default", lgd_col="lgd", ead_col="ead",
    drawn_col="drawn", limit_col="limit",
    lgd_model=ps.LGDModel("fractional"), ccf_model=ps.CCFModel("fractional"),
).fit(train).calibrate_pd(cal)
pred = model.predict(test)
errors = model.evaluate(test)
print(model.counts_)
print(errors.round(4).to_string())
print(pred.head())"""),
("## 2. Contrôler la calibration et la perte attendue", """grades = pd.cut(pred.pd, [0, .04, .07, .12, .20, 1], include_lowest=True,
                labels=["A", "B", "C", "D", "E"])
display(ps.pd_calibration_plot(grades, test.default, pred.pd))
display(ps.credit_loss_plot(pred.pd, pred.lgd, pred.ead))"""),
("## 3. Calculer une LGD à partir des recouvrements actualisés", """dossiers = pd.DataFrame({"ref": [1], "jour": ["2021-01-01"], "encours": [1000.]})
flux = pd.DataFrame({"ref": [1, 1], "date": ["2021-01-01", "2022-01-01"],
                     "recu": [100., 550.], "frais": [10., 0.]})
print(ps.workout_lgd(dossiers, flux, id_col="ref", default_date_col="jour",
                     ead_col="encours", date_col="date", recovery_col="recu",
                     cost_col="frais", discount_rate=.10))
defo = cal[cal.default.eq(1)]
ccf = ps.realized_ccf(defo.drawn, defo.limit, defo.ead)
print(ccf.describe())"""),
("## 4. Décomposer les marges. A et B sont des hypothèses fictives.", """margins = ps.margin_of_conservatism(
    cal.default, parameter="pd", segments=cal.segment,
    category_a=.001, category_b=.002, confidence=.95,
)
assert margins.status.eq("ok").all()
adjusted = model.predict(test, margins={"pd": test.segment.map(margins.moc_total)})
print(margins.to_string())
print("Perte de base et scénario avec marge de PD", pred.el.sum(), adjusted.el.sum())
display(ps.moc_plot(margins))
for name, values in [("lgd", defo.lgd), ("ccf", ccf), ("ead", defo.ead)]:
    print(ps.margin_of_conservatism(values, parameter=name).to_string())"""),
("## 5. Comparer à une estimation directe de l’exposition", """direct = ps.EADModel("ridge")
cols = ["drawn", "limit", "usage", "overdue"]
observed = train[train.default.eq(1)]
holdout = test[test.default.eq(1)]
direct.fit(observed[cols], observed.ead)
print(direct.evaluate(holdout[cols], holdout.ead))
print(errors.loc["ead", ["bias", "mae", "rmse"]])""")])

create("17_credit_lifetime.ipynb", "Crédit · du cycle aux pertes à maturité et aux RWA",
       "Données simulées. Les seuils, les périodes dégradées et les pondérations sont des hypothèses d’étude. Les montants comptables et prudentiels sont suivis séparément.", [
("## 1. Décider du stage et conserver le motif", """import numpy as np
import pandas as pd
import polystat as ps
sys.path.insert(0, str(ROOT / 'examples'))
from credit_lifetime import loans_and_macro, baseline_paths, workout_inputs, migration_example
loans, history, macro = loans_and_macro()
# Variante Excel. Garder les colonnes et les unités du jeu de démonstration.
# tables = pd.read_excel(ROOT / "data/credit_cycle.xlsx", sheet_name=["Prets", "Historique", "Scenarios"])
# loans, history, macro = tables["Prets"], tables["Historique"], tables["Scenarios"]
decision = ps.ifrs9_stage(loans.dpd, impaired=loans.impaired,
                          initial_pd=loans.initial_risk, current_pd=loans.current_risk,
                          relative_threshold=2.)
loans = loans.join(decision)
print(loans[["id", "dpd", "initial_risk", "current_risk", "stage", "reason"]])"""),
("## 2. Caler les PD de long terme et comparer deux lectures du cycle", """active = loans.in_default.eq(0)
loans["ttc"] = 1.
loans.loc[active, "ttc"] = ps.calibrate_ttc(loans.loc[active, "annual_score"], .028)
ttc = loans.loc[active, "ttc"]
pit = ps.ttc_to_pit(ttc, factor=-1., correlation=.12)
np.testing.assert_allclose(ps.pit_to_ttc(pit, -1., .12), ttc)
print(pd.DataFrame({"TTC": ttc, "PIT dégradée": pit}))
# Pour les projections ci-dessous, le modèle macro remplace le facteur gaussien.
cycle = ps.MacroPDModel(["unemployment", "growth"]).fit(
    history, defaults_col="defaults", count_col="accounts")
print(cycle.coef_)"""),
("## 3. Projeter les pertes mensuelles et réconcilier la pondération", """paths = ps.scenario_paths(
    baseline_paths(loans), macro, macro_model=cycle,
    reference={"unemployment": 7.3, "growth": 1.5},
    lgd_shift_col="severity_shift", ead_multiplier_col="draw_x",
    recovery_multiplier_col="recovery_x")
weights = {"Favorable": .2, "Central": .5, "Dégradé": .3}
result = ps.ifrs9_ecl(loans, paths, weights)
print(result.contracts.round(2))
print(result.by_stage().round(2))
print(result.scenarios.groupby("scenario")[["loss", "weighted_loss"]].sum().round(2))
assert np.isclose(result.total, result.contracts.before_floor.clip(lower=0).sum())
display(ps.ecl_plot(result))"""),
("## 4. Projeter les recouvrements ouverts à la date d’arrêté", """cases, flows = workout_inputs()
recovery = ps.project_workouts(
    cases, flows, id_col="case", default_date_col="start", closed_date_col="end",
    ead_col="balance", date_col="date", recovery_col="received", cost_col="cost",
    discount_rate=.05, as_of="2023-12-31", horizon_days=1095)
recovery = recovery.join(cases.set_index("case")[["year"]])
print(recovery.groupby("status").size())
print(recovery.groupby("year")[["observed_lgd", "projected_lgd"]].mean())
adverse = ps.downturn_lgd(recovery, period_col="year", lgd_col="projected_lgd",
                          downturn_periods={"2019–2020": [2019, 2020]}, min_defaults=20)
print(adverse.to_string())"""),
("## 5. Passer des migrations annuelles aux PD cumulées", """matrix = migration_example()
print(matrix)
print(ps.transition_pd(matrix, 5, default_state="D"))
display(ps.transition_plot(matrix))"""),
("## 6. Comparer les RWA et simuler le plancher agrégé", """portfolio = loans.set_index("id")
irb = ps.irb_rwa(portfolio.ttc, portfolio.lgd_base + adverse.uplift.iloc[0],
                 portfolio.gross, asset_class=portfolio.asset,
                 maturity=np.maximum(1., portfolio.months / 12),
                 defaulted=portfolio.in_default, elbe=portfolio.elbe)
sa = ps.standardized_rwa(portfolio.gross, portfolio.sa_weight)
print(irb[["asset_class", "defaulted", "risk_weight", "rwa", "capital"]])
print(ps.capital_summary(irb.rwa, sa.rwa, floor_ratio=.725))
display(ps.rwa_plot(irb, sa))""")])

create("18_classes_climat_esg.ipynb", "Classes de risque, climat et ESG",
       "Entreprises et contrats simulés. Les coefficients illustrent des hypothèses de stress. "
       "Aucune calibration réglementaire ni recommandation financière.", [
("## 1. Figer les seuils en 2022 et contrôler 2023", """import numpy as np
import pandas as pd
import polystat as ps
sys.path.insert(0, str(ROOT / 'examples'))
from climate_esg import companies, stress_example
data = ps.credit_risk_demo(12000)
model = ps.CreditRiskModel(
    ["overdue", "usage", "coverage", "segment"], default_col="default", lgd_col="lgd",
    ead_col="ead", drawn_col="drawn", limit_col="limit",
    lgd_model=ps.LGDModel("fractional"), ccf_model=ps.CCFModel("fractional"))
model.fit(data[data.year < 2021]).calibrate_pd(data[data.year == 2021])
model.fit_classes(data[data.year == 2022], settings={"pd": {"min_events": 8}})
test = data[data.year == 2023]
validation = model.validate_classes(test, subgroup_cols=["segment"],
    tolerances={"pd": .05, "lgd": .1, "ccf": .1, "ead": 5000})
print(model.predict_classes(test).head())
print(pd.DataFrame({k: v.summary for k, v in validation.items()}).round(4))
print(validation["pd"].adjacent.round(4))
display(ps.class_validation_plot(validation["pd"]))"""),
("## 2. Mesurer la discrimination de la LGD et analyser les écarts internes", """resolved = test[test.default == 1]
y, prediction = resolved.lgd, model.predict(resolved).lgd
print(ps.somers_interval(y, prediction, n_resamples=500))
print("D pondéré par les expositions", ps.somers_d(y, prediction, weights=resolved.ead))
print(validation["lgd"].within.round(4).to_string(index=False))
print(validation["lgd"].subgroups.round(4))
display(ps.class_validation_plot(validation["lgd"]))"""),
("## 3. Contrôler les publications et la couverture carbone", """prices, firms, footprint, scores = companies()
print(firms[["period", "released", "age_days", "stale"]])
print(ps.esg_coverage(firms.exposure, firms, ["direct", "purchased", "upstream"]))
print(footprint.summary.round(3))
print(footprint.by_group.round(3).to_string())
print(scores.round(2))
display(ps.esg_plot(scores))"""),
("## 4. Simuler des crues et un changement de prix du carbone", """stress, sites = stress_example(firms, year=2030, price=140., depth_factor=1.5)
# Variante de sensibilité. Conserver le même horizon et modifier le seul prix du carbone.
# choc, _ = stress_example(firms, year=2030, price=180., depth_factor=1.5)
# display(choc.effects.compare(stress.effects))
print(stress.name, stress.horizon_year, stress.source)
print(sites[["issuer", "gross_aal", "avoided_aal", "insured_aal", "net_aal"]])
print(stress.effects.round(4).to_string())
# Rapprochement fictif de quatre lignes entreprises avec les quatre émetteurs.
lines = test.loc[test.segment == "Entreprises"].head(4).set_axis(firms.index)
baseline = model.predict(lines).join(lines[["drawn", "limit"]])
stressed = ps.stress_credit(baseline, stress, ccf_col="ccf", drawn_col="drawn", limit_col="limit")
print(stressed.round(4))
for key in ("pd", "lgd", "ead", "ccf"):
    scale = model.classes_[key]
    comparison = pd.DataFrame({"avant": scale.transform(baseline[key]),
                               "après": scale.transform(stressed[key])})
    print(comparison)
display(ps.climate_plot(stress))"""),
("## 5. Comparer les ECL des trois stages sur deux années de scénario", """loans = pd.DataFrame(dict(id=["A","B","C"], stage=[1,2,3], months=24, eir=.04, gross=100.))
path = loans.loc[loans.index.repeat(24), ["id", "stage"]].reset_index(drop=True)
path["month"] = np.tile(np.arange(1,25), 3)
path["year"] = 2029 + (path.month-1)//12
path["company"] = path.id.map({"A":"Alpha","B":"Gamma","C":"Delta"})
base = path.assign(pd=.04, lgd=.4, ead=100., cashflow=2., scenario="Référence")
shocks = {2029: stress_example(firms, year=2029, price=100., depth_factor=1.2)[0], 2030: stress}
alternative = ps.stress_credit_paths(base, shocks, issuer_col="company", stage_col="stage",
                                     year_col="year").assign(scenario="Choc")
result = ps.ifrs9_ecl(loans, pd.concat([base, alternative]), {"Référence": .75, "Choc": .25})
print(result.scenarios.round(4))
print(result.contracts.round(4))
display(ps.ecl_plot(result))"""),
("## 6. Réallouer avec exclusions et budget carbone, puis revaloriser", """book = ps.Portfolio.from_prices(prices)
reference = book.evaluate(firms.exposure/firms.exposure.sum())
allocation = ps.optimize_esg(book, firms.intensity, carbon_budget=120., scores=scores.esg,
    min_esg=70., excluded=scores.excluded, max_weight=.6, benchmark=reference.weights)
print(ps.stress_market(prices.iloc[-1], stress).round(4))
print(ps.stress_portfolio(allocation.weights, stress).round(4))
print(ps.stress_option(stress, "Alpha", S=100, K=100, T=1, r=.025, sigma=.2))
curve = ps.ZeroCurve([1, 3, 5], [.025, .03, .032])
print(ps.stress_bond(stress, "Alpha", curve, maturity=5, coupon_rate=.04, base_spread_bps=100))
assert allocation.weights @ firms.intensity <= 120.000001
display(ps.allocation_plot({"Référence": reference, "Contraintes ESG": allocation}))""")])

create("19_validation_et_competition.ipynb", "Revue indépendante et compétition",
       "Étude hors ligne sur des prêts simulés. Les limites de revue sont illustratives. "
       "Toutes les décisions de sélection utilisent les données de développement.", [
("## 1. Comparer les modèles sur les mêmes périodes et les mêmes chocs", """import numpy as np
import pandas as pd
import polystat as ps
sys.path.insert(0, str(ROOT/'examples'))
from risk_study import compare, loss_bridge, climate
run, result, train, test = compare()
# Variante de diagnostic hors période sans utiliser les cibles de test.
# derive = ps.covariate_shift(train, test, columns=run.features_)
# display(derive)
print(run.metric_, run.champion_)
print(run.fold_info_)
print(run.leaderboard_.round(5))
print(run.scores_.groupby(["model", "scenario"]).score.mean().unstack().round(4))
print(run.evaluate(test).round(5))"""),
("## 2. Détecter les changements de population sans utiliser les cibles externes", """audit = ps.adversarial_validation(
    train, test[run.features_], columns=run.features_)
print("AUC de domaine", round(audit.auc, 4), "Décision", audit.reason)
print("Effectif pondéré", round(audit.effective_n, 1))
print(audit.shifts.round(4).to_string(index=False))
print(result.tables["Dérive conditionnelle"].round(4).to_string(index=False))"""),
("## 3. Examiner les diagnostics et les inconnues", """print(result.findings().round(4).to_string(index=False))
print(result.tables["Calibration"][["level","bias","interpretation"]].to_string(index=False))
print(result.tables["Incertitude"].round(4))
print(result.tables["Méthodes"].to_string(index=False))"""),
("## 4. Expliquer une prévision par rapport à une ligne de référence", """print(run.explain(test).round(4))
local = ps.local_explanation(run.predict, test[run.features_].iloc[[0]],
    train[run.features_].iloc[[1]], permutations=64)
print(local.round(5))
print(local.attrs)
assert abs(local.attrs["residual"]) < 1e-8"""),
("## 5. Rapprocher les variations et tester des scénarios climatiques", """bridge = loss_bridge()
print(bridge.totals.round(2))
display(bridge.plot())
stress, accounts = climate()
print(stress.summary.round(2).to_string(index=False))
print(accounts[["id", "year", "scenario", "stressed_ebitda", "stressed_pd"]].round(4))"""),
("## 6. Simuler des facteurs dépendants et rechercher un seuil de rupture", """factors = ps.factor_scenarios({"rates":0., "stocks":0.}, [[.0001,-.0002],[-.0002,.0064]],
                              draws=20000, df=6)
tail = ps.stress_losses(factors, lambda f: pd.DataFrame({
    "obligations": 500000*4*f.rates, "actions": -300000*f.stocks}))
print("Perte moyenne en queue", round(tail["expected_shortfall"], 2))
print(tail["contributions"].round(2))
print(ps.reverse_stress(lambda x: 100000*x+25000*x*x, 50000))"""),
("## 7. Archiver une version et la recharger sur la même population", """from tempfile import TemporaryDirectory
with TemporaryDirectory() as folder:
    store = ps.WorkRegistry(folder)
    key = store.save("etude", run, author="Démo", description="Sélection sur périodes disjointes",
                     data=train, metrics=run.evaluate(test), revision="v1")
    restored = store.load("etude", key, trusted=True)
    print(store.history("etude")[["revision","status","metric.auc"]])
    np.testing.assert_allclose(restored.predict(test), run.predict(test))
report = ps.RiskReport.from_validation(result).add_competition(run, test)
report.add_attribution(bridge).add_stress(stress)
print([page.title for page in report.pages])
# report.bundle(ROOT/"reports", "Revue")  # éditions HTML, Excel, Word, PDF, PowerPoint""")])
