"""Generate a credit notebook covering learned, hybrid and manual reference partitions."""
from pathlib import Path
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
import polystat as ps


def build():
    """Generate a PD notebook contrasting automatic, protected and analyst-edited groups.

    Returns
    -------
    str or Path
        Rebuilt local notebook 25, including conditional LGD, CCF and EAD demonstrations on
        defaults. Existing demonstration output can be replaced.
    """
    data = ROOT / "data"
    # Variante autonome. Apprendre sur le développement et appliquer les mêmes classes hors période.
    # train = ps.read_starter_data(data / "credit_train.csv", id_col="id")
    # oot = ps.read_starter_data(data / "credit_oot.csv", id_col="id")
    # champs = ["income", "debt_ratio"]
    # regles = ps.Discretizer(method="quantile", max_bins=4, reference="highest", encoding="onehot")
    # regles.fit(train[champs], train.default)
    # print(regles.reference_table_)
    # print(regles.transform(oot[champs]).head())
    # Pour reprendre ces règles ultérieurement, conserver aussi la référence de chaque variable.
    # regles.to_json(ROOT / "regles_credit.json")
    # recharge = ps.Discretizer.from_json(ROOT / "regles_credit.json")
    # print(recharge.transform(oot[champs]).head())
    path = ps.starter_notebook(data/"credit_train.csv", ROOT/"notebooks"/"25_discretisation_credit.ipynb",
        test=data/"starter_credit_test.csv",sample_submission=data/"starter_format.csv",
        target="default",parameter="pd",time_col="date",id_col="id",segment_col="sector",
        features=["debt_ratio","income","balance","delinquencies","tenure_years","sector"],
        discretization=dict(method="quantile", max_bins=4, reference="lowest",
            per_column={"debt_ratio":{"method":"tree","fixed_splits":[.30],"criterion":"entropy"},
                        "income":{"method":"chimerge","reference":"highest"},
                        "delinquencies":{"method":"merge"},
                        "sector":{"method":"tree"}}), overwrite=True)
    notebook = nbformat.read(path,as_version=4)
    notebook.cells.extend([
        nbformat.v4.new_markdown_cell("""## Exercice sur les seuils et la référence

La borne de 30 % est une hypothèse illustrative. Les changements suivants utilisent uniquement le développement et une copie du jeu de règles. La soumission précédente reste inchangée. Après une révision, réestimer les coefficients et réserver une nouvelle période indépendante."""),
        nbformat.v4.new_code_cell("""copy = ps.Discretizer.from_json(OUTPUT / "bins.json")
copy.set_cutpoints("debt_ratio", [.15, .30, .45], study.binning_inputs(dev), dev[PLAN.target],
                   reference={"value": .20})
display(copy.tables_["debt_ratio"])
print("Référence choisie", copy.references_["debt_ratio"])
copy.to_json(OUTPUT / "proposition_manuelle.json")
display(copy.plot("debt_ratio"))"""),
        nbformat.v4.new_markdown_cell("""## Pertes, conversions et expositions conditionnelles

La seconde simulation isole les contrats en défaut. Le modèle apprend les classes sur les années antérieures à 2022. Les deux années suivantes servent au suivi. La cible LGD est supposée observée à clôture. Les coefficients Ridge expriment un écart de taux ou de montant, toutes les autres variables du modèle étant maintenues constantes, avant application du plancher éventuel."""),
        nbformat.v4.new_code_cell("""cohorts = ps.credit_risk_demo(6000)
defaults = cohorts.loc[cohorts.default.eq(1)].copy()
defaults["ccf"] = ps.realized_ccf(defaults.drawn, defaults.limit, defaults.ead)
training = defaults.loc[defaults.year < 2022]
held = defaults.loc[defaults.year >= 2022]
features = ["usage", "coverage", "limit", "overdue", "segment"]
metrics = {}
for key, estimator in [("lgd", ps.LGDModel), ("ccf", ps.CCFModel), ("ead", ps.EADModel)]:
    config = dict(method="tree", max_bins=4, min_size=.08, reference="lowest",
                  per_column={"coverage":{"method":"merge","test":"mannwhitney"},
                              "usage":{"method":"tree","fixed_splits":[.50],"monotonic":"auto"}})
    fitted = estimator("ridge", discretization=config).fit(training[features], training[key])
    rules = fitted.discretizer_
    metrics[key] = fitted.evaluate(held[features], held[key])
    print(key.upper())
    display(rules.reference_table_)
    display(fitted.contrasts().loc["usage"])
    monitored = rules.stability(held[features], held[key], period=held.year)
    display(monitored.summary.pivot(index="variable",columns="period",values="psi"))
    rules.to_json(OUTPUT / (key + "_bins.json"))
    fitted.contrasts().to_csv(OUTPUT / (key + "_contrasts.csv"))
display(pd.DataFrame(metrics).T)"""),
    ])
    for index, cell in enumerate(notebook.cells):
        cell.id = f"step-{index:02d}"
    nbformat.validate(notebook)
    path.write_text(nbformat.writes(notebook) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    print(build())
