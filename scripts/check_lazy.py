"""Generate and execute the local lazy-execution walkthrough on synthetic data."""
from pathlib import Path
import os

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def build():
    """Build examples for delayed tables, model training, validation and DIC projections.

    Returns
    -------
    nbformat.NotebookNode
        Unexecuted demonstration containing the authored Markdown and Python cells.
    """
    book = nbformat.v4.new_notebook()
    def section(heading,text,code):
        """Keep executable examples next to their scope and interpretation.

        Parameters
        ----------
        heading : str
            Markdown heading labeling the next analysis step.
        text : str
            Explanation of the assumptions and expected interpretation.
        code : str
            Trusted example code to insert into the notebook, without executing it here.
        """
        book.cells.extend([nbformat.v4.new_markdown_cell(heading+"\n\n"+text),
                           nbformat.v4.new_code_cell(code.strip())])
    section("# Calcul différé dans Polystat",
        "Ce parcours sur données fictives montre comment examiner un plan, partager un apprentissage et isoler une valorisation. "
        "Les compteurs permettent de voir quand le travail démarre.",
        """
from pathlib import Path
import polystat as ps
from IPython.display import display

root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
dossier = root / "examples" / "priips_autocall"
lectures = []

def charger():
    # Cette fonction sera appelée uniquement lors de la collecte.
    lectures.append(1)
    return ps.credit_risk_demo(1800)

donnees = ps.defer(charger)
train = donnees[donnees.year < 2022]
test = donnees[donnees.year >= 2022]
print(ps.explain_plan(train, test))
assert not lectures
""")
    section("## 1 · Réduire les données à la source",
        "Le fichier d’options a 28 lignes. Un budget de 4 lignes suffit pour recevoir le tableau agrégé. "
        "Les lecteurs CSV et Parquet permettent aussi une lecture par lots.",
        """
options = ps.scan(dossier / "options.csv", max_rows=4)
# Variante Parquet avec projection des seules colonnes nécessaires.
# options = ps.scan(dossier / "options.parquet", columns=["t", "iv"], max_rows=4)
# Variante Excel différée. Le classeur est lu par Pandas à la collecte.
# import pandas as pd
# lecture = ps.defer(pd.read_excel, dossier / "options.xlsx", sheet_name="Options", usecols=["t", "iv"])
# options = ps.scan(lecture, max_rows=4)
# Variante Polars avec lecture différée du CSV fourni.
# options = ps.scan(dossier / "options.csv", engine="polars", max_rows=4)
synthese = (
    options.filter(ps.col("iv") > 0)
    .select("t", "iv")
    .aggregate("t", {"nb": ("iv", "count"), "vol_moyenne": ("iv", "mean")}, max_groups=4)
)
print(synthese.explain())
table = synthese.collect().sort_values("t")
assert table.nb.sum() == 28 and len(table) == 4
display(table)
""")
    section("## 2 · Apprendre sur le développement puis évaluer hors période",
        "Le découpage est effectué avant l’ajustement. Le même estimateur alimente les prédictions et le backtesting. "
        "La consultation du plan ne lit toujours pas la base de crédit.",
        """
champs = ["usage", "overdue", "coverage"]
modele = ps.lazy.PDModel().fit(train[champs], train.default)
scores = modele.predict(test[champs])
cohorte = test.assign(score=scores)
moteur = ps.BacktestEngine(
    [ps.BacktestRule("auc", "min", .70, .60), ps.BacktestRule("brier", "max", .10, .13)],
    parameter="pd", observed="default", predicted="score", period="year",
)
exercices = moteur.run(cohorte, lazy=True)
print(ps.explain_plan(scores, exercices))
assert not lectures
""")
    section("## 3 · Partager un calcul",
        "La collecte commune évalue la source une seule fois. L’exemple conserve les scores pour de futurs graphiques.",
        """
memorises = scores.persist()
predictions, rapport = ps.collect(memorises, exercices)
assert len(lectures) == 1
assert len(predictions) == len(memorises.collect())
assert len(lectures) == 1
display(rapport[["period","metric","n","measured","target","limit","status"]])
print(memorises.explain())
memorises.clear_cache()
""")
    section("## 4 · Examiner le DIC indépendamment des calibrations",
        "L’exemple utilise les conventions non certifiées du dossier fictif. La branche de rapprochement "
        "utilise les conditions contractuelles et l’historique, sans lire les cotations d’options.",
        """
plan = ps.PRIIPSAudit(mc_paths=3000, steps=24).run(dossier, lazy=True)
print(plan.comparison.explain())
classement, ecarts = ps.collect(plan.tables["Classement"], plan.comparison)
assert "OPTIONS" not in ecarts.attrs["trace"]["sources"]
display(classement, ecarts[["metric","displayed","recalculated","status"]])
""")
    section("## 5 · Limiter la revue à un modèle",
        "La valorisation de sensibilité Black-Scholes utilise ici un budget réduit. Elle reste indépendante des scénarios du DIC. "
        "Un rapport complet ou son export demandera les autres branches configurées.",
        """
bs = plan.model("Black-Scholes")
print(bs.explain())
prix = bs.collect()
assert set(prix.attrs["trace"]["sources"]) == {"TERMS","CURVE","OPTIONS"}
display(prix[["model","fair_value","ci_low","ci_high","converged"]])
display(prix.attrs["trace"])
""")
    for number,cell in enumerate(book.cells):
        cell.id = f"lazy-{number:02d}"
    return book


def main():
    """Execute the walkthrough offline with a project kernel and save the validated notebook."""
    os.environ["PYTHONPATH"] = str(ROOT/"src")+os.pathsep+os.getenv("PYTHONPATH","")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    path = ROOT/"notebooks"/"29_calcul_differe.ipynb"
    book = build()
    NotebookClient(book,timeout=420,kernel_name="python3",record_timing=False,
                   resources={"metadata":{"path":str(path.parent)}}).execute()
    nbformat.validate(book)
    path.write_text(nbformat.writes(book)+"\n",encoding="utf-8",newline="\n")
    log = ROOT/"notebook-results.txt"
    lines = [s for s in log.read_text(encoding="utf-8").splitlines() if not s.startswith("PASS 29_")]
    lines.append(f"PASS {path.name} ({len(book.cells)} cells, lazy credit and PRIIPs)")
    log.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    print(lines[-1])


if __name__=="__main__":
    main()
