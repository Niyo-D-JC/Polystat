"""Build the reproducible DIC workbook using the synthetic case and a local Python kernel."""
from pathlib import Path
import os

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def build():
    """Present evidence, recalculation and independent valuations on distinct notebook pages.

    Returns
    -------
    nbformat.NotebookNode
        Unexecuted demonstration containing the authored Markdown and Python cells.
    """
    book = nbformat.v4.new_notebook()
    def section(heading,text,code):
        """Add a short instruction followed by a runnable check.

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
    section("# Contrôler le DIC d’un autocall sur indice",
        "Cas fictif au 31 décembre 2024. Les montants, paramètres et seuils sont pédagogiques. "
        "Les règles de travail restent à confirmer sur le texte consolidé. "
        "Le dossier d’entrée contient volontairement des écarts et des preuves manquantes.",
        """
from pathlib import Path
import polystat as ps
from IPython.display import display

root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
dossier = root / "examples" / "priips_autocall"
audit = ps.PRIIPSAudit(paths=10000, mc_paths=12000, steps=96, seed=102)
result = audit.run(dossier)
# Pour un calcul partiel, s’arrêter à la définition de audit puis exécuter un seul bloc ci-dessous.
# Variante pour limiter la revue au rapprochement du DIC, sans calibrer les modèles.
# ecarts = audit.run(dossier, lazy=True).comparison.collect()
# display(ecarts[["metric", "gap", "status"]])
# Variante de valorisation indépendante avec un modèle unique.
# prix = audit.run(dossier, lazy=True).model("Heston").collect()
# display(prix[["fair_value", "ci_low", "ci_high", "feller"]])
display(result.tables["Exécution"])
display(result.tables["Inventaire"][["ref","file","status","sha256"]])
display(result.tables["Journal de revue"])
""")
    section("## 1 · Examiner le classement et le remboursement",
        "La note au pair rembourse au premier franchissement d’une barrière de rappel. "
        "La protection n’est testée qu’à la dernière observation si le titre existe encore.",
        """
display(result.tables["Classement"])
display(result.tables["Paramètres"].query("ref == 'TERMS'"))
code = result.tables["Inventaire"].set_index("ref")
print(code.at["PAYOFF","excerpt"])
""")
    section("## 2 · Recalculer les éléments affichés dans le DIC",
        "Mesurer chaque écart dans son unité. Les rendements sont exprimés en décimal. "
        "Un écart de fenêtre documenté doit faire l’objet d’un rejeu séparé pour en isoler l’effet.",
        """
display(result.tables["Scénarios"],result.tables["Calcul du risque"])
d = result.comparison.set_index("metric")
display(d[["displayed","recalculated","rounded","gap","tolerance","status"]])
display(d.loc[d.status == "écart",["reason","location","proof_refs"]])
assert d.at["category","recalculated"] == 3
assert d.at["total_cost","gap"] == 20
""")
    section("## 3 · Valoriser indépendamment",
        "Sous la mesure risque-neutre, comparer les valorisations et le risque de modèle. "
        "Les intervalles à 95 % couvrent l’erreur de tirage conditionnelle aux paramètres ajustés.",
        """
m = result.models.set_index("model")
display(m[["fair_value","implicit_cost","ci_low","ci_high","early_probability","loss_barrier_probability"]])
display(result.tables["Dispersion"],result.tables["Rappels"])
assert m.status.eq("calculé").all() and len(m)==7
""")
    section("## 4 · Examiner la calibration et la convergence",
        "Les erreurs d’ajustement ont des unités différentes selon les instruments. "
        "Comparer aussi les primes d’options sur une même grille, puis étudier les bornes, "
        "la condition de Feller et l’écart entre les deux simulations.",
        """
display(m[["fit_bp","rate_rmse_bp","price_rmse","relative_shift","boundary","feller_margin","converged"]])
display(m[["parameters","difference","edge_share"]])
display(result.tables["Revalorisation"].head())
""")
    section("## 5 · Relier chaque constat à ses preuves",
        "Un extrait de code permet d’examiner la procédure. Sa réalisation à la date voulue requiert aussi "
        "un journal rapproché de la bonne version. Confirmer les causes avant diffusion.",
        """
display(result.controls[["id","file","line","excerpt","alternative","conclusion","reason"]])
display(result.findings.drop(columns="run_id"))
for suffix in ("html","xlsx"):
    path = result.export(root / "reports" / ("Polystat_DIC."+suffix))
    print(path.name)
""")
    for number,cell in enumerate(book.cells):
        cell.id = f"dic-{number:02d}"
    return book


def main():
    """Execute only the example notebook authored here. Source evidence stays inert."""
    os.environ["PYTHONPATH"] = str(ROOT/"src")+os.pathsep+os.getenv("PYTHONPATH","")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    path = ROOT/"notebooks"/"28_audit_dic_autocall.ipynb"
    book = build()
    NotebookClient(book,timeout=420,kernel_name="python3",record_timing=False,
                   resources={"metadata":{"path":str(path.parent)}}).execute()
    nbformat.validate(book)
    path.write_text(nbformat.writes(book)+"\n",encoding="utf-8",newline="\n")
    log = ROOT/"notebook-results.txt"
    lines = [s for s in log.read_text(encoding="utf-8").splitlines() if not s.startswith("PASS 28_")]
    lines.append(f"PASS {path.name} ({len(book.cells)} cells, synthetic index autocall)")
    log.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    print(lines[-1])


if __name__=="__main__":
    main()
