"""Generate and execute the audit notebook using only the project's synthetic example."""
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def build():
    """Create an independent model audit with deliberately inconsistent declared exercises.

    Returns
    -------
    nbformat.NotebookNode
        Unexecuted demonstration containing the authored Markdown and Python cells.
    """
    book = nbformat.v4.new_notebook()
    def section(title,notes,code):
        """Add a reproducible check and explain the expected conclusion in French.

        Parameters
        ----------
        title : str
            Displayed title of the study or section.
        notes : str
            Review instructions shown immediately before the code.
        code : str
            Trusted example code to insert into the notebook, without executing it here.
        """
        book.cells.extend([nbformat.v4.new_markdown_cell(title+"\n\n"+notes),
                           nbformat.v4.new_code_cell(code.strip())])
    section("# Audit de modèle et backtesting",
        "Exercice pédagogique sur 5 400 dossiers fictifs. L’apprentissage porte sur 2018 à 2020. "
        "Les résultats 2021 à 2023 sont disponibles à l’arrêté de fin 2024. Les seuils sont illustratifs.",
        """
from pathlib import Path
import sys
import pandas as pd
import polystat as ps
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
examples = ROOT / "examples"
sys.path.insert(0,str(examples))
from audit_model import sample
model,dev,validation,population = sample()
display(validation.groupby("year").default.agg(["size","sum","mean"]))
""")
    section("## 1 · Inventorier les pièces",
        "La cellule précédente appelle explicitement le simulateur de confiance livré avec le projet. "
        "Le lecteur de pièces ci-dessous analyse statiquement les fichiers fournis. Le second notebook "
        "contient une variable décalée vers le futur et trois chiffres déclarés dans ses métadonnées.",
        """
sources = [examples / "audit_model.py", examples / "audit_exercises.ipynb"]
evidence = ps.inspect_sources(sources)
display(evidence.inventory, evidence.findings, evidence.operations)
display(pd.DataFrame(evidence.declarations["exercises"]))
assert "lead" in evidence.findings.rule.to_list()
""")
    section("## 2 · Appliquer une politique indépendante",
        "Le tableau de seuils est fourni séparément du notebook examiné. Le moteur rapproche les dates, "
        "les clés et les sorties finales. Le rapprochement des scores utilise une tolérance absolue.",
        """
policy = pd.read_csv(examples / "audit_policy.csv")
# Variante Excel pour la politique de seuils, avec les mêmes colonnes que le CSV.
# policy = pd.read_excel(examples / "politique.xlsx", sheet_name="Seuils")
display(policy)
audit = ps.ModelAudit(parameter="pd", observed="default", predicted="score",
    period="year", id_col="id", segment="segment", decision_col="decision", maturity_col="mature",
    features=["usage","overdue","coverage"], expected_periods=[2021,2022,2023],
    rules=policy, tolerance=1e-8)
# Variante avec résultats soumis en CSV. Remplacer l’appel à audit.run ci-dessous.
# Garder uniquement le script dans sources pour éviter une seconde déclaration des exercices.
# result = audit.run(validation, development=dev, population=population, model=model,
#                    sources=[examples / "audit_model.py"], submitted=examples / "audit_exercises.csv",
#                    as_of="2024-12-31", n_resamples=60)
result = audit.run(validation, development=dev, population=population, as_of="2024-12-31",
    sources=sources, model=model, n_resamples=60,
    actions={"thresholds":{"owner":"Pilotage", "disposition":"en analyse"},
             "reconcile":{"owner":"Validation indépendante", "disposition":"en analyse"}})
display(result.findings(), result.tables["Matrice réglementaire"])
""")
    section("## 3 · Reconstituer les variables et apprécier l’échantillon",
        "Les règles de calcul viennent du dictionnaire déclaré dans le script. Les corrélations sont "
        "calculées sur le développement. Une population simulée séparément sert à examiner la couverture.",
        """
for name in ["Maturité","Construction des variables","Représentativité","Couverture des segments",
             "Hypothèses de signe","Corrélations","VIF"]:
    display(result.tables[name])
assert result.tables["Construction des variables"].mismatches.sum()==0
""")
    section("## 4 · Examiner la généralisation et les explications",
        "Le gain est calculé par rapport à la moyenne du développement. Les contributions locales "
        "utilisent le premier contrat de développement comme référence. Une attribution ne démontre "
        "aucun effet causal.",
        """
display(result.tables["Généralisation"], result.tables["Réconciliation du score"])
display(result.tables["Explications locales"],result.validation.tables["Incertitude"])
assert result.tables["Réconciliation du score"].mismatches.sum()==0
""")
    section("## 5 · Rapprocher les exercices annuels",
        "Les chiffres soumis sont volontairement différents des résultats recalculés. En 2023, "
        "les cibles et limites d’AUC déclarées changent également. Les résultats par segment "
        "restent consultables dans la table complète.",
        """
bt = result.backtests
display(bt[bt.segment.eq("ALL")][["period","metric","target","limit","measured","status",
    "reported","gap","reconciliation","policy_match"]])
display(result.plot("auc"),result.plot("bias",segment="Particuliers"))
assert len(bt)==80 and bt.policy_match.eq("écart").sum()==1
assert result.verdict=="fail"
display(result.tables["Actions"])
display(result.proofs("code"))
display(result.proofs("thresholds"))
""")
    section("## 6 · Conserver les preuves",
        "Le rapport HTML fonctionne hors connexion. Le classeur reprend les résultats et les contrôles "
        "par feuille. Les éléments manquants demeurent identifiables pour la prochaine revue.",
        """
folder = ROOT / "reports"
result.export(folder/"Polystat_Audit.html")
result.export(folder/"Polystat_Audit.xlsx")
print(result.summary())
""")
    for i,cell in enumerate(book.cells):
        cell.id = f"audit-{i:02d}"
    return book


def main():
    """Execute the demonstration only and verify notebook integrity before publishing locally."""
    os.environ["PYTHONPATH"] = str(ROOT/"src")+os.pathsep+os.getenv("PYTHONPATH","")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    path = ROOT/"notebooks"/"27_audit_modeles.ipynb"
    book = build()
    NotebookClient(book,timeout=420,kernel_name="python3",record_timing=False,
                   resources={"metadata":{"path":str(path.parent)}}).execute()
    nbformat.validate(book)
    path.write_text(nbformat.writes(book)+"\n",encoding="utf-8",newline="\n")
    log = ROOT/"notebook-results.txt"
    previous = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    lines = [line for line in previous if not line.startswith("PASS 27_")]
    lines.append(f"PASS {path.name} ({len(book.cells)} cells, 5400 synthetic observations)")
    log.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    print(lines[-1])


if __name__=="__main__":
    main()
