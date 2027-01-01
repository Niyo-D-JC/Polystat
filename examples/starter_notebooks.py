"""Regenerate the three editable starters on artificial, local data."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import polystat as ps


def build():
    """Generate editable starter notebooks for three independent synthetic problems.

    Yields
    ------
    str or Path
        Local path of each credit, market and survival notebook. Iteration also refreshes the
        synthetic scoring inputs.
    """
    data = ROOT / "data"
    books = ROOT / "notebooks"
    # Variante Excel pour un seul jeu de développement. Adapter feuille, cible et rôles.
    # import pandas as pd
    # train = pd.read_excel(data / "credit.xlsx", sheet_name="Train", dtype={"id": "string"})
    # yield ps.starter_notebook(train, books / "credit_excel.ipynb", target="default", parameter="pd",
    #                           id_col="id", time_col="date", features=["income", "balance", "sector"])
    # Variante CSV avec séparateur point-virgule et montants déjà en notation décimale à point.
    # yield ps.starter_notebook(data / "credit_fr.csv", books / "credit_csv.ipynb", sep=";",
    #                           target="default", parameter="pd", id_col="id", time_col="date")
    # Variante sans cible. Les trois colonnes sont utilisées pour la segmentation.
    # yield ps.starter_notebook(data / "credit_train.csv", books / "segments.ipynb", task="clustering",
    #                           features=["income", "balance", "tenure_years"], id_col="id", k=4)
    # This synthetic holdout also contains realised labels. Only the inputs
    # available at scoring time are passed to the notebook.
    scoring = ps.read_starter_data(data / "credit_test.csv").drop(columns="default")
    scoring.to_csv(data / "starter_credit_test.csv", index=False)
    template = scoring[["id"]].iloc[::-1].assign(probabilite=0.)
    template.to_csv(data / "starter_format.csv", index=False)
    ps.market_demo(320).to_csv(data / "starter_market.csv")
    yield ps.starter_notebook(data / "credit_train.csv", books / "20_starter_credit.ipynb",
        test=data / "starter_credit_test.csv", sample_submission=data / "starter_format.csv",
        target="default", parameter="pd", time_col="date", id_col="id", segment_col="sector",
        features=["income", "balance", "debt_ratio", "delinquencies", "tenure_years", "sector"],
        overwrite=True)
    yield ps.starter_notebook(data / "starter_market.csv", books / "21_starter_marche.ipynb",
        symbol="Actif fictif", calendar="sessions", overwrite=True)
    yield ps.starter_notebook(data / "survival_train.csv", books / "22_starter_survie.ipynb",
        test=data / "survival_test.csv", target=("duration", "event"),
        prediction_col="risk", overwrite=True)


if __name__ == "__main__":
    for path in build():
        print(path)
