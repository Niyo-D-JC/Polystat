"""Regenerate the three editable starters on artificial, local data."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import polystat as ps


def build():
    data = ROOT / "data"
    books = ROOT / "notebooks"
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
