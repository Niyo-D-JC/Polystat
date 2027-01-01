"""Generate two reproducible starters from local, artificial data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import polystat as ps


def build():
    """Generate a paired time-series study and a credit missing-data comparison.

    Yields
    ------
    str or Path
        Generated notebook path in execution order. Iteration rewrites the synthetic series CSV and
        the two demonstration notebooks.
    """
    data, books = ROOT / "data", ROOT / "notebooks"
    rng = np.random.default_rng(42)
    n = 200
    factor = 40 + rng.normal(size=n).cumsum()
    noise = rng.normal(size=n)
    for i in range(1, n):
        noise[i] *= np.sqrt(.4 + .4*noise[i-1]**2)
    y = 12 + 1.5*factor + .7*np.sin(2*np.pi*np.arange(n)/5) + noise
    frame = pd.DataFrame(dict(date=pd.date_range("2020-01-01", periods=n), facteur=factor, mesure=y))
    frame.loc[[38, 39, 93, 154], "facteur"] = np.nan
    frame.loc[[53, 166], "mesure"] = np.nan
    # Variante pour remplacer la simulation par une série locale, sans écraser le CSV de démonstration.
    # frame = pd.read_excel(data / "series.xlsx", sheet_name="Historique", parse_dates=["date"])
    # frame = frame.sort_values("date").rename(columns={"valeur": "mesure", "indice": "facteur"})
    # etude = ps.time_series_study(frame, target="mesure", time_col="date", features=["facteur"],
    #                              models=["arima", "arimax"], horizons=[1, 5], origins=5,
    #                              imputation="ffill", target_fill="ffill")
    # print(etude.metrics)
    # return
    # Variante de volatilité sur les rendements logarithmiques de clôture des séances fournies.
    # cours = pd.read_csv(data / "starter_market.csv", parse_dates=["date"]).sort_values("date")
    # rendements = np.log(cours["close"]).diff().dropna()
    # garch = ps.VolatilityModel("garch", p=1, q=1, distribution="t").fit(rendements)
    # print(garch.forecast(steps=5))
    source = data / "starter_dynamics.csv"
    frame.to_csv(source, index=False, lineterminator="\n")
    yield ps.starter_notebook(source, books / "23_series_temporelles.ipynb", task="time_series",
        target="mesure", time_col="date", features=["facteur"],
        models=["arima", "sarima", "ecm", "vecm", "ardl", "ets", "arimax"],
        order=(1, 1, 0), seasonal_order=(1, 0, 0, 5), season=5, horizons=[1, 5, 10],
        step=5, origins=10, volatility=["arch", "garch", "egarch"], distribution="t",
        volatility_input="residuals", mean_model="arima",
        imputation="ffill", target_fill="ffill", overwrite=True)
    yield ps.starter_notebook(data / "credit_train.csv", books / "24_imputation_credit.ipynb",
        test=data / "starter_credit_test.csv", sample_submission=data / "starter_format.csv",
        target="default", parameter="pd", time_col="date", id_col="id", segment_col="sector",
        features=["income", "balance", "debt_ratio", "delinquencies", "tenure_years", "sector"],
        imputation=["median", "predictive", {"strategy":"rolling_median","window":20,"name":"historique"}],
        overwrite=True)


if __name__ == "__main__":
    for path in build():
        print(path)
