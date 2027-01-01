"""Lectures locales interchangeables. Décommenter une seule variante à la fois."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import polystat as ps


def charger(dossier):
    """Charger un portefeuille local et contrôler le schéma avant toute modélisation.

    Paramètres
    ----------
    dossier : str ou Path
        Répertoire du fichier credit_train.csv. Pour une autre source, modifier la lecture indiquée
        et conserver les quatre rôles requis.

    Résultat
    --------
    pandas.DataFrame
        Contrats avec les champs id, date, income et default. La date est convertie en date Pandas.
        Le couple id-date est unique et default vaut 0 ou 1.
    """
    dossier = Path(dossier)
    # Par défaut, utiliser le CSV fictif fourni. Les variantes ci-dessous remplacent cette ligne.
    contrats = ps.read_starter_data(dossier / "credit_train.csv", id_col="id")

    # Variante CSV avec séparateur point-virgule et virgule décimale.
    # contrats = pd.read_csv(dossier / "contrats.csv", sep=";", decimal=",", encoding="utf-8-sig",
    #                       dtype={"id": "string"}, parse_dates=["date"], dayfirst=True)

    # Variante Excel .xlsx avec feuille nommée. Installer openpyxl dans l’environnement de travail.
    # contrats = pd.read_excel(dossier / "contrats.xlsx", sheet_name="Contrats", engine="openpyxl",
    #                         dtype={"id": "string"}, parse_dates=["date"])

    # Variante Excel historique .xls avec la première feuille. Le moteur xlrd est facultatif.
    # contrats = pd.read_excel(dossier / "contrats.xls", sheet_name=0, engine="xlrd", dtype={"id": "string"})

    # Variante Excel multi-feuilles avec un référentiel unique par secteur.
    # feuilles = pd.read_excel(dossier / "contrats.xlsx", sheet_name=["Contrats", "Secteurs"],
    #                         dtype={"id": "string"}, engine="openpyxl")
    # contrats = feuilles["Contrats"].merge(feuilles["Secteurs"], on="sector", how="left", validate="many_to_one")

    # Variante TSV. Le séparateur est une tabulation.
    # contrats = ps.read_starter_data(dossier / "contrats.tsv", id_col="id", sep="\t")

    # Variante Parquet local avec PyArrow et sélection des colonnes à la lecture.
    # contrats = ps.scan(dossier / "contrats.parquet", columns=["id", "date", "income", "default"]).collect()

    # Variante JSON tabulaire exporté avec DataFrame.to_json(..., orient="table").
    # contrats = ps.read_starter_data(dossier / "contrats.json", id_col="id")

    # Variante JSON Lines avec un objet par ligne.
    # contrats = pd.read_json(dossier / "contrats.jsonl", lines=True, dtype={"id": "string"})

    # Variante Polars avec lecture différée et clé conservée en texte.
    # import polars as pl
    # source = pl.scan_csv(dossier / "credit_train.csv", schema_overrides={"id": pl.String})
    # contrats = ps.scan(source).select("id", "date", "income", "default").collect()

    # Variante DuckDB sur le fichier CSV fourni, sans créer de base persistante.
    # import duckdb
    # with duckdb.connect(":memory:") as connexion:
    #     source = connexion.read_csv(str(dossier / "credit_train.csv"), dtype={"id": "VARCHAR"})
    #     contrats = ps.scan(source).collect()

    # Variante SQLite en lecture seule. La connexion doit rester ouverte jusqu’à la collecte.
    # import sqlite3
    # from contextlib import closing
    # uri = (dossier / "portefeuille.sqlite").resolve().as_uri() + "?mode=ro"
    # with closing(sqlite3.connect(uri, uri=True)) as connexion:
    #     source = ps.SQLSource(connexion, "SELECT id, date, income, [default] FROM contrats WHERE date >= ?",
    #                           ("2020-01-01",))
    #     contrats = ps.scan(source).collect()

    # Variante Spark avec une session spark déjà initialisée.
    # source = spark.read.parquet(str(dossier / "contrats.parquet"))
    # contrats = ps.scan(source).select("id", "date", "income", "default").collect()

    # Variante Excel différée. La lecture a lieu au premier collect().
    # lecture = ps.defer(pd.read_excel, dossier / "contrats.xlsx", sheet_name="Contrats",
    #                    dtype={"id": "string"}, engine="openpyxl", nrows=250001)
    # contrats = ps.as_frame(lecture, max_rows=250000, lazy=True).collect()

    # Variante pour un schéma métier différent. Adapter les noms avant les contrôles.
    # contrats = contrats.rename(columns={"contrat": "id", "arrete": "date", "revenu": "income", "defaut": "default"})

    colonnes = {"id", "date", "income", "default"}
    if colonnes.difference(contrats.columns):
        raise ValueError(f"Colonnes manquantes {sorted(colonnes.difference(contrats.columns))}")
    contrats["date"] = pd.to_datetime(contrats["date"], errors="raise")
    if contrats[["id", "date"]].isna().any().any() or contrats.duplicated(["id", "date"]).any():
        raise ValueError("Clé contrat-date absente ou dupliquée.")
    if not contrats["default"].isin([0, 1]).all():
        raise ValueError("La cible doit être renseignée et codée 0 ou 1.")
    return contrats


if __name__ == "__main__":
    donnees = charger(ROOT / "data")
    print(ps.profile(donnees))

    # Variante de synthèse par année avec nombre de dossiers et taux de défaut.
    # par_an = ps.scan(donnees.assign(annee=donnees.date.dt.year)).aggregate(
    #     "annee", {"effectif": ("id", "count"), "taux_defaut": ("default", "mean")})
    # print(par_an.collect())

    # Variante de génération d’un notebook PD. La cible et la date sont exclues des prédicteurs.
    # carnet = ps.starter_notebook(donnees, "demarrage_pd.ipynb", parameter="pd", target="default",
    #                              id_col="id", time_col="date", features=["income"], lazy=True)
    # print(carnet.collect())
