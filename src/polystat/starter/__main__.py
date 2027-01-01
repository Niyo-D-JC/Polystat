"""Command-line entry point for local, analyst-ready notebooks."""
import argparse

from .generator import starter_notebook
from ..tasks.catalog import TASKS
import json


def main(args=None):
    """Parse dataset paths, role mappings and optional JSON settings. Generate an unexecuted notebook
    and print its location.

    Parameters
    ----------
    args : sequence, optional
        Positional arguments forwarded in the order received.
    """
    cli = argparse.ArgumentParser(description="Générer un notebook Polystat à partir de données locales.")
    cli.add_argument("data", help="CSV, TSV, Parquet ou JSON table")
    cli.add_argument("path", nargs="?", default="starter.ipynb", help="Notebook de destination")
    cli.add_argument("--target", nargs="+", help="Cible ou paire durée événement")
    cli.add_argument("--task", choices=["auto", "exploration", "binary", "multiclass",
                                      "regression", "survival", "market", *TASKS], default="auto")
    cli.add_argument("--task-options", type=json.loads, help="Objet JSON des paramètres propres à la tâche")
    cli.add_argument("--progress", action="store_true")
    cli.add_argument("--imputation", nargs="+", help="Stratégie ou liste de stratégies à comparer")
    cli.add_argument("--discretization", type=json.loads, help="Booléen ou configuration JSON de discrétisation")
    cli.add_argument("--history-col", help="Clé des historiques d’imputation")
    cli.add_argument("--domain", choices=["auto", "general", "credit", "market"], default="auto")
    cli.add_argument("--parameter", choices=["pd", "lgd", "ead", "ccf"])
    for name in ("id-col", "time-col", "group-col", "domain-col", "segment-col", "available-col", "exposure-col",
                 "default-col", "closed-col", "test", "sample-submission", "submission-id", "prediction-col", "sep"):
        cli.add_argument("--"+name)
    cli.add_argument("--features", nargs="+")
    cli.add_argument("--exclude", nargs="+", default=[])
    cli.add_argument("--folds", type=int, default=3)
    cli.add_argument("--gap", type=int, default=0)
    cli.add_argument("--calendar", choices=["sessions", "24/7"], default="sessions")
    cli.add_argument("--symbol", default="Série")
    cli.add_argument("--overwrite", action="store_true")
    options = vars(cli.parse_args(args))
    for key in ("target", "imputation"):
        if options[key] and len(options[key]) == 1:
            options[key] = options[key][0]
    try:
        print(starter_notebook(**options))
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
