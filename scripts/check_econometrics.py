"""Execute the econometric and imputation starters and check their actual exports."""
from pathlib import Path
import os
import sys

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from econometrics import build


def main():
    """Run each notebook in a new local kernel, validate its outputs, and save the rendered cells."""
    os.environ["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + os.getenv("PYTHONPATH", "")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    passed = []
    for path in build():
        print(path.name, flush=True)
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        client = NotebookClient(book, timeout=360, kernel_name="python3", record_timing=False,
                                resources={"metadata": {"path": str(path.parent)}})
        client.execute()
        nbformat.validate(book)
        folder = path.with_name(path.stem+"_outputs")
        if book.metadata.polystat.task == "time_series":
            result = pd.read_csv(folder / "results.csv")
            assert result.horizon.tolist() == [1, 5, 10]
            assert np.isfinite(result.prediction).all() and not result.fallback.any()
            assert {"ecm","vecm","ardl","arima","sarima"} <= set(pd.read_csv(folder / "forecasts.csv").model)
            assert {"arch","garch","egarch"} <= set(pd.read_csv(folder / "volatility_backtest.csv").model)
        else:
            result = pd.read_csv(folder / "submission.csv")
            template = pd.read_csv(ROOT / "data" / "starter_format.csv")
            assert list(result) == list(template) and result.id.equals(template.id)
            assert result.probabilite.between(0, 1).all()
            assert set(pd.read_csv(folder / "imputations.csv").imputation) == {"median","predictive","historique"}
        assert any("application/vnd.plotly.v1+json" in o.get("data", {})
                   for c in book.cells for o in c.get("outputs", []))
        nbformat.write(book, path)
        passed.append(f"PASS {path.name} ({len(book.cells)} cells, {len(result)} predictions)")
        print(f"OK   {len(book.cells)} cellules   {len(result)} lignes", flush=True)
    log = ROOT / "notebook-results.txt"
    previous = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    previous = [entry for entry in previous if not entry.startswith(("PASS 23_", "PASS 24_"))]
    log.write_text("\n".join(previous+passed)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
