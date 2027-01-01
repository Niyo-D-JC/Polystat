"""Run freshly generated, synthetic starters through independent Python kernels."""
from pathlib import Path
import os
import sys

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from starter_notebooks import build


def main():
    """Regenerate the synthetic starter examples and verify their independent execution."""
    os.environ["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + os.getenv("PYTHONPATH", "")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    passed = []
    for path in build():
        print(path.name, flush=True)
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        client = NotebookClient(book, timeout=180, kernel_name="python3", record_timing=False,
                                resources={"metadata": {"path": str(path.parent)}})
        client.execute()
        nbformat.validate(book)
        result = pd.read_csv(path.with_name(path.stem+"_outputs")/"submission.csv")
        task = book.metadata.polystat.task
        if task == "binary":
            template = pd.read_csv(ROOT / "data" / "starter_format.csv")
            assert list(result) == list(template) and result.id.equals(template.id)
            assert result.probabilite.between(0, 1).all()
        elif task == "market":
            assert list(result.Horizon) == ["1 jour", "1 semaine", "1 mois"]
            assert (result.prediction > 0).all()
        elif task == "survival":
            test = pd.read_csv(ROOT / "data" / "survival_test.csv")
            assert result.id.equals(test.id)
        assert np.isfinite(result.iloc[:, 1:].to_numpy()).all()
        assert any("application/vnd.plotly.v1+json" in o.get("data", {})
                   for c in book.cells for o in c.get("outputs", []))
        nbformat.write(book, path)
        passed.append(f"PASS {path.name} ({len(book.cells)} cells, {len(result)} predictions)")
        print(f"OK   {len(book.cells)} cellules   {len(result)} lignes", flush=True)
    log = ROOT / "notebook-results.txt"
    previous = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    previous = [entry for entry in previous if "_starter_" not in entry]
    log.write_text("\n".join(previous+passed)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
