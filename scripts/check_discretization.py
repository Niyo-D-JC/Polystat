"""Execute the credit discretization notebook and verify class exports, dates and submission alignment."""
from pathlib import Path
import os
import sys

import nbformat
import pandas as pd
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"examples")]
from discretization import build
import polystat as ps


def main():
    """Validate a fresh starter in a separate kernel and reopen the saved partitions."""
    os.environ["PYTHONPATH"] = str(ROOT/"src")+os.pathsep+os.getenv("PYTHONPATH","")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    path = build()
    print(path.name,flush=True)
    book = nbformat.read(path,as_version=4)
    NotebookClient(book,timeout=360,kernel_name="python3",record_timing=False,
                   resources={"metadata":{"path":str(path.parent)}}).execute()
    nbformat.validate(book)
    folder = path.with_name(path.stem+"_outputs")
    score = pd.read_csv(folder/"submission.csv")
    assert score.id.equals(pd.read_csv(ROOT/"data"/"starter_format.csv").id)
    assert score.probabilite.between(0,1).all()
    assert .30 in ps.Discretizer.from_json(folder/"bins.json").cutpoints_["debt_ratio"]
    assert ps.Discretizer.from_json(folder/"proposition_manuelle.json").references_["debt_ratio"] == "B02"
    for target in ("lgd","ccf","ead"):
        assert ps.Discretizer.from_json(folder/(target+"_bins.json")).target == target
    assert pd.read_csv(folder/"fold_bins.csv").fold.nunique() == 3
    assert pd.read_csv(folder/"bin_psi.csv").psi.ge(0).all()
    path.write_text(nbformat.writes(book) + "\n", encoding="utf-8", newline="\n")
    log = ROOT/"notebook-results.txt"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    lines = [entry for entry in lines if not entry.startswith("PASS 25_")]
    lines.append(f"PASS {path.name} ({len(book.cells)} cells, {len(score)} predictions)")
    log.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    print(lines[-1])


if __name__ == "__main__":
    main()
