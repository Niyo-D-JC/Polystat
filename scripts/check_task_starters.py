"""Validate and execute each specialized notebook in an isolated Jupyter kernel."""
import json
import os
from pathlib import Path
import sys
import tempfile
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "examples"), str(ROOT / "src")]
from task_starters import examples
import polystat as ps


def main():
    """Replay the synthetic catalogue, checking all native tables and row submissions."""
    os.environ["PYTHONPATH"] = str(ROOT / "src")+os.pathsep+os.getenv("PYTHONPATH", "")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    rows = []
    catalog = ps.task_catalog()
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        for name, data, options in examples():
            print(name, flush=True)
            path = ps.starter_notebook(data, Path(folder)/(name+".ipynb"), task=name, **options)
            book = nbformat.read(path, as_version=4)
            nbformat.validate(book)
            client = NotebookClient(book, timeout=180, kernel_name="python3", record_timing=False,
                                    resources={"metadata":{"path":folder}})
            client.execute()
            nbformat.validate(book)
            nbformat.write(book, path)
            assert any("application/vnd.plotly.v1+json" in o.get("data", {})
                       for c in book.cells for o in c.get("outputs", []))
            out = Path(folder)/(name+"_outputs")
            assert (out/"results.csv").is_file() and (out/"metrics.csv").is_file()
            assert (out/"submission.csv").is_file() == catalog.loc[name, "row"]
            rows.append(dict(task=name, cells=len(book.cells),
                             exports=sorted(p.name for p in out.glob("*.csv"))))
        assert {r["task"] for r in rows} == set(catalog.index)
        reports = ROOT / "reports"
        reports.mkdir(exist_ok=True)
        archive = Path(folder)/"Polystat_Starter_Tasks.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for entry in rows:
                task = entry["task"]
                for file in [Path(folder)/(task+".ipynb"), Path(folder)/(task+"_inputs")/"train.json",
                             *(Path(folder)/(task+"_outputs")/name for name in entry["exports"])]:
                    bundle.write(file, file.relative_to(folder))
        # A Windows temporary directory can have a private access list.
        # Create the published copy under reports so it inherits the project permissions.
        staged = reports/(uuid4().hex+".partial")
        try:
            staged.write_bytes(archive.read_bytes())
            staged.replace(reports/archive.name)
        finally:
            staged.unlink(missing_ok=True)
    (ROOT/"task-notebook-results.json").write_text(json.dumps(rows, indent=2)+"\n", encoding="utf-8")
    print(len(rows), "OK")


if __name__ == "__main__":
    main()
