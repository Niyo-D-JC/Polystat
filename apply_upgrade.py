"""Merge advanced modules into an unpacked Polystat v0.1.0 or its zip.
Creates a new output directory; never modifies the original.
Usage: python apply_upgrade.py --base /path/to/Polystat_v0.1.0.zip --output ./Polystat_v0.2.0
"""
from pathlib import Path
import argparse,shutil,tempfile,zipfile,re
HERE=Path(__file__).resolve().parent
def upgrade(base,output):
    base,output=Path(base).resolve(),Path(output).resolve()
    if output.exists(): raise FileExistsError("Output must not already exist.")
    if base.is_dir() and (base==output or base in output.parents): raise ValueError("Output must be outside original repository.")
    with tempfile.TemporaryDirectory() as temp:
        if base.is_file():
            with zipfile.ZipFile(base) as z:
                for m in z.infolist():
                    dest=(Path(temp)/m.filename).resolve()
                    if not dest.is_relative_to(Path(temp).resolve()): raise ValueError("Unsafe ZIP path.")
                    if (m.external_attr>>16)&0o170000==0o120000: raise ValueError("Symbolic link in archive.")
                z.extractall(temp)
            candidates=[p.parent for p in Path(temp).rglob("pyproject.toml") if (p.parent/"src/polystat/__init__.py").exists()]
            if len(candidates)!=1: raise ValueError("Expected one base Polystat project in archive.")
            root=candidates[0]
        else: root=base
        init=root/"src/polystat/__init__.py"
        if not init.is_file() or not re.search(r'__version__\s*=\s*["\']0\.1\.0["\']',init.read_text()): raise ValueError("Expected Polystat v0.1.0; decline ambiguous overwrite.")
        if (root/"src/polystat/advanced").exists(): raise ValueError("Advanced module already exists.")
        shutil.copytree(root,output,ignore=shutil.ignore_patterns("__pycache__","*.egg-info","build","dist",".venv",".git",".wheel-check"))
    shutil.copytree(HERE/"src/polystat/advanced",output/"src/polystat/advanced",ignore=shutil.ignore_patterns("__pycache__"))
    for folder in ("notebooks","tests","examples","docs","data","reports","scripts"):
        incoming=HERE/folder
        if not incoming.exists(): continue
        for p in incoming.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts: continue
            rel=p.relative_to(HERE); dest=output/rel
            if dest.exists(): raise FileExistsError(f"Unexpected collision: {rel}")
            dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
    init=output/"src/polystat/__init__.py"; init.write_text(re.sub(r'(__version__\s*=\s*)["\']0\.1\.0["\']',r'\g<1>"0.2.0"',init.read_text(),count=1))
    py=output/"pyproject.toml"; text=py.read_text(); text,num=re.subn(r'(?m)^version\s*=\s*["\']0\.1\.0["\']', 'version = "0.2.0"',text,count=1)
    if num!=1: raise ValueError("Base metadata version mismatch.")
    text=text.replace("[project.optional-dependencies]","[project.optional-dependencies]\nadvanced = [\"matplotlib>=3.7\"]\nshap = [\"shap\"]")
    py.write_text(text)
    shutil.copy2(HERE/"README.md",output/"README_ADVANCED.md")
    if (output/"README.md").exists():
        with (output/"README.md").open("a",encoding="utf-8") as f: f.write("\n\n## Advanced v0.2.0\nSee README_ADVANCED.md for robust survival, scorecards, inference and Model Studio.\n")
    shutil.copy2(HERE/"test-results.txt",output/"advanced-test-results.txt")
    return output
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--base",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(upgrade(a.base,a.output))
