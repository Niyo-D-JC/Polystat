"""Bounded evidence ingestion and static Python, notebook and Dataiku recipe checks."""
from ..execution import lazy_option
import ast
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import re
import tokenize

import pandas as pd

from ..data import as_frame

MAX_SOURCE = 16*1024*1024


def read_table(value, *, max_rows=250000):
    """Read an audit table from a Polystat backend, records, CSV, Parquet, JSON or Excel.

    Parameters
    ----------
    value : object
        Local audit file, records or table from a supported backend.
    max_rows : int, default=250000
        Hard limit on the locally collected result. Exceeding it raises an error instead of
        sampling.

    Returns
    -------
    pandas.DataFrame
        Locally materialized evidence in original column order subject to the row cap.
    """
    if isinstance(value,(str,Path)):
        path = Path(value)
        ext = path.suffix.lower()
        if ext==".csv":
            value = pd.read_csv(path,nrows=max_rows+1)
        elif ext in (".xlsx",".xls"):
            value = pd.read_excel(path,nrows=max_rows+1)
        elif ext==".parquet":
            value = pd.read_parquet(path)
        elif ext==".json":
            value = pd.read_json(path)
        else:
            raise ValueError(f"Unsupported evidence table {ext}.")
    if isinstance(value,(list,tuple)):
        value = pd.DataFrame(value)
    return as_frame(value,max_rows=max_rows)


@dataclass
class SourceReview:
    """Evidence inventory, located findings, observed operations and literal audit declarations.

    Attributes
    ----------
    inventory : pandas.DataFrame
        File identities, content hashes and processing status.
    findings : pandas.DataFrame
        Located concerns with identifiers and supporting evidence.
    operations : pandas.DataFrame
        Located source operations relevant to the review.
    declarations : dict
        Literal audit metadata supplied in the files.
    locations : pandas.DataFrame
        Evidence locators by declaration, file, cell and line.
    """
    inventory: pd.DataFrame
    findings: pd.DataFrame
    operations: pd.DataFrame
    declarations: dict
    locations: pd.DataFrame = field(default_factory=pd.DataFrame)


def _redacted(text):
    """Keep executable structure, masking comments, strings and sensitive assignments before export.

    Parameters
    ----------
    text : str
        Source text read for static inspection.
    """
    lines = text.splitlines()
    hidden = "⟪masqué⟫"
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError,IndentationError,SyntaxError):
        return [hidden]*len(lines)
    for token in reversed(tokens):
        kind = tokenize.tok_name[token.type]
        if kind in {"STRING","COMMENT","ERRORTOKEN"} or kind.startswith(("FSTRING","TSTRING")):
            (i,a),(j,b) = token.start,token.end
            for n in range(i,j+1):
                if 1<=n<=len(lines):
                    lines[n-1] = (lines[n-1][:a] if n==i else "")+hidden+(lines[n-1][b:] if n==j else "")
    return [hidden if re.search(r"password|api.?key|secret|token|credential|authorization",line,re.I)
            else line.strip()[:360] for line in lines]


def _items(inputs):
    """Yield named bounded files from local paths or in-memory bytes, without following references.

    Parameters
    ----------
    inputs : sequence
        Local evidence files or named in-memory contents, inspected without executing submitted
        code.
    """
    if isinstance(inputs,(str,Path,dict)):
        inputs = [inputs]
    for item in inputs:
        if isinstance(item,dict):
            for name,data in item.items():
                if not isinstance(data,(bytes,str)):
                    raise TypeError("In-memory sources must contain text or bytes.")
                yield name,data.encode() if isinstance(data,str) else data
        else:
            path = Path(item)
            with path.open("rb") as stream:
                yield path.name,stream.read(MAX_SOURCE+1)


def _path(node):
    """Extract qualified call names without evaluating expressions.

    Parameters
    ----------
    node : ast.AST
        Syntax node representing the referenced object.
    """
    if isinstance(node,ast.Name):
        return node.id
    if isinstance(node,ast.Attribute):
        return _path(node.value)+"."+node.attr
    if isinstance(node,ast.Call):
        return _path(node.func)
    return ""


def _code(text,cell,issue,operations,declare):
    """Scan statements, flag opaque notebook magics and record line-specific review leads.

    Parameters
    ----------
    text : str
        Source text read for static inspection.
    cell : int
        Notebook cell locator, omitted for a plain source file.
    issue : callable
        Callback recording an inspection finding or declaration.
    operations : pandas.DataFrame
        Located source operations relevant to the review.
    declare : callable
        Callback recording an inspection finding or declaration.
    """
    if text.lstrip().startswith("%%"):
        issue(cell,1,"magic","review","Vérifier cette cellule dans son langage d’origine.")
        return False
    lines = text.splitlines()
    for i,line in enumerate(lines):
        if line.lstrip().startswith(("%","!","?")):
            issue(cell,i+1,"magic","review","Instruction IPython à vérifier séparément.")
            lines[i] = " "*(len(line)-len(line.lstrip()))+"pass"
    try:
        tree = ast.parse("\n".join(lines))
    except (SyntaxError,ValueError,RecursionError) as exc:
        issue(cell,getattr(exc,"lineno",0),"syntax","fail","Source Python non analysable. Vérifier la syntaxe.")
        return False
    for stmt in tree.body:
        if isinstance(stmt,(ast.Assign,ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt,ast.Assign) else [stmt.target]
            if any(_path(t)=="POLYSTAT_AUDIT" for t in targets):
                try:
                    record = ast.literal_eval(stmt.value)
                except (TypeError,ValueError,RecursionError):
                    issue(cell,stmt.lineno,"manifest","fail","Le dossier déclaré doit être un dictionnaire littéral.")
                else:
                    declare(record,cell,stmt.lineno,"POLYSTAT_AUDIT")
    for node in ast.walk(tree):
        number = getattr(node,"lineno",0)
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and not ast.get_docstring(node):
            issue(cell,number,"documentation","review","Documenter les entrées, sorties et hypothèses.")
        if isinstance(node,ast.ExceptHandler) and (node.type is None or
                all(isinstance(s,ast.Pass) for s in node.body)):
            issue(cell,number,"exception","review","Tracer les erreurs et éviter les exceptions silencieuses.")
        if isinstance(node,ast.ImportFrom) and any(alias.name=="*" for alias in node.names):
            issue(cell,number,"wildcard","review","Nommer les imports pour faciliter la reproduction.")
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):
            if any(re.search(r"(password|api_key|secret|token)$",_path(t),re.I) for t in node.targets):
                issue(cell,number,"credential","fail","Retirer la valeur sensible du code et vérifier sa diffusion.")
        if not isinstance(node,ast.Call):
            continue
        call = _path(node.func)
        name = call.split(".")[-1]
        args = {k.arg:k.value for k in node.keywords}
        if name in {"fit","fit_transform","fit_predict","partial_fit","train_test_split","predict",
                    "predict_proba","cross_validate","transform","Dataset","Folder","write_with_schema",
                    "get_dataframe","iter_dataframes","read_csv","read_parquet","merge","join","to_csv"}:
            operations.append(dict(cell=cell,line=number,call=call,
                                   input=_path(node.args[0]) if node.args else ""))
        if name in ("eval","exec"):
            issue(cell,number,"dynamic","review","Le contenu exécuté dynamiquement nécessite une revue séparée.")
        if name in ("train_test_split","RandomForestClassifier","RandomForestRegressor","KMeans","sample"):
            if ("random_state" not in args or isinstance(args["random_state"],ast.Constant)
                    and args["random_state"].value is None) and not (
                    isinstance(args.get("shuffle"),ast.Constant) and args["shuffle"].value is False):
                issue(cell,number,"seed","review","Documenter la graine et le protocole de reproduction.")
        if name in ("fit","fit_transform","fit_predict","partial_fit") and node.args:
            labels = [v.id for v in ast.walk(node.args[0]) if isinstance(v,ast.Name)]
            if any(re.search(r"(^|_)(test|valid|validation|oot|holdout)($|_)",s,re.I) for s in labels):
                issue(cell,number,"heldout_fit","review","Vérifier un ajustement sur une population réservée.")
        if name=="merge" and "validate" not in args:
            issue(cell,number,"join","review","Contrôler la cardinalité de la jointure.")
        if name=="get_dataframe" and not any(k in args for k in ("limit","ratio")):
            issue(cell,number,"materialization","review","Vérifier le volume chargé localement dans la recette.")
        if name=="shift":
            period = node.args[0] if node.args else args.get("periods")
            if isinstance(period,ast.UnaryOp) and isinstance(period.op,ast.USub):
                issue(cell,number,"lead","review","Décalage vers le futur. Distinguer cible et prédicteur.")
    return True


@lazy_option
def inspect_sources(sources):
    """Analyze .py, .ipynb and .json evidence statically. Include redacted excerpts and locators.

    Pass paths or a mapping of file names to bytes/text. Notebook outputs are counted
    and checked for errors only. A JSON manifest, notebook metadata.polystat_audit or
    top-level POLYSTAT_AUDIT dictionary can declare evidence. Conflicts are rejected.

    Parameters
    ----------
    sources : sequence
        Local evidence files or named in-memory contents, inspected without executing submitted
        code.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.

    Returns
    -------
    SourceReview
        Source inventory, findings, detected operations, declarations and locators. Static
        inspection cannot establish that the submitted program ran.
    """
    files,issues,calls,manifest,locations = [],[],[],{},[]
    seen = set()
    for name,data in _items(sources):
        name = str(name)
        if name in seen or len(data)>MAX_SOURCE:
            raise ValueError("Provide unique source names of at most 16 MiB each.")
        seen.add(name)
        ext = Path(name).suffix.lower()
        declared = set()
        digest = hashlib.sha256(data).hexdigest()
        start = len(issues)
        def issue(cell,line,rule,status,action):
            """Record a location and guidance, with excerpts resolved after cell parsing.

            Parameters
            ----------
            cell : int
                Notebook cell locator, omitted for a plain source file.
            line : int
                Line number within the source file or notebook cell.
            rule : str
                Identifier of the static check that triggered.
            status : str
                Technical outcome to record for the finding.
            action : str
                Proposed follow-up for the reviewer.
            """
            issues.append(dict(file=name,cell=cell,line=line,rule=rule,status=status,action=action))
        def declare(record,cell=0,line=0,pointer="$"):
            """Accept JSON-compatible evidence only, avoiding ambiguous overrides.

            Parameters
            ----------
            record : mapping
                Extracted literal declaration.
            cell : int, default=0
                Notebook cell locator, omitted for a plain source file.
            line : int, default=0
                Line number within the source file or notebook cell.
            pointer : str, default='$'
                Location of the declaration within a structured document.
            """
            if not isinstance(record,dict) or not all(isinstance(k,str) for k in record):
                raise ValueError("Audit metadata must be a mapping.")
            json.dumps(record,allow_nan=False)
            for k,v in record.items():
                if k in manifest and manifest[k]!=v:
                    raise ValueError(f"Conflicting declarations for {k}.")
                manifest[k] = v
                declared.add(k)
                locations.append(dict(file=name,sha256=digest,cell=cell,line=line,
                                      section=k,pointer=pointer+"."+k))
        cells,outputs,execution = [],0,[]
        if ext==".py":
            encoding,_ = tokenize.detect_encoding(io.BytesIO(data).readline)
            cells = [(0,data.decode(encoding))]
        elif ext==".ipynb":
            book = json.loads(data)
            if not isinstance(book,dict) or not isinstance(book.get("cells"),list):
                raise ValueError("A notebook with a cells array is required.")
            declare(book.get("metadata",{}).get("polystat_audit",{}),pointer="metadata.polystat_audit")
            for i,cell in enumerate(book["cells"],1):
                if cell.get("cell_type")!="code":
                    continue
                cells.append((i,"".join(cell.get("source",""))))
                count = cell.get("execution_count")
                if count is not None:
                    if not isinstance(count,int) or execution and count<=execution[-1]:
                        issue(i,0,"order","review","Rejouer les cellules dans un noyau neuf et vérifier l’ordre.")
                    if isinstance(count,int):
                        execution.append(count)
                elif cells[-1][1].strip():
                    issue(i,0,"unexecuted","review","Cellule sans compteur d’exécution enregistré.")
                for j,out in enumerate(cell.get("outputs",[])):
                    outputs += 1
                    if out.get("output_type")=="error":
                        issue(i,0,"cell_error","fail","Une erreur est enregistrée dans la cellule.")
                    structured = out.get("data",{}).get("application/json")
                    if isinstance(structured,dict) and "polystat_audit" in structured:
                        declare(structured["polystat_audit"],i,0,f"outputs[{j}].data.application/json.polystat_audit")
        elif ext==".json":
            declare(json.loads(data))
        else:
            raise ValueError("Submit .py, .ipynb or .json audit sources.")
        operations = []
        parsed = sum(_code(text,i,issue,operations,declare) for i,text in cells)
        if ext!=".json" and not any(text.strip() for _,text in cells):
            issue(0,0,"empty","review","Fournir le code des traitements.")
        splits = [r for r in operations if r["call"].split(".")[-1]=="train_test_split"]
        if splits:
            first = min((r["cell"],r["line"]) for r in splits)
            for r in operations:
                if r["call"].endswith("fit_transform") and (r["cell"],r["line"])<first:
                    issue(r["cell"],r["line"],"before_split","review","Transformation ajustée avant le découpage apparent.")
        masked = {i:_redacted(code) for i,code in cells}
        for row in issues[start:]+operations:
            code,number = masked.get(row["cell"],[]),row["line"]
            row["sha256"] = digest
            row["excerpt"] = (code[number-1] if number and number<=len(code)
                              else "Métadonnées ou sortie de cellule" if row["cell"] else "")
            if row.get("rule") in {"magic","credential","syntax"}:
                row["excerpt"] = "⟪masqué⟫"
        calls.extend(dict(file=name,**r) for r in operations)
        files.append(dict(file=name,format=ext,sha256=digest,
                          size=len(data),code_cells=len(cells),parsed=parsed,outputs=outputs,
                          declared=", ".join(sorted(declared))))
    return SourceReview(pd.DataFrame(files,columns=["file","format","sha256","size","code_cells","parsed","outputs","declared"]),
        pd.DataFrame(issues,columns=["file","cell","line","rule","status","action","excerpt","sha256"]),
        pd.DataFrame(calls,columns=["file","cell","line","call","input","excerpt","sha256"]),manifest,
        pd.DataFrame(locations,columns=["file","sha256","cell","line","section","pointer"]))
