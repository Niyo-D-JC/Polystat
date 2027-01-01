"""Optional Dataiku DSS recipe adapter. No Dataiku import at package import time."""
from ..execution import lazy_option
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import pandas as pd

from .sources import MAX_SOURCE


def _resolve(value,kind):
    """Resolve DSS dataset or folder names lazily, or use supplied API objects.

    Parameters
    ----------
    value : str or DSS object
        Flow object name or a previously resolved DSS handle.
    kind : str
        Category identifying the object or evidence type.
    """
    if not isinstance(value,str):
        return value
    try:
        import dataiku
    except ImportError as exc:
        raise ImportError("Resolve Dataiku names inside a DSS recipe or pass API objects.") from exc
    return getattr(dataiku,kind)(value)


def _dataset(dataset,max_rows):
    """Read bounded DSS batches without silently sampling or truncating the evaluation table.

    Parameters
    ----------
    dataset : str or DSS object
        Named DSS dataset or dataset handle for the corresponding Flow input or output.
    max_rows : int
        Hard limit on the locally collected result. Exceeding it raises an error instead of
        sampling.
    """
    node = _resolve(dataset,"Dataset")
    frames,total = [],0
    for frame in node.iter_dataframes(chunksize=min(max_rows+1,10000)):
        total += len(frame)
        if total>max_rows:
            raise ValueError("Dataiku input exceeds the local row budget. Filter upstream.")
        frames.append(frame)
    if not total:
        raise ValueError("Empty Dataiku input.")
    return pd.concat(frames,ignore_index=True)


def _sources(folder,paths):
    """Read only explicitly named evidence from a possibly remote, non-seekable managed folder.

    Parameters
    ----------
    folder : str or DSS object
        Managed folder identifier or DSS folder handle with the required access.
    paths : sequence
        Explicit paths inside the evidence folder. Only the listed files are read.
    """
    node = _resolve(folder,"Folder")
    evidence = {}
    if isinstance(paths,str):
        paths = [paths]
    for name in paths:
        if name in evidence or Path(name).suffix.lower() not in (".ipynb",".py",".json"):
            raise ValueError("Select distinct .py, .ipynb or .json folder paths.")
        with node.get_download_stream(name) as stream:
            content = bytearray()
            while len(content)<=MAX_SOURCE:
                chunk = stream.read(min(MAX_SOURCE+1-len(content),65536))
                if not chunk:
                    break
                content.extend(chunk)
        if len(content)>MAX_SOURCE:
            raise ValueError("Source exceeds 16 MiB.")
        evidence[name] = bytes(content)
    return evidence


def _write(dataset,frame):
    """Serialize heterogeneous audit evidence and interval bounds to DSS-compatible strings.

    Parameters
    ----------
    dataset : str or DSS object
        Named DSS dataset or dataset handle for the corresponding Flow input or output.
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    """
    copy = frame.copy()
    for c in ("value","target","limit","reported_target","reported_limit"):
        if c in copy:
            copy[c] = copy[c].map(lambda v:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,tuple))
                                  else None if pd.isna(v) else str(v))
    _resolve(dataset,"Dataset").write_with_schema(copy)


@lazy_option
def audit_dataiku(audit,*,validation=None,development=None,population=None,exercises=None,
                  evidence_folder=None,paths=(),findings_output=None,backtests_output=None,
                  report_folder=None,report_path="audit.html",max_rows=250000,**options):
    """Run ModelAudit inside DSS from named datasets or supplied API objects.

    All outputs are opt-in. Writing with schema replaces the specified output dataset.
    Use separate DSS input and output nodes. Submitted code is read as evidence only.
    report_folder is a managed folder, possibly on remote storage.

    Parameters
    ----------
    audit : ModelAudit
        Audit configuration defining roles, tolerances and policies.
    validation : str or DSS object, optional
        Named DSS dataset or dataset handle for the corresponding Flow input or output.
    development : str or DSS object, optional
        Named DSS dataset or dataset handle for the corresponding Flow input or output.
    population : str or DSS object, optional
        Named DSS dataset or dataset handle for the corresponding Flow input or output.
    exercises : str or DSS object, optional
        Named DSS dataset or dataset handle for the corresponding Flow input or output.
    evidence_folder : str or DSS object, optional
        Managed folder identifier or DSS folder handle with the required access.
    paths : sequence, default=()
        Explicit paths inside the evidence folder. Only the listed files are read.
    findings_output : str or DSS object, optional
        Named DSS dataset or dataset handle for the corresponding Flow input or output.
    backtests_output : str or DSS object, optional
        Named DSS dataset or dataset handle for the corresponding Flow input or output.
    report_folder : str or DSS object, optional
        Managed folder identifier or DSS folder handle with the required access.
    report_path : str, default='audit.html'
        Relative destination of the exported HTML in the report folder.
    max_rows : int, default=250000
        Hard limit on the locally collected result. Exceeding it raises an error instead of
        sampling.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.
    **options : dict
        Additional keyword arguments for ModelAudit.run.

    Returns
    -------
    AuditResult
        Computed review, including evidence and threshold checks. Only explicitly configured output
        destinations receive data.
    """
    if not isinstance(max_rows,int) or not 1<=max_rows<=250000:
        raise ValueError("Choose a local budget between 1 and 250000 rows.")
    if bool(paths)!=(evidence_folder is not None):
        raise ValueError("Supply both evidence_folder and an explicit set of source paths.")
    if report_folder is not None and (not report_path.endswith(".html") or ".." in Path(report_path).parts):
        raise ValueError("Choose an HTML file inside the output folder.")
    inputs = [v for v in (validation,development,population,exercises) if v is not None]
    for output in (findings_output,backtests_output):
        if output is not None:
            if any(output is v or isinstance(output,str) and isinstance(v,str) and output==v for v in inputs):
                raise ValueError("Use distinct Dataiku datasets for inputs and outputs.")
            inputs.append(output)
    for key,value in (("validation",validation),("development",development),
                      ("population",population),("submitted",exercises)):
        if value is not None:
            if key in options:
                raise ValueError(f"Duplicate evidence input {key}.")
            options[key] = _dataset(value,max_rows)
    if evidence_folder is not None:
        if "sources" in options:
            raise ValueError("Supply sources once.")
        options["sources"] = _sources(evidence_folder,paths)
    result = audit.run(**options)
    if backtests_output is not None and result.backtests.empty:
        raise ValueError("Backtesting output requested without backtest results.")
    if report_folder is not None:
        with TemporaryDirectory() as folder:
            page = result.export(Path(folder)/"audit.html")
            _resolve(report_folder,"Folder").upload_data(report_path,page.read_bytes())
    if findings_output is not None:
        _write(findings_output,result.findings())
    if backtests_output is not None:
        _write(backtests_output,result.backtests)
    return result
