"""Cross-reference audit checks, immutable source locations and computed exhibits."""
from pathlib import Path
import hashlib
import inspect
import json

import pandas as pd


def digest(value):
    """Fingerprint a local file, byte payload or canonical JSON-compatible run descriptor.

    Parameters
    ----------
    value : object
        Local file, bytes or serializable descriptor to fingerprint.

    Returns
    -------
    str
        SHA-256 digest in hexadecimal for identifying the reviewed content.
    """
    if isinstance(value,Path):
        with value.open("rb") as stream:
            h = hashlib.sha256()
            for chunk in iter(lambda:stream.read(65536),b""):
                h.update(chunk)
            return h.hexdigest()
    if not isinstance(value,bytes):
        value = json.dumps(value,default=str,ensure_ascii=False,sort_keys=True).encode()
    return hashlib.sha256(value).hexdigest()


def implementation(fn):
    """Locate a trusted library function, never load a submitted module.

    Parameters
    ----------
    fn : callable
        Function to invoke with the supplied arguments.

    Returns
    -------
    dict
        Trusted implementation name, file, line and excerpt for reproducing a check.
    """
    path = Path(inspect.getsourcefile(fn))
    text,line = inspect.getsourcelines(fn)
    excerpt = "\n".join(f"{line+i}  {v.rstrip()}" for i,v in enumerate(text) if v.strip())
    return dict(file=path.name,line=line,locator=fn.__qualname__,excerpt=excerpt,sha256=digest(path))


def bind_evidence(result,review,inputs):
    """Index the exact supplied sources and result tables behind each technical recommendation.

    Parameters
    ----------
    result : AuditResult
        Evidence accumulator to which controls and supporting tables are added.
    review : SourceReview
        Inventory, declarations and locations extracted from submitted evidence.
    inputs : sequence
        Local evidence files or named in-memory contents, inspected without executing submitted
        code.
    """
    locations,domains = [],{}
    def add(check,kind,**item):
        """Add one evidence record and a stable reference scoped to the current audit.

        Parameters
        ----------
        check : str
            Control identifier to link to the new evidence.
        kind : str
            Category identifying the object or evidence type.
        **item : mapping
            Evidence metadata and source locator.
        """
        key = f"E{len(locations)+1:04d}"
        locations.append(dict(ref=key,control=check,kind=kind,**item))
        domains.setdefault(check,[]).append(key)
    for row in review.findings.to_dict("records"):
        add("code","repère statique",**{k:row[k] for k in ("file","cell","line","sha256","excerpt")},
            locator=row["rule"])
    if review.findings.empty:
        for row in review.inventory.itertuples():
            if row.format!=".json":
                add("code","inventaire",file=row.file,sha256=row.sha256,locator=f"{row.parsed} cellules analysées")
    checks = {"variables":["lineage","hypotheses"],"exercises":["thresholds","backtest","reconcile"],
              "rules":["thresholds","backtest"],"design":["design"],"regulations":["framework"]}
    for item in review.locations.to_dict("records"):
        for control in checks.get(item["section"],[]):
            add(control,"déclaration",file=item["file"],line=item["line"],cell=item["cell"],
                sha256=item["sha256"],locator=item["pointer"])
    for role,original in inputs.items():
        if isinstance(original,(str,Path)):
            path = Path(original)
            if path.is_file():
                add(role,"fichier local",file=str(path),sha256=digest(path),locator=role)
    for item in result.tables["Empreintes"].to_dict("records"):
        add(item["sample"],"table reçue",file=item["sample"],sha256=item["sha256"],
            locator=f'{item["n"]} observations')
    population = ["Développement","Validation","Population"]
    for entry in result.records:
        control,name = entry["id"],entry["evidence"]
        evidence = result.tables.get(name)
        if control=="metrics" and result.validation is not None:
            evidence = result.validation.issues
        if evidence is not None and not evidence.empty:
            rows = evidence.index
            if name=="Exercices":
                if control=="thresholds":
                    rows = evidence.index[evidence.policy_match.ne("non fourni")]
                if control=="reconcile":
                    rows = evidence.index[evidence.reconciliation.ne("non fourni")]
            locator = f"{len(rows)} lignes"
            if 0<len(rows)<=20:
                locator = "indices "+", ".join(map(str,rows))
            add(control,"résultat",file=name,locator=locator,
                sha256=digest(evidence.to_json(orient="split",date_format="iso",double_precision=15).encode()))
        if control in {"design","framework","code"}:
            roles = []
        elif control in {"population","coverage","quality"}:
            roles = population
        else:
            roles = population[:2]
        if control in {"thresholds","backtest","reconcile"}:
            roles = roles+["rules","exercises"]
        if control=="xai":
            roles = roles+["contributions"]
        refs = [ref for key in [control,*roles] for ref in domains.get(key,[])]
        if not refs or entry["status"]=="unavailable":
            add(control,"preuve à compléter",file=name,locator=entry["action"])
            refs.append(locations[-1]["ref"])
        entry["proof_refs"] = ", ".join(refs)
    result.tables["Pièces probantes"] = pd.DataFrame(locations).reindex(
        columns=["ref","control","kind","file","cell","line","locator","excerpt","sha256"])
