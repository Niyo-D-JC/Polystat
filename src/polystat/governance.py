"""Local immutable work versions, explicit trusted reloads and append-only reviews."""
from .progress import track
import hashlib
import json
import os
import platform
import re
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from .data import as_frame


def _safe(value):
    """Validate a registry name as a safe single path component.

    Parameters
    ----------
    value : object
        Metadata to validate or convert before serialization.
    """
    name = str(value)
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", name) or name.endswith(".")
            or re.match(r"^(con|nul|prn|aux|com[0-9]|lpt[0-9])($|\.)", name, re.I)):
        raise ValueError("Invalid local work, version or artifact name.")
    return name


def _digest(path):
    """Compute a streaming file digest for subsequent artifact integrity checks.

    Parameters
    ----------
    path : str or Path
        Local file location, resolved from the working directory when relative.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now():
    """Return a UTC timestamp for registry metadata."""
    return datetime.now(timezone.utc).isoformat()


def _json(path, values):
    """Serialize structured metadata to the registry in UTF-8 JSON.

    Parameters
    ----------
    path : str or Path
        Local file location, resolved from the working directory when relative.
    values : mapping
        Version metadata written to the JSON file.
    """
    def convert(value):
        """Convert supported scalar or structured values into JSON-compatible metadata.

        Parameters
        ----------
        value : object
            Metadata to validate or convert before serialization.
        """
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (datetime, Path)):
            return str(value)
        raise TypeError("Store JSON-compatible settings only.")
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False, default=convert),
                    encoding="utf-8")


def _runtime():
    """Collect interpreter and dependency versions needed to assess model portability."""
    packages = {"python": platform.python_version()}
    for key in ("polystat", "numpy", "pandas", "scikit-learn", "scipy", "joblib", "polars", "duckdb", "pyspark"):
        try:
            packages[key] = version(key)
        except PackageNotFoundError:
            pass
    return packages


def data_fingerprint(data):
    """Fingerprint values, order, index and schema. No raw rows are written.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.

    Returns
    -------
    dict
        Row count, schema and digest identifying the input representation.
    """
    d = as_frame(data)
    schema = [(key, str(value)) for key, value in d.dtypes.items()]
    digest = hashlib.sha256(json.dumps(schema).encode())
    digest.update(pd.util.hash_pandas_object(d, index=True).to_numpy().tobytes())
    return dict(rows=len(d), schema=schema, fingerprint=digest.hexdigest())


def _metric_values(metrics):
    """Keep scalar and multi-parameter scores comparable, including undefined statistics.

    Parameters
    ----------
    metrics : dict
        Named performance measures and their estimated values.
    """
    if metrics is None:
        return {}
    if isinstance(metrics, pd.DataFrame):
        if not metrics.index.is_unique or not metrics.columns.is_unique:
            raise ValueError("Use unique labels for stored metrics.")
        metrics = {f"{i}.{j}": metrics.loc[i, j] for i in metrics.index for j in metrics.columns}
    out = {}
    for key, value in dict(metrics).items():
        if not pd.api.types.is_scalar(value) or str(key) in out:
            raise ValueError("Expected unique names and scalar metrics.")
        out[str(key)] = None if pd.isna(value) else value
    return out


class WorkRegistry:
    """Every save creates a new directory. No mutable 'latest' model pointer.

    Parameters
    ----------
    root : str or Path, default='.polystat'
        Local directory containing one subdirectory per project.
    """
    def __init__(self, root=".polystat"):
        """Set the local root for projects, immutable revisions and independent reviews.

        Parameters
        ----------
        root : str or Path, default='.polystat'
            Local directory containing one subdirectory per project.
        """
        self.root = Path(root).resolve()

    def _dir(self, project, revision=None):
        """Resolve the project or revision folder from validated registry identifiers.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.
        revision : str, optional
            Identifier of one immutable model snapshot.
        """
        path = self.root/_safe(project)
        if revision is not None:
            path = path/_safe(revision)
        if path.resolve() != path:
            raise ValueError("Registry links are not supported.")
        return path

    def save(self, project, model, *, author, description, metrics=None, parameters=None, data=None,
             parent=None, artifacts=None, code_version=None, tags=(), revision=None):
        """Archive fitted model, manifest, dependencies, lineage and optional report files.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.
        model : object
            Fitted estimator or pipeline to serialize together with its revision metadata.
        author : str
            Person or team responsible for the saved work.
        description : str
            Purpose and material changes of this version.
        metrics : dict, optional
            Named performance measures and their estimated values.
        parameters : mapping, optional
            Fitting settings and assumptions recorded with the model.
        data : pandas.DataFrame, optional
            Input observations. Column roles refer to names in this table.
        parent : str, optional
            Earlier revision from which this version was derived.
        artifacts : mapping, optional
            Named supporting files to retain with the snapshot.
        code_version : str, optional
            Source revision used to train or implement the model.
        tags : sequence, default=()
            Search labels for identifying comparable work.
        revision : str, optional
            Identifier of one immutable model snapshot.

        Returns
        -------
        str
            Revision key to use for inspection, comparison or subsequent authorized loading.
        """
        base = self._dir(project)
        if not author.strip() or not description.strip():
            raise ValueError("Record the owner and motivation.")
        if parent is not None:
            self.inspect(project, parent)
        key = _safe(revision if revision is not None else datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S")+"-"+uuid4().hex[:10])
        final = self._dir(project, key)
        if final.exists():
            raise FileExistsError(final)
        base.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".saving-", dir=base))
        try:
            joblib.dump(model, tmp/"model.joblib", compress=3)
            files = {"model.joblib": _digest(tmp/"model.joblib")}
            for name, source in (artifacts or {}).items():
                name = _safe(name)
                dest = tmp/"artifacts"/name
                dest.parent.mkdir(exist_ok=True)
                if dest.exists():
                    raise FileExistsError(name)
                shutil.copyfile(source, dest)
                files["artifacts/"+name] = _digest(dest)
            record = dict(project=project, revision=key, parent=parent, created=_now(),
                          author=author, description=description, code_version=code_version,
                          model_type=type(model).__module__+"."+type(model).__qualname__,
                          data=data_fingerprint(data) if data is not None else None,
                          parameters=dict(parameters) if parameters is not None else {},
                          metrics=_metric_values(metrics), tags=list(tags),
                          environment=_runtime(), files=files)
            _json(tmp/"manifest.json", record)
            os.rename(tmp, final)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        return key

    def inspect(self, project, revision, *, verify=True):
        """Read a saved revision manifest and optionally verify the integrity of its recorded files
        without loading the model.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.
        revision : str
            Identifier of one immutable model snapshot.
        verify : bool, default=True
            Recompute integrity checks against the stored manifest.

        Returns
        -------
        dict
            Version manifest and recorded provenance, without loading the estimator.
        """
        folder = self._dir(project, revision)
        record = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
        if record["project"] != project or record["revision"] != revision or "model.joblib" not in record["files"]:
            raise ValueError("Invalid version metadata.")
        if verify:
            for name, digest in record["files"].items():
                item = (folder/name).resolve()
                if not item.is_relative_to(folder) or not item.is_file() or _digest(item) != digest:
                    raise ValueError(f"Missing or modified artifact {name}.")
        return record

    def import_model(self, project, path, *, trusted=False, expected_type=None, **metadata):
        """Create a version from a trusted legacy joblib object, retaining its original file.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.
        path : str or Path
            Local file location, resolved from the working directory when relative.
        trusted : bool, default=False
            Confirm the source is trusted before deserialization, which may execute Python code.
        expected_type : type, optional
            Required Python class of the deserialized object, checked after loading.
        **metadata : dict
            Additional provenance passed to the registry when saving the imported model.

        Returns
        -------
        str
            Revision key to use for inspection, comparison or subsequent authorized loading.
        """
        from .common import load_model
        if trusted is not True:
            raise PermissionError("The origin of the external model must be trusted.")
        path = Path(path)
        fitted = load_model(path, expected_type=expected_type)
        artifacts = dict(metadata.pop("artifacts", {}))
        if "original.joblib" in artifacts:
            raise ValueError("Reserved legacy artifact name.")
        artifacts["original.joblib"] = path
        return self.save(project, fitted, artifacts=artifacts, **metadata)

    def history(self, project):
        """Return the saved revision metadata for one project in a tabular history.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.

        Returns
        -------
        pandas.DataFrame
            Chronological version or decision records for the requested project scope.
        """
        rows = []
        for path in self._dir(project).glob("*/manifest.json"):
            if path.parent.name.startswith("."):
                continue
            record = self.inspect(project, path.parent.name, verify=False)
            reviews = self.reviews(project, path.parent.name)
            rows.append({**{k: record[k] for k in ("revision", "parent", "created", "author",
                                                   "description", "code_version", "model_type")},
                         "status": "draft" if reviews.empty else reviews.iloc[-1].decision,
                         **{"metric."+k: v for k, v in record["metrics"].items()}})
        return pd.DataFrame(rows).sort_values("created", ignore_index=True) if rows else pd.DataFrame()

    def review(self, project, revision, *, reviewer, decision, rationale):
        """Append a dated review record with reviewer, explicit decision and rationale for an
        existing revision.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.
        revision : str
            Identifier of one immutable model snapshot.
        reviewer : str
            Identity of the reviewer recording the decision.
        decision : str
            Review status, one of approved, rejected, review or retired.
        rationale : str
            Reason for the decision, including reservations or required changes.
        """
        record = self.inspect(project, revision)
        if (not reviewer.strip() or not rationale.strip() or decision not in ("approved", "rejected", "review", "retired")
                or decision == "approved" and reviewer.strip().casefold() == record["author"].strip().casefold()):
            raise ValueError("Document rationale and use an independent reviewer for approval.")
        directory = self._dir(project, revision)/"reviews"
        directory.mkdir(exist_ok=True)
        key = uuid4().hex
        _json(directory/(key+".tmp"), dict(created=_now(), reviewer=reviewer,
                                            decision=decision, rationale=rationale))
        os.rename(directory/(key+".tmp"), directory/(key+".json"))

    def reviews(self, project, revision):
        """Retrieve the chronological appraisal records attached to one saved revision.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.
        revision : str
            Identifier of one immutable model snapshot.

        Returns
        -------
        pandas.DataFrame
            Chronological version or decision records for the requested project scope.
        """
        paths = (self._dir(project, revision)/"reviews").glob("*.json")
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        return pd.DataFrame(rows).sort_values("created", ignore_index=True) if rows else pd.DataFrame()

    def load(self, project, revision, *, trusted=False, require_approved=False, strict_environment=False):
        """Only for files you trust. Joblib can execute code. A checksum cannot prove origin.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.
        revision : str
            Identifier of one immutable model snapshot.
        trusted : bool, default=False
            Confirm the source is trusted before deserialization, which may execute Python code.
        require_approved : bool, default=False
            Restrict loading to revisions with the required approval status.
        strict_environment : bool, default=False
            Reject incompatible runtime metadata instead of allowing an environment mismatch.

        Returns
        -------
        object
            Deserialized model from the selected revision. Only load trusted files.
        """
        if trusted is not True:
            raise PermissionError("Only reload a trusted local archive with trusted=True.")
        record = self.inspect(project, revision)
        if strict_environment and record["environment"] != _runtime():
            raise RuntimeError("Dependency versions differ from the saved model.")
        if require_approved:
            reviews = self.reviews(project, revision)
            if reviews.empty or reviews.iloc[-1].decision != "approved":
                raise PermissionError("The specified version has no current approval.")
        return joblib.load(self._dir(project, revision)/"model.joblib")

    def compare(self, project, before, after):
        """Compare recorded metrics and metadata between two project revisions without retraining
        either model.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.
        before : str
            Earlier and later revision identifiers for the comparison.
        after : str
            Earlier and later revision identifiers for the comparison.

        Returns
        -------
        pandas.DataFrame
            Changes between revision records in the supplied comparison order.
        """
        left, right = [self.inspect(project, r) for r in (before, after)]
        rows = []
        for section in ("parameters", "metrics", "environment", "data"):
            a, b = left[section] or {}, right[section] or {}
            for key in sorted(set(a) | set(b)):
                x, y = a.get(key), b.get(key)
                delta = y-x if all(type(t) in (float, int) for t in (x, y)) else None
                rows.append(dict(section=section, field=key, before=x, after=y, delta=delta,
                                 changed=x != y or (key in a) != (key in b)))
        return pd.DataFrame(rows)

    def reassess(self, project, revisions, data, *, evaluator=None, trusted=False):
        """Run archived estimators on independent copies of the exact same population.

        Parameters
        ----------
        project : str
            Stable project identifier grouping comparable revisions.
        revisions : sequence
            Revision identifiers evaluated on the same observations.
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        evaluator : callable, optional
            Procedure computing comparable metrics for each restored model and sample.
        trusted : bool, default=False
            Confirm the source is trusted before deserialization, which may execute Python code.

        Returns
        -------
        pandas.DataFrame
            Metrics by revision on the identical evaluation population.
        """
        frame = as_frame(data)
        rows = []
        for key in track(revisions, "Versions"):
            fitted = self.load(project, key, trusted=trusted)
            result = fitted.evaluate(frame.copy()) if evaluator is None else evaluator(fitted, frame.copy())
            rows.append(pd.Series(_metric_values(result), name=key))
        return pd.DataFrame(rows).rename_axis("revision")
