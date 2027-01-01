"""Generate a portable, unexecuted notebook and optional local input snapshots."""
from ..execution import lazy_option
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from ..market.forecast import LABELS
from ..tasks.catalog import TASKS
from ..tasks.core import Study
from . import cells
from .design import inspect_dataset, read_starter_data
from .market import prepare_market
from .workflow import prepare_starter, starter_split, submission_frame


def _write_text(path, text):
    """Publish UTF-8 content by replacing the destination with a completed temporary file in the same
    directory.

    Parameters
    ----------
    path : str or Path
        Local file location, resolved from the working directory when relative.
    text : str
        UTF-8 content to write to the destination.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@lazy_option
def starter_notebook(data, path="starter.ipynb", *, test=None, sample_submission=None,
                     submission_id=None, prediction_col=None, class_columns=None,
                     overwrite=False, sep=None, progress=False, **options):
    """Write an editable notebook and return its absolute pathlib.Path.

    data is a local data file or a bounded table supported by read_starter_data.
    path must end in .ipynb. Existing notebooks and snapshots are protected
    unless overwrite=True. Files are referenced by relative path. Other inputs
    are copied in clear text to <stem>_inputs without connection credentials.
    sep overrides delimiter detection for training and scoring files.

    Pass target, task, features and role names through options to inspect_dataset.
    task_catalog() describes the required fields for specialized workflows.
    test provides independent rows to score. sample_submission supplies exact
    keys, column names and order. submission_id and prediction_col rename the
    key and scalar output. Use class_columns to map multiclass probabilities.
    For specialized row tasks prediction_col selects the primary result only.

    Generation performs structural checks without fitting a model. Executing
    the cells writes diagnostics to <stem>_outputs and produces submission.csv
    for row predictions and market horizons. progress=True requests optional
    tqdm displays. Exploration does not write predictions. An incompatible
    schema or split raises ValueError, an existing destination FileExistsError.

    Parameters
    ----------
    data : object
        Local source path, in-memory table or supported backend inspected to build the plan.
    path : str or Path, default='starter.ipynb'
        Local file location, resolved from the working directory when relative.
    test : object, optional
        Independent scoring table or local path. For a forecast supply the dated exogenous scenario
        when required.
    sample_submission : object, optional
        Template file or table defining required row keys and column order.
    submission_id : str, optional
        Key name expected in the submission when different from the source identifier.
    prediction_col : str, optional
        Destination field for one prediction or risk score.
    class_columns : mapping, optional
        Mapping between fitted class labels and required output fields.
    overwrite : bool, default=False
        Permit replacement of an existing notebook and its input snapshots.
    sep : str, optional
        Delimiter for text input. Override when the separator differs from the file convention.
    progress : bool, default=False
        Request tqdm displays when available, or inherit the enclosing setting when None is
        accepted.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.
    **options : dict
        Additional inspect_dataset arguments including the target, task and structural keys.

    Returns
    -------
    str or Path
        Local path of the unexecuted notebook. Non-file inputs also produce clear-text snapshots
        beside it.

    Raises
    ------
    FileExistsError
        If the notebook or a required snapshot exists and overwrite=False.
    ValueError
        If the destination, field roles, scoring schema or requested split is incompatible with the
        supplied inputs.

    Examples
    --------
    >>> import pandas as pd
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from polystat.starter.generator import starter_notebook
    >>> frame = pd.DataFrame({"spend": range(100), "visits": [2, 4, 7, 3] * 25})
    >>> with TemporaryDirectory() as folder:
    ...     path = starter_notebook(frame, Path(folder) / "groups.ipynb", task="clustering",
    ...                             features=["spend", "visits"], k=3)
    ...     print(path.is_file())
    True
    """
    path = Path(path).absolute()
    if path.suffix.lower() != ".ipynb" or not path.stem.strip():
        raise ValueError("Chemin de notebook .ipynb requis.")
    if not overwrite and path.exists():
        raise FileExistsError(path)
    inputs = path.with_name(path.stem+"_inputs")
    output = path.with_name(path.stem+"_outputs")
    sources, snapshots, files = {}, {}, set()

    def register(role, source, key, delimiter):
        """Validate one source and register its relative file path or a deferred local snapshot
        without serializing connections.

        Parameters
        ----------
        role : str
            Name of the partition to access.
        source : object
            Local input file or supported data backend providing observations.
        key : str
            Identifier field to preserve when reading this partition.
        delimiter : str
            Delimiter for text input. Override when the separator differs from the file convention.
        """
        frame = read_starter_data(source, id_col=key, sep=delimiter)
        if isinstance(source, (str, Path)):
            file = Path(source).absolute()
            files.add(file.resolve())
        else:
            file = inputs/(role+".json")
            if file.exists() and not overwrite:
                raise FileExistsError(file)
            snapshots[file] = frame
        sources[role] = dict(path=Path(os.path.relpath(file, path.parent)).as_posix(),
                             id_col=key, sep=delimiter)
        return frame

    train = register("train", data, options.get("id_col"), sep)
    plan = inspect_dataset(train, **options)
    external = None
    if test is not None and plan.task != "market":
        external = register("test", test, plan.id_col, sep)
        if plan.task == "exploration" and options.get("task", "auto") == "auto":
            # Only a single unmatched field in an otherwise identical schema
            # can define the response in an anonymised competition.
            absent = set(train)-set(external)
            if len(absent) == 1 and not set(external)-set(train):
                candidate = next(iter(absent))
                if (candidate in plan.features and train[candidate].nunique() > 1
                        and not (train[candidate].is_unique and not pd.api.types.is_numeric_dtype(train[candidate]))):
                    plan = inspect_dataset(train, **dict(options, target=candidate))
                    plan.notes.append("Cible déduite du seul champ absent du jeu test. Confirmer ce rôle.")
    sources["train"]["id_col"] = plan.id_col
    if plan.task in ("exploration", "market") and test is not None:
        raise ValueError("Un jeu test requiert une cible supervisée. Le marché projette les dernières clôtures.")
    if plan.task == "exploration" and sample_submission is not None:
        raise ValueError("Préciser la cible pour préparer une soumission.")
    if class_columns is not None and plan.task != "multiclass":
        raise ValueError("class_columns est réservé aux probabilités multiclasses.")
    if plan.task == "multiclass" and prediction_col is not None:
        raise ValueError("Utiliser class_columns pour associer les probabilités aux classes.")
    if plan.task in TASKS:
        Study(train, plan, external)
        if sample_submission is not None and not TASKS[plan.task].row:
            raise ValueError("Ce résultat possède son propre schéma, sans gabarit de soumission.")
    elif plan.task == "market":
        prepare_market(train, plan)
        keys = LABELS
    elif plan.task != "exploration":
        split = starter_split(prepare_starter(train, plan), plan)
        score = split.validation
        if external is not None:
            score = prepare_starter(external, plan, scoring=True)
        keys = score[plan.id_col] if plan.id_col else score.index

    key = submission_id or ("Horizon" if plan.task == "market" else plan.id_col or "id")
    template = None
    if sample_submission is not None:
        template = register("template", sample_submission, key, None)
        remaining = list(template.columns.drop(key, errors="ignore"))
        if prediction_col is None and len(remaining) == 1 and plan.task != "multiclass":
            prediction_col = remaining[0]
    contract = dict(id_col=key, prediction_col=prediction_col or "prediction", class_columns=class_columns)
    if plan.task != "exploration" and plan.task not in TASKS:
        labels = np.unique(train[plan.target]) if plan.task == "multiclass" else None
        check = (np.zeros(len(keys)) if labels is None else
                 np.full((len(keys), len(labels)), 1./len(labels)))
        submission_frame(keys, check, template=template, labels=labels, **contract)

    if files & {f.resolve() for f in snapshots} or any(output.resolve() in f.parents for f in files):
        raise ValueError("Séparer les fichiers sources et le répertoire des résultats.")
    # Only primitive values are allowed in the literal configuration cells.
    json.dumps([asdict(plan), contract, sources], allow_nan=False)
    notebook = cells.Cells()
    cells.introduction(notebook, plan, sources, output.name, path.name, train.shape, contract, bool(progress))
    if plan.task in TASKS:
        cells.specialized(notebook, plan, prediction_col is not None)
    elif plan.task == "exploration":
        cells.exploratory(notebook, plan)
    else:
        if plan.task == "market":
            cells.market(notebook)
        else:
            cells.tabular(notebook, plan, test is not None)
        cells.export(notebook, plan)
    metadata = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                    language_info=dict(name="python"),
                    polystat=dict(domain=plan.domain, task=plan.task, parameter=plan.parameter,
                                  rigorous=plan.rigorous, stability=plan.stability))
    content = dict(nbformat=4, nbformat_minor=5, cells=notebook.items, metadata=metadata)
    for file, frame in snapshots.items():
        snapshot = frame.to_json(orient="table", index=False, date_format="iso", date_unit="ns",
                                 double_precision=15, force_ascii=False)
        _write_text(file, snapshot)
    _write_text(path, json.dumps(content, ensure_ascii=False, indent=1)+"\n")
    return path
