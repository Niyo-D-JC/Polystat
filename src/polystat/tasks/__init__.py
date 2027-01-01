"""Specialized statistical tasks sharing the same Python and notebook workflows."""
from ..execution import lazy_option
from .catalog import TASKS, task_catalog, transpositions
from .core import Study, TaskResult
from .decision import causal, optimization, reinforcement
from .discovery import anomaly, association, clustering, density, reduction
from .generation import generation
from .ordered import ranking, recommendation, time_series
from .responses import count, ordinal, uncertainty
from .structured import graph, multilabel, segmentation, sequence
from .transforms import lagged_supervised, ordinal_thresholds, person_period, survival_to_ordinal
from ..progress import progress as progress_scope


_HANDLERS = {fn.__name__: fn for fn in (
    anomaly, association, causal, clustering, count, density, generation, graph, multilabel,
    optimization, ordinal, ranking, recommendation, reduction, reinforcement,
    segmentation, sequence, time_series, uncertainty,
)}


@lazy_option
def run_task(data, task, *, test=None, progress=None, **options):
    """Run a specialized analysis from a task name or an inspected StarterPlan.

    Supply source columns by role, e.g. target, group_col or treatment_col, and
    algorithm settings by keyword. task_catalog() lists available options. File
    inputs and bounded dataframe backends use read_starter_data. Row tasks accept
    an independent test frame. For time_series, test supplies a dated path of
    external variables through the last requested horizon. Pass imputation
    to complete predictors or target_fill for past-only time series repairs.
    When passing a StarterPlan, use its existing
    configuration without additional options. A plan must be compatible with
    both tables. Set progress=True to request tqdm, False to suppress it, or
    None to inherit the active progress context.

    Returns a TaskResult whose output uses the original row keys or natural
    entity index. metrics contains scalar diagnostics and tables contains
    supporting DataFrames. fitted may include estimators and transformations.
    Unsupervised methods describe their training data when test is omitted.
    Predictive methods evaluate reserved rows or cross-fitted predictions.
    Review task_catalog() for the unit of analysis and interpretation.

    Parameters
    ----------
    data : object
        Observations in a local file or a supported tabular backend.
    task : str or StarterPlan
        Name from task_catalog or an existing StarterPlan. With a plan, reuse its options rather
        than specifying them again.
    test : object, optional
        Separate scoring observations or future explanatory variables for a time series.
    progress : bool, optional
        Request tqdm displays when available, or inherit the enclosing setting when None is
        accepted.
    lazy : bool, default=False
        Pass True to return a deferred plan. Call collect() to execute it and obtain the result
        described below.
    **options : dict
        Additional role definitions and task-specific settings.

    Returns
    -------
    TaskResult
        Output indexed by the task’s unit of analysis, scalar metrics, supporting tables and fitted
        objects.

    Examples
    --------
    >>> import pandas as pd
    >>> from polystat.tasks import run_task
    >>> frame = pd.DataFrame({"rating": ["A", "B", "C"] * 40, "ratio": [0.2, 0.6, 0.5, 0.9] * 30})
    >>> study = run_task(frame, "ordinal", target="rating", features=["ratio"], order=["A", "B", "C"])
    >>> "ordinal_mae" in study.metrics
    True
    """
    from ..starter.design import StarterPlan, inspect_dataset, read_starter_data
    supplied = isinstance(task, StarterPlan)
    if supplied and options:
        raise ValueError("Ajuster les paramètres directement dans le plan fourni.")
    sep = options.get("sep")
    frame = read_starter_data(data, id_col=task.id_col if supplied else options.get("id_col"), sep=sep)
    plan = task if supplied else inspect_dataset(frame, task=task, **options)
    if plan.task not in _HANDLERS:
        raise ValueError("Consulter task_catalog() ou utiliser AutoCompetition pour les tâches supervisées classiques.")
    external = None if test is None else read_starter_data(test, id_col=plan.id_col, sep=sep)
    with progress_scope(progress):
        return _HANDLERS[plan.task](Study(frame, plan, external))
