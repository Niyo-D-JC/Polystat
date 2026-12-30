"""Specialized statistical tasks sharing the same Python and notebook workflows."""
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

    Examples
    --------
    >>> result = run_task(data, "ordinal", target="rating", order=["A", "B", "C"])  # doctest: +SKIP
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
