"""Opt-in progress for iterative work, scoped to the current execution context."""
from contextlib import contextmanager
from contextvars import ContextVar

_enabled = ContextVar("polystat_progress", default=False)


@contextmanager
def progress(enabled=True):
    """Temporarily enable or silence tqdm in Polystat loops.

    Use as a context manager around one or more analyses. None inherits the
    enclosing setting. Nested scopes restore their predecessor even on error.
    If tqdm is absent, calculations run unchanged and silently.

    Parameters
    ----------
    enabled : bool, default=True
        Enable progress within this execution context and restore the prior setting on exit.
    """
    token = _enabled.set(_enabled.get() if enabled is None else bool(enabled))
    try:
        yield
    finally:
        _enabled.reset(token)


def track(iterable, description, *, total=None):
    """Return iterable unchanged when disabled, otherwise a transient tqdm iterator.

    Supply total for streams without a length. Import the optional package only
    on a request to display progress, including in interactive notebooks.

    Parameters
    ----------
    iterable : iterable
        Items to yield in their original order.
    description : str
        Label displayed beside the progress bar.
    total : int, optional
        Expected iteration count when it cannot be inferred from the iterable.

    Returns
    -------
    iterable
        Original item sequence optionally wrapped with a progress display.
    """
    if _enabled.get():
        try:
            from tqdm.auto import tqdm
        except ImportError:
            return iterable
        return tqdm(iterable, desc=description, total=total, leave=False)
    return iterable
