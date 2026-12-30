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
    """
    if _enabled.get():
        try:
            from tqdm.auto import tqdm
        except ImportError:
            return iterable
        return tqdm(iterable, desc=description, total=total, leave=False)
    return iterable
