"""Keyed reconciliation and convex blending of external or locally produced scores."""
from pathlib import Path

import numpy as np
import pandas as pd

from ._competition_features import _names
from .data import as_frame
from .execution import lazy_option


def _weights(names, weights):
    """Align and normalize a finite, nonnegative mixture by model name.

    Parameters
    ----------
    names : sequence
        Ordered estimator names.
    weights : mapping, optional
        Coefficients for every estimator. None assigns equal weight.
    """
    if not names or (weights is not None and set(names) != set(weights)):
        raise ValueError("Provide exactly one weight per model.")
    w = np.ones(len(names)) if weights is None else np.array([weights[k] for k in names], float)
    if w.ndim != 1 or not np.isfinite(w).all() or w.min() < 0 or w.max() <= 0:
        raise ValueError("Expected finite nonnegative weights with a positive sum.")
    w = w / w.max()
    return w / w.sum()


def _read(source, keys):
    """Read a local CSV or supported table, rejecting ambiguous row identities.

    Parameters
    ----------
    source : table or local path
        Prediction file or reference template. CSV identifiers are read as text.
    keys : list
        Columns identifying each prediction exactly once.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() != ".csv" or not path.is_file():
            raise ValueError("Provide a local CSV file or a table.")
        source = pd.read_csv(path, dtype={k: str for k in keys}, keep_default_na=False)
    d = as_frame(source)
    if (not set(keys) <= set(d) or d[keys].isna().any().any() or d.duplicated(keys).any()
            or d[keys].astype("string").eq("").any().any()):
        raise ValueError("Every prediction must have a unique, complete key.")
    return d


@lazy_option
def align_predictions(predictions, *, keys, value, template=None):
    """Return one score column per source, aligned by exact keys for blending or stacking.

    Parameters
    ----------
    predictions : mapping
        Model name to table or local CSV path. Use only independently generated
        out-of-fold scores when training a second-level estimator.
    keys : str or sequence
        Simple or composite identity. A repeated entity may require a query and item.
    value : str or mapping
        Common score column or score column by model. Values must be finite.
    template : table or path, optional
        Required keys and output order. Defaults to the first prediction table.
    lazy : bool
        Delay file reads and alignment until collection.
    """
    keys = _names(keys)
    names = _names(predictions)
    if set(keys) & set(names) or (not isinstance(value, str) and set(value) != set(names)):
        raise ValueError("Model names must be distinct from keys and match the score mapping.")
    result = None if template is None else _read(template, keys)[keys].copy()
    for name in names:
        source = _read(predictions[name], keys)
        col = value if isinstance(value, str) else value[name]
        if col in keys or col not in source:
            raise ValueError(f"Missing or invalid score column for {name}.")
        if result is None:
            result = source[keys].copy()
        positions = pd.MultiIndex.from_frame(source[keys]).get_indexer(pd.MultiIndex.from_frame(result[keys]))
        if len(result) != len(source) or (positions < 0).any():
            raise ValueError(f"Prediction keys differ for {name}. Check IDs and data types.")
        scores = source[col].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite scores from {name}.")
        result[name] = scores[positions]
    return result.reset_index(drop=True)


@lazy_option
def blend_predictions(predictions, *, keys, value, weights=None, template=None, output="prediction"):
    """Average named prediction tables after a one-to-one key reconciliation.

    Parameters
    ----------
    predictions : mapping
        Name to table or local CSV. All sources must use the same score scale.
    keys : str or sequence
        Shared identity columns. No sorting or positional matching is assumed.
    value : str or mapping
        Shared score field or name-to-field mapping.
    weights : mapping, optional
        Relative weights keyed by model. The default is an arithmetic mean.
    template : table or path, optional
        Reference identity set and output row order.
    output : str
        Name of the blended column returned after the keys.
    lazy : bool
        Schedule a deferred blend.
    """
    keys = _names(keys)
    if output in keys:
        raise ValueError("Output must differ from keys.")
    aligned = align_predictions(predictions, keys=keys, value=value, template=template)
    result = aligned[keys].copy()
    result[output] = aligned[list(predictions)].to_numpy() @ _weights(list(predictions), weights)
    return result
