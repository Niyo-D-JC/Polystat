"""Local statistical generators trained solely on the supplied data."""
from ..acceleration.kernels import product as _product
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from sklearn.decomposition import PCA

from ..monitoring import covariate_shift
from ..progress import track
from .core import TaskResult, positive


def _text(series, n, length, rng):
    """Sample whitespace tokens from a first-order chain with sentence restarts and a length cap.

    Parameters
    ----------
    series : pandas.Series
        Ordered observations for one variable.
    n : int
        Number of observations.
    length : int
        Requested size of the generated text sequence.
    rng : numpy.random.Generator
        Random stream advanced by this operation.
    """
    starts, transitions = [], defaultdict(list)
    for row in series.dropna():
        words = str(row).split()
        if words:
            starts.append(words[0])
            for a, b in zip(words, words[1:]+[None]):
                transitions[a].append(b)
    if not starts:
        raise ValueError("Corpus vide.")
    rows = []
    for _ in track(range(n), "Séquences de texte"):
        words = [starts[rng.integers(len(starts))]]
        while len(words) < length:
            options = transitions[words[-1]]
            nxt = options[rng.integers(len(options))]
            if nxt is None:
                break
            words.append(nxt)
        rows.append(" ".join(words))
    return TaskResult(pd.DataFrame({"text": rows}), dict(vocabulary=len(transitions), samples=n))


def _images(frame, shape, n, components, rng):
    """Sample Gaussian PCA factors from flattened grayscale images and clip to the observed range.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    shape : sequence
        Image dimensions associated with each flattened input.
    n : int
        Number of observations.
    components : int
        Number of latent dimensions retained for reconstruction.
    rng : numpy.random.Generator
        Random stream advanced by this operation.
    """
    if len(shape) != 2 or np.prod([positive(v, "image_shape") for v in shape]) != frame.shape[1]:
        raise ValueError("Dimensions incompatibles avec les pixels aplatis.")
    pixels = frame.to_numpy(float)
    if len(pixels) < 2 or not np.isfinite(pixels).all() or np.ptp(pixels, axis=0).max() == 0:
        raise ValueError("Au moins deux images distinctes et complètes sont requises.")
    model = PCA(n_components=components, random_state=int(rng.integers(2**30))).fit(pixels)
    z = rng.normal(size=(n, components))*np.sqrt(model.explained_variance_)
    generated = model.inverse_transform(z).clip(pixels.min(), pixels.max())
    return TaskResult(pd.DataFrame(generated, columns=frame.columns),
                      dict(explained_variance=model.explained_variance_ratio_.sum(), samples=n),
                      dict(image=pd.DataFrame(generated[0].reshape(shape))), dict(pca=model))


def generation(s):
    """Generate synthetic rows, token sequences or grayscale images using seeded local samplers.

    Copula sampling preserves empirical marginals approximately, including
    integer support and category labels. Missingness is reused by row.
    These small generators can reproduce source values and confer no privacy guarantee.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Generated examples and their observed exact-match share. A low match rate alone cannot
        establish privacy.
    """
    o, rng = s.options, np.random.default_rng(s.seed)
    n = positive(o.get("samples", 100), "samples")
    method = o.get("method", "tabular")
    data, = s.complete(s.d)
    # Missingness indicators are auxiliary model inputs, never synthetic output fields or pixels.
    data = data[s.cols]
    if n*max(len(s.cols), o.get("length", 40) if method == "text" else 1) > 10_000_000:
        raise ValueError("Réduire le volume de génération.")
    if method == "text":
        if len(s.cols) != 1:
            raise ValueError("Préciser une seule colonne de texte.")
        generated = _text(data.iloc[:, 0], n, positive(o.get("length", 40), "length"), rng)
    elif method == "image":
        k = positive(o.get("components", min(12, len(data)-1, len(s.cols))), "components")
        generated = _images(data, o.get("image_shape", []), n, k, rng)
    if method in ("text","image"):
        generated.tables.update(s.tables)
        generated.fitted.update(s.fitted)
        return generated
    if method != "tabular" or len(data) < 2 or len(s.cols) > 1000:
        raise ValueError("Méthodes tabular, text et image. Table de 2 lignes minimum et 1000 variables maximum.")
    latent, marginals = [], {}
    for c in s.cols:
        series = data[c]
        if series.isna().all():
            raise ValueError(f"Variable entièrement manquante {c}.")
        codes = series if pd.api.types.is_numeric_dtype(series) else pd.Series(pd.factorize(series)[0]).where(series.notna())
        observed = codes.dropna()
        if not np.isfinite(observed.to_numpy(float)).all():
            raise ValueError("Valeurs infinies interdites.")
        ranks = (codes.rank()-.5)/len(observed)
        latent.append(ndtri(ranks.fillna(.5).to_numpy(float)))
        marginals[c] = series.loc[observed.sort_values().index].to_numpy()
    a = np.column_stack(latent)
    a = (a-a.mean(axis=0))/np.maximum(a.std(axis=0), 1.e-10)
    cov = _product(a.T, a)/len(a)
    draws = ndtr(rng.multivariate_normal(np.zeros(len(s.cols)), cov, size=n))
    out = pd.DataFrame({c: values[np.minimum((draws[:, i]*len(values)).astype(int), len(values)-1)]
                        for i, (c, values) in enumerate(marginals.items())})
    missing = data.isna().to_numpy()[rng.integers(len(data), size=n)]
    out = out.mask(missing)
    shift = covariate_shift(data, out)
    duplicates = pd.util.hash_pandas_object(out, index=False).isin(pd.util.hash_pandas_object(data, index=False))
    return TaskResult(out, dict(samples=n, exact_match_share=duplicates.mean()), dict(s.tables, stability=shift), s.fitted)
