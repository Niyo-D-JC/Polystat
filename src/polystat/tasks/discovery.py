"""Descriptive models for unlabeled rows and transactional baskets."""
from ..acceleration.kernels import product as _product
from collections import Counter
from inspect import signature
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KernelDensity, LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..progress import track
from ..benchmarking import validation_folds
from .core import TaskResult, positive


def clustering(s):
    """Select k by silhouette and report partition agreement after a seeded 80% subsample refit.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Assigned cluster and distance diagnostics per observation. Cluster numbers have no intrinsic
        ordering.
    """
    target = s.d if s.test is None else s.test
    x, z = s.encode(s.d, target)
    limit = min(len(x)-1, len(np.unique(x, axis=0)))
    k = s.options.get("k")
    sizes = [positive(k, "k")] if k is not None else list(range(2, min(limit, positive(s.options.get("max_k", 6), "max_k"))+1))
    if not sizes or min(sizes) < 2 or max(sizes) > limit:
        raise ValueError("Nombre de groupes incompatible avec le support distinct.")
    rows, models = [], {}
    for size in track(sizes, "Partitions"):
        model = KMeans(size, n_init=10, random_state=s.seed).fit(x)
        subset = np.random.default_rng(s.seed).choice(len(x), max(size, int(.8*len(x))), replace=False)
        repeat = KMeans(size, n_init=5, random_state=s.seed+1).fit(x[subset])
        labels = model.labels_
        quality = silhouette_score(x, labels, sample_size=min(len(x), 3000), random_state=s.seed)
        rows.append(dict(k=size, silhouette=quality, agreement=adjusted_rand_score(labels, repeat.predict(x)),
                         inertia=model.inertia_))
        models[size] = model
    table = pd.DataFrame(rows).sort_values(["silhouette", "agreement"], ascending=False)
    best = models[int(table.k.iloc[0])]
    s.fitted["model"] = best
    s.tables["partitions"] = table
    s.tables["sizes"] = pd.Series(best.labels_).value_counts().rename("n").to_frame()
    return s.result(target, dict(cluster=best.predict(z), distance=best.transform(z).min(axis=1)),
                    k=best.n_clusters, silhouette=table.silhouette.iloc[0])


def reduction(s):
    """Fit PCA, a tanh bottleneck autoencoder, or optional UMAP on the reference rows only.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Coordinates in the reduced space and fitted transformation diagnostics.
    """
    method = s.options.get("method", "pca")
    n = positive(s.options.get("components", 2), "components")
    target = s.d if s.test is None else s.test
    x, z = s.encode(s.d, target)
    measures = {}
    if method == "pca":
        model = PCA(n_components=n, random_state=s.seed).fit(x)
        embedded = model.transform(z)
        measures["explained_variance"] = float(model.explained_variance_ratio_.sum())
        s.tables["loadings"] = pd.DataFrame(model.components_.T, index=s.fitted["encoder"].get_feature_names_out())
        measures["reconstruction_mse"] = np.mean((model.inverse_transform(embedded)-z)**2)
    elif method == "autoencoder":
        if n >= x.shape[1]:
            raise ValueError("Le goulot de l’autoencodeur doit réduire la dimension.")
        model = MLPRegressor(hidden_layer_sizes=(n,), activation="tanh", solver="lbfgs",
                             max_iter=500, random_state=s.seed).fit(x, x)
        embedded = np.tanh(_product(z, model.coefs_[0])+model.intercepts_[0])
        measures["reconstruction_mse"] = np.mean((model.predict(z)-z)**2)
    elif method == "umap":
        if len(x) < max(n+3, 5):
            raise ValueError("Support insuffisant pour UMAP.")
        try:
            from umap import UMAP
        except ImportError as exc:
            raise ImportError("Installer polystat[umap] pour utiliser UMAP.") from exc
        layout = {"compatibility_layout": True} if "compatibility_layout" in signature(UMAP).parameters else {}
        model = UMAP(n_components=n, n_neighbors=min(15, len(x)-1), random_state=s.seed,
                     transform_seed=s.seed, n_jobs=1, **layout).fit(x)
        embedded = model.embedding_ if s.test is None else model.transform(z)
        measures["neighbors"] = model.n_neighbors
    else:
        raise ValueError("Méthodes de projection disponibles : pca, autoencoder, umap.")
    s.fitted["model"] = model
    return s.result(target, pd.DataFrame(embedded, columns=[f"axis_{i+1}" for i in range(n)]), **measures)


def anomaly(s):
    """Score by negative isolation or local density. Fit the review cutoff on training scores.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Anomaly score and threshold flag for each case. Larger values identify candidates for
        investigation.
    """
    method, share = s.options.get("method", "isolation"), s.options.get("contamination", .05)
    if not 0 < share <= .5 or len(s.d) < 3:
        raise ValueError("Contamination dans ]0, 0.5] et au moins trois lignes requises.")
    target = s.d if s.test is None else s.test
    x, z = s.encode(s.d, target)
    if method == "isolation":
        model = IsolationForest(n_estimators=150, random_state=s.seed).fit(x)
        ref = -model.score_samples(x)
    elif method == "lof":
        model = LocalOutlierFactor(n_neighbors=min(20, len(x)-1), novelty=True).fit(x)
        ref = -model.negative_outlier_factor_
    else:
        raise ValueError("Méthode isolation ou lof attendue.")
    scores = ref if s.test is None else -model.score_samples(z)
    threshold = np.quantile(ref, 1-share)
    s.fitted["model"] = model
    return s.result(target, dict(anomaly_score=scores, flagged=(scores > threshold).astype(int)),
                    cutoff=threshold, review_share=np.mean(scores > threshold))


def association(s):
    """Mine exact basket rules up to max_size, counting each product once per transaction.

    Enumerate frequent-item subsets under a bounded candidate budget. Report
    joint support, conditional confidence, lift, leverage and distinct basket counts.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Item association rules and support diagnostics. Co-occurrence alone does not establish a
        causal effect.
    """
    o = s.options
    size = positive(o.get("max_size", 3), "max_size")
    support, confidence = o.get("min_support", .05), o.get("min_confidence", .5)
    if not 2 <= size <= 5 or not 0 < support <= 1 or not 0 <= confidence <= 1:
        raise ValueError("Vérifier seuils de fréquence, confiance et taille de règle (2 à 5).")
    codes, items = pd.factorize(s.d[o["item_col"]])
    baskets = pd.Series(codes).groupby(s.d[o["transaction_col"]], observed=True).agg(set)
    n = len(baskets)
    counts = Counter((item,) for basket in baskets for item in basket)
    eligible = {i for i, in counts if counts[(i,)]/n >= support}
    work = 0
    for basket in track(baskets, "Paniers"):
        active = sorted(basket & eligible)
        for k in range(2, size+1):
            work += comb(len(active), k)
            if work > 2_000_000:
                raise ValueError("Trop de combinaisons. Relever min_support ou réduire max_size.")
            counts.update(combinations(active, k))
    rows = []
    for group, count in counts.items():
        if len(group) < 2 or count/n < support:
            continue
        for k in range(1, len(group)):
            for left in combinations(group, k):
                right = tuple(i for i in group if i not in left)
                conf = count/counts[left]
                if conf >= confidence:
                    rows.append((tuple(items[list(left)]), tuple(items[list(right)]), count, count/n, conf,
                                 conf*n/counts[right], count/n-counts[left]*counts[right]/n**2))
    names = ["antecedent", "consequent", "baskets", "support", "confidence", "lift", "leverage"]
    table = pd.DataFrame(rows, columns=names).sort_values(["lift", "support"], ascending=False)
    return TaskResult(table.reset_index(drop=True), dict(transactions=n, rules=len(table)))


def density(s):
    """Estimate a Gaussian KDE on complete continuous columns, correcting the scaling Jacobian.

    Compare bandwidths in standard-deviation units using fold-local scaling.
    Output log densities in the input coordinates, not probabilities.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Estimated log density by row. Smaller values indicate less typical observations under this
        model.
    """
    target = s.d if s.test is None else s.test
    if len(s.d) < 4:
        raise ValueError("Au moins quatre observations requises.")
    def numeric(*blocks):
        """Complete density coordinates within a split and exclude artificial missingness indicators.

        Parameters
        ----------
        *blocks : sequence
            Encoded feature blocks to combine for density estimation.
        """
        values = [frame[s.cols].to_numpy(float) for frame in s.complete(*blocks)]
        if not all(np.isfinite(v).all() for v in values):
            raise ValueError("Coordonnées numériques finies requises. Choisir une imputation adaptée.")
        return values
    folds = validation_folds(s.d, folds=min(s.plan.folds,len(s.d)), time_col=s.plan.time_col,
                             group_col=s.plan.group_col, random_state=s.seed)
    samples = [numeric(s.d.iloc[f.train],s.d.iloc[f.test]) for f in folds]
    widths = [s.options["bandwidth"]] if "bandwidth" in s.options else [.1, .25, .5, 1., 2.]
    rows = []
    for width in track(widths, "Largeurs du noyau"):
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Largeur de noyau strictement positive requise.")
        pipe = make_pipeline(StandardScaler(), KernelDensity(bandwidth=width))
        ll = []
        for train, validation in samples:
            pipe.fit(train)
            ll.extend(pipe.score_samples(validation)-np.log(pipe[0].scale_).sum())
        rows.append(dict(bandwidth=width, mean_log_density=np.mean(ll)))
    table = pd.DataFrame(rows).sort_values("mean_log_density", ascending=False)
    best = table.bandwidth.iloc[0]
    x, z = numeric(s.d, target)
    if (np.ptp(x, axis=0) == 0).any():
        raise ValueError("Coordonnées constantes après imputation.")
    model = make_pipeline(StandardScaler(), KernelDensity(bandwidth=best)).fit(x)
    s.tables["bandwidths"], s.fitted["model"] = table, model
    return s.result(target, dict(log_density=model.score_samples(z)-np.log(model[0].scale_).sum()), bandwidth=best)
