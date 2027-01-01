"""Structured responses, raster partitions and simple undirected network learning."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from ..progress import track
from .core import TaskResult, partition, positive


def multilabel(s):
    """Fit one logistic classifier per binary label, retaining training constants without fitting.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Label predictions by observation and joint exact-match diagnostics.
    """
    names = s.plan.outcomes
    threshold = s.options.get("threshold", .5)
    if not 0 < threshold < 1 or not s.d[names].isin([0, 1]).all().all():
        raise ValueError("Étiquettes 0/1 et seuil strictement entre zéro et un requis.")
    a, b = partition(s.d, s.plan)
    target = b if s.test is None else s.test
    x, z, v = s.encode(a, target, b)
    results, held, models = {}, {}, {}
    for c in track(names, "Étiquettes"):
        y = a[c].to_numpy(int)
        if len(np.unique(y)) == 1:
            models[c] = int(y[0])
            results[c], held[c] = np.full(len(z), y[0]), np.full(len(v), y[0])
        else:
            model = LogisticRegression(max_iter=500).fit(x, y)
            models[c] = model
            results[c], held[c] = model.predict_proba(z)[:, 1], model.predict_proba(v)[:, 1]
    predict = pd.DataFrame(held).to_numpy() >= threshold
    truth = b[names].to_numpy(int)
    s.fitted["models"] = models
    s.tables["labels"] = pd.DataFrame(dict(label=names, prevalence=truth.mean(axis=0),
        f1=f1_score(truth, predict, average=None, zero_division=0)))
    return s.result(target, results, exact_match=np.all(truth == predict, axis=1).mean(),
                    micro_f1=f1_score(truth, predict, average="micro", zero_division=0))


def _decode(frame, groups, time, emissions, start, transition, weight):
    """Maximize a weighted sum of log classifier scores and log transitions over each full sequence.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    groups : array-like
        Group identifier for each row, keeping dependent observations together.
    time : array-like
        Observation order within each sequence.
    emissions : 2D array-like
        Local class probabilities by observation and candidate label.
    start : array-like
        Initial label probabilities at sequence boundaries.
    transition : 2D array-like
        Conditional probabilities of moving from each label to the next.
    weight : float
        Relative strength of transition information during decoding.
    """
    output = np.empty(len(frame), int)
    for indices in frame.groupby(groups, observed=True).indices.values():
        idx = indices[np.argsort(frame[time].to_numpy()[indices])]
        score = emissions[idx[0]]+weight*start
        back = []
        for i in idx[1:]:
            scores = score[:, None]+weight*transition
            back.append(scores.argmax(axis=0))
            score = scores.max(axis=0)+emissions[i]
        output[idx[-1]] = score.argmax()
        for j in range(len(idx)-2, -1, -1):
            output[idx[j]] = back[j][output[idx[j+1]]]
    return output


def sequence(s):
    """Learn smoothed first-order transitions and decode whole unseen sequences in timestamp order.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Decoded label at each sequence position with held-out accuracy.
    """
    g, t = s.plan.group_col, s.plan.time_col
    a, b = partition(s.d, s.plan)
    target = b if s.test is None else s.test
    weight = s.options.get("transition_weight", 1.)
    if not np.isfinite(weight) or weight < 0 or any(d.duplicated([g, t]).any() for d in (s.d, target)):
        raise ValueError("Chaque position de séquence doit être unique et le poids positif ou nul.")
    x, z, v = s.encode(a, target, b)
    model = LogisticRegression(max_iter=500).fit(x, a[s.y])
    levels = pd.Index(model.classes_)
    if not b[s.y].isin(levels).all():
        raise ValueError("Étiquette absente de l’apprentissage.")
    counts = np.ones((len(levels), len(levels)))
    first = np.ones(len(levels))
    for _, part in a.sort_values(t).groupby(g, observed=True):
        codes = levels.get_indexer(part[s.y])
        first[codes[0]] += 1
        np.add.at(counts, (codes[:-1], codes[1:]), 1)
    trans = counts/counts.sum(axis=1, keepdims=True)
    s.tables["transitions"] = pd.DataFrame(trans, index=levels, columns=levels)
    s.fitted.update(model=model, initial=first/first.sum())
    def decode(frame, matrix):
        """Return decoded labels restored to the caller's row order.

        Parameters
        ----------
        frame : pandas.DataFrame
            Rows under analysis, indexed in observation order.
        matrix : 2D array-like
            Encoded predictors, one row per case.
        """
        indices = _decode(frame, g, t, model.predict_log_proba(matrix), np.log(first/first.sum()), np.log(trans), weight)
        return levels.to_numpy()[indices]
    truth = b[s.y].to_numpy()
    return s.result(target, dict(prediction=decode(target, z)),
                    accuracy=np.mean(decode(b, v) == truth), independent_accuracy=np.mean(model.predict(v) == truth))


def segmentation(s):
    """Partition pixels by standardized channels and spatial coordinates within each image.

    Input is long form with unique image, x, y triples. Return one region
    per pixel. Region numbers are local to the image and have no semantic label.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Region label per input location. Label identifiers are local to the segmentation.
    """
    g, cx, cy = s.plan.group_col, s.options["x_col"], s.options["y_col"]
    k = positive(s.options.get("k", 3), "k")
    weight = s.options.get("spatial_weight", .2)
    channels, = s.complete(s.d)
    if (s.d.duplicated([g, cx, cy]).any() or not np.isfinite(weight) or weight < 0
            or not np.isfinite(s.d[[cx, cy]].to_numpy(float)).all() or not np.isfinite(channels.to_numpy(float)).all()):
        raise ValueError("Pixels uniques, coordonnées et canaux finis et poids spatial non négatif requis.")
    labels = np.zeros(len(s.d), int)
    for ids in track(s.d.groupby(g, observed=True).indices.values(), "Images"):
        pixels = s.d.iloc[ids]
        x = np.c_[StandardScaler().fit_transform(channels.iloc[ids]),
                  weight*StandardScaler().fit_transform(pixels[[cx, cy]])]
        if len(np.unique(x, axis=0)) < k:
            raise ValueError("Pixels distincts insuffisants pour le nombre de régions demandé.")
        labels[ids] = KMeans(k, n_init=10, random_state=s.seed).fit_predict(x)
        if "image" not in s.tables and pixels[cx].nunique()*pixels[cy].nunique() <= 1_000_000:
            s.tables["image"] = pd.Series(labels[ids], index=pd.MultiIndex.from_frame(pixels[[cy, cx]])).unstack()
    return s.result(s.d, dict(region=labels), images=s.d[g].nunique(), k=k)


def graph(s):
    """Detect communities by asynchronous label propagation and rank two-hop nonedges by Jaccard.

    Duplicate undirected edges are collapsed. Self-loops are rejected. Scores
    are structural similarities without a probabilistic calibration.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Node-level community assignments and supporting network or link diagnostics.
    """
    source, dest = s.options["source_col"], s.options["destination_col"]
    top = positive(s.options.get("top_k", 20), "top_k")
    codes, names = pd.factorize(pd.concat([s.d[source], s.d[dest]], ignore_index=True))
    adj = defaultdict(set)
    for i, j in zip(*np.split(codes, 2)):
        if i == j:
            raise ValueError("Supprimer les boucles sur un même sommet.")
        adj[i].add(j)
        adj[j].add(i)
    labels = np.arange(len(names))
    rng = np.random.default_rng(s.seed)
    for _ in track(range(100), "Propagation des communautés"):
        changed = False
        for i in rng.permutation(len(names)):
            counts = Counter(labels[j] for j in adj[i])
            best = max(counts.values())
            if counts[labels[i]] < best:
                labels[i] = min(k for k in counts if counts[k] == best)
                changed = True
        if not changed:
            break
    if sum(len(v)*(len(v)-1)//2 for v in adj.values()) > 2_000_000:
        raise ValueError("Trop de paires de voisins. Restreindre le graphe.")
    shared = Counter((i, j) for v in adj.values() for i, j in combinations(sorted(v), 2) if j not in adj[i])
    rows = [(names[i], names[j], n, n/(len(adj[i])+len(adj[j])-n)) for (i, j), n in shared.items()]
    links = pd.DataFrame(rows, columns=["source", "destination", "shared", "jaccard"])
    nodes = pd.DataFrame(dict(community=pd.factorize(labels)[0], degree=[len(adj[i]) for i in range(len(names))]),
                         index=pd.Index(names, name="node"))
    return TaskResult(nodes, dict(communities=nodes.community.nunique(), edges=nodes.degree.sum()//2),
                      dict(links=links.sort_values("jaccard", ascending=False).head(top)))
