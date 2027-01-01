"""Direct time forecasts, within-query ranking and implicit-feedback retrieval."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import ndcg_score
from sklearn.preprocessing import normalize

from ..progress import track
from .core import TaskResult, partition, positive


def temporal_history(y, w, decay):
    """Return trailing difference volatility and retrospective local shift peaks for an ordered series.

    Parameters
    ----------
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    w : int
        Width of the trailing history window in observations.
    decay : float
        Weight carried forward from earlier time periods.

    Returns
    -------
    pandas.DataFrame
        Time-aligned rolling volatility and retrospective changes for the observed series.
    """
    w = positive(w, "window")
    if w < 2 or not 0 < decay < 1:
        raise ValueError("Fenêtre d’au moins deux pas et décroissance entre 0 et 1 requises.")
    history = pd.DataFrame(dict(observed=y, volatility=y.diff().pow(2).ewm(alpha=1-decay, adjust=False).mean()**.5))
    left, right = y.rolling(w), y.iloc[::-1].rolling(w)
    delta = right.mean().shift(1).reindex(y.index)-left.mean()
    sd = np.sqrt((left.var()+right.var().shift(1).reindex(y.index))/w)
    strength = delta.abs()/sd.clip(lower=1.e-12)
    history["shift"] = strength
    history["break_signal"] = (strength >= 3) & strength.eq(strength.rolling(2*w-1, center=True, min_periods=1).max())
    return history


def time_series(s):
    """Backtest each direct horizon against persistence and a seasonal lag without future labels.

    Horizons count observed steps. Report rolling-origin absolute errors, trailing
    EWMA volatility of first differences and retrospective two-window mean shifts.
    The shift threshold is descriptive, not a multiple-testing guarantee.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Forecasts indexed by horizon and historical prediction diagnostics.
    """
    if s.cols or s.test is not None or set(s.options)-{"horizons", "window", "season", "decay"}:
        from ..time_series.study import econometrics
        return econometrics(s)
    t = s.plan.time_col
    frame = s.d.sort_values(t).set_index(t)
    y = frame[s.y].astype(float)
    o = s.options
    period = positive(o.get("season", 7), "season")
    w = positive(o.get("window", 10), "window")
    decay = o.get("decay", .94)
    horizons = sorted({positive(k, "horizon") for k in o.get("horizons", [1, 5, 20])})
    if (not horizons or not 0 < decay < 1 or not frame.index.is_unique or not np.isfinite(y).all()
            or w < 2 or len(y) < max(2*w, period+2*max(horizons)+20)):
        raise ValueError("Série unique, complète, suffisamment longue et paramètres valides requis.")
    history = temporal_history(y, w, decay)
    design = np.column_stack([y, y.shift(1), y.shift(period), y.rolling(period).mean()])
    values = y.to_numpy()
    errors, predictions, summaries = [], [], []
    for h in track(horizons, "Prévisions directes"):
        def estimate(i):
            """Fit only responses observed by origin i and use the latest matching seasonal observation.

            Parameters
            ----------
            i : int
                Forecast origin in the ordered series.
            """
            end = i-h+1
            model = Ridge(alpha=1.).fit(design[period:end], values[period+h:end+h])
            return np.array([values[i], values[i+h-int(np.ceil(h/period))*period],
                             model.predict(design[i:i+1])[0]])
        origins = range(max(period+h+9, len(y)-h-80), len(y)-h)
        candidates = np.stack([estimate(i) for i in origins])
        forecast = np.median(candidates, axis=1)
        actual = values[np.array(origins)+h]
        for j, name in enumerate(("persistence", "seasonal", "ridge", "ensemble")):
            pred = candidates[:, j] if j < 3 else forecast
            summaries.append(dict(horizon=h, model=name, n=len(origins), mae=np.abs(actual-pred).mean(),
                                  rmse=np.mean((actual-pred)**2)**.5))
        errors.append(pd.DataFrame(dict(horizon=h, origin=y.index[list(origins)],
                                        maturity=y.index[np.array(origins)+h], predicted=forecast, actual=actual)))
        center = np.median(estimate(len(y)-1))
        radius = np.quantile(abs(actual-forecast), .9, method="higher")
        predictions.append(dict(horizon=h, prediction=center, lower90=center-radius, upper90=center+radius))
    return TaskResult(pd.DataFrame(predictions).set_index("horizon"),
                      dict(last_volatility=history.volatility.iloc[-1], breaks=history.break_signal.sum()),
                      dict(history=history, backtest=pd.DataFrame(summaries), errors=pd.concat(errors, ignore_index=True)))


def ranking(s):
    """Learn a linear pairwise preference model and measure mean query NDCG at top_k.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Scores and ranks within each query. Compare ranks inside a group.
    """
    g = s.plan.group_col
    k = positive(s.options.get("top_k", 10), "top_k")
    limit = positive(s.options.get("max_pairs", 30000), "max_pairs")
    a, b = partition(s.d, s.plan)
    target = b if s.test is None else s.test
    x, z, v = s.encode(a, target, b)
    rng = np.random.default_rng(s.seed)
    y = a[s.y].to_numpy(float)
    all_y = s.d[s.y].to_numpy(float)
    if not np.isfinite(all_y).all() or (all_y < 0).any():
        raise ValueError("Pertinences finies non négatives requises.")
    groups = a.groupby(g, observed=True).indices
    pairs = []
    quota = max(1, int(np.ceil(limit/len(groups))))
    for ids in track(groups.values(), "Paires par requête"):
        if len(ids) <= 1:
            continue
        if len(ids)**2 <= 4*quota:
            i, j = np.triu_indices(len(ids), 1)
            i, j = ids[i], ids[j]
        else:
            i, j = rng.choice(ids, (2, 4*quota))
        keep = np.flatnonzero(y[i] != y[j])
        if len(keep):
            ix = rng.choice(keep, min(quota, len(keep)), replace=False)
            pairs.append(np.column_stack([i[ix], j[ix]]))
    if not pairs:
        raise ValueError("Aucune préférence stricte au sein des requêtes d’apprentissage.")
    pairs = np.concatenate(pairs)
    i, j = pairs[rng.permutation(len(pairs))[:limit]].T
    diff = x[i]-x[j]
    prefer = y[i] > y[j]
    model = LogisticRegression(fit_intercept=False).fit(np.vstack([diff, -diff]), np.r_[prefer, ~prefer])
    s.fitted["model"] = model
    held = model.decision_function(v)
    measures = []
    for query, ix in b.groupby(g, observed=True).indices.items():
        truth = b[s.y].to_numpy(float)[ix]
        if len(ix) > 1 and truth.sum() > 0:
            measures.append(dict(query=query, ndcg=ndcg_score(truth[None, :], held[ix][None, :], k=k)))
    if not measures:
        raise ValueError("Aucune requête évaluable en validation.")
    s.tables["queries"] = pd.DataFrame(measures)
    scores = model.decision_function(z)
    ranks = pd.Series(scores, index=target.index).groupby(target[g], observed=True).rank(method="first", ascending=False)
    return s.result(target, dict(score=scores, rank=ranks.to_numpy(int)), pairs=len(i),
                    mean_ndcg=s.tables["queries"].ndcg.mean(), k=k)


def _retrieve(d, user, item, k):
    """Compute sparse item-cosine scores per user, excluding consumed items and breaking ties by popularity.

    Parameters
    ----------
    d : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    user : str
        User key and item key respectively in the interaction history.
    item : str
        User key and item key respectively in the interaction history.
    k : int
        Maximum number of recommendations to retrieve per user.
    """
    users, people = pd.factorize(d[user])
    items, names = pd.factorize(d[item])
    matrix = sparse.csr_matrix((np.ones(len(d)), (users, items)), shape=(len(people), len(names)))
    matrix.data[:] = 1.
    normalized = normalize(matrix, axis=0).tocsr()
    popularity = np.asarray(matrix.sum(axis=0)).ravel()
    rows = []
    for i, person in enumerate(track(people, "Recommandations")):
        seen = matrix[i].indices
        weights = np.asarray(normalized[:, seen].sum(axis=1)).ravel()
        scores = np.asarray(weights@normalized).ravel()
        scores[seen] = -np.inf
        order = np.lexsort((-popularity, -scores))
        for rank, j in enumerate(order[:k], 1):
            if np.isfinite(scores[j]):
                rows.append(dict(user=person, item=names[j], rank=rank, score=scores[j]))
    return pd.DataFrame(rows, columns=["user", "item", "rank", "score"])


def recommendation(s):
    """Recommend novel items and evaluate recall using a global time cutoff or seeded per-user masking.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Ranked candidate items and retrieval performance at the requested cutoff.
    """
    user, item = s.options["user_col"], s.options["item_col"]
    k = positive(s.options.get("top_k", 5), "top_k")
    t = s.plan.time_col
    d = s.d.sort_values(t) if t else s.d.sample(frac=1., random_state=s.seed)
    d = d.drop_duplicates([user, item])
    if t:
        levels = np.sort(d[t].unique())
        if len(levels) < 2:
            raise ValueError("Plusieurs périodes nécessaires.")
        cutoff = levels[int(.8*len(levels))]
        train, valid = d[d[t] < cutoff], d[d[t] >= cutoff]
    else:
        valid = d.groupby(user, observed=True).tail(1)
        train = d.drop(index=valid.index)
    if train.empty:
        raise ValueError("Interactions répétées nécessaires.")
    known = valid[valid[user].isin(train[user])]
    predicted = _retrieve(train, user, item, k)
    pairs = set(zip(predicted.user, predicted.item))
    hits = [pair in pairs for pair in zip(known[user], known[item])]
    return TaskResult(_retrieve(d, user, item, k),
                      dict(recall_at_k=np.mean(hits) if hits else np.nan, evaluable=len(hits),
                           excluded_new_users=len(valid)-len(known), k=k))
