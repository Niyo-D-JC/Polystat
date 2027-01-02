"""Candidate boundaries, conditional permutation tests and constrained interval pooling."""
from ..acceleration.kernels import contrast
import numpy as np
from scipy import stats
from scipy.special import xlogy
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

UNSUPERVISED = {"uniform", "quantile", "kmeans", "expert"}
METHODS = UNSUPERVISED | {"tree", "ctree", "mdlp", "chimerge", "merge", "optimal"}


def pair_test(left, right, binary, test):
    """Test two nonempty samples without a continuity correction for binary Pearson tests.

    Parameters
    ----------
    left : array-like
        Outcomes in the left and right neighboring partitions respectively.
    right : array-like
        Outcomes in the left and right neighboring partitions respectively.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    test : str
        Adjacent-group test for continuous outcomes, mannwhitney for rank separation or ks for
        distributional differences.

    Returns
    -------
    tuple
        Test identifier, observed statistic and p-value for the neighboring outcomes.
    """
    if binary:
        table = [[len(a)-a.sum(), a.sum()] for a in (left,right)]
        if min(np.sum(table, axis=0)) == 0:
            return "chi2", 0., 1.
        statistic, p = stats.chi2_contingency(table, correction=False)[:2]
        return "chi2", statistic, p
    if test == "ks":
        result = stats.ks_2samp(left, right, method="asymp" if min(len(left),len(right)) >= 10000 else "auto")
    else:
        result = stats.mannwhitneyu(left, right, alternative="two-sided", method="asymptotic")
    return test, result.statistic, result.pvalue


def _entropy(events, n):
    """Compute binary entropy in bits, with zero entropy for pure nodes.

    Parameters
    ----------
    events : int
        Count of positive outcomes in the group.
    n : int
        Number of observations.
    """
    p = events/n
    return -(xlogy(p,p)+xlogy(1-p,1-p))/np.log(2.)


def _recursive(x, y, cfg, rng):
    """Generate univariate MDLP or permutation-calibrated tree splits, keeping ties intact.

    The conditional test compares the maximum absolute standardized cumulative
    contrast over admissible cuts to its within-node permutation distribution.
    MDLP uses information gain and the Fayyad–Irani description length penalty.

    Parameters
    ----------
    x : array-like
        Numeric predictor values for the current candidate partition.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    cfg : mapping
        Resolved method, constraints and splitting options for one predictor.
    rng : numpy.random.Generator
        Random stream advanced by this operation.
    """
    cuts, work = [], [(0, len(x))]
    while work and len(cuts) < cfg["prebins"]-1:
        start, end = work.pop()
        v, z = x[start:end], y[start:end]
        n = len(v)
        k = np.flatnonzero(v[1:] != v[:-1])+1
        k = k[(k >= cfg["minimum"]) & (n-k >= cfg["minimum"])]
        if not len(k) or np.ptp(z) == 0:
            continue
        if cfg["method"] == "mdlp":
            events = z.cumsum()[k-1]
            total = z.sum()
            h, a, b = _entropy(total,n), _entropy(events,k), _entropy(total-events,n-k)
            gain = h - (k*a + (n-k)*b)/n
            j = gain.argmax()
            delta = np.log2(7) - (2*h - (1+int(a[j]>0))*a[j] - (1+int(b[j]>0))*b[j])
            if gain[j] <= (np.log2(n-1)+delta)/n:
                continue
        else:
            centered = z-z.mean()
            sd = np.sqrt(k*(n-k)/n)*z.std(ddof=1)
            scores = np.abs(centered.cumsum()[k-1])/sd
            j = scores.argmax()
            exceed = 0
            if cfg["categorical"]:
                _, first, counts = np.unique(v,return_index=True,return_counts=True)
                scale = z.std(ddof=1)
                for _ in range(cfg["permutations"]):
                    # Preserve target reordering under every categorical null permutation.
                    totals = np.add.reduceat(rng.permutation(centered),first)
                    order = np.argsort(totals/counts,kind="stable")
                    sizes = counts[order].cumsum()[:-1]
                    valid = (sizes >= cfg["minimum"]) & (n-sizes >= cfg["minimum"])
                    den = np.sqrt(sizes*(n-sizes)/n)*scale
                    score = np.max((np.abs(totals[order].cumsum()[:-1])/den)[valid],initial=0.)
                    exceed += score >= scores[j]-1e-12
            else:
                block = max(1, 250000//n)
                for offset in range(0,cfg["permutations"],block):
                    count = min(block, cfg["permutations"]-offset)
                    rows = np.stack([rng.permutation(centered) for _ in range(count)])
                    exceed += np.count_nonzero(contrast(rows,k,sd) >= scores[j]-1e-12)
            if (exceed+1)/(cfg["permutations"]+1) > cfg["alpha"]:
                continue
        split = start+k[j]
        cuts.append(x[split-1]/2+x[split]/2)
        work.extend([(split,end),(start,split)])
    return cuts


def _quantiles(x, n):
    """Return unique lower-inclusive quantile cuts, omitting empty leading bins.

    Parameters
    ----------
    x : array-like
        Numeric predictor values for the current candidate partition.
    n : int
        Number of observations.
    """
    levels = np.unique(x)
    if len(levels) <= n:
        return levels[1:].tolist()
    cuts = np.unique(np.quantile(x,np.arange(1,n)/n,method="higher"))
    return cuts[cuts > x.min()].tolist()


def _optimal(x, y, cfg, locks):
    """Call OptBinning on ordinary observations and require a successful solver status.

    Parameters
    ----------
    x : array-like
        Numeric predictor values for the current candidate partition.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    cfg : mapping
        Resolved method, constraints and splitting options for one predictor.
    locks : str or mapping
        Mandatory thresholds protected from removal during supervised merging.
    """
    try:
        from optbinning import OptimalBinning, ContinuousOptimalBinning
    except ImportError as exc:
        raise ImportError("La méthode optimal requiert l’option polystat[binning] et ses solveurs.") from exc
    arguments = dict(max_n_bins=cfg["max_bins"], max_n_prebins=cfg["prebins"],
        min_bin_size=cfg["minimum"]/len(x), monotonic_trend={
            "increasing":"ascending","decreasing":"descending","auto":"auto",None:None}[cfg["monotonic"]])
    if locks:
        grid = sorted(set(_quantiles(x,cfg["prebins"])) | set(locks))
        arguments.update(user_splits=grid, user_splits_fixed=[v in locks for v in grid])
    if cfg["binary"]:
        model = OptimalBinning(**arguments, min_bin_n_event=cfg["min_events"] or None,
            min_bin_n_nonevent=cfg["min_non_events"] or None, min_event_rate_diff=cfg["min_gap"])
    else:
        model = ContinuousOptimalBinning(**arguments, min_mean_diff=cfg["min_gap"])
    result = model.fit(x, y)
    if result.status not in ("OPTIMAL", "FEASIBLE"):
        raise ValueError(f"OptBinning n’a pas trouvé de solution admissible ({result.status}).")
    cuts = result.splits.tolist()
    if not set(locks) <= set(cuts):
        raise ValueError("Le solveur n’a pas conservé les coupures obligatoires.")
    return cuts, result.status


def _merge(x, y, cuts, cfg, locks):
    """Iteratively combine adjacent intervals with the weakest evidence of separation.

    Parameters
    ----------
    x : array-like
        Numeric predictor values for the current candidate partition.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    cuts : str or mapping
        Ordered numerical boundaries for the expert or edited partition.
    cfg : mapping
        Resolved method, constraints and splitting options for one predictor.
    locks : str or mapping
        Mandatory thresholds protected from removal during supervised merging.
    """
    cuts = sorted(cuts)
    groups = np.split(y, np.searchsorted(x, cuts))
    def compare(i):
        """Return the weakest-pair priority or mark this boundary as protected.

        Parameters
        ----------
        i : int
            Position of the boundary separating two adjacent groups.
        """
        if cuts[i] in locks:
            return None
        _, stat, p = pair_test(groups[i],groups[i+1],cfg["binary"],cfg["test"])
        return (stat if cfg["method"] == "chimerge" else -p, p)
    tests = [compare(i) for i in range(len(cuts))]
    while cuts:
        candidates = [i for i, t in enumerate(tests) if t is not None]
        if not candidates:
            break
        j = min(candidates,key=lambda i:tests[i][0])
        if tests[j][1] < cfg["alpha"] and len(groups) <= cfg["max_bins"]:
            break
        groups[j:j+2] = [np.concatenate(groups[j:j+2])]
        cuts.pop(j)
        tests.pop(j)
        for i in (j-1,j):
            if 0 <= i < len(tests):
                tests[i] = compare(i)
    return cuts


def _candidates(x, y, cfg, rng):
    """Fit the selected generator in a single interval between protected boundaries.

    Parameters
    ----------
    x : array-like
        Numeric predictor values for the current candidate partition.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    cfg : mapping
        Resolved method, constraints and splitting options for one predictor.
    rng : numpy.random.Generator
        Random stream advanced by this operation.
    """
    method = cfg["method"]
    n = min(len(np.unique(x)),cfg["max_bins"])
    if n < 2:
        return []
    if method == "uniform":
        return np.linspace(x.min(), x.max(), n+1)[1:-1].tolist()
    if method == "quantile":
        return _quantiles(x,n)
    if method == "kmeans":
        centers = KMeans(n_clusters=n,random_state=cfg["seed"],n_init=10).fit(x[:,None]).cluster_centers_
        z = np.sort(centers.ravel())
        return (z[:-1]/2+z[1:]/2).tolist()
    if method in ("ctree","mdlp"):
        return _recursive(x,y,cfg,rng)
    if method in ("merge","chimerge"):
        return _quantiles(x,cfg["prebins"])
    if method == "tree":
        criterion = cfg["criterion"] or ("gini" if cfg["binary"] else "squared_error")
        if criterion == "variance":
            criterion = "squared_error"
        cls = DecisionTreeClassifier if cfg["binary"] else DecisionTreeRegressor
        tree = cls(criterion=criterion, max_leaf_nodes=n, min_samples_leaf=cfg["minimum"],
                   random_state=cfg["seed"]).fit(x[:,None],y).tree_
        return tree.threshold[tree.children_left != -1].tolist()
    raise ValueError(f"Méthode inconnue {method}.")


def _partition(x, y, cuts, locks, cfg):
    """Find a feasible coarsening with dynamic programming, never bridging a locked edge.

    Prefer more retained classes. Within a class count, maximize explained
    variation for supervised methods and balance counts for unsupervised
    methods. Each state keeps its last interval, which determines all feasible
    successors under the signed or absolute minimum gap constraint.

    Parameters
    ----------
    x : array-like
        Numeric predictor values for the current candidate partition.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    cuts : str or mapping
        Ordered numerical boundaries for the expert or edited partition.
    locks : str or mapping
        Mandatory thresholds protected from removal during supervised merging.
    cfg : mapping
        Resolved method, constraints and splitting options for one predictor.
    """
    positions = np.r_[0,np.searchsorted(x,cuts),len(x)]
    sums = np.r_[0.,y.cumsum()]
    m = len(cuts)+1
    directions = ["increasing","decreasing"] if cfg["monotonic"] == "auto" else [cfg["monotonic"]]
    winner = None
    for direction in directions:
        states = [[] for _ in range(m+1)]
        states[0].append((0,None,0.,[]))
        for end in range(1,m+1):
            for start in range(end-1,-1,-1):
                if start < end-1 and cuts[start] in locks:
                    break
                a,b = positions[start],positions[end]
                n, total = b-a, sums[b]-sums[a]
                if n < cfg["minimum"] or (cfg["binary"] and
                        (total < cfg["min_events"] or n-total < cfg["min_non_events"])):
                    continue
                mean = total/n
                cost = -float(n)**2 if cfg["method"] in UNSUPERVISED else n*mean**2
                best = {}
                for k, last, quality, path in states[start]:
                    if k >= cfg["max_bins"]:
                        continue
                    if last is not None:
                        diff = mean-last
                        gap = diff if direction == "increasing" else -diff if direction == "decreasing" else abs(diff)
                        if gap+1e-14 < cfg["min_gap"]:
                            continue
                    if k not in best or quality > best[k][0]:
                        best[k] = (quality,path)
                for k,(quality,path) in best.items():
                    new = path+[cuts[start-1]] if start else []
                    states[end].append((k+1,mean,quality+cost,new))
        for k,_,quality,path in states[m]:
            if winner is None or (k,quality) > winner[:2]:
                winner = (k,quality,path,direction)
    if winner is None:
        raise ValueError("Contraintes incompatibles avec les effectifs, les seuils imposés ou les moyennes.")
    return winner[2],winner[3]


def boundaries(x, y, cfg, locks, categorical=False):
    """Build cuts on regular training observations and return final cuts, direction and solver status.

    Parameters
    ----------
    x : array-like
        Numeric predictor values for the current candidate partition.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    cfg : mapping
        Resolved method, constraints and splitting options for one predictor.
    locks : str or mapping
        Mandatory thresholds protected from removal during supervised merging.
    categorical : bool, default=False
        Interpret ordered codes as category groups rather than numeric measurements.

    Returns
    -------
    tuple
        Retained split points, fitted monotonic direction and constraint status.
    """
    idx = np.argsort(x,kind="stable")
    x, y = x[idx], y[idx]
    if len(locks) >= cfg["max_bins"] or any(v <= x[0] or v > x[-1] for v in locks):
        raise ValueError("Seuil imposé hors support ou nombre maximal de classes insuffisant.")
    status = "native"
    method = cfg["method"]
    if method == "expert":
        cuts = locks
    elif cfg["max_bins"] == 1 or x[0] == x[-1]:
        cuts = []
    elif method == "optimal":
        cuts, status = _optimal(x,y,cfg,locks)
    elif categorical and method in UNSUPERVISED and len(np.unique(x)) <= cfg["max_bins"]:
        cuts = np.unique(x)[1:].tolist()
    else:
        rng = np.random.default_rng(cfg["seed"])
        cuts = list(locks)
        ends = np.r_[0,np.searchsorted(x,locks),len(x)]
        for a,b in zip(ends,ends[1:]):
            if b <= a:
                raise ValueError("Deux seuils imposés délimitent une classe vide.")
            cuts.extend(_candidates(x[a:b], y[a:b], cfg, rng))
        cuts = sorted(set(float(v) for v in cuts if x[0] < v <= x[-1]))
        if method in ("merge","chimerge"):
            cuts = _merge(x,y,cuts,cfg,locks)
    result, direction = _partition(x,y,cuts,locks,cfg)
    while method in ("merge","chimerge") and len(result) < len(cuts):
        # A constraint-driven merge changes both adjacent tests. Recheck the new neighbors.
        cuts = _merge(x,y,result,cfg,locks)
        result, direction = _partition(x,y,cuts,locks,cfg)
    return [float(v) for v in result], direction, status
