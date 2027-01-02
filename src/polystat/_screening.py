"""Fold-local encodings, sparse regression and shadow-feature screening."""
from .acceleration.kernels import product as _product
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binom
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mutual_info_score, adjusted_mutual_info_score

from .common import bh
from .progress import track


def design(train, test=None):
    """Fit numeric scaling and grouped dummies on training rows. Retain one block per source field.

    Parameters
    ----------
    train : pandas.DataFrame
        Development rows used to estimate parameters and transformations.
    test : pandas.DataFrame, optional
        Separate observations reserved for evaluation or scoring.

    Returns
    -------
    tuple
        Training and scoring matrices, original-variable groups and fitted scales, in the same
        encoded column order.
    """
    a, b, groups, scales = [], [], {}, {}
    start = 0
    for name, x in train.items():
        z = x if test is None else test[name]
        if pd.api.types.is_numeric_dtype(x):
            u,v = [s.to_numpy(dtype=float, na_value=np.nan) for s in (x,z)]
            if np.isinf(u).any() or np.isinf(v).any():
                raise ValueError(f"Clean infinities in {name}.")
            median = np.nanmedian(u) if x.notna().any() else 0.
            left, right = [np.column_stack([np.nan_to_num(t, nan=median), np.isnan(t)]) for t in (u,v)]
            scales[name] = left[:,0].std() or 1.
        else:
            levels = x.value_counts().head(30).index
            left, right = [np.column_stack([s.eq(k).fillna(False).to_numpy(bool) for k in levels]
                                             + [s.isna().to_numpy()]).astype(float) for s in (x,z)]
        mean, sd = left.mean(0), left.std(0)
        sd[sd < 1e-10] = 1.
        a.append((left-mean)/sd)
        b.append((right-mean)/sd)
        groups[name] = np.arange(start, start+left.shape[1])
        start += left.shape[1]
    return np.column_stack(a), np.column_stack(b), groups, scales


def sparse_fit(X, y, binary, strength, ratio, blocks=None, iterations=180):
    """Accelerated proximal gradient on mean log-loss or half squared error with free intercept.

    Minimize loss + strength * (ratio * L1 + (1-ratio)/2 * squared L2).
    With blocks replace L1 by a sum of sqrt(group size) times the group L2 norm.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    strength : float
        Penalty multiplier applied to the selected regularizer.
    ratio : float
        Share of the elastic-net penalty assigned to the L1 term.
    blocks : mapping, optional
        Encoded column positions grouped by original predictor.
    iterations : int, default=180
        Maximum number of proximal or coordinate updates.

    Returns
    -------
    array-like
        Penalized slopes excluding the free intercept. A zero coefficient removes that encoded term.
    """
    m = np.column_stack([np.ones(len(X)), X])
    l2 = strength*(1-ratio)
    # The smaller Gram matrix gives a global curvature bound for both likelihoods.
    gram = _product(m.T, m) if m.shape[1] <= len(m) else _product(m, m.T)
    step = 1/(np.linalg.eigvalsh(gram)[-1]/len(y)*(.25 if binary else 1.) + l2)
    beta = np.zeros(m.shape[1])
    v = beta.copy()
    threshold = step*strength*ratio
    if blocks is not None:
        sizes = np.asarray([len(ix) for ix in blocks])
        indices = np.concatenate(blocks).astype(int)+1
        group = np.repeat(np.arange(len(blocks)), sizes)
        group_thresholds = threshold*np.sqrt(sizes)
    if not binary and m.shape[1] < len(m):
        # A fixed quadratic loss admits a precomputed gradient for every iteration.
        target = _product(m.T, y)
    for i in range(iterations):
        if not binary and m.shape[1] < len(m):
            gradient = _product(gram, v)-target
        else:
            z = _product(m, v)
            gradient = _product(m.T, (expit(z) if binary else z)-y)
        u = v-step*(gradient/len(y))
        u[1:] -= step*l2*v[1:]
        if blocks is None:
            u[1:] = np.sign(u[1:])*np.maximum(abs(u[1:])-threshold, 0)
        else:
            lengths = np.sqrt(np.bincount(group,weights=u[indices]**2,minlength=len(blocks)))
            factors = np.maximum(0., 1-group_thresholds/np.maximum(lengths,1e-15))
            u[indices] *= factors[group]
        if np.max(abs(u-beta)) < 1e-7:
            beta = u
            break
        v, beta = u+(u-beta)*i/(i+3), u
    return beta[1:]


def regular(X, y, binary):
    """Fit ridge or logistic regression, returning a prediction function and standardized slopes.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.

    Returns
    -------
    tuple
        Prediction function and slopes used as the smooth reference for effect stability.
    """
    if binary and len(np.unique(y)) != 2:
        raise ValueError("Both classes are needed in each training fold.")
    if not X.shape[1]:
        return lambda z: np.full(len(z),y.mean()), np.array([])
    model = (LogisticRegression(max_iter=500) if binary else Ridge()).fit(X,y)
    return (lambda z: model.predict_proba(z)[:,1] if binary else model.predict(z)), model.coef_.ravel()


def draws(x, y, binary, strength, sampler, count):
    """Refit encodings, Elastic Net selections and smooth slopes on each resample.

    Parameters
    ----------
    x : pandas.DataFrame
        Raw predictors to re-encode inside each resample.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    strength : float
        Penalty multiplier applied to the selected regularizer.
    sampler : callable
        Function drawing training row positions with replacement.
    count : int
        Number of resampled fits.

    Returns
    -------
    pandas.DataFrame
        One row per draw and feature, including selection status and estimated slope.
    """
    rows = []
    for i in track(range(count), "Stabilité des variables"):
        ix = sampler()
        if np.ptp(y[ix]) == 0:
            continue
        a, _, blocks, scales = design(x.iloc[ix])
        z = y[ix]
        fitted, coef = regular(a,z,binary)
        sparse = sparse_fit(a, z if binary else (z-z.mean())/z.std(), binary, strength, .7)
        p = fitted(a)
        derivative = np.mean(p*(1-p)) if binary else 1.
        for c, cols in blocks.items():
            value = coef[cols[0]]/scales[c] if c in scales else np.nan
            rows.append(dict(draw=i, variable=c, selected=bool(np.linalg.norm(sparse[cols])>1e-7),
                             slope=value, effect=value*derivative))
    return pd.DataFrame(rows,columns=["draw","variable","selected","slope","effect"])


def boruta(X, y, blocks, binary, rounds, rng, splits):
    """Compare held-out grouped permutation losses to the best shadow in each round.

    Refit preprocessing and forests inside each split. A common permutation across
    fields preserves comparability of real and shadow losses. Binomial tests are
    screening rules because the development folds overlap.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictor rows in outcome order. Preserve field names and units across fitting, validation
        and scoring.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    blocks : mapping
        Encoded column positions grouped by original predictor.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    rounds : int
        Number of comparisons with freshly permuted shadow variables.
    rng : numpy.random.Generator
        Random stream advanced by this operation.
    splits : sequence
        Pairs of training and held-out row positions.

    Returns
    -------
    pandas.DataFrame
        Shadow comparisons by feature. Hits count rounds beating the strongest shuffled alternative.
    """
    active, hits, trials = list(blocks), dict.fromkeys(blocks,0), dict.fromkeys(blocks,0)
    status = dict.fromkeys(blocks,"tentative" if rounds else "disabled")
    for k in track(range(1,rounds+1), "Boruta"):
        if not active or not any(status[c]=="tentative" for c in active):
            break
        fold = splits[(k-1)%len(splits)]
        train,test,parts,_ = design(X.iloc[fold.train][active],X.iloc[fold.test][active])
        ids = list(parts.values())
        shadow_ids = [ids[j%len(ids)] for j in range(max(5,len(ids)))]
        def append_shadows(matrix):
            """Permute complete source blocks separately in training and validation.

            Parameters
            ----------
            matrix : 2D array-like
                Predictor array to augment with independently shuffled feature blocks.
            """
            return np.column_stack([matrix]+[matrix[rng.permutation(len(matrix))][:,j] for j in shadow_ids])
        a,b = append_shadows(train),append_shadows(test)
        ends = np.cumsum([0]+[len(j) for j in ids+shadow_ids])
        forest = (RandomForestClassifier if binary else RandomForestRegressor)(
            n_estimators=48, min_samples_leaf=3, random_state=int(rng.integers(2**30)))
        forest.fit(a,y[fold.train])
        def loss(z):
            """Score probability or response error on the fixed held-out observations.

            Parameters
            ----------
            z : 2D array-like
                Perturbed holdout predictors in the fitted design order.
            """
            scores = forest.predict_proba(z)[:,1] if binary else forest.predict(z)
            return np.mean((scores-y[fold.test])**2)
        order = rng.permutation(len(b))
        base = loss(b)
        gains = []
        for start,end in zip(ends,ends[1:]):
            z = b.copy()
            z[:,start:end] = b[order,start:end]
            gains.append(loss(z)-base)
        threshold = max(gains[len(active):])
        for c,v in zip(active,gains):
            trials[c] += 1
            hits[c] += int(v>threshold)
        a = np.array([hits[c] for c in active])
        positive, negative = bh(binom.sf(a-1,k,.5)), bh(binom.cdf(a,k,.5))
        for c,hi,lo in zip(active,positive,negative):
            if status[c]=="tentative":
                if hi <= .05/rounds:
                    status[c] = "confirmed"
                elif lo <= .05/rounds:
                    status[c] = "rejected"
        active = [c for c in active if status[c]!="rejected"]
    return pd.DataFrame(dict(boruta=status, boruta_hits=hits, boruta_trials=trials))


def buckets(x):
    """Use up to ten quantiles for continuous predictors, and pool infrequent nominal levels.

    Parameters
    ----------
    x : array-like
        Observed values of the predictor to group.

    Returns
    -------
    array-like
        Group or category codes in the original row order.
    """
    if pd.api.types.is_numeric_dtype(x) and x.nunique()>10:
        return pd.qcut(x,10,labels=False,duplicates="drop").fillna(-1).to_numpy(int)
    return pd.factorize(x.where(x.isin(x.value_counts().head(30).index)))[0]


def associations(d,y,binary,discrimination,collinearity):
    """Describe marginal information, pair redundancy and conditional numeric variance inflation.

    Parameters
    ----------
    d : pandas.DataFrame
        Raw features before scaling and categorical expansion.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    binary : bool
        Use a two-class response coded 0 and 1 when true, a quantitative response otherwise.
    discrimination : bool
        Include the named family of screening statistics.
    collinearity : bool
        Include the named family of screening statistics.

    Returns
    -------
    tuple
        Per-feature diagnostics and pairwise association table, including the names of both
        predictors.
    """
    bins = {c:buckets(s) for c,s in d.items()}
    ybins = y.astype(int) if binary else buckets(pd.Series(y))
    numeric = d.select_dtypes(include=["number","bool"]).astype(float)
    pearson, spearman = numeric.corr(), numeric.corr(method="spearman")
    pairs, rows = [], {}
    for i,(c,x) in enumerate(d.items()):
        z = bins[c]
        item = {}
        if discrimination:
            item["mutual_information"] = mutual_info_score(ybins,z)
            if binary:
                counts = pd.crosstab(z,ybins).to_numpy()+.5
                dist = counts/counts.sum(axis=0)
                item["iv"] = np.sum((dist[:,0]-dist[:,1])*np.log(dist[:,0]/dist[:,1]))
            if c in numeric and numeric[c].nunique()>1:
                item["pearson"] = numeric[c].corr(pd.Series(y,index=d.index))
                item["spearman"] = numeric[c].corr(pd.Series(y,index=d.index),method="spearman")
        if collinearity:
            if c in numeric and numeric[c].nunique()>1:
                data = numeric.fillna(numeric.median()).fillna(0)
                v = data[c].to_numpy()
                m = np.column_stack([np.ones(len(d)),data.drop(columns=c)])
                rss = np.sum((v-_product(m, np.linalg.lstsq(m,v,rcond=None)[0]))**2)
                tss = np.sum((v-v.mean())**2)
                item["vif"] = tss/rss if rss > 1e-12*tss else np.inf
            for other in list(d)[:i]:
                p,r = (pearson.loc[c,other],spearman.loc[c,other]) if c in numeric and other in numeric else (np.nan,np.nan)
                mi = adjusted_mutual_info_score(z,bins[other])
                pairs.append(dict(left=c,right=other,pearson=p,spearman=r,adjusted_mi=mi,
                                  redundancy=max(0.,mi,abs(p),abs(r))))
        rows[c] = item
    return pd.DataFrame(rows).T, pd.DataFrame(pairs,columns=["left","right","pearson","spearman","adjusted_mi","redundancy"])
