"""Cross-fitted treatment contrasts, finite empirical control and constrained decisions."""
from ..acceleration.kernels import product as _product
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from ..benchmarking import validation_folds
from ..features import RobustPreprocessor
from ..progress import track
from .core import TaskResult, positive


def causal(s):
    """Estimate a binary-treatment ATE by cross-fitted augmented inverse propensity weighting.

    Return T-learner conditional contrasts and an influence-score interval for the
    average effect. Require pre-treatment adjustment variables, independent units,
    positivity, consistency and conditional exchangeability. Clipping trades bias
    against variance. No causal identification test is implied.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Estimated treated and untreated outcomes and their difference. A positive uplift favors the
        treatment on the modeled outcome scale, conditional on identification assumptions.
    """
    t = s.options["treatment_col"]
    y = s.d[s.y].to_numpy(float)
    treatment = s.d[t].to_numpy(float)
    clip = s.options.get("clip", .025)
    if (set(treatment) != {0, 1} or not np.isfinite(y).all() or not 0 < clip < .5
            or min(np.bincount(treatment.astype(int))) < s.plan.folds):
        raise ValueError("Traitement binaire avec effectifs suffisants, résultat fini et seuil dans ]0, 0.5[ requis.")
    folds = validation_folds(s.d, folds=s.plan.folds, stratify=treatment,
                             group_col=s.plan.group_col, random_state=s.seed)
    def fit(ix, frame):
        """Estimate propensity and two conditional outcome regressions on disjoint training indices.

        Parameters
        ----------
        ix : array-like
            Fitting positions inside the current split.
        frame : pandas.DataFrame
            Rows under analysis, indexed in observation order.
        """
        encoder = RobustPreprocessor(gaussian=False, min_support=0)
        train, hold = s.complete(s.d.iloc[ix], frame)
        x = encoder.fit_transform(train)
        v = encoder.transform(hold)
        a = treatment[ix]
        if len(np.unique(a)) != 2:
            raise ValueError("Les deux traitements doivent figurer dans chaque apprentissage.")
        propensity = LogisticRegression(max_iter=500).fit(x, a)
        models = [RandomForestRegressor(n_estimators=80, min_samples_leaf=4, random_state=s.seed)
                  .fit(x[a == level], y[ix][a == level]) for level in (0, 1)]
        estimates = np.column_stack([propensity.predict_proba(v)[:, 1], *(m.predict(v) for m in models)])
        return estimates, dict(encoder=encoder, propensity=propensity, outcomes=models)
    predictions = np.empty((len(y), 3))
    for fold in track(folds, "Estimation croisée des effets"):
        predictions[fold.test], _ = fit(fold.train, s.d.iloc[fold.test])
    raw, m0, m1 = predictions.T
    propensity = np.clip(raw, clip, 1-clip)
    influence = m1-m0+treatment*(y-m1)/propensity-(1-treatment)*(y-m0)/(1-propensity)
    ate = influence.mean()
    se = influence.std(ddof=1)/np.sqrt(len(y))
    if s.plan.group_col:
        totals = pd.Series(influence-ate).groupby(s.d[s.plan.group_col], observed=True).sum()
        se = np.sqrt((totals**2).sum()*len(totals)/(len(totals)-1))/len(y)
    margin = norm.ppf((1+s.plan.confidence)/2)*se
    ranked = pd.DataFrame(dict(estimated=m1-m0, score=influence, treated=treatment))
    ranked["band"] = pd.qcut(ranked.estimated, min(len(y), 5), duplicates="drop")
    s.tables["uplift"] = ranked.groupby("band", observed=True).agg(
        n=("score","size"), mean_estimate=("estimated","mean"), mean_aipw=("score","mean"), treated=("treated","mean"))
    s.tables["overlap"] = pd.DataFrame(dict(propensity=raw, treated=treatment)).groupby("treated").propensity.describe()
    target = s.d if s.test is None else s.test
    if s.test is not None:
        predictions, components = fit(np.arange(len(y)), s.test)
        s.fitted.update(components)
    p, zero, one = predictions.T
    return s.result(target, dict(uplift=one-zero, untreated=zero, treated=one, propensity=p),
                    ate=ate, se=se, lower=ate-margin, upper=ate+margin, clipped_share=np.mean(raw != propensity))


def reinforcement(s):
    """Solve an empirical discounted Markov decision process restricted to observed state-actions.

    Each row is a transition with finite reward and binary terminal flag. Terminal
    transitions do not bootstrap. Every other successor must have outgoing actions.
    Report the fitted greedy policy, action support and final Bellman residual.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Policy by state, convergence diagnostics and estimated decision values for the observed
        transitions.
    """
    o, d = s.options, s.d
    discount, tolerance = o.get("discount", .95), o.get("tolerance", 1.e-7)
    iterations = positive(o.get("iterations", 2000), "iterations")
    state, action, reward, dest, terminal = [o[c+"_col"] for c in ("state","action","reward","next","terminal")]
    r = d[reward].to_numpy(float)
    if (not 0 <= discount < 1 or not np.isfinite(tolerance) or tolerance <= 0 or not np.isfinite(r).all()
            or not d[terminal].isin([0, 1]).all()):
        raise ValueError("Vérifier récompenses, indicateur terminal, tolérance et actualisation.")
    names = pd.Index(d[state].unique(), name="state")
    successor = names.get_indexer(d[dest])
    live = d[terminal].to_numpy() == 0
    if (successor[live] < 0).any():
        raise ValueError("État suivant non terminal sans action observée.")
    pairs, unique = pd.factorize(pd.MultiIndex.from_frame(d[[state, action]]))
    visits = np.bincount(pairs)
    src = names.get_indexer(unique.get_level_values(0))
    values = np.zeros(len(names))
    for step in track(range(iterations), "Itérations de Bellman"):
        total = r.copy()
        total[live] += discount*values[successor[live]]
        q = np.bincount(pairs, weights=total)/visits
        nxt = np.full(len(names), -np.inf)
        np.maximum.at(nxt, src, q)
        residual = np.max(abs(nxt-values))
        values = nxt
        if residual <= tolerance:
            break
    else:
        raise ValueError("Itération non convergée. Augmenter iterations ou réduire discount.")
    table = pd.DataFrame(dict(state=names.take(src), action=unique.get_level_values(1), value=q, observations=visits))
    policy = table.loc[table.groupby("state", sort=False).value.idxmax()].set_index("state")
    return TaskResult(policy, dict(iterations=step+1, residual=residual), dict(actions=table))


def optimization(s):
    """Maximize total unit value subject to total cost, capacities and optional integer quantities.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Chosen quantities and their costs and objective contributions subject to the supplied
        resource constraints.
    """
    o, d = s.options, s.d
    budget = float(o["budget"])
    cost = d[o["cost_col"]].to_numpy(float)
    value = d[s.y].to_numpy(float)
    cap = np.ones(len(d)) if "capacity_col" not in o else d[o["capacity_col"]].to_numpy(float)
    if (not np.isfinite([cost, value, cap]).all() or not np.isfinite(budget) or budget < 0
            or (cost < 0).any() or (cap < 0).any() or type(o.get("integer", False)) is not bool):
        raise ValueError("Budget, coûts et capacités finis non négatifs et valeurs finies requis.")
    result = milp(-value, integrality=int(o.get("integer", False)), bounds=Bounds(0., cap),
                  constraints=LinearConstraint(cost[None, :], -np.inf, budget))
    if not result.success:
        raise ValueError(result.message)
    amount = result.x
    return s.result(d, dict(quantity=amount, cost=amount*cost, value=amount*value),
                    objective=_product(value, amount), spent=_product(cost, amount), remaining=budget-_product(cost, amount))
