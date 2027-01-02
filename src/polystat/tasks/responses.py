"""Likelihood models for counts and ordered responses, plus conformal quantiles."""
from ..acceleration.kernels import product as _product
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_poisson_deviance

from ..progress import track
from .core import partition


def _exposure(frame, col):
    """Return observation time in common units, defaulting to one unit per count.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    col : str
        Field containing exposure time or volume for each count.
    """
    exposure = np.ones(len(frame)) if col is None else frame[col].to_numpy(float)
    if not np.isfinite(exposure).all() or (exposure <= 0).any():
        raise ValueError("Expositions strictement positives et finies requises.")
    return exposure


def _fit_counts(x, y, exposure, nb):
    """Minimize the Poisson or NB2 negative log likelihood with a log-exposure offset.

    Parameters
    ----------
    x : 2D array-like
        Encoded predictors, one row per case.
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    exposure : array-like
        Positive time or volume at risk paired with the observed counts.
    nb : bool
        Use a negative binomial count distribution to allow overdispersion.
    """
    design = np.column_stack([np.ones(len(x)), x])
    start = np.zeros(design.shape[1]+int(nb))
    start[0] = np.log(y.sum()/exposure.sum())

    def loss(params):
        """Evaluate the likelihood including count factorials for comparable AIC values.

        Parameters
        ----------
        params : array-like
            Trial model coefficients and distribution-specific parameters.
        """
        eta = _product(design, params[:design.shape[1]])+np.log(exposure)
        if nb:
            r = np.exp(params[-1])
            base = np.logaddexp(np.log(r), eta)
            ll = gammaln(y+r)-gammaln(r)-gammaln(y+1)+r*(np.log(r)-base)+y*(eta-base)
        else:
            ll = y*eta-np.exp(np.clip(eta, -700, 700))-gammaln(y+1)
        return -ll.sum()

    bounds = [(None, None)]*design.shape[1]+([(-6, 9)] if nb else [])
    result = minimize(loss, start, bounds=bounds, method="L-BFGS-B", options={"maxiter":500})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"Vraisemblance de comptage non convergée. {result.message}")
    return dict(coef=result.x[:design.shape[1]], dispersion=np.exp(-result.x[-1]) if nb else 0.,
                aic=2*(len(start)+result.fun))


def count(s):
    """Fit count rates with an offset, select by training AIC and report independent Poisson deviance.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Expected event count and rate per unit of exposure, with held-out diagnostics.
    """
    method = s.options.get("method", "auto")
    if method not in ("auto", "poisson", "negative_binomial"):
        raise ValueError("Méthodes de comptage attendues : auto, poisson, negative_binomial.")
    a, b = partition(s.d, s.plan)
    target = b if s.test is None else s.test
    y = s.d[s.y].to_numpy(float)
    if not np.isfinite(y).all() or (y < 0).any() or (y != np.floor(y)).any() or a[s.y].sum() <= 0:
        raise ValueError("Comptages entiers non négatifs et au moins un événement en apprentissage requis.")
    x, z, v = s.encode(a, target, b)
    exposure = s.plan.exposure_col
    train_time = _exposure(a, exposure)
    fits = {}
    for model in track(["poisson", "negative_binomial"] if method == "auto" else [method], "Comptages"):
        fits[model] = _fit_counts(x, a[s.y].to_numpy(float), train_time, model == "negative_binomial")
    best = min(fits, key=lambda k: fits[k]["aic"])
    beta = fits[best]["coef"]
    s.fitted["models"] = fits
    s.tables["comparison"] = pd.DataFrame([{k:v for k, v in fit.items() if k != "coef"} for fit in fits.values()],
                                         index=list(fits))
    s.tables["coefficients"] = pd.DataFrame({"beta":beta}, index=["intercept", *s.fitted["encoder"].get_feature_names_out()])
    rate = np.exp(beta[0]+_product(z, beta[1:]))
    predicted = np.exp(beta[0]+_product(v, beta[1:]))*_exposure(b, exposure)
    return s.result(target, dict(expected=rate*_exposure(target, exposure), rate=rate),
                    model=best, poisson_deviance=mean_poisson_deviance(b[s.y], predicted),
                    validation_events=b[s.y].sum(), expected_events=predicted.sum())


def ordinal(s):
    """Fit proportional odds by likelihood with ordered cutpoints and a common linear predictor.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Predicted ordered labels, fitted class probabilities and absolute error on the ordinal
        scale.
    """
    order = list(s.options["order"])
    labels = pd.Index(order)
    if len(order) < 2 or not labels.is_unique or set(order) != set(s.d[s.y]):
        raise ValueError("L’ordre doit contenir exactement les niveaux observés, une seule fois.")
    a, b = partition(s.d, s.plan)
    target = b if s.test is None else s.test
    x, z, v = s.encode(a, target, b)
    y, truth = labels.get_indexer(a[s.y]), labels.get_indexer(b[s.y])
    if len(np.unique(y)) != len(order):
        raise ValueError("Classe absente de l’apprentissage ordinal.")
    m = len(order)-1
    def thresholds(p):
        """Parameterize each distance between adjacent cutpoints by a positive softplus increment.

        Parameters
        ----------
        p : array-like
            Trial model coefficients and distribution-specific parameters.
        """
        return np.r_[p[0], p[0]+np.cumsum(np.logaddexp(0., p[1:m])+1e-6)]

    def probabilities(p, matrix):
        """Difference adjacent cumulative probabilities to obtain ordered class masses.

        Parameters
        ----------
        p : array-like
            Trial model coefficients and distribution-specific parameters.
        matrix : 2D array-like
            Encoded predictors, one row per case.
        """
        cumulative = expit(thresholds(p)[None, :]-(_product(matrix, p[m:]))[:, None])
        return np.diff(cumulative, axis=1, prepend=0., append=1.)

    def objective(p):
        """Penalize slopes mildly to keep estimates finite under separation.

        Parameters
        ----------
        p : array-like
            Trial model coefficients and distribution-specific parameters.
        """
        likelihood = probabilities(p, x)[np.arange(len(x)), y]
        return -np.log(np.maximum(likelihood, 1.e-15)).sum()+.01*np.sum(p[m:]**2)
    result = minimize(objective, np.zeros(m+x.shape[1]), method="L-BFGS-B", options={"maxiter":500})
    if not result.success:
        raise ValueError(f"Ajustement ordinal non convergé. {result.message}")
    p, held = probabilities(result.x, z), probabilities(result.x, v)
    s.fitted.update(cuts=thresholds(result.x), coefficients=result.x[m:], order=order)
    s.tables["thresholds"] = pd.DataFrame(dict(level=order[:-1], cut=thresholds(result.x)))
    cols = [f"prob_{label}" for label in order]
    if len(set(cols)) != len(cols):
        raise ValueError("Niveaux ambigus après conversion en texte.")
    out = pd.DataFrame(p, columns=cols)
    out.insert(0, "prediction", labels.take(p.argmax(axis=1)))
    rps = np.square(held.cumsum(axis=1)[:, :-1]-(truth[:, None] <= np.arange(m))).sum(axis=1).mean()
    return s.result(target, out, ordinal_mae=np.abs(held.argmax(axis=1)-truth).mean(), ranked_probability_score=rps)


def uncertainty(s):
    """Fit three quantiles and widen the outer pair with split-conformal calibration.

    The finite-sample quantile uses ceil((n+1)*coverage). The nonnegative
    conformity score prevents interval shrinkage. Coverage assumes exchangeability.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Point predictions with lower and upper conformalized bounds and coverage diagnostics.
    """
    coverage = s.options.get("coverage", .9)
    if not 0 < coverage < 1:
        raise ValueError("Couverture entre zéro et un requise.")
    a, c, b = partition(s.d, s.plan, calibration=True)
    target = b if s.test is None else s.test
    x, u, z, v = s.encode(a, c, target, b)
    k = int(np.ceil((len(c)+1)*coverage))
    if k > len(c):
        raise ValueError("Calibration trop petite pour la couverture demandée.")
    levels = [(1-coverage)/2, .5, (1+coverage)/2]
    models = [GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=80, max_depth=2,
              random_state=s.seed).fit(x, a[s.y]) for q in track(levels, "Quantiles")]
    s.fitted["models"] = models
    def quantiles(matrix):
        """Rearrange crossing estimates monotonically, identically in all three blocks.

        Parameters
        ----------
        matrix : 2D array-like
            Encoded predictors, one row per case.
        """
        return np.sort(np.stack([m.predict(matrix) for m in models]), axis=0)
    lo, _, hi = quantiles(u)
    y = c[s.y].to_numpy(float)
    scores = np.maximum(0., np.maximum(lo-y, y-hi))
    radius = np.partition(scores, k-1)[k-1]
    low, _, high = quantiles(v)
    truth = b[s.y].to_numpy(float)
    lower, upper = low-radius, high+radius
    s.tables["calibration"] = pd.DataFrame({"residual":scores})
    s.tables["validation"] = pd.DataFrame(dict(lower=lower, upper=upper, actual=truth,
        covered=(lower <= truth) & (truth <= upper), width=upper-lower))
    l, mid, h = quantiles(z)
    return s.result(target, dict(prediction=mid, lower=l-radius, upper=h+radius, q_low=l, q_high=h),
                    nominal=coverage, calibration_n=len(c), validation_n=len(b), correction=radius,
                    empirical=np.mean((lower <= truth) & (truth <= upper)), mean_width=np.mean(upper-lower))
