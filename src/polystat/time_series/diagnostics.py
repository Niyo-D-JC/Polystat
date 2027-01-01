"""Descriptive decomposition, unit-root, residual and cointegration diagnostics."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import periodogram

from ..common import bh


def require_statsmodels():
    """Fail only when an econometric routine is requested without the time-series extra."""
    try:
        import statsmodels
    except ImportError as exc:
        raise ImportError("Installer polystat[timeseries] pour utiliser les modèles économétriques.") from exc


def series(values, minimum=12):
    """Return a finite, nonconstant numeric series with unique ordered observation keys.

    Parameters
    ----------
    values : array-like
        Numeric observations ordered from earliest to latest.
    minimum : int, default=12
        Minimum usable series length.

    Returns
    -------
    array-like
        Checked finite series in original observation order.
    """
    y = pd.Series(values, dtype=float)
    if (len(y) < minimum or not np.isfinite(y).all() or y.nunique() < 2 or y.index.hasnans
            or not y.index.is_unique or not y.index.is_monotonic_increasing):
        raise ValueError(f"Prévoir au moins {minimum} observations ordonnées, distinctes dans le temps, finies et non constantes.")
    return y


def residual_tests(residuals, *, lags=10, model_df=0):
    """Test innovations for autocorrelation, conditional heteroskedasticity and nonnormality.

    Ljung–Box uses the supplied fitted ARMA degrees of freedom. ARCH LM and
    Jarque–Bera are descriptive diagnostics. Rows retain the null hypothesis.

    Parameters
    ----------
    residuals : array-like
        Ordered forecast innovations from the fitted mean equation.
    lags : int, default=10
        Lag count in observation steps for the diagnostic or model.
    model_df : int, default=0
        Fitted degrees of freedom to subtract from the portmanteau test lag count.

    Returns
    -------
    pandas.DataFrame
        Test statistic, null hypothesis, lag and significance results. Small p-values flag evidence
        against the stated null.
    """
    require_statsmodels()
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    z = np.asarray(residuals, float)
    if z.ndim != 1 or type(lags) is not int or lags < 1 or model_df < 0:
        raise ValueError("Résidus unidimensionnels et retards valides requis.")
    z = z[np.isfinite(z)]
    if len(z) < 10 or np.ptp(z) == 0:
        return pd.DataFrame(columns=["test","null","lag","statistic","p_value"])
    lag = min(lags, max(1, len(z)//5))
    jb = stats.jarque_bera(z)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="acorr_lm currently returns.*", category=FutureWarning)
        lm = het_arch(z, nlags=lag)
    rows = [("ARCH LM", "Pas d’effet ARCH", lag, lm[0], lm[1]),
            ("Jarque-Bera", "Normalité", 0, jb.statistic, jb.pvalue)]
    for name, values, df in (("Ljung-Box", z, model_df), ("Ljung-Box²", z**2, 0)):
        if lag > df and np.ptp(values) > 0:
            result = acorr_ljungbox(values, lags=[lag], model_df=df, return_df=True)
            rows.append((name, "Pas d’autocorrélation", lag, result.lb_stat.iloc[0], result.lb_pvalue.iloc[0]))
    return pd.DataFrame(rows, columns=["test","null","lag","statistic","p_value"])


def series_diagnostics(values, *, season=7, lags=20, trend="c"):
    """Diagnose levels and first differences without using diagnostic output as model inputs.

    Return ADF, KPSS, optional Phillips–Perron, ACF/PACF, spectral peaks,
    rolling moments and robust STL when two seasons are available. Trend is
    'c' for an intercept or 'ct' for intercept and trend. Periods count rows.
    Inspect test warnings and check calendar regularity before interpretation.

    Parameters
    ----------
    values : array-like
        Numeric observations ordered from earliest to latest.
    season : int, default=7
        Number of observations in one complete seasonal cycle.
    lags : int, default=20
        Lag count in observation steps for the diagnostic or model.
    trend : str, default='c'
        Deterministic terms to include, such as a constant or time trend.

    Returns
    -------
    dict
        Stationarity tests and time-dependence diagnostics for levels and differences. Inspect
        seasonal patterns before choosing a differencing order.
    """
    require_statsmodels()
    from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
    from statsmodels.tsa.seasonal import STL
    y = series(values, 16)
    if type(season) is not int or season < 1 or type(lags) is not int or lags < 1 or trend not in ("c", "ct"):
        raise ValueError("Saisonnalité, tendance ou retards incorrects.")
    rows = []
    try:
        from arch.unitroot import PhillipsPerron
    except ImportError:
        PhillipsPerron = None
    for transform, z in (("level", y), ("difference", y.diff().dropna())):
        if np.ptp(z.to_numpy()) <= 1.e-12:
            continue
        tests = ["ADF", "KPSS"] + (["Phillips-Perron"] if PhillipsPerron else [])
        for name in tests:
            note = ""
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    if name == "ADF":
                        stat, p, lag = adfuller(z, regression=trend, autolag="AIC")[:3]
                    elif name == "KPSS":
                        stat, p, lag = kpss(z, regression=trend, nlags="auto")[:3]
                    else:
                        pp = PhillipsPerron(z, trend=trend)
                        stat, p, lag = pp.stat, pp.pvalue, pp.lags
                except (ValueError, np.linalg.LinAlgError, ZeroDivisionError) as exc:
                    stat, p, lag, note = np.nan, np.nan, None, str(exc)
                rows.append(dict(transform=transform, test=name, trend=trend,
                    null="Stationnarité" if name == "KPSS" else "Racine unitaire", statistic=stat,
                    p_value=p, lags=lag, note=note+" ".join(str(w.message) for w in caught
                                                            if not issubclass(w.category, FutureWarning))))
    lag = min(lags, len(y)//2-1)
    correlations = pd.DataFrame(dict(lag=np.arange(lag+1), acf=acf(y, nlags=lag, fft=True),
                                     pacf=pacf(y, nlags=lag, method="ywm")))
    freq, power = periodogram(y, detrend="linear")
    period = pd.DataFrame(dict(frequency=freq[1:], period=1/freq[1:], power=power[1:]))
    smooth = y.rolling(max(2,season))
    result = dict(stationarity=pd.DataFrame(rows), correlogram=correlations, spectrum=period.nlargest(10,"power"),
                  moments=pd.DataFrame(dict(mean=smooth.mean(), volatility=smooth.std(), difference=y.diff())))
    if season > 1 and len(y) >= 2*season:
        stl = STL(y, period=season, robust=True).fit()
        result["decomposition"] = pd.DataFrame(dict(trend=stl.trend, seasonal=stl.seasonal, residual=stl.resid))
    return result


def cointegration_tests(data, *, lags=1, confidence=.95):
    """Run Engle–Granger versus the first column and Johansen trace tests on complete levels.

    lags counts lagged differences. Johansen uses a constant deterministic
    specification. A common order of integration must be justified separately.
    Granger tests on differences describe incremental predictive information.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    lags : int, default=1
        Lag count in observation steps for the diagnostic or model.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.

    Returns
    -------
    dict
        Single-equation and system diagnostics for long-run equilibrium relationships under the
        supplied lag and trend assumptions.
    """
    require_statsmodels()
    from statsmodels.tsa.stattools import coint
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    from statsmodels.tsa.api import VAR
    d = pd.DataFrame(data).astype(float)
    if (not 2 <= d.shape[1] <= 12 or not d.columns.is_unique or type(lags) is not int or lags < 0
            or confidence not in (.9, .95, .99)):
        raise ValueError("Johansen requiert 2 à 12 séries et un niveau de 90, 95 ou 99 %.")
    for c in d:
        series(d[c], max(24, 4*d.shape[1]*(lags+1)))
    if np.linalg.matrix_rank(d.to_numpy()-d.mean().to_numpy()) != d.shape[1]:
        raise ValueError("Séries colinéaires. Écarter les copies avant l’analyse de cointégration.")
    a = d.to_numpy()
    stat, p, _ = coint(a[:, 0], a[:, 1:], trend="c", autolag="aic")
    with warnings.catch_warnings(record=True) as caught:
        jo = coint_johansen(a, det_order=0, k_ar_diff=lags)
    if np.iscomplexobj(np.real_if_close(jo.eig)):
        raise ValueError("Valeurs propres complexes au test de Johansen. Vérifier le conditionnement.")
    cv = jo.cvt[:, (.90,.95,.99).index(confidence)]
    trace = pd.DataFrame(dict(rank_under_null=np.arange(len(cv)), trace=jo.lr1, critical=cv, reject=jo.lr1 > cv))
    trace["note"] = " ".join(dict.fromkeys(str(w.message) for w in caught))
    granger = []
    var = VAR(d.diff().dropna().reset_index(drop=True)).fit(max(1, lags))
    for cause in d.columns:
        for response in d.columns:
            if cause != response:
                test = var.test_causality(response, [cause], kind="f")
                granger.append(dict(cause=cause, response=response, f_stat=test.test_statistic, p_value=test.pvalue))
    tests = pd.DataFrame(granger)
    tests["q_value"] = bh(tests.p_value)
    return dict(engle_granger=pd.DataFrame([dict(dependent=d.columns[0], statistic=stat, p_value=p,
                        null="Absence de cointégration")]), johansen=trace, granger_differences=tests)
