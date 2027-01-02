"""Direct multi-horizon forecasts and chronological, delayed-label evaluation."""
from ..acceleration.kernels import product as _product
from ..progress import track
import numpy as np
import pandas as pd

HORIZONS = {"sessions": (1, 5, 21), "24/7": (1, 7, 30)}
LABELS = ("1 jour", "1 semaine", "1 mois")
MODELS = ("Inchangé", "Dérive", "Retour à la moyenne", "Ridge", "Ensemble")
MIN_DAYS = 150


def _design(log_price):
    """Build past-only log returns, rolling volatility and distance from the local moving average for
    each forecast origin.

    Parameters
    ----------
    log_price : array-like
        Natural logarithms of positive close prices, oldest first.
    """
    series = pd.Series(log_price)
    return np.column_stack([
        series.diff(), series.diff(5), series.diff(20),
        series.diff().rolling(20).std(), series - series.rolling(20).mean(),
    ])


def _predict(log_price, design, origin, horizon):
    """Fit on at most 252 labels ending on or before the origin.

    Parameters
    ----------
    log_price : array-like
        Natural logarithms of positive close prices, oldest first.
    design : 2D array-like
        Lagged predictors available at each forecast origin.
    origin : int
        Position of the latest observation available to the forecast.
    horizon : int
        Number of future trading observations to predict.
    """
    stop = origin - horizon + 1
    start = max(20, stop-252)
    X = design[start:stop]
    y = log_price[start+horizon:stop+horizon] - log_price[start:stop]
    mean = X.mean(axis=0)
    scale = np.maximum(X.std(axis=0), 1e-10)
    Z = (X-mean)/scale
    coef = np.linalg.solve(_product(Z.T, Z) + 10*np.eye(Z.shape[1]), _product(Z.T, y-y.mean()))
    ridge = y.mean() + _product((design[origin]-mean)/scale, coef)
    drift = (log_price[origin]-log_price[origin-60]) * horizon/60
    reversion = -design[origin, -1] * (1-0.5**(horizon/10))
    estimates = [0., drift, reversion, ridge]
    return np.array([*estimates, np.median(estimates)])


def _evaluate(close, calendar, *, include_history=False):
    """Evaluate direct calendar horizons on matured outcomes. Return forecast and backtest tables,
    plus origin-level paired relative errors when include_history is true.

    Parameters
    ----------
    close : pandas.Series
        Closed daily prices in chronological order.
    calendar : str
        Use sessions for traded days or 24/7 for continuous daily observations.
    include_history : bool, default=False
        Retain individual backtest observations as well as summary scores.
    """
    log_price = np.log(close.to_numpy(float))
    design = _design(log_price)
    forecasts, scores, history = [], [], []
    for label, h in track(zip(LABELS, HORIZONS[calendar]), "Horizon de marché"):
        # Origins are trailing daily closes. Only matured labels enter calibration.
        last = len(close)-1
        origins = np.arange(max(89, last-h-119), last-h+1)
        predictions = np.stack([_predict(log_price, design, i, h) for i in origins])
        observed = log_price[origins+h] - log_price[origins]
        residuals = np.abs(observed - predictions[:, -1])
        if include_history:
            history.append(pd.DataFrame(dict(
                horizon=label, sessions=h, origin=close.index[origins], maturity=close.index[origins+h],
                last_training_maturity=close.index[origins], actual=close.to_numpy()[origins+h],
                baseline=close.to_numpy()[origins], ensemble=np.exp(log_price[origins]+predictions[:, -1]),
                baseline_error=np.expm1(-observed), ensemble_error=np.expm1(predictions[:, -1]-observed))))
        current = _predict(log_price, design, last, h)
        radius = np.quantile(residuals, .8, method="higher")
        prices = close.iloc[-1]*np.exp(current)
        estimates = dict(zip(MODELS, prices))
        forecasts.append(dict(Horizon=label, Séances=h, **estimates,
                              Variation=np.expm1(current[-1]),
                              Bas80=prices[-1]*np.exp(-radius), Haut80=prices[-1]*np.exp(radius)))
        # Quantile at historical date i uses errors with target date <= i only.
        covered = [
            residuals[j] <= np.quantile(residuals[:j-h+1], .8, method="higher")
            for j in range(h+19, len(origins))
        ]
        for k, model in enumerate(MODELS):
            error = np.exp(log_price[origins] + predictions[:, k]) - np.exp(log_price[origins+h])
            direction = np.sign(predictions[:, k])
            active = (direction != 0) & (observed != 0)
            accuracy = np.mean(direction[active] == np.sign(observed[active])) if active.any() else np.nan
            scores.append(dict(Horizon=label, Modèle=model, N=len(origins),
                               MAE=np.mean(abs(error)), RMSE=np.sqrt(np.mean(error**2)),
                               MAPE=np.mean(abs(error)/np.exp(log_price[origins+h])),
                               Directions=int(active.sum()), Justesse=accuracy,
                               N80=len(covered) if k == len(MODELS)-1 else 0,
                               Couverture80=np.mean(covered) if covered and k == len(MODELS)-1 else np.nan))
    if include_history:
        return pd.DataFrame(forecasts), pd.DataFrame(scores), pd.concat(history, ignore_index=True)
    return pd.DataFrame(forecasts), pd.DataFrame(scores)
