"""Rolling forecasts with explicit information sets and conditional variance scoring."""
import numpy as np
import pandas as pd

from ..imputation import DataImputer, PAST
from ..progress import track
from .diagnostics import cointegration_tests, residual_tests, series_diagnostics
from .models import CONDITIONAL, JOINT, MODELS, SARIMAX_FAMILY, TimeSeriesModel
from .volatility import VOLATILITY, VolatilityModel


def time_series_study(data, *, target=None, time_col=None, features=None, future=None,
                      models=None, volatility=None, **options):
    """Run rolling econometric analysis and return a TaskResult with forecasts and diagnostics.

    data can be an ordered Series or a table with time_col and target. features
    identifies external series for conditional or multivariate models. future is
    an optional dated path through max(horizons). Historical external values
    beyond each origin are used only with exog_mode='known'. The default holds
    regressors at their most recent values for conditional predictions.

    Configure horizons, origins, step, train_window, season and model orders by
    keyword. volatility specifies one or several conditional variance families.
    Use volatility_input='difference', 'log_return' or 'levels' for innovations
    already centered at zero. Set volatility_input='residuals' and mean_model
    to an ARIMA family candidate to propagate innovation variance to the
    forecast error at each horizon. Missing targets need causal target_fill.
    Scores always use observed outcomes only. Confidence bands are empirical.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    target : str, optional
        Name of the response column to be explained or predicted.
    time_col : str, optional
        Observation timestamp used for chronological ordering.
    features : sequence of str, optional
        Names of the variables to use, in design order.
    future : pandas.DataFrame, optional
        Future dates and assumed exogenous inputs through the maximum requested horizon.
    models : sequence, optional
        Candidate mean equations to compare at the same rolling origins.
    volatility : object, optional
        Variance model or list of challengers, such as arch, garch and egarch. Use matching
        innovation definitions for comparisons.
    **options : dict
        Additional role definitions and task-specific settings.

    Returns
    -------
    TaskResult
        Future paths and tables of rolling forecast errors, residual checks and model diagnostics.
        Compare models at matching horizons and origins.
    """
    from ..tasks import run_task
    if isinstance(data, pd.Series):
        if not data.index.is_monotonic_increasing or not data.index.is_unique:
            raise ValueError("Index temporel unique et croissant requis.")
        target = target or "value"
        time_col = time_col or "time"
        data = pd.DataFrame({time_col:data.index, target:data.to_numpy()})
    if models is None:
        models = ["naive","ets","arimax" if features else "arima"]
    return run_task(data, "time_series", target=target, time_col=time_col, features=features, test=future,
                    models=models, volatility=volatility, **options)


def _names(value, allowed):
    """Normalize family labels and reject undeclared estimators before any fit.

    Parameters
    ----------
    value : object
        Requested method name or collection of method names.
    allowed : sequence
        Recognized names for the current model family.
    """
    if value is None:
        return []
    items = [value] if isinstance(value, str) else list(value)
    names = [name.lower() for name in items]
    if set(names)-allowed or len(set(names)) != len(names):
        raise ValueError(f"Modèles inconnus ou dupliqués. Choisir parmi {sorted(allowed)}.")
    return names


def _innovation(y, kind):
    """Convert observations to the series whose conditional second moment is estimated.

    Parameters
    ----------
    y : array-like
        Ordered response values in levels or in the transformation chosen before fitting.
    kind : str
        Transformation defining the innovations to model.
    """
    if kind == "levels":
        return y
    if kind == "log_return":
        if (y <= 0).any():
            raise ValueError("Les rendements logarithmiques exigent des observations positives.")
        return np.log(y).diff().iloc[1:]
    if kind == "difference":
        return y.diff().iloc[1:]
    raise ValueError("Choisir difference, log_return ou levels.")


def _settings(o, model):
    """Select the global or per-family specification for a mean equation.

    Parameters
    ----------
    o : mapping
        Validated time-series settings shared by the rolling fits.
    model : str
        Mean-equation family, for example arima, sarimax, ecm, var or vecm.
    """
    keys = ("order","seasonal_order","order_grid","season","lags","driver_lags","rank","trend")
    return {key:(value[model] if isinstance(value, dict) else value)
            for key, value in o.items() if key in keys and (not isinstance(value, dict) or model in value)}


def _variance_model(o, model, seed):
    """Resolve shared innovation distribution and family-specific volatility order overrides.

    Parameters
    ----------
    o : mapping
        Validated time-series settings shared by the rolling fits.
    model : str
        Mean-equation family, for example arima, sarimax, ecm, var or vecm.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.
    """
    config = dict(distribution=o.get("distribution","normal"), decay=o.get("decay",.94), random_state=seed)
    config.update(o.get("volatility_options",{}).get(model, {}))
    return VolatilityModel(model, **config)


def _drivers(s, train, origin, size, last, data):
    """Fit driver imputation on this origin only, then construct the declared future scenario.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.
    train : pandas.DataFrame
        Development rows used to estimate parameters and transformations.
    origin : int
        Index of the last available observation before forecasting.
    size : int
        Number of future driver rows needed to cover the forecast.
    last : object
        Most recent driver observation available at this origin.
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    """
    if not s.cols:
        return None, None
    t = s.plan.time_col
    future = None
    if last and s.test is not None:
        future = s.test.sort_values(t)
        if (not future[t].is_unique or len(future) != size or future[t].min() <= train[t].max()):
            raise ValueError("Fournir chaque pas futur une fois, après la dernière observation.")
    elif s.options.get("exog_mode", "persistence") == "known":
        if last:
            raise ValueError("Le mode known exige le scénario des covariables futures.")
        future = data.iloc[origin+1:origin+1+size]
    if future is None:
        observed, = s.complete(train)
        path = pd.concat([observed.iloc[[-1]]]*size, ignore_index=True)
    else:
        observed, path = s.complete(train, future)
    observed = observed[s.cols].astype(float).reset_index(drop=True)
    path = path[s.cols].astype(float).reset_index(drop=True)
    if not np.isfinite(observed.to_numpy()).all() or not np.isfinite(path.to_numpy()).all():
        raise ValueError("Covariables incomplètes. Préciser imputation.")
    return observed, path


def _score(history, horizons, forecasts, total, coverage):
    """Compare equally covered origins and freeze selection before the last validation origins.

    Choose by early MAE only when enough selection outcomes have matured
    before the validation block. Otherwise retain persistence and show the
    limitation. Forecast errors on later origins never enter model choice.

    Parameters
    ----------
    history : pandas.DataFrame
        Earlier forecasts with subsequently observed outcomes.
    horizons : sequence
        Forecast lead times measured in observation steps.
    forecasts : pandas.DataFrame
        Predicted values and intervals by model and forecast origin.
    total : int
        Expected number of forecast cases before exclusions.
    coverage : float
        Target fraction of future observations covered by the prediction sets.
    """
    comparisons, selected = [], []
    for h in horizons:
        part = history[history.horizon == h]
        baseline = part[part.model == "naive"]
        origins = sorted(baseline.origin.unique())
        if len(origins) < 3:
            raise ValueError(f"Pas assez d’échéances observées à l’horizon {h}.")
        cutoff = origins[max(1, int(.7*len(origins)))]
        for model, tab in part.groupby("model", sort=False):
            err = tab.predicted-tab.actual
            train = err[tab.maturity <= cutoff]
            hold = err[tab.origin >= cutoff]
            radius = train.abs().quantile(coverage, interpolation="higher") if len(train) >= 2 else np.nan
            observed = (hold.abs() <= radius).mean() if np.isfinite(radius) else np.nan
            valid = len(train) >= 2 and len(train) == (baseline.maturity <= cutoff).sum()
            comparisons.append(dict(horizon=h, model=model, n=len(tab), available=len(baseline),
                missing_outcomes=total-len(baseline), mae=err.abs().mean(), rmse=np.sqrt((err**2).mean()),
                bias=err.mean(), selection_n=len(train), selection_mae=train.abs().mean(),
                validation_start=cutoff, validation_n=len(hold), validation_mae=hold.abs().mean(),
                validation_coverage=observed, validation_radius=radius, eligible=valid,
                validation_complete=len(hold) == (baseline.origin >= cutoff).sum()))
        compare = pd.DataFrame([r for r in comparisons if r["horizon"] == h])
        valid = compare[compare.eligible].sort_values("selection_mae", kind="stable")
        chosen = valid.model.iloc[0] if not valid.empty else "naive"
        fallback = valid.empty or chosen not in forecasts
        if fallback:
            chosen = "naive"
        center = forecasts[chosen].loc[h,"prediction"]
        z = part[part.model == chosen]
        abs_error = (z.actual-z.predicted).abs()
        radius = abs_error.quantile(coverage, interpolation="higher")
        selected.append(dict(horizon=h, prediction=center, lower=center-radius, upper=center+radius,
            model=chosen, fallback=fallback, validation_mae=compare.loc[compare.model == chosen,"validation_mae"].iloc[0]))
    return pd.DataFrame(comparisons), pd.DataFrame(selected).set_index("horizon")


def econometrics(s):
    """Evaluate every candidate at the same origins and expose failed fits instead of masking them.

    Parameters
    ----------
    s : Study
        Prepared observations, validation partitions and task options for this analysis.

    Returns
    -------
    TaskResult
        Future paths and tables of rolling forecast errors, residual checks and model diagnostics.
        Compare models at matching horizons and origins.
    """
    from ..tasks.core import TaskResult, positive
    from ..tasks.ordered import temporal_history
    o = s.options
    t, target = s.plan.time_col, s.y
    d = s.d.sort_values(t).reset_index(drop=True)
    if d[t].duplicated().any():
        raise ValueError("Une ligne par instant est requise.")
    if s.cols and any(d[c].equals(d[target]) for c in s.cols):
        raise ValueError("Copie exacte de la cible dans les covariables.")
    original = d[target].astype(float)
    if np.isinf(original).any():
        raise ValueError("Observations infinies interdites.")
    y = original.copy()
    if o.get("target_fill") is not None and o["target_fill"] not in PAST:
        raise ValueError("La série ne peut être complétée qu’à partir du passé.")
    if original.isna().any():
        if not o.get("target_fill") or pd.isna(original.iloc[0]):
            raise ValueError("Historique incomplet. Choisir target_fill et commencer par une mesure observée.")
        y = DataImputer(o["target_fill"], columns=[target], time_col=t,
                        period=o.get("season",7)).fit_transform(d)[target]
    models = _names(o.get("models", ["naive","arima"] if not s.cols else ["naive","arimax"]), MODELS)
    if "naive" not in models:
        models.insert(0,"naive")
    vols = _names(o.get("volatility"), VOLATILITY)
    if set(models) & (CONDITIONAL | JOINT) and not s.cols:
        raise ValueError("Utiliser features pour préciser les séries explicatives.")
    if s.cols and not set(models) & (CONDITIONAL | JOINT):
        raise ValueError("Pour utiliser features, inclure au moins un modèle avec covariables.")
    if o.get("exog_mode","persistence") not in ("persistence","known"):
        raise ValueError("Choisir exog_mode='persistence' ou 'known'.")
    if (s.test is not None or o.get("exog_mode") == "known") and not set(models) & CONDITIONAL:
        raise ValueError("Scénario externe réservé à ARIMAX, SARIMAX, ARDL et ECM.")
    horizons = sorted({positive(k, "horizon") for k in o.get("horizons", [1,5,20])})
    if not horizons:
        raise ValueError("Au moins un horizon est requis.")
    size, season = max(horizons), positive(o.get("season",7), "season")
    count = positive(o.get("origins",12), "origins")
    step = positive(o.get("step",max(1,int(np.ceil(size/3)))), "step")
    min_train = max(32, 2*season+4)
    window = positive(o.get("train_window",len(d)), "train_window")
    last = len(d)-1
    origins = list(range(last-size, min_train-2, -step))[:count][::-1]
    if len(origins) < 3 or window < min_train:
        raise ValueError("Historique trop court pour trois origines. Réduire les horizons, le pas ou la saison.")
    kind = o.get("volatility_input","difference")
    mean_model = o.get("mean_model","arima") if kind == "residuals" else None
    if kind == "residuals" and (not vols or mean_model not in SARIMAX_FAMILY.intersection(models)):
        raise ValueError("Le mode residuals requiert volatility et un mean_model ARIMA inclus dans models.")
    if kind != "residuals" and "mean_model" in o:
        raise ValueError("mean_model est réservé au mode residuals.")
    if kind == "log_return" and (y <= 0).any():
        raise ValueError("Une série strictement positive est requise pour le rendement logarithmique.")
    if set(o.get("volatility_options",{}))-set(vols):
        raise ValueError("Options de volatilité pour une famille absente.")
    series = y.set_axis(d[t])
    hist = temporal_history(series,o.get("window",10),o.get("decay",.94))
    hist["observed"] = original.to_numpy()
    hist["completed"] = y.to_numpy()
    hist["imputed"] = original.isna().to_numpy()
    tables = {"history":hist}
    spacing = d[t].diff().dropna()
    tables["calendar"] = spacing.value_counts().rename_axis("step").reset_index(name="count")
    tables.update(series_diagnostics(series, season=season))
    rows, risks, failed, fitted, current, sigma, diagnostics, audits = [], [], [], {}, {}, [], [], []
    def record(model, origin, exc):
        """Trace numerical failures by origin without admitting an incomplete model to selection.

        Parameters
        ----------
        model : str
            Mean-equation family, for example arima, sarimax, ecm, var or vecm.
        origin : int
            Index of the last available observation before forecasting.
        exc : Exception
            Captured numerical or specification failure to disclose in the diagnostics.
        """
        failed.append(dict(model=model, origin=d[t].iloc[origin], reason=str(exc)))
    for i in track([*origins,last], "Réestimations chronologiques"):
        start = max(0,i-window+1)
        train = d.iloc[start:i+1]
        levels = y.iloc[start:i+1].reset_index(drop=True)
        drivers, path = _drivers(s, train, i, size, i == last, d)
        if "imputation_selection" in s.tables:
            audits.append(s.tables["imputation_selection"].reset_index().assign(origin=d[t].iloc[i]))
        if i == last and drivers is not None and set(models) & CONDITIONAL:
            tables["driver_scenario"] = path.set_axis(pd.RangeIndex(1,size+1,name="horizon"))
            if s.test is not None:
                tables["driver_scenario"].insert(0,t,s.test[t].sort_values().to_numpy())
        mean_fit = None
        for model in models:
            try:
                estimator = TimeSeriesModel(model, **_settings(o,model)).fit(
                    levels,drivers if model in JOINT|CONDITIONAL else None)
                pred = estimator.forecast(size, future_exog=path if model in CONDITIONAL else None,
                                          confidence=s.plan.confidence)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as exc:
                record(model,i,exc)
                continue
            if model == mean_model:
                mean_fit, mean_pred = estimator, pred.prediction
            if i == last:
                current[model], fitted[model] = pred.loc[horizons], estimator
                diagnostics.append(dict(model=model, aic=estimator.aic_, bic=estimator.bic_))
                for key,table in estimator.tables_.items():
                    tables[model+"_"+key] = table
                if len(estimator.residuals_):
                    tables[model+"_residuals"] = residual_tests(estimator.residuals_, model_df=estimator.df_)
            else:
                for h in horizons:
                    if pd.notna(original.iloc[i+h]):
                        rows.append(dict(model=model,horizon=h, origin=d[t].iloc[i], maturity=d[t].iloc[i+h],
                                         actual=original.iloc[i+h], predicted=pred.prediction.loc[h]))
        if vols:
            if kind == "residuals" and mean_fit is None:
                for model in vols:
                    record(model,i,f"Modèle de moyenne {mean_model} indisponible.")
                continue
            innovations = mean_fit.residuals_ if mean_fit is not None else _innovation(levels, kind)
            for model in vols:
                try:
                    estimator = _variance_model(o,model,s.seed).fit(innovations)
                    pred = estimator.forecast(size)
                    if mean_fit is not None:
                        pred["innovation_variance"] = pred.variance
                        pred["variance"] = mean_fit.forecast_variance(pred.variance)
                        pred["volatility"] = np.sqrt(pred.variance)
                        pred["mean_prediction"] = mean_pred
                except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as exc:
                    record(model,i,exc)
                    continue
                if i == last:
                    fitted[model] = estimator
                    sigma.append(pred.loc[horizons].reset_index().assign(model=model))
                    for key,table in estimator.tables_.items():
                        tables[model+"_"+key] = table
                    diagnostics.append(dict(model=model,aic=estimator.aic_,bic=estimator.bic_,
                                            scale=estimator.scale_, note=" ".join(estimator.warnings_)))
                    values = estimator.conditional_volatility_.to_numpy()
                    hist.loc[hist.index[-len(values):],model+"_volatility"] = values
                else:
                    for h in horizons:
                        value = original.iloc[i+h]
                        if kind == "residuals":
                            value -= mean_pred.loc[h]
                        elif kind != "levels":
                            prior = original.iloc[i+h-1]
                            value = np.log(value/prior) if kind == "log_return" else value-prior
                        if np.isfinite(value):
                            var = max(pred.variance.loc[h],np.finfo(float).tiny)
                            risks.append(dict(model=model,horizon=h, origin=d[t].iloc[i],maturity=d[t].iloc[i+h],
                                variance=var, realized_proxy=value**2, qlike=np.log(var)+value**2/var,
                                squared_error=(var-value**2)**2))
    if (len(models) > 1 and len(current) == 1) or (vols and not sigma):
        raise ValueError(f"Ajustement final impossible. {failed[-1]['reason'] if failed else 'Vérifier les modèles.'}")
    if not rows:
        raise ValueError("Aucune échéance observée pour évaluer la prévision.")
    errors = pd.DataFrame(rows)
    comparisons, output = _score(errors,horizons,current,len(origins),s.plan.confidence)
    forecasts = pd.concat([frame.reset_index().assign(model=model) for model,frame in current.items()],ignore_index=True)
    tables.update(errors=errors, backtest=comparisons, forecasts=forecasts, diagnostics=pd.DataFrame(diagnostics))
    if audits:
        tables["imputation_by_origin"] = pd.concat(audits,ignore_index=True)
    if sigma:
        tables["volatility_forecasts"] = pd.concat(sigma,ignore_index=True)
        risk = pd.DataFrame(risks)
        if not risk.empty:
            tables["volatility_errors"] = risk
            tables["volatility_backtest"] = risk.groupby(["model","horizon"]).agg(
                n=("qlike","size"), mean_qlike=("qlike","mean"), mse=("squared_error","mean")).reset_index()
            paired = risk.groupby(["horizon","origin"]).model.transform("nunique") == len(vols)
            common = risk[paired].groupby(["model","horizon"]).agg(
                paired_n=("qlike","size"), paired_qlike=("qlike","mean")).reset_index()
            tables["volatility_backtest"] = tables["volatility_backtest"].merge(
                common, on=["model","horizon"], how="left")
    if s.cols and set(models) & (JOINT | {"ecm","ardl"}):
        try:
            tables.update(cointegration_tests(pd.concat([levels.rename(target),drivers], axis=1),
                                              lags=o.get("lags",1) if isinstance(o.get("lags",1),int) else 1))
        except (ValueError, np.linalg.LinAlgError) as exc:
            record("cointegration",last,exc)
    tables.update(s.tables)
    if failed:
        tables["failures"] = pd.DataFrame(failed)
    return TaskResult(output, dict(origins=len(origins), missing=int(original.isna().sum()), regular_steps=spacing.nunique()==1,
        failed_fits=len(failed), coverage_level=s.plan.confidence, volatility_input=kind,
        mean_model=mean_model, scenario=o.get("exog_mode","persistence"),
        future_scenario="provided" if s.test is not None else "persistence"),tables,{**s.fitted, **fitted})
