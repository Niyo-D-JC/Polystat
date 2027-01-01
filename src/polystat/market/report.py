"""Market figures usable in notebooks, a standalone report or Model Studio."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..dashboard import Dashboard
from ..visuals import _style, TEAL, ROSE, GOLD, BLUE, INK
from .analysis import DISCLAIMER, market_indicators
from .feeds import INTERVALS, MarketSnapshot
from .forecast import MODELS


def market_plot(frame, *, title="Cours et indicateurs", periods=260):
    """Render the most recent periods, with a shared time axis and optional overlays.

    Parameters
    ----------
    frame : pandas.DataFrame
        Chronological bars with open, high, low and close prices, plus volume when available.
    title : str, default='Cours et indicateurs'
        Heading shown above the result.
    periods : int, default=260
        Number of recent candles to display.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    if periods < 2:
        raise ValueError("Afficher au moins deux périodes.")
    return _candles(market_indicators(frame).tail(periods), title)


def _candles(z, title):
    """Build a Plotly candlestick figure sharing the time axis with available volume and momentum
    indicators.

    Parameters
    ----------
    z : pandas.DataFrame
        Validated bars and the indicators computed from them.
    title : str
        Heading shown above the result.
    """
    volume = "volume" in z
    heights = [.53, .13, .17, .17] if volume else [.6, .2, .2]
    n = len(heights)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, row_heights=heights, vertical_spacing=.035)
    x = z.index
    fig.add_candlestick(x=x, open=z.open, high=z.high, low=z.low, close=z.close,
                        name="Bougies", increasing_line_color=TEAL, decreasing_line_color=ROSE,
                        row=1, col=1)
    fig.add_scatter(x=x, y=z.close, name="Clôture", mode="lines", line_color=INK,
                    visible="legendonly", row=1, col=1)
    for field, name, color in [("sma20","MM 20",BLUE), ("sma50","MM 50",GOLD),
                               ("upper","Bollinger","#8b9bb1"), ("lower","Bollinger","#8b9bb1"),
                               ("support","Support",TEAL), ("resistance","Résistance",ROSE)]:
        fig.add_scatter(x=x, y=z[field], mode="lines", name=name, legendgroup=name,
                        showlegend=field != "lower", fill="tonexty" if field=="lower" else None,
                        fillcolor="rgba(57,110,171,.06)", line=dict(color=color, width=1.4,
                        dash="dot" if field in ("support","resistance") else "solid"),
                        visible="legendonly" if field in ("support","resistance") else True,
                        row=1, col=1)
    marked = z[z.pattern != ""]
    fig.add_scatter(x=marked.index, y=marked.high, mode="markers", name="Formes",
                    text=marked.pattern, hovertemplate="%{text}<extra></extra>",
                    marker=dict(color=INK, size=7, symbol="diamond-open"), row=1, col=1)
    if volume:
        fig.add_bar(x=x, y=z.volume, marker_color=np.where(z.close >= z.open, TEAL, ROSE).tolist(),
                    opacity=.7, name="Volume", showlegend=False, row=2, col=1)
        fig.update_yaxes(title="Vol.", row=2, col=1)
    fig.add_scatter(x=x, y=z.rsi14, mode="lines", line_color="#7353a5",
                    name="RSI 14", showlegend=False, row=n-1, col=1)
    for level in (30, 70):
        fig.add_hline(y=level, line_width=1, line_dash="dot", line_color="#8796ac", row=n-1, col=1)
    fig.update_yaxes(range=[0,100], tickvals=[30,70], title="RSI 14", row=n-1, col=1)
    fig.add_bar(x=x, y=z.histogram, marker_color=np.where(z.histogram >= 0, TEAL, ROSE).tolist(),
                name="Écart", showlegend=False, row=n, col=1)
    for field, name, color in [("macd","MACD",BLUE), ("signal","Signal",GOLD)]:
        fig.add_scatter(x=x, y=z[field], name=name, mode="lines", line_color=color, row=n, col=1)
    fig.update_yaxes(title="MACD", row=n, col=1)
    fig.update_xaxes(rangeslider_visible=False, showspikes=True, spikemode="across", spikesnap="cursor")
    _style(fig, title, 760, True)
    buttons = []
    for count, label in [(30,"30"), (90,"90"), (len(z),"Tout")]:
        step = x[-1]-x[-2]
        bounds = [(x[max(0, len(x)-count)]-step/2).isoformat(), (x[-1]+step/2).isoformat()]
        buttons.append(dict(label=label, method="relayout", args=[{f"xaxis{n}.range":bounds}]))
    fig.update_layout(
        uirevision=title, hovermode="x unified", hoversubplots="axis",
        legend=dict(y=-.09, font_size=11), margin_t=89,
        updatemenus=[dict(type="buttons", buttons=buttons, showactive=False,
                           direction="right", x=1, xanchor="right", y=1.01, yanchor="bottom")],
    )
    fig.update_layout(title_y=.98)
    return fig


def forecast_plot(analysis):
    """Compare per-horizon model prices and the ensemble's empirical 80 percent band in a Plotly
    figure.

    Parameters
    ----------
    analysis : MarketAnalysis
        Daily indicators, forecasts and out-of-sample diagnostics for one instrument.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    df = analysis.forecasts
    fig = go.Figure()
    for model in MODELS[:-1]:
        fig.add_scatter(x=df.Horizon, y=df[model], mode="markers", marker_size=9, name=model)
    fig.add_scatter(x=df.Horizon, y=df.Ensemble, name="Ensemble · plage 80 %", mode="markers",
                    marker=dict(color=INK, size=12, symbol="diamond"),
                    error_y=dict(type="data", symmetric=False, array=df.Haut80-df.Ensemble,
                                 arrayminus=df.Ensemble-df.Bas80, thickness=2, width=7),
                    customdata=df[["Bas80","Haut80"]],
                    hovertemplate="%{y:.6g} [%{customdata[0]:.6g}, %{customdata[1]:.6g}]<extra>Ensemble</extra>")
    fig.update_layout(hovermode="x unified")
    return _style(fig, "Scénarios par horizon", 425, True)


def _errors(analysis):
    """Visualize historical prediction errors by model and forecast horizon from the analysis
    backtest.

    Parameters
    ----------
    analysis : MarketAnalysis
        Daily indicators, forecasts and out-of-sample diagnostics for one instrument.
    """
    fig = go.Figure()
    for model in MODELS:
        z = analysis.backtest.loc[analysis.backtest.Modèle == model]
        fig.add_bar(x=z.Horizon, y=z.MAPE, name=model)
    fig.update_yaxes(tickformat=".1%")
    fig.update_layout(hovermode="x unified")
    return _style(fig, "Erreur relative absolue moyenne", 425, True)


def _format(x):
    """Format a market observation for display with explicit treatment of unavailable values.

    Parameters
    ----------
    x : scalar
        Quoted number to format for display.
    """
    return f"{x:.6g}" if np.isfinite(x) else "—"


def _live_info(snapshot):
    """Collect snapshot metadata and freshness information for the live report.

    Parameters
    ----------
    snapshot : MarketSnapshot
        Last chart and daily analysis received for the instrument.
    """
    z = snapshot.chart
    r = z.iloc[-1]
    label = INTERVALS[snapshot.interval]
    facts = {"Dernier cours":_format(r.close), "Depuis la clôture précédente":f"{r['return']:+.2%}",
             "RSI 14":_format(r.rsi14), "ATR 14":_format(r.atr14), "MACD – signal":_format(r.histogram)}
    info = (f"{snapshot.status} · reçu le {snapshot.received.strftime('%Y-%m-%d %H:%M:%S UTC')}.\n"
            f"Bougie {label} ouverte le {z.index[-1].isoformat()} · forme provisoire "
            f"{r.pattern or 'non détectée'}. Support {_format(r.support)}, résistance {_format(r.resistance)}.\n"
            "La dernière bougie peut changer. Les scénarios utilisent uniquement les clôtures journalières confirmées.")
    return facts, info


def _live_plot(snapshot):
    """Build the recent quotation chart for the supplied market snapshot.

    Parameters
    ----------
    snapshot : MarketSnapshot
        Last chart and daily analysis received for the instrument.
    """
    return _candles(snapshot.chart.tail(260), "Cours · " + INTERVALS[snapshot.interval])


def add_market_section(studio, analysis):
    """Add daily research, or a quote panel followed by the daily research.

    Parameters
    ----------
    studio : Dashboard
        Existing report receiving the market section.
    analysis : MarketAnalysis
        Daily indicators, forecasts and out-of-sample diagnostics for one instrument.

    Returns
    -------
    Dashboard
        Supplied report with the instrument’s charts and diagnostics attached.
    """
    if isinstance(analysis, MarketSnapshot):
        facts, info = _live_info(analysis)
        studio.add(analysis.symbol + " · Cotation", info+"\n"+DISCLAIMER, facts,
                   charts={"Bougies récentes · sélectionner une légende pour modifier les séries":_live_plot(analysis)})
        analysis = analysis.analysis
    z = analysis.indicators
    r = z.iloc[-1]
    units = "jours calendaires" if analysis.calendar == "24/7" else "séances de bourse"
    subtitle = "\n".join([
        DISCLAIMER,
        f"Clôtures au {z.index[-1].date()} · {len(z)} observations · horizons en {units}.",
        *analysis.observations,
        "La plage à 80 % repose sur les erreurs passées. Sa couverture future n’est pas garantie.",
    ])
    projections = analysis.forecasts.copy()
    projections["Variation"] = projections.Variation.map(lambda v: f"{v:+.2%}")
    if analysis.calendar == "24/7":
        projections = projections.rename(columns={"Séances":"Jours"})
    scores = analysis.backtest.copy()
    for c in ("MAPE","Justesse","Couverture80"):
        scores[c] = scores[c].map(lambda v: f"{v:.2%}" if np.isfinite(v) else "—")
    cards = {"Clôture":_format(r.close), "Variation":f"{r['return']:+.2%}",
             "Volatilité journalière · 20 j":f"{r.volatility20:.2%}", "Repli depuis le sommet":f"{r.drawdown:.2%}"}
    for _, forecast in analysis.forecasts.iterrows():
        cards[f"Projection · {forecast.Horizon}"] = _format(forecast.Ensemble)
    return studio.add(analysis.symbol+" · Marchés", subtitle, cards,
        charts={"Historique journalier · cliquer sur la légende pour choisir les indicateurs":
                    _candles(z.tail(260), "Bougies journalières"),
                "Les barres verticales indiquent la plage empirique de l’ensemble":forecast_plot(analysis),
                "Évaluation chronologique · une erreur plus faible est préférable":_errors(analysis)},
        tables={"Prévisions par méthode et par horizon":projections,
                "Validation chronologique · erreurs, direction et couverture":scores,
                "Formes des bougies · résultats historiques descriptifs":analysis.patterns,
                "Série journalière et indicateurs":z.iloc[::-1]})


def market_dashboard(analysis, path):
    """Write an offline snapshot. Network streams are available via serve_market.

    Parameters
    ----------
    analysis : MarketAnalysis
        Daily indicators, forecasts and out-of-sample diagnostics for one instrument.
    path : str or Path
        Local file location, resolved from the working directory when relative.

    Returns
    -------
    str or Path
        Generated local dashboard containing the series and statistical diagnostics.
    """
    studio = Dashboard("Polystat | Marchés", "Instantané hors ligne · "+DISCLAIMER)
    return add_market_section(studio, analysis).export(path)
