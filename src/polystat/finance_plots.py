"""Interactive pricing and allocation figures for notebooks and Dashboard."""
from .acceleration.kernels import product as _product
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .pricing import greeks
from .visuals import _style


def option_plot(spots, K, T, r, sigma, option_type="call", q=0.):
    """Select price, delta, gamma, vega, annual theta or rho against the spot.

    Parameters
    ----------
    spots : array-like
        Trial underlying prices in the strike currency.
    K : float or array-like
        Exercise price per unit of the underlying.
    T : float or array-like
        Remaining time to expiry in years. A quarter year is 0.25.
    r : float or array-like
        Continuously compounded annual risk-free rate as a decimal.
    sigma : float or array-like
        Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
    option_type : str, default='call'
        Exercise direction, call for upside or put for downside.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    spots = np.asarray(spots,float)
    if spots.ndim != 1 or len(spots) < 2 or (np.diff(spots) <= 0).any():
        raise ValueError("Provide a strictly increasing spot grid.")
    values = greeks(spots, K, T, r, sigma, option_type, q)
    fig = go.Figure()
    buttons = []
    for i, (name, y) in enumerate(values.items()):
        label = "Prix" if name == "price" else name.capitalize()
        fig.add_scatter(x=spots, y=y, mode="lines", name=label, visible=(i==0))
        buttons.append(dict(label=label,method="update",
                            args=[{"visible":[j == i for j in range(len(values))]},
                                  {"yaxis.title.text":label,"yaxis.autorange":True}]))
    fig.update_layout(updatemenus=[dict(buttons=buttons,x=1,xanchor="right",y=1.01,yanchor="bottom")])
    fig.update_xaxes(title="Cours du sous-jacent")
    fig.update_yaxes(title="Prix")
    fig.add_vline(x=K,line_dash="dot",line_color="#8a94ab")
    _style(fig,"Option européenne · "+option_type,420)
    return fig.update_layout(margin_t=95, title_y=.98)


def volatility_plot(quotes):
    """Observed volatility smiles. Only valid, positive volatilities are shown.

    Parameters
    ----------
    quotes : pandas.DataFrame
        Option quotations and implied volatility estimates by strike and maturity.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    fig = go.Figure()
    valid = quotes[(quotes.IV > 0) & (quotes["T"] > 0)]
    for maturity, table in valid.sort_values("K").groupby("T"):
        fig.add_scatter(x=table.K, y=table.IV, mode="lines+markers", name=f"{maturity:.4g} {'ans' if maturity >= 2 else 'an'}")
    fig.update_xaxes(title="Prix d’exercice")
    fig.update_yaxes(tickformat=".1%")
    return _style(fig,"Volatilités implicites par échéance",420,True)


def curve_plot(curve):
    """Plot the fitted zero curve across maturities with interactive rate inspection.

    Parameters
    ----------
    curve : ZeroCurve
        Calibrated discount and zero-rate term structure.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    t = np.linspace(0,curve.times[-1],201)
    fig = go.Figure()
    fig.add_scatter(x=t, y=curve.zero_rate(t), mode="lines", name="Courbe")
    fig.add_scatter(x=curve.times, y=curve.rates, mode="markers", name="Observations")
    fig.update_xaxes(title="Maturité en années")
    fig.update_yaxes(tickformat=".2%")
    return _style(fig,"Taux zéro-coupon",420,True)


def frontier_plot(frontier, allocations=None):
    """Add named Allocation objects to the efficient frontier.

    Parameters
    ----------
    frontier : pandas.DataFrame
        Expected return and volatility of efficient allocations.
    allocations : mapping, optional
        Named portfolios with labeled component weights.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    fig = go.Figure()
    fig.add_scatter(x=frontier.volatility, y=frontier["return"], mode="lines",
                    name="Frontière", line_width=3)
    for name,item in (allocations or {}).items():
        fig.add_scatter(x=[item.volatility], y=[item.expected_return], mode="markers",
                        marker_size=11, name=name)
    fig.update_xaxes(title="Volatilité annualisée",tickformat=".1%")
    fig.update_yaxes(title="Rendement espéré",tickformat=".1%")
    return _style(fig,"Frontière efficiente",450,True)


def bond_sensitivity_plot(cashflows):
    """Revalue fixed cash flows under parallel shifts of continuously compounded rates.

    Parameters
    ----------
    cashflows : pandas.DataFrame
        Payment times, discounted amounts and rate sensitivity contributions.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    shifts = np.arange(-200.,201.,5.)
    prices = _product(np.exp(-np.outer(shifts/10000, cashflows.time)), cashflows.pv.to_numpy())
    fig = go.Figure(go.Scatter(x=shifts,y=prices,mode="lines",name="Prix"))
    fig.update_xaxes(title="Choc parallèle en points de base")
    fig.update_yaxes(title="Prix de l’obligation")
    return _style(fig,"Sensibilité aux taux",420)


def allocation_plot(allocations):
    """Compare weights and shares of total variance across named portfolios.

    Parameters
    ----------
    allocations : mapping
        Named portfolios with labeled component weights.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    fig = go.Figure()
    for name,item in allocations.items():
        fig.add_bar(x=item.weights.index,y=item.weights,name=name,customdata=item.risk_contributions,
                    hovertemplate="%{x}<br>Poids %{y:.2%}<br>Part de risque %{customdata:.2%}")
    fig.update_yaxes(tickformat=".0%")
    return _style(fig,"Poids et contributions au risque",450,True)


def backtest_plot(result):
    """Show net growth and the actual target weights set at each decision date.

    Parameters
    ----------
    result : BacktestResult
        Historical growth, trading and allocation records.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.62,.38], vertical_spacing=.07)
    for col,name in [("portfolio","Portefeuille net"), ("benchmark","Indice")]:
        if col in result.growth:
            fig.add_scatter(x=[result.weights.index[0],*result.growth.index],
                            y=[100.,*(100*result.growth[col])], mode="lines",name=name,row=1,col=1)
    for label,w in result.weights.items():
        fig.add_scatter(x=[*w.index,result.growth.index[-1]], y=[*w,w.iloc[-1]],
                        name=str(label),mode="lines",line_shape="hv",row=2,col=1)
    fig.update_yaxes(title="Base 100",row=1,col=1)
    fig.update_yaxes(title="Poids cibles",row=2,col=1,tickformat=".0%")
    fig.update_layout(hovermode="x unified")
    return _style(fig,"Évaluation hors échantillon · frais inclus",580,True)
