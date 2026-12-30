"""Interactive ESG dashboards using issuer identifiers."""
import plotly.graph_objects as go

from ..visuals import _style


def climate_plot(stress):
    """Incremental annual costs by channel, as shares of issuer revenue."""
    fig = go.Figure()
    for channel, label in [("physical", "Physique"), ("transition", "Transition"),
                           ("social", "Social"), ("governance", "Gouvernance")]:
        x = stress.effects
        fig.add_bar(name=label, x=x.index.astype(str), y=x[channel]/x.revenue,
                    customdata=x[channel], hovertemplate="%{x} · %{y:.2%} (%{customdata:,.0f})")
    fig.update_layout(barmode="relative")
    fig.update_yaxes(tickformat=".1%")
    return _style(fig, f"Coût annuel / CA · {stress.horizon_year}", 420, True)


def esg_plot(scores):
    """Display ESG scores and coverage indicators as an interactive Plotly figure for portfolio
    review.
    """
    names = ["E", "S", "G"]
    fig = go.Figure(go.Heatmap(
        x=["Environnement", "Social", "Gouvernance"], y=scores.index.astype(str),
        z=scores[names].to_numpy(), customdata=scores[[k+"_coverage" for k in names]].to_numpy(),
        zmin=0, zmax=100, colorscale=["#ae3b51", "#fff1ce", "#087e72"],
        colorbar=dict(title=" / 100"), texttemplate="%{z:.1f}", hoverongaps=False,
        hovertemplate="%{y} · %{x} · %{z:.1f}/100<br>Couverture %{customdata:.1%}<extra></extra>"))
    return _style(fig, "Piliers ESG", max(360, 32*len(scores)+130))
