"""Interactive statistical figures. Use polystat.static for Matplotlib output."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .common import survival_target

INK, BLUE, TEAL, GOLD, ROSE = "#172c45", "#2459a6", "#087e72", "#b47817", "#ba3e59"
COLORS = [BLUE, TEAL, GOLD, ROSE, "#7656a7", "#3682af", "#895231"]


def _style(fig, title, height=390, legend=False):
    """Apply shared Plotly typography, height and legend settings and return the configured figure.

    Parameters
    ----------
    fig : object
        Plotly figure to style.
    title : str
        Heading shown above the result.
    height : int, default=390
        Figure height in pixels.
    legend : bool, default=False
        Display trace labels in a legend.
    """
    fig.update_layout(
        template="none", title=dict(text=title, x=.04, font_size=16),
        colorway=COLORS, height=height, showlegend=legend,
        font=dict(family="Arial, sans-serif", size=12, color=INK),
        legend=dict(orientation="h", x=0, y=-.2),
        margin=dict(t=55, l=45, r=25, b=55), hoverlabel=dict(namelength=-1),
        paper_bgcolor="white", plot_bgcolor="white", dragmode="zoom",
    )
    fig.update_xaxes(automargin=True, gridcolor="#e5edf5", zerolinecolor="#adbac8")
    fig.update_yaxes(automargin=True, gridcolor="#e5edf5", zerolinecolor="#adbac8")
    return fig


def missingness(profile_table, top=20):
    """Return an interactive plot of the largest missing fractions in a predictor profile.

    Parameters
    ----------
    profile_table : pandas.DataFrame
        Per-variable counts and missing fractions produced by profile.
    top : int, default=20
        Maximum number of ranked entries to display.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    z = profile_table.nlargest(top, "missing_fraction").sort_values("missing_fraction")
    fig = go.Figure(go.Bar(x=z.missing_fraction, y=z.index.astype(str), orientation="h",
                           marker_color=TEAL, texttemplate="%{x:.1%}", textposition="outside",
                           hovertemplate="%{y} · %{x:.2%}<extra></extra>"))
    fig.update_xaxes(tickformat=".0%", range=[0, max(.05, z.missing_fraction.max()*1.3)])
    return _style(fig, "Missing or invalid values", max(320, len(z)*28+100))


def importance_plot(table, top=15):
    """Show the leading predictor importance estimates in an interactive Plotly figure.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    top : int, default=15
        Maximum number of ranked entries to display.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    z = table.head(top).sort_values("mean_drop")
    fig = go.Figure(go.Bar(x=z.mean_drop, y=z.feature.astype(str), orientation="h",
                           marker_color=np.where(z.mean_drop >= 0, TEAL, ROSE).tolist(),
                           error_x=dict(type="data", array=z["std"], color=INK, thickness=1.3),
                           customdata=z["std"], name="Permutation",
                           hovertemplate="%{y} · %{x:.4f} ± %{customdata:.4f}<extra></extra>"))
    fig.update_xaxes(title="Held-out metric decrease")
    return _style(fig, "Permutation importance", max(340, len(z)*27+120))


def _intervals(z, point, low, high, reference, title, label):
    """Plot labeled point estimates with asymmetric confidence limits and a reference line.

    Parameters
    ----------
    z : pandas.DataFrame
        Estimate table with lower and upper confidence limits.
    point : str
        Estimate, lower-limit and upper-limit field names respectively.
    low : str
        Estimate, lower-limit and upper-limit field names respectively.
    high : str
        Estimate, lower-limit and upper-limit field names respectively.
    reference : float
        Null-effect coordinate shown as a reference line.
    title : str
        Heading shown above the result.
    label : str
        Human-readable identifier used in tables and diagnostic messages.
    """
    x = z[point]
    fig = go.Figure(go.Scatter(
        x=x, y=z.index.astype(str), mode="markers",
        marker=dict(size=10, color=np.where(x >= reference, TEAL, ROSE).tolist()),
        error_x=dict(type="data", symmetric=False, array=z[high]-x, arrayminus=x-z[low], color=BLUE),
        customdata=z[[low, high]],
        hovertemplate="%{y} · %{x:.4g}<br>[%{customdata[0]:.4g}, %{customdata[1]:.4g}]<extra></extra>",
    ))
    fig.add_vline(x=reference, line_dash="dot", line_color=INK)
    fig.update_xaxes(title=label)
    return _style(fig, title, max(340, len(z)*30+120))


def coefficient_plot(table, top=18, odds=False):
    """Plot fitted coefficients and interval estimates on the raw or exponentiated odds scale.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    top : int, default=18
        Maximum number of ranked entries to display.
    odds : bool, default=False
        Show exponentiated coefficients and confidence limits on the odds-ratio scale.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    z = table.loc[table.estimate.abs().nlargest(top).index].sort_values("estimate")
    if odds:
        fig = _intervals(z, "odds_ratio", "OR_lower", "OR_upper", 1, "Coefficient intervals", "Odds ratio (log scale)")
        return fig.update_xaxes(type="log")
    return _intervals(z, "estimate", "CI_lower", "CI_upper", 0, "Coefficient intervals", "Coefficient")


def survival_bootstrap_plot(table):
    """Compare concordance point estimates and bootstrap limits interactively.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    return _intervals(table.sort_values("score"), "score", "CI_lower", "CI_upper", .5,
                      "Conditional bootstrap", "C-index")


def roc_pr_plot(y, p):
    """Build linked ROC and precision–recall panels for binary outcomes and predicted event
    probabilities.

    Parameters
    ----------
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    p : array-like
        Event probabilities in observation order. Larger values indicate higher risk.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=.18)
    fig.add_scatter(x=fpr, y=tpr, name=f"AUC {roc_auc_score(y,p):.3f}", mode="lines", row=1, col=1)
    fig.add_scatter(x=recall, y=precision, name=f"AP {average_precision_score(y,p):.3f}",
                    mode="lines", line_shape="hv", row=1, col=2)
    fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line_dash="dot", line_width=1, row=1, col=1)
    fig.add_hline(y=float(np.mean(y)), line_dash="dot", line_width=1, row=1, col=2)
    for i, (x, ylab) in enumerate([("False positive rate", "True positive rate"), ("Recall", "Precision")], 1):
        fig.update_xaxes(title=x, range=[0,1.01], row=1, col=i)
        fig.update_yaxes(title=ylab, range=[0,1.02], row=1, col=i)
    return _style(fig, "ROC & precision–recall", legend=True)


def bin_plot(table, bin_col, title="Risk grade profile"):
    """Display risk-bin support and event rates with their available uncertainty bounds.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    bin_col : str
        Name of the group or grade field on the categorical axis.
    title : str, default='Risk grade profile'
        Heading shown above the result.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    z = table
    x = z[bin_col].astype(str)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.09)
    fig.add_bar(x=x, y=z.frequency, name="Portfolio share", row=1, col=1)
    fig.add_scatter(x=x, y=z.event_rate, mode="lines+markers", name="Observed ± Wilson CI",
                    error_y=dict(type="data", symmetric=False, array=(z.ci_upper-z.event_rate).clip(lower=0),
                                 arrayminus=(z.event_rate-z.ci_lower).clip(lower=0)), row=2, col=1)
    if "mean_pd" in z:
        fig.add_scatter(x=x, y=z.mean_pd, name="Mean predicted PD", line_dash="dash", row=2, col=1)
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(hovermode="x unified")
    return _style(fig, title, 440, True)


def stability_plot(table, bin_col):
    """Plot changes in observed risk by bin and evaluation period.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    bin_col : str
        Name of the group or grade field on the categorical axis.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    fig = go.Figure()
    for label, z in table.groupby(bin_col, sort=True):
        z = z.sort_values("period")
        fig.add_scatter(x=z.period.astype(str), y=z.event_rate, mode="lines+markers", name=str(label))
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickformat=".0%")
    return _style(fig, "Observed default rate by period", legend=True)


def stress_heatmap(table):
    """Display a scenario-by-model score matrix with interactive cell values.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    fig = go.Figure(go.Heatmap(
        x=table.columns.astype(str), y=table.index.astype(str), z=table.to_numpy(float),
        colorscale="YlGnBu", zmin=.4, zmax=max(.8, np.nanmax(table.to_numpy(float))),
        texttemplate="%{z:.3f}", colorbar=dict(thickness=12),
        hovertemplate="%{y} · %{x}<br>C-index %{z:.4f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Robustness across scenarios", max(390, len(table)*38+150))


def ale_plot(table, feature):
    """Show the accumulated local effect curve for a selected predictor.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    feature : str
        Original predictor whose marginal influence is summarized.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    fig = go.Figure(go.Scatter(x=table.value, y=table.ALE, mode="lines+markers", name="ALE", line_color=TEAL))
    fig.update_xaxes(title=feature)
    fig.update_yaxes(title="Centered effect")
    return _style(fig, "Accumulated local effects")


def km_by_risk(y, risk, groups=4):
    """Stratify paired duration/event observations by risk quantiles and plot Kaplan–Meier survival
    estimates.

    Parameters
    ----------
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    risk : array-like
        Predicted risk in outcome order. Higher values indicate earlier events.
    groups : int, default=4
        Number of risk strata used to display the survival curves.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    t, e = survival_target(y)
    z = pd.qcut(np.asarray(risk), groups, duplicates="drop")
    fig = go.Figure()
    for i, label in enumerate(z.categories):
        tt, ee = t[z == label], e[z == label]
        times, index, counts = np.unique(tt, return_inverse=True, return_counts=True)
        n = counts[::-1].cumsum()[::-1]
        deaths = np.bincount(index, weights=ee)
        survival = np.cumprod(1-deaths/n)
        fig.add_scatter(x=np.r_[0, times], y=np.r_[1, survival], mode="lines", line_shape="hv",
                        name=f"Risk group {i+1} (n={len(tt)})")
    fig.update_xaxes(title="Time")
    fig.update_yaxes(title="Estimated survival", range=[0,1.03], tickformat=".0%")
    return _style(fig, "Kaplan–Meier by predicted risk group", legend=True)
