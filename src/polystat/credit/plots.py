"""Interactive credit monitoring and sensitivity plots."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..scorecard import grade_calibration
from ..visuals import _style
from .exposure import _inputs, expected_loss


def pd_calibration_plot(grades, observed, predicted, confidence=.95):
    """Compare mean PD to observed defaults with two-sided Wilson intervals.

    Parameters
    ----------
    grades : array-like
        Risk grade assigned to each observation, aligned with the outcomes.
    observed : array-like
        Realized outcomes in the same order and units as the predictions.
    predicted : array-like
        Model estimates paired row by row with the observed outcomes.
    confidence : float, default=0.95
        Confidence level as a fraction in (0, 1). A value of 0.95 requests 95% confidence.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence.")
    index, (y, p) = _inputs(observed, predicted)
    if isinstance(grades, pd.Series) and index is not None and not grades.index.equals(index):
        raise ValueError("Misaligned grade index.")
    if np.shape(grades) != p.shape or pd.isna(grades).any():
        raise ValueError("One complete grade per prediction required.")
    table = grade_calibration(grades, y, p, confidence)
    fig = go.Figure()
    fig.add_scatter(x=table.grade, y=table.event_rate, name="Défauts observés", mode="markers",
                    marker_size=10, customdata=table.n,
                    error_y=dict(type="data", symmetric=False, array=table.ci_upper - table.event_rate,
                                 arrayminus=table.event_rate - table.ci_lower),
                    hovertemplate="%{x} · %{y:.2%}<br>%{customdata} contrats<extra>Observé</extra>")
    fig.add_scatter(x=table.grade, y=table.mean_pd, name="PD moyenne", mode="lines+markers",
                    hovertemplate="%{x} · %{y:.2%}<extra>PD</extra>")
    fig.update_yaxes(tickformat=".1%", rangemode="tozero")
    fig.update_xaxes(type="category")
    return _style(fig, f"Calibration par grade · Wilson à {confidence:.0%}", 410, True)


def moc_plot(report):
    """Show the three additive contributions on their original scale.

    Parameters
    ----------
    report : pandas.DataFrame
        Segment-level estimates and components returned by margin_of_conservatism.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    if report.parameter.nunique() != 1:
        raise ValueError("Plot one risk parameter at a time.")
    fig = go.Figure()
    for col, label in [("moc_a", "A · Données"), ("moc_b", "B · Changements"),
                       ("moc_c", "C · Estimation")]:
        fig.add_bar(x=report.index.astype(str), y=report[col], name=label,
                    customdata=report.status, hovertemplate="%{x} · %{y:.5f}<br>%{customdata}")
    fig.update_layout(barmode="stack")
    unit = report.parameter.iloc[0]
    fig.update_xaxes(type="category")
    fig.update_yaxes(tickformat=",.2f" if unit == "ead" else ".2%")
    return _style(fig, "Marges de conservatisme · " + unit.upper(), 420, True)


def credit_loss_plot(probability, lgd, ead, *, pd_shifts=None, lgd_shifts=None):
    """Portfolio EL surface under additive PD and LGD shocks, keeping EAD fixed.

    Parameters
    ----------
    probability : float or array-like
        Baseline PD in decimal units on the same horizon as the LGD and EAD assumptions.
    lgd : float or array-like
        Loss per unit of exposure conditional on default, in decimal form.
    ead : float or array-like
        Exposure at default in currency units, on the same basis as related cash flows.
    pd_shifts : array-like, optional
        Additive shocks in decimal units to the indicated risk component.
    lgd_shifts : array-like, optional
        Additive shocks in decimal units to the indicated risk component.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    _, (p, severity, exposure) = _inputs(probability, lgd, ead)
    expected_loss(p, severity, exposure)
    grids = []
    for grid, maximum in [(pd_shifts, .05), (lgd_shifts, .20)]:
        a = np.linspace(0, maximum, 11) if grid is None else np.asarray(grid, float)
        if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all() or (np.diff(a) <= 0).any():
            raise ValueError("Supply finite increasing grids in decimal units.")
        grids.append(a)
    x, y = grids
    losses = [[np.sum(np.clip(p + dp, 0, 1) * np.maximum(severity + dl, 0) * exposure)
               for dp in x] for dl in y]
    fig = go.Figure(go.Heatmap(
        x=x * 100, y=y * 100, z=losses, colorscale=["#edf6f6", "#087e72", "#172c45"],
        colorbar=dict(title="Perte", thickness=12),
        hovertemplate="PD %{x:+.1f} pts<br>LGD %{y:+.1f} pts<br>Perte %{z:,.2f}<extra></extra>"))
    fig.update_xaxes(title="Variation de PD en points")
    fig.update_yaxes(title="Variation de LGD en points")
    return _style(fig, "Sensibilité de la perte attendue", 420)


def ecl_plot(result):
    """Unweighted conditional scenario losses split by stage, before the final floor.

    Parameters
    ----------
    result : ECLResult
        Scenario-weighted expected losses and their detailed paths.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    split = result.scenarios.groupby(["scenario", "stage"], sort=False).loss.sum().unstack(fill_value=0)
    fig = go.Figure()
    for stage in sorted(split.columns):
        fig.add_bar(x=split.index.astype(str), y=split[stage], name=f"Stage {stage}",
                    hovertemplate="%{x} · %{y:,.2f}")
    fig.update_layout(barmode="relative")
    fig.update_yaxes(rangemode="tozero")
    return _style(fig, "Pertes par scénario avant pondération", 420, True)


def transition_plot(matrix):
    """Render a rating matrix in its declared grade order.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Transition probabilities by starting grade in rows and ending grade in columns.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    fig = go.Figure(go.Heatmap(
        x=matrix.columns.astype(str), y=matrix.index.astype(str), z=matrix.to_numpy(float),
        zmin=0., zmax=1., colorscale=["#edf6f6", "#087e72", "#172c45"],
        texttemplate="%{z:.1%}", hovertemplate="%{y} → %{x} · %{z:.2%}<extra></extra>",
        showscale=False))
    fig.update_xaxes(title="Note d’arrivée", type="category")
    fig.update_yaxes(title="Note initiale", type="category", autorange="reversed")
    return _style(fig, "Probabilités de migration", max(380, 45*len(matrix)))


def rwa_plot(irb, standard):
    """Compare two sets of RWA with exactly the same facility index.

    Parameters
    ----------
    irb : pandas.DataFrame
        Position-level results from the internal and standardized RWA approaches respectively.
    standard : pandas.DataFrame
        Position-level results from the internal and standardized RWA approaches respectively.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    if not irb.index.equals(standard.index) or not irb.index.is_unique:
        raise ValueError("Use the same unique facility index in both approaches.")
    fig = go.Figure()
    for name, result in [("IRB", irb), ("Standard", standard)]:
        fig.add_bar(x=result.index.astype(str), y=result.rwa, name=name,
                    customdata=result.risk_weight,
                    hovertemplate="%{x} · %{y:,.2f}<br>Pondération %{customdata:.2%}")
    fig.update_xaxes(type="category")
    return _style(fig, "Actifs pondérés par contrat", 420, True)


def class_validation_plot(validation):
    """Compare frozen grade estimates with observed outcomes and uncertainty.

    Parameters
    ----------
    validation : ClassValidation
        Pool-level estimates and tests returned by HomogeneousClasses.validate.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure ready for notebook display or export as HTML.
    """
    z = validation.classes
    fig = go.Figure()
    fig.add_scatter(x=z.index, y=z.estimate, name="Calibration", mode="lines+markers")
    fig.add_scatter(x=z.index, y=z.observed, name="Validation", mode="markers",
                    customdata=z.n, marker=dict(size=9),
                    hovertemplate="%{x} · %{y:.4g} · n = %{customdata}",
                    error_y=dict(type="data", symmetric=False,
                                 array=(z.upper_ci-z.observed).clip(lower=0),
                                 arrayminus=(z.observed-z.lower_ci).clip(lower=0)))
    if str(z.index[0]).startswith(("PD", "LGD", "CCF")):
        fig.update_yaxes(tickformat=".1%")
    return _style(fig, "Niveaux par classe", legend=True)
