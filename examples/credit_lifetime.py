"""Synthetic amortising loans, recoveries and cycle data for the extended credit example."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import polystat as ps


def loans_and_macro():
    """Create illustrative contracts and macroeconomic inputs for the impairment study.

    Returns
    -------
    tuple
        Facility balances and risk measures, historical macro and default counts, and monthly
        scenarios.
    """
    loans = pd.DataFrame({
        "id": ["P01", "P02", "P03", "P04", "P05", "P06"],
        "months": [36, 24, 36, 18, 30, 18], "eir": [.04, .05, .06, .04, .05, .05],
        "gross": [95000, 54000, 170000, 36000, 81000, 24000],
        "dpd": [0, 5, 0, 41, 15, 105], "impaired": [0, 0, 0, 0, 1, 1],
        "initial_risk": [.04, .05, .025, .04, .05, .06],
        "current_risk": [.05, .06, .09, .05, 1., 1.],
        "annual_score": [.012, .022, .035, .045, 1., 1.],
        "lgd_base": [.24, .38, .44, .42, .53, .59],
        "asset": ["mortgage", "retail", "corporate", "retail", "corporate", "retail"],
        "in_default": [0, 0, 0, 0, 1, 1], "elbe": [0., 0., 0., 0., .41, .47],
        "sa_weight": [.40, .75, 1., .75, 1., 1.],
    })
    history = pd.DataFrame({
        "year": np.arange(2013, 2024), "accounts": 2000,
        "unemployment": [8., 7.6, 8.3, 7.8, 7., 6.5, 6., 9.5, 8.5, 7.4, 6.9],
        "growth": [.8, 1.4, .9, 1.6, 2.2, 1.9, 2.1, -3., 2.7, 1.5, 1.7],
        "defaults": [70, 63, 76, 62, 45, 40, 37, 130, 64, 56, 49],
    })
    scenarios = []
    for name, u, g, spread, draw, recovery in [
        ("Favorable", 5.8, 2.8, -.04, .99, 1.08),
        ("Central", 7.3, 1.5, 0., 1., 1.),
        ("Dégradé", 9.6, -2., .1, 1.04, .72),
    ]:
        for month in range(1, 37):
            impact = np.exp(-(month-1)/18)
            scenarios.append([name, month, 7.3 + (u-7.3)*impact, 1.5 + (g-1.5)*impact,
                              spread*impact, 1 + (draw-1)*impact, 1 + (recovery-1)*impact])
    return loans, history, pd.DataFrame(scenarios, columns=[
        "scenario", "month", "unemployment", "growth", "severity_shift", "draw_x", "recovery_x"])


def baseline_paths(loans):
    """Expand synthetic loan balances to a monthly path before scenario adjustments.

    Parameters
    ----------
    loans : pandas.DataFrame
        Synthetic facility terms, gross balances, remaining months and baseline credit parameters.

    Returns
    -------
    pandas.DataFrame
        One row per facility and remaining month, with baseline risk and recovery assumptions.
    """
    rows = []
    for loan in loans.itertuples():
        balances = ps.amortizing_ead(loan.gross, loan.months, loan.eir)
        for month, balance in enumerate(balances, 1):
            row = {"id": loan.id, "month": month}
            if loan.stage == 3:
                # The recovery horizon may differ from the contractual term.
                row["cashflow"] = loan.gross * (.55 if loan.id == "P05" else .45) / loan.months
            else:
                row.update(pd=loan.ttc, lgd=loan.lgd_base, ead=balance)
            rows.append(row)
    return pd.DataFrame(rows)


def impairment_example():
    """Assign stages, fit the economic cycle response and calculate scenario-weighted losses.

    Returns
    -------
    tuple
        Staged facilities, adjusted scenario paths and the ECLResult containing the allowance and
        its monthly reconciliation.
    """
    loans, history, scenarios = loans_and_macro()
    # Variante Excel avec trois feuilles. Ne charger que les données disponibles à l’arrêté.
    # tables = pd.read_excel("cycle.xlsx", sheet_name=["Prets", "Historique", "Scenarios"])
    # loans, history, scenarios = tables["Prets"], tables["Historique"], tables["Scenarios"]
    audit = ps.ifrs9_stage(loans.dpd, impaired=loans.impaired,
                           initial_pd=loans.initial_risk, current_pd=loans.current_risk,
                           relative_threshold=2.)
    loans = loans.join(audit)
    active = loans.in_default.eq(0)
    loans["ttc"] = 1.
    loans.loc[active, "ttc"] = ps.calibrate_ttc(loans.loc[active, "annual_score"], .028)
    model = ps.MacroPDModel(["unemployment", "growth"]).fit(
        history, defaults_col="defaults", count_col="accounts")
    paths = ps.scenario_paths(
        baseline_paths(loans), scenarios, macro_model=model,
        reference={"unemployment": 7.3, "growth": 1.5},
        lgd_shift_col="severity_shift", ead_multiplier_col="draw_x",
        recovery_multiplier_col="recovery_x")
    result = ps.ifrs9_ecl(loans, paths, {"Favorable": .2, "Central": .5, "Dégradé": .3})
    # Sensibilité illustrative au poids du scénario dégradé, à trajectoires inchangées.
    # autre = ps.ifrs9_ecl(loans, paths, {"Favorable": .1, "Central": .4, "Dégradé": .5})
    # print("Variation de l’ECL", autre.total - result.total)
    return loans, paths, result


def workout_inputs():
    """Build synthetic default cases with completed and incomplete recovery histories.

    Returns
    -------
    tuple
        One table of default dates and balances and a second table of dated workout transactions.
    """
    rng = np.random.default_rng(ps.DEFAULT_RANDOM_STATE)
    cases, payments = [], []
    for i in range(120):
        year = 2018 + i//20
        start = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=int(rng.integers(0, 120)))
        balance = float(rng.integers(10000, 30000))
        horizon = int(rng.integers(12, 31))
        end = start + pd.DateOffset(months=horizon)
        cases.append([i, year, start, end, balance])
        recovery = (.45 if year in (2019, 2020) else .68) * rng.uniform(.8, 1.1)
        for month in range(1, horizon + 1):
            payments.append([i, start + pd.DateOffset(months=month),
                             balance * recovery / horizon, balance * .04 / horizon])
    return (pd.DataFrame(cases, columns=["case", "year", "start", "end", "balance"]),
            pd.DataFrame(payments, columns=["case", "date", "received", "cost"]))


def recovery_example():
    """Estimate unresolved cash flows and compare severity under adverse conditions.

    Returns
    -------
    tuple
        Recovery projections by case and the downturn estimates by segment and reference window.
    """
    cases, flows = workout_inputs()
    recovery = ps.project_workouts(
        cases, flows, id_col="case", default_date_col="start", closed_date_col="end",
        ead_col="balance", date_col="date", recovery_col="received", cost_col="cost",
        discount_rate=.05, as_of="2023-12-31", horizon_days=1095)
    recovery = recovery.join(cases.set_index("case")[["year"]])
    adverse = ps.downturn_lgd(recovery, period_col="year", lgd_col="projected_lgd",
                              downturn_periods={"2019–2020": [2019, 2020]}, min_defaults=20)
    return recovery, adverse


def capital_example(loans, uplift):
    """Measure capital sensitivity to the downturn increase in loss severity.

    Parameters
    ----------
    loans : pandas.DataFrame
        Synthetic facility terms, gross balances, remaining months and baseline credit parameters.
    uplift : float
        Additive increase in LGD expressed as a decimal. A value of 0.02 adds two percentage points.

    Returns
    -------
    tuple
        Internal and standardized exposure calculations followed by the aggregate capital and floor
        comparison.
    """
    data = loans.set_index("id")
    irb = ps.irb_rwa(data.ttc, data.lgd_base + uplift, data.gross, asset_class=data.asset,
                     maturity=np.maximum(1., data.months/12), defaulted=data.in_default, elbe=data.elbe)
    standard = ps.standardized_rwa(data.gross, data.sa_weight)
    summary = ps.capital_summary(irb.rwa, standard.rwa, floor_ratio=.725)
    return irb, standard, summary


def migration_example():
    """Estimate a synthetic credit migration matrix allowing entry into absorbing default.

    Returns
    -------
    pandas.DataFrame
        Empirical transition probabilities, with initial grades in rows and final grades in columns.
    """
    grades = ["A", "B", "C", "D"]
    counts = [[862, 98, 35, 5], [80, 751, 147, 22], [15, 110, 764, 111]]
    changes = pd.DataFrame([(grade, target, n) for grade, row in zip(grades, counts)
                            for target, n in zip(grades, row)], columns=["start", "end", "n"])
    return ps.transition_matrix(changes, from_col="start", to_col="end", default_state="D",
                                states=grades, weight_col="n")


def add_lifetime_sections(report):
    """Add impairment, recoveries, rating migrations and capital diagnostics to the example report.

    Parameters
    ----------
    report : Dashboard
        Dashboard to extend in place with additional credit sections.

    Returns
    -------
    Dashboard
        The supplied report with the new sections appended, ready for export.
    """
    loans, paths, result = impairment_example()
    recovery, adverse = recovery_example()
    irb, standard, capital = capital_example(loans, adverse.uplift.iloc[0])
    matrix = migration_example()
    evolution = ps.transition_pd(matrix, 5, default_state="D")
    stages = result.by_stage()
    example = paths[paths.id.eq("P03")]
    fig = go.Figure()
    for name, curve in example.groupby("scenario", sort=False):
        fig.add_scatter(x=curve.month, y=curve.pd, name=name, mode="lines",
                        hovertemplate="Mois %{x} · %{y:.2%}")
    fig.update_xaxes(title="Mois de projection")
    fig.update_yaxes(tickformat=".1%")
    ps.visuals._style(fig, "PD annuelle conditionnelle · P03", 420, True)
    report.add(
        "IFRS 9",
        "Six contrats fictifs, scénarios favorable (20 %), central (50 %) et dégradé (30 %). "
        "Le stage 1 retient les défauts sur douze mois, le stage 2 couvre la durée restante "
        "et le stage 3 repose sur les recouvrements actualisés. Les critères de transfert sont illustratifs.",
        {"ECL pondérée": f"{result.total:,.0f} €",
         **{f"Stage {s}": f"{row.ecl:,.0f} €" for s, row in stages.iterrows()}},
        charts={"Montants conditionnels par stage en euros": ps.ecl_plot(result),
                "Retour progressif à la trajectoire centrale": fig},
        tables={"Pertes pondérées et critères de transfert": result.contracts.join(loans.set_index("id")[["reason", "dpd"]]),
                "Réconciliation par scénario": result.scenarios,
                "Échéancier actualisé par contrat et scénario": result.schedule})
    cohorts = recovery.groupby("year")[["observed_lgd", "projected_lgd"]].mean()
    fig = go.Figure()
    for column, name in [("observed_lgd", "À l’arrêté"), ("projected_lgd", "Avec projection")]:
        fig.add_bar(x=cohorts.index.astype(str), y=cohorts[column], name=name,
                    hovertemplate="%{x} · %{y:.1%}")
    fig.update_yaxes(tickformat=".0%")
    ps.visuals._style(fig, "LGD par année de défaut", 420, True)
    report.add(
        "Recouvrements",
        "Arrêté au 31 décembre 2023. Les dossiers ouverts utilisent des historiques de même ancienneté. "
        "La période dégradée 2019–2020 est une hypothèse synthétique.",
        {"Épisodes": len(recovery), "Projections": int(recovery.status.eq("projected").sum()),
         "LGD de long terme": f"{adverse.long_run.iloc[0]:.1%}",
         "LGD dégradée": f"{adverse.downturn_lgd.iloc[0]:.1%}"},
        charts={"Les flux ultérieurs à l’arrêté sont masqués": fig},
        tables={"Comparaison des périodes": adverse, "Détail des dossiers": recovery})
    report.add(
        "Migrations et RWA",
        "Matrice annuelle illustrative, défaut absorbant. Calcul IRB sur les six contrats avec un "
        "supplément de LGD commun. Les pondérations standard et le plancher global de 72,5 % "
        "sont des hypothèses de simulation sur ce périmètre réduit.",
        {"RWA IRB": f"{capital.model_rwa:,.0f} €", "RWA standard": f"{capital.standard_rwa:,.0f} €",
         "RWA après plancher": f"{capital.rwa:,.0f} €", "Capital à 8 %": f"{capital.capital:,.0f} €"},
        charts={"Migrations sur un an": ps.transition_plot(matrix),
                "Approches comparées avant plancher": ps.rwa_plot(irb, standard)},
        tables={"PD cumulées par année": evolution, "Calcul IRB": irb,
                "Approche standard": standard, "Simulation du plancher": capital})
    return report
