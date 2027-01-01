"""Offline, deterministic study from development to independent re-evaluation."""
from pathlib import Path
import numpy as np
import pandas as pd

import polystat as ps


def populations():
    """Create chronological credit cohorts with a change in coverage and missingness.

    Returns
    -------
    tuple
        Pre-2022 development sample, 2022 reference sample and 2023 monitoring population in that
        order.
    """
    d = ps.credit_risk_demo(5400)
    d["facility"] = np.arange(len(d))
    later = d.year == 2023
    d.loc[later, "coverage"] *= .72
    d.loc[later & (d.index % 6 == 0), "coverage"] = np.nan
    return (d[d.year < 2022].copy(), d[d.year == 2022].copy(), d[later].copy())


def compare():
    """Compare PD estimators, calibrate homogeneous groups and validate frozen scores.

    Returns
    -------
    tuple
        Competition study, independent validation result, development observations and final test
        observations.
    """
    train, ref, test = populations()
    fields = ["usage", "overdue", "segment", "coverage"]
    run = ps.AutoCompetition("default", features=fields, time_col="year", folds=3,
                             adapt=True, repeats=2)
    run.fit(train, deployment=ref[fields])
    # Diagnostic complémentaire sans utiliser les défauts de la période de test.
    # derive = ps.lazy.covariate_shift(train, test, columns=fields, bins=10)
    # print(derive.collect())
    for frame in (ref, test):
        frame["risk"] = run.predict(frame)
    scale = ps.HomogeneousClasses("pd", min_events=5).fit(ref.risk, ref.default)
    result = ps.ModelValidation(parameter="pd", observed="default", predicted="risk",
        period="year", segment="segment", features=fields, thresholds={"max_bias": .02, "min_d": .2}
    ).run(test, reference=ref, scale=scale)
    return run, result, train, test


def loss_bridge():
    """Reconcile a simulated change in credit losses between two portfolio snapshots.

    Returns
    -------
    Attribution
        Signed contributions by contract and driver including changes in portfolio composition.
    """
    opening = pd.DataFrame(dict(key=list("ABCD"), pd=[.04, .02, .01, .08], lgd=[.4, .6, .35, .3],
                                ead=[2e6, 1e6, 2e6, 5e5]))
    closing = pd.DataFrame(dict(key=list("ACDE"), pd=[.07, .015, .07, .025], lgd=[.42, .3, .32, .35],
                                ead=[1.95e6, 1.8e6, 5.2e5, 1e6]))
    return ps.financial_attribution(opening, closing, id_col="key",
        factors={"Défaut": "pd", "Sévérité": "lgd", "Exposition": "ead"},
        value=lambda d: d.pd*d.lgd*d.ead)


def climate():
    """Evaluate the financial transmission of synthetic climate scenarios.

    Returns
    -------
    tuple
        Portfolio stress results and issuer-level accounting impacts across scenarios.
    """
    firms = pd.DataFrame(dict(id=["A", "B"], sector=["Metal", "Power"], sales=[5e7, 9e7],
        tons=[35000, 80000], passed=[.35, .4], cost=[100000, 170000], profit=[6e6, 12e6],
        debt=[1.2e7, 2.4e7], interest=[1e6, 3e6], risk=[.02, .04], net=[250000, 330000], base=[1e5, 2e5]))
    paths = pd.DataFrame([(s, y, industry, p*m, "Scénarios fictifs v1")
                           for s, m in [("Ordonnée", 1.), ("Retardée", 1.5)]
                           for y, p in [(2030, 90.), (2040, 145.)] for industry in firms.sector],
                          columns=["case", "year", "sector", "price", "version"])
    stresses = ps.climate_paths(firms, paths, scenario_col="case", year_col="year", source_col="version",
        price_col="price", join_cols=["sector"], id_col="id", revenue_col="sales", emissions_col="tons",
        base_price=50., pass_through_col="passed", physical_col="net", base_physical_col="base",
        transition_cost_col="cost", sensitivity=ps.ClimateSensitivity(
            lgd=.7, log_ead=.2, log_spot=1.5, spread_bps=1100, volatility=.4))
    cases, accounts = [], []
    for shock in stresses:
        adjusted, metrics = ps.climate_accounts(firms, shock, issuer_col="id", ebitda_col="profit",
            interest_col="interest", debt_col="debt", pd_col="risk",
            coverage_beta=.25, leverage_beta=.01, minimum_ebitda=500000)
        cases.append(adjusted)
        accounts.append(metrics.reset_index().assign(year=shock.horizon_year, scenario=shock.name))
    loans = pd.DataFrame(dict(pd=firms.risk.to_numpy(), lgd=[.35, .45], ead=[2e6, 1.5e6]), index=firms.id)
    equity = pd.Series(dict(A=200000., B=100000.))
    curve = ps.ZeroCurve([1, 3, 5], [.02, .025, .03])
    pricers = {"Bond": lambda s: ps.stress_bond(s, "A", curve, maturity=5., coupon_rate=.04, face=200000.),
               "Option": lambda s: 100*ps.stress_option(s, "B", S=100, K=105, T=2., r=.02, sigma=.22)}
    result = ps.stress_book(cases, credit=loans, equity=equity, pricers=pricers,
                            probabilities={"Ordonnée": .6, "Retardée": .4})
    return result, pd.concat(accounts, ignore_index=True)


def risk_report():
    """Assemble model comparison, loss attribution and climate sensitivity in a single review.

    Returns
    -------
    tuple
        RiskReport, fitted competition and the development and evaluation samples used in the
        demonstration.
    """
    study, validation, train, test = compare()
    stress, accounts = climate()
    report = ps.RiskReport.from_validation(validation, title="Polystat | Revue de portefeuille",
        subtitle="Données simulées   ·   Validation 2023   ·   Hypothèses illustratives")
    report.add_competition(study, evaluation=test)
    report.add_attribution(loss_bridge(), include_positions=True)
    report.add_stress(stress)
    report.pages[-1].tables["Transmission financière"] = accounts
    report.pages[-1].tables["Scénarios agrégés"] = stress.summary.groupby("year")[["weighted_loss"]].sum()
    return report, study, train, test


def build(root):
    """Export the local study and verify predictions after saving and restoring a revision.

    Parameters
    ----------
    root : str or Path
        Local project or competition directory containing the required input files.

    Returns
    -------
    dict
        Report paths keyed by format. The demonstration also creates a local registry revision.
    """
    report, study, train, test = risk_report()
    paths = report.bundle(Path(root)/"reports", "Polystat_Risques")
    store = ps.WorkRegistry(Path(root)/".polystat")
    version = store.save("credit-demo", study, author="Démonstration", description="Étude synthétique",
                         data=train, metrics=study.evaluate(test), tags=["PD", "démo"],
                         parameters={"features": study.features_, "seed": study.random_state,
                                     "champion": study.champion_}, artifacts={p.name: p for p in paths.values()})
    restored = store.load("credit-demo", version, trusted=True)
    # Comparer deux versions locales après avoir relevé leurs identifiants dans l’historique.
    # historique = store.history("credit-demo")
    # if len(historique) >= 2:
    #     print(store.compare("credit-demo", *historique.revision.tail(2)))
    np.testing.assert_allclose(study.predict(test), restored.predict(test))
    return paths


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[1]))
