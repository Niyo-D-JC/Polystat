"""Reproducible, entirely synthetic credit and cross-asset stress demonstration."""
from pathlib import Path

import numpy as np
import pandas as pd

import polystat as ps


def grade_example():
    """Compare observed and predicted loss across risk pools on a later synthetic cohort.

    Returns
    -------
    tuple
        Fitted model, held-out rows, pool validation results and a Somers D uncertainty interval.
    """
    data = ps.credit_risk_demo(12000)
    model = ps.CreditRiskModel(
        ["overdue", "usage", "coverage", "segment"], default_col="default", lgd_col="lgd",
        ead_col="ead", drawn_col="drawn", limit_col="limit",
        lgd_model=ps.LGDModel("fractional"), ccf_model=ps.CCFModel("fractional"),
    ).fit(data[data.year < 2021]).calibrate_pd(data[data.year == 2021])
    model.fit_classes(data[data.year == 2022], settings={"pd": dict(min_events=8)})
    test = data[data.year == 2023]
    checks = model.validate_classes(test, subgroup_cols=["segment"],
                                    tolerances={"pd": .05, "lgd": .1, "ccf": .1, "ead": 5000})
    default = test[test.default == 1]
    # Variante pour évaluer la discrimination LGD en pondérant les paires par les expositions.
    # print(ps.somers_d(default.lgd, model.predict(default).lgd, weights=default.ead))
    interval = ps.somers_interval(default.lgd, model.predict(default).lgd, n_resamples=500)
    return model, test, checks, interval


def companies():
    """Construct a reporting-date ESG snapshot matched to the simulated investment universe.

    Returns
    -------
    tuple
        Historical prices, issuer snapshot, attributed emissions and multidimensional ESG scores.
    """
    prices, _ = ps.portfolio_demo()
    firms = pd.DataFrame({
        "company": prices.columns, "sector": ["Industrie", "Services", "Industrie", "Services"],
        "period": "2024-12-31", "released": "2025-05-01", "source": "Simulation v1",
        "exposure": [450000, 300000, 200000, 50000], "value": [8e7, 5e7, 6e7, 4e7],
        "sales": [6e7, 4e7, 3e7, 5e7], "direct": [22000, 800, 12000, 1200],
        "purchased": [2000, 1200, 3000, 800], "upstream": [54000, 10000, np.nan, 30000],
        "quality": [2, 1, 4, 2], "accidents": [5, 1, 3, 2], "independent": [.6, .9, .7, .8],
        "controversies": [1, 0, 4, 0], "pass_share": [.2, .5, .15, .3],
        "cut": [.3, .15, .05, .1], "annual_investment": [100000, 20000, 70000, 35000],
        "heat_cost": [40000, 10000, 70000, 10000], "social_cost": [20000, 0, 25000, 0],
        "governance_cost": [0, 0, 85000, 0], "beta": [8, 4, 10, 5],
    })
    # Variante locale. Vérifier séparément la période couverte et la date réelle de publication.
    # firms = pd.read_excel("esg.xlsx", sheet_name="Emetteurs", parse_dates=["period", "released"])
    # firms = firms.rename(columns={"emetteur": "company", "secteur": "sector", "scope_1": "direct"})
    point = ps.esg_snapshot(firms, id_col="company", period_col="period", published_col="released",
                            as_of="2025-06-30", max_age_days=365)
    footprint = ps.carbon_footprint(
        point.reset_index(), id_col="company", exposure_col="exposure", revenue_col="sales",
        value_col="value", scope1_col="direct", scope2_col="purchased", scope3_col="upstream",
        group_col="sector", quality_col="quality")
    point["intensity"] = footprint.detail.intensity_12
    # Couverture de chaque périmètre, avant toute imputation des émissions absentes.
    # print(ps.esg_coverage(point.exposure, point, ["direct", "purchased", "upstream"]))
    scores = ps.esg_scores(point, [
        ps.ESGIndicator("intensity", "E", 600, 0),
        ps.ESGIndicator("accidents", "S", 8, 0),
        ps.ESGIndicator("independent", "G", 0, 1),
    ], controversy_col="controversies", exclusion_at=4)
    return prices, point, footprint, scores


def stress_example(firms, year=2030, price=140., depth_factor=1.5):
    """Combine a carbon price change with increased flood depth at the simulated facilities.

    Parameters
    ----------
    firms : pandas.DataFrame
        Issuer snapshot returned by companies, indexed to the holdings being stressed.
    year : int, default=2030
        Calendar year of the hypothetical shock.
    price : float, default=140.0
        Scenario carbon price in currency units per tonne of covered emissions.
    depth_factor : float, default=1.5
        Multiplier on baseline flood depth. A value of 1.5 increases depth by half before applying
        the damage curve.

    Returns
    -------
    tuple
        Issuer-level ClimateStress for the stated horizon and site-level monetary loss estimates.
    """
    sites = pd.DataFrame({
        "owner": firms.index, "location": ["Nord", "Est", "Sud", "Ouest"], "peril": "Crue",
        "replacement": [2e7, 1e7, 3e7, 8e6], "chance": [.05, .02, .08, .02],
        "water_m": [.9, .5, 1.5, .45], "resilience": [.15, .05, .25, .1],
        "share": [.6, .7, .3, .8], "excess": 50000, "cap": 3e6,
    })

    def losses(factor):
        """Translate a water-depth multiplier into damage and insurance outcomes.

        Parameters
        ----------
        factor : float
            Water-depth multiple. A value of one reproduces the baseline hazard.

        Returns
        -------
        pandas.DataFrame
            Physical loss by site on the same currency basis as asset values.
        """
        damage = ps.damage_curve(sites.water_m*factor, [0, .5, 1, 2, 3], [0, .05, .18, .5, .85])
        return ps.physical_risk(
            sites.assign(loss=damage), id_col="owner", site_col="location", hazard_col="peril",
            value_col="replacement", probability_col="chance", damage_col="loss",
            adaptation_col="resilience", insured_col="share", deductible_col="excess", limit_col="cap")

    base, stressed = losses(1.), losses(depth_factor)
    assumptions = firms.assign(aal=stressed.groupby("issuer").net_aal.sum(),
                               baseline=base.groupby("issuer").net_aal.sum())
    sensitivity = ps.ClimateSensitivity(pd_log_odds="beta", lgd=1.2, ccf=.8, log_ead=.4,
                                        log_recovery=2., log_spot=3., spread_bps=1200., volatility=.5)
    result = ps.climate_stress(
        assumptions.reset_index(), name="Transition tardive et crues", source="Simulation v1",
        horizon_year=year, sensitivity=sensitivity, id_col="company", revenue_col="sales",
        emissions_col="direct", base_price=50., carbon_price=price,
        abatement_col="cut", pass_through_col="pass_share", transition_cost_col="annual_investment",
        physical_col="aal", base_physical_col="baseline", chronic_cost_col="heat_cost",
        social_cost_col="social_cost", governance_cost_col="governance_cost")
    return result, stressed


def build(path):
    """Demonstrate how a common climate shock propagates through credit and market exposures.

    Parameters
    ----------
    path : str or Path
        Destination file. Use a new name to preserve an earlier report or submission.

    Returns
    -------
    str or Path
        Local HTML dashboard containing the scenario assumptions and impact estimates.
    """
    model, test, checks, ci = grade_example()
    summary = pd.DataFrame({k.upper(): v.summary for k, v in checks.items()}).T.rename_axis("Paramètre")
    report = ps.Dashboard("Polystat | Crédit, climat et ESG",
                          "Données simulées · Hypothèses illustratives · Aucune validation réglementaire")
    report.add(
        "Classes et pertes",
        "Modèles ajustés sur 2018–2020, PD recalée en 2021, classes figées en 2022. "
        "Les points indiquent les moyennes de 2023 avec leurs intervalles à 95 %. "
        "Une inversion signale deux classes voisines dont les moyennes observées changent d’ordre.",
        {"Contrats": len(test), "Défauts": int(test.default.sum()), "D de Somers LGD": f"{ci.somers_d:.3f}",
         "Intervalle à 95 %": f"[{ci.lower:.3f}, {ci.upper:.3f}]",
         "Inversions PD": int(summary.loc["PD", "inversions"])},
        charts={k.upper()+" · calibration et validation": ps.class_validation_plot(checks[k])
                for k in ("pd", "lgd", "ead", "ccf")},
        tables={"Discrimination et concentration": summary,
                "Performance individuelle": model.evaluate(test),
                **{k.upper()+" · bornes et statistiques": v.classes for k, v in checks.items()}})
    report.add(
        "Homogénéité",
        "Dans une classe, un écart entre segments peut justifier une revue. Une case vide indique "
        "une comparaison impossible ou un effectif insuffisant. Les valeurs q sont ajustées par "
        "famille de tests et par paramètre. Les tolérances illustratives valent 5 points de PD, "
        "10 points de LGD ou de CCF et 5 000 € d’EAD. Seule une borne supérieure sous le seuil "
        "permet de conclure à un écart suffisamment petit dans cette simulation.",
        tables={title: pd.concat([getattr(v, field).assign(parameter=k.upper()) for k, v in checks.items()],
                                 ignore_index=True)
                for title, field in [("Séparation entre classes voisines", "adjacent"),
                                     ("Comparaison des segments dans chaque classe", "within"),
                                     ("Détail des écarts au niveau de la classe", "subgroups")]})
    prices, firms, fp, scores = companies()
    stress, sites = stress_example(firms)
    report.add(
        "Climat et ESG",
        "Données disponibles au 30 juin 2025. Crues et transition tardive à l’horizon 2030. "
        "Les valeurs absentes du scope 3 restent inconnues. L’intensité carbone est exprimée en "
        "tonnes de CO₂e par million d’euros de chiffre d’affaires sur les lignes couvertes.",
        {"WACI scopes 1 et 2": f"{fp.summary.waci_12:.1f}",
         "Émissions financées 1 et 2": f"{fp.summary.financed_12:.1f} t",
         "Couverture scope 3": f"{fp.summary.waci_coverage_3:.0%}",
         "Exclusions": int(scores.excluded.sum())},
        charts={"Scores sur 100 et couverture au survol": ps.esg_plot(scores),
                "Coûts supplémentaires par rapport à la référence": ps.climate_plot(stress)},
        tables={"Impacts par entreprise": stress.effects, "Dommages physiques annuels en euros": sites,
                "Couverture des encours en euros": ps.esg_coverage(
                    firms.exposure, firms, ["direct", "purchased", "upstream", "accidents", "independent"]),
                "Empreinte et qualité des données": fp.detail, "Secteurs": fp.by_group,
                "Piliers et controverses": scores, "Sources et hypothèses": firms})
    book = pd.DataFrame({"pd": [.03, .02, .08, .015], "lgd": [.4, .3, .5, .25],
                         "ead": firms.exposure}, index=firms.index)
    credit = ps.stress_credit(book, stress)
    portfolio = ps.Portfolio.from_prices(prices)
    benchmark = portfolio.evaluate(firms.exposure/firms.exposure.sum())
    green = ps.optimize_esg(portfolio, firms.intensity, carbon_budget=120, scores=scores.esg,
                            min_esg=70, excluded=scores.excluded, max_weight=.6, benchmark=benchmark.weights)
    costs = ps.stress_portfolio(green.weights, stress)
    curve = ps.ZeroCurve([1, 3, 5], [.025, .03, .032])
    repricing = pd.DataFrame({
        "Call Alpha": ps.stress_option(stress, "Alpha", S=100, K=100, T=1, r=.025, sigma=.2),
        "Obligation Alpha": ps.stress_bond(stress, "Alpha", curve, maturity=5, coupon_rate=.04,
                                            base_spread_bps=100)}).T
    report.add(
        "Impacts financiers",
        "Simulation instantanée à maturités constantes. L’allocation minimise la variance de l’écart "
        "à la référence sous plafond d’intensité de 120, note minimale de 70 et limite de 60 % par ligne. "
        + ps.DISCLAIMER,
        {"Hausse de perte attendue": f"{credit.delta_el.sum():,.0f} €",
         "Variation du portefeuille": f"{costs.contribution.sum():.2%}",
         "WACI après allocation": f"{green.weights @ firms.intensity:.1f}",
         "Score pondéré": f"{green.weights @ scores.esg:.1f}"},
        charts={"Poids et contributions à la variance":
                ps.allocation_plot({"Référence": benchmark, "Contraintes ESG": green})},
        tables={"Crédit en euros": credit, "Actions": ps.stress_market(prices.iloc[-1], stress),
                "Contributions au rendement": costs, "Revalorisation en euros": repricing},
        interactive=credit[["base_el", "el", "delta_el"]])
    return report.export(path)


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[1] / "reports/Polystat_ESG.html"))
