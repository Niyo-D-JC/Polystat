"""Offline one-year credit risk example on independent synthetic cohorts."""
from pathlib import Path

import pandas as pd
import polystat as ps
if __package__:
    from .credit_lifetime import add_lifetime_sections
else:
    from credit_lifetime import add_lifetime_sections


def build(path):
    """Evaluate a synthetic credit portfolio over independent periods and export the analysis.

    Parameters
    ----------
    path : str or Path
        Destination file. Use a new name to preserve an earlier report or submission.

    Returns
    -------
    str or Path
        Location of the HTML report with annual component metrics and lifetime loss sections.
    """
    data = ps.credit_risk_demo()
    # Variante Excel ou CSV avec le même schéma. Choisir une source avant le découpage.
    # data = pd.read_excel("risque.xlsx", sheet_name="Contrats", dtype={"id": "string"})
    # data = pd.read_csv("risque.csv", sep=";", decimal=",", dtype={"id": "string"})
    # data = data.rename(columns={"annee": "year", "defaut": "default", "tirage": "drawn", "plafond": "limit"})
    train = data[data.year < 2022]
    cal = data[data.year == 2022]
    test = data[data.year == 2023]
    features = {"pd": ["segment", "usage", "overdue"],
                "lgd": ["coverage", "overdue"], "ccf": ["usage", "overdue"]}
    model = ps.CreditRiskModel(
        features, default_col="default", lgd_col="lgd", ead_col="ead",
        drawn_col="drawn", limit_col="limit",
        lgd_model=ps.LGDModel("fractional"), ccf_model=ps.CCFModel("fractional"),
    ).fit(train).calibrate_pd(cal)
    pred = model.predict(test)
    errors = model.evaluate(test)
    # Variante de comparaison avec une PD logistique sans discrétisation.
    # concurrent = ps.PDModel("logit", discretization=False).fit(train[features["pd"]], train.default)
    # print(concurrent.evaluate(test[features["pd"]], test.default))
    # Variante LGD sur les seuls défauts dont la perte finale est observée.
    # resolus = test.default.eq(1) & test.lgd.notna()
    # print(ps.somers_d(test.loc[resolus, "lgd"], pred.loc[resolus, "lgd"], weights=test.loc[resolus, "ead"]))
    grades = pd.cut(pred.pd, [0, .04, .07, .12, .20, 1], include_lowest=True,
                    labels=["A", "B", "C", "D", "E"])
    margins = ps.margin_of_conservatism(
        cal.default, parameter="pd", segments=cal.segment,
        category_a=.001, category_b=.002, confidence=.95,
    )
    assert margins.status.eq("ok").all()
    adjusted = model.predict(test, margins={"pd": test.segment.map(margins.moc_total)})
    rates, pooled = ps.default_rates(train, cohort_col="year", default_col="default",
                                     segment_col="segment")
    results = pd.DataFrame({
        "Segment": test.segment, "EAD estimée": pred.ead, "Perte attendue": pred.el,
        "Perte avec marge PD": adjusted.el,
        "Perte observée": (test.lgd * test.ead).where(test.default.eq(1), 0.),
    }).groupby("Segment").sum()
    report = ps.Dashboard("Polystat | Risque de crédit",
                          "Données synthétiques · Études à 12 mois et à maturité · Simulation sans validation réglementaire")
    report.add(
        "Défaut et calibration",
        "Apprentissage de 2018 à 2021, recalage de la PD sur 2022 et évaluation sur 2023. "
        "Les intervalles de Wilson décrivent les fréquences observées par grade.",
        {"Contrats évalués": len(test), "Défauts observés": int(test.default.sum()),
         "PD moyenne": f"{pred.pd.mean():.2%}", "Taux observé": f"{test.default.mean():.2%}",
         "AUC": f"{errors.loc['pd', 'AUC']:.3f}"},
        charts={"Grade A à E, du risque estimé le plus faible au plus élevé":
                ps.pd_calibration_plot(grades, test.default, pred.pd),
                "Discrimination sur la cohorte 2023": ps.roc_pr_plot(test.default, pred.pd)},
        tables={"Calibration 2023": ps.grade_calibration(grades, test.default, pred.pd),
                "Historique par segment": rates, "Moyennes annuelles et taux cumulés": pooled})
    report.add(
        "Exposition et pertes",
        "La LGD, le CCF et l’EAD sont évalués sur les défauts. La perte attendue couvre "
        "l’ensemble des contrats. Les chocs du graphique laissent l’exposition inchangée.",
        {"EAD estimée": f"{pred.ead.sum():,.0f} €", "Perte attendue": f"{pred.el.sum():,.0f} €",
         "Perte observée": f"{results['Perte observée'].sum():,.0f} €",
         "Perte avec marge PD": f"{adjusted.el.sum():,.0f} €"},
        charts={"Survoler une case pour lire le montant en euros":
                ps.credit_loss_plot(pred.pd, pred.lgd, pred.ead)},
        tables={"Montants par segment en euros": results,
                "Erreurs sur 2023, biais égal à la prévision moins le réalisé":
                errors[["n", "observed", "predicted", "bias", "mae", "rmse",
                        "somers_d", "concordance", "r2"]]},
        interactive=results[["Perte attendue", "Perte observée", "Perte avec marge PD"]])
    report.add(
        "Conservatisme",
        "Illustration sur les fréquences de défaut 2022. Les marges A et B de 10 et 20 points "
        "de base sont fictives. C repose sur une borne binomiale unilatérale à 95 %. "
        "L’application additive aux PD de 2023 est un scénario de sensibilité. "
        "Aucune validation réglementaire ni provision comptable.",
        charts={"Décomposition par segment": ps.moc_plot(margins)},
        tables={"Calcul des marges de PD en décimales": margins})
    return add_lifetime_sections(report).export(path)


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[1] / "reports/Polystat_Credit.html"))
