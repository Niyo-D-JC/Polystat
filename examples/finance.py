"""Generate an interactive pricing and asset management report without data downloads."""
from pathlib import Path

import numpy as np
import pandas as pd

import polystat as ps


def build(path):
    report = ps.Dashboard("Polystat | Finance", "Données synthétiques · "+ps.DISCLAIMER)
    chain = ps.Pricing(data=ps.option_demo())
    quotes = chain.calculate_greeks(.03)
    args = (100,100,1,.03,.20)
    mc = ps.monte_carlo(*args, product="asian", control_variate=True)
    curve = ps.ZeroCurve([.25,.5,1,2,3,5,7,10],[.025,.026,.027,.029,.03,.032,.033,.034],
                         method="nelson_siegel")
    bond = curve.bond_metrics(5,.04,interval=.5)
    flows = curve.bond_cashflows(5,.04,interval=.5)
    report.add("Pricing", "Sélectionner une sensibilité dans le premier graphique. "
               "Les taux et volatilités des tableaux sont en décimales. Le nominal obligataire vaut 100.",
               {"Call européen":f"{ps.black_scholes(*args):.4f}",
                "Asiatique · moyenne arithmétique":f"{mc.price:.4f}",
                "Erreur type de simulation":f"{mc.standard_error:.5f}",
                "Obligation à 5 ans":f"{bond['price']:.3f}"},
               charts={"Prix et grecques":ps.option_plot(np.linspace(60,140,161),100,1,.03,.2),
                       "Cotations synthétiques":ps.volatility_plot(quotes),
                       "Ajustement de Nelson–Siegel":ps.curve_plot(curve),
                       "Choc de −200 à +200 points de base":ps.bond_sensitivity_plot(flows)},
               tables={"Options et volatilités implicites":quotes,
                       "Obligation · flux semestriels":flows,
                       "Prix et sensibilité aux taux":pd.DataFrame([bond])})
    prices, benchmark = ps.portfolio_demo()
    portfolio = ps.Portfolio.from_prices(prices,covariance="ledoit_wolf")
    allocations = {name:portfolio.optimize(method,risk_free=.01) for name,method in
                   [("Variance minimale","min_variance"),("Sharpe maximal","max_sharpe"),
                    ("Parité de risque","risk_parity"),("CVaR minimale","min_cvar")]}
    result = ps.backtest_replication(prices,benchmark,max_assets=3,cost_bps=5)
    report.add("Gestion de portefeuille",
               "Les allocations statiques utilisent l’historique complet. La réplication de l’indice est une "
               "étude séparée, avec 52 semaines d’apprentissage, rééquilibrage mensuel et 5 points de base de frais par montant échangé.\n"+ps.DISCLAIMER,
               {"Écart de suivi annualisé":f"{result.summary.tracking_error:.2%}",
                "Repli maximal":f"{result.summary.max_drawdown:.2%}",
                "Décisions":len(result.weights)},
               charts={"Croissance et poids de réplication":ps.backtest_plot(result),
                       "Allocations statiques":ps.frontier_plot(portfolio.efficient_frontier(),allocations),
                       "Survoler un poids pour lire sa part de risque":ps.allocation_plot(allocations)},
               tables={"Poids statiques":pd.DataFrame({k:v.weights for k,v in allocations.items()}),
                       "Réplication · performances":result.summary,
                       "Poids aux dates de décision":result.weights,"Transactions":result.trades})
    return report.export(path)


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[1]/"reports/Polystat_Finance.html"))
