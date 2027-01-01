"""Frozen-model example for the audit notebook. All populations and thresholds are synthetic."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import polystat as ps


POLYSTAT_AUDIT = {
    "design": {
        "purpose": "Classer des contrats simulés selon le risque à un an",
        "population": "Contrats fictifs observés avant défaut, trois segments",
        "outcome": "Défaut observé au cours des douze mois suivants",
        "horizon": "12 mois",
        "method": "Régression logistique avec régularisation L2",
        "assumptions": "Effets additifs sur les log-cotes et données connues à la décision",
        "limitations": "Les cohortes sont artificielles. Les conditions de collecte sont simulées.",
        "version": "démo 1"
    },
    "variables": {
        "usage": {"definition":"Part de la limite déjà tirée","sources":["drawn","limit"],
                  "operation":"ratio","available_at":"received","sign":1},
        "overdue": {"definition":"Nombre de retards enregistrés","sources":["delays"],
                    "operation":"identity","available_at":"received","sign":1},
        "coverage": {"definition":"Part du montant couvert","sources":["secured","limit"],
                     "operation":"ratio","available_at":"received"}
    },
    "regulations": [
        {"jurisdiction":"UE, exercice pédagogique","reference":"EBA, manuel de validation IRB, qualité des données",
         "version":"2023","requirement":"Documenter les contrôles de qualité et la traçabilité",
         "controls":["quality","lineage","maturity"],"owner":"Validation indépendante",
         "evidence":"Construction des variables"},
        {"jurisdiction":"Interne, exercice pédagogique","reference":"Politique fictive BT-01",
         "version":"1","valid_from":"2024-01-01","requirement":"Reproduire les exercices annuels",
         "controls":["backtest","thresholds","reconcile"],"owner":"Équipe de suivi",
         "evidence":"Exercices"}
    ]
}


def sample():
    """Fit a frozen logistic PD model on synthetic pre-2021 observations.

    Returns
    -------
    tuple
        Fitted estimator, development rows, later validation rows and an independently generated
        comparison population. The score column holds default probabilities.
    """
    d = ps.credit_risk_demo(5400)
    d["id"] = np.arange(len(d))
    d["decision"] = pd.to_datetime(d.year.astype(str)+"-01-01")
    d["received"] = d.decision-pd.Timedelta(days=1)
    d["mature"] = d.decision+pd.DateOffset(years=1)
    d["delays"] = d.overdue
    d["secured"] = d.coverage*d.limit
    d["usage"] = d.drawn/d.limit
    d = d.drop(columns=["lgd","ead"])
    train = d.loc[d.year<2021].copy()
    check = d.loc[d.year>=2021].copy()
    fields = ["usage","overdue","coverage"]
    model = LogisticRegression(max_iter=500).fit(train[fields],train.default)
    for frame in (train,check):
        frame["score"] = model.predict_proba(frame[fields])[:,1]
    population = ps.credit_risk_demo(2500,random_state=202)[fields+["segment"]]
    return model,train,check,population


# Variante autonome à exécuter depuis ce script, sans importer de modèle externe.
# if __name__ == "__main__":
#     from pathlib import Path
#     dossier = Path(__file__).resolve().parent
#     model, dev, validation, population = sample()
#     audit = ps.ModelAudit(parameter="pd", observed="default", predicted="score",
#                           features=["usage", "overdue", "coverage"], id_col="id", period="year",
#                           segment="segment", decision_col="decision", maturity_col="mature",
#                           rules=dossier / "audit_policy.csv")
#     revue = audit.run(validation, development=dev, population=population, model=model,
#                       sources=[dossier / "audit_model.py"], submitted=dossier / "audit_exercises.csv",
#                       as_of="2024-12-31", lazy=True)
#     print(revue.proofs("thresholds").collect())
