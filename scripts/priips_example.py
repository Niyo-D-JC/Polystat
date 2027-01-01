"""Generate a strictly synthetic, deterministic one-year dossier and a deliberately inconsistent DIC."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))


def create(folder):
    """Write all fictitious inputs. Never infer or fill a field in a real audit.

    Parameters
    ----------
    folder : str or Path
        Local destination for artificial inputs. Existing files of the same name are overwritten.
    """
    from polystat.audit.priips.contract import Carry
    from polystat.audit.priips.models import _bonds
    folder = Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    date = "2024-12-31"
    def save(name,data):
        """Write a standalone local JSON fixture.

        Parameters
        ----------
        name : str
            Output filename including its extension.
        data : object
            JSON-compatible synthetic terms, policy or declared control inputs.
        """
        (folder/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    def csv(name,frame):
        """Persist a synthetic table with its original column names.

        Parameters
        ----------
        name : str
            Output filename including its extension.
        frame : pandas.DataFrame
            Artificial observations in the column order required by the demonstration.
        """
        frame.to_csv(folder/name,index=False,lineterminator="\n",float_format="%.12g")
    terms = dict(index="INDEX-FICTIF",currency="EUR",as_of=date,spot=100.,nominal=10000.,issue_price=10000.,
        payoff="european_autocall_cumulative_v1",protection=.7,terms_source="Conditions fictives §2",
        observations=[dict(date=d,level=1.,premium=.02*(i+1)) for i,d in enumerate(
            ["2025-03-31","2025-06-30","2025-09-30","2025-12-31"])],
        classification=dict(loss_above_investment=False,standalone_derivative=False,
            unobservable_factors=False,sufficient_history_or_proxy=True,linear_or_constant_leverage=False),
        crm=2,credit_source="Cotation interne fictive §4",credit_date=date,
        reference_fair_value=9720.,fair_value_source="Juste valeur de fabrication fictive §5",redemption_fee=0.)
    save("contract.json",terms)
    dates = pd.bdate_range("2019-12-31",date)
    rng = np.random.default_rng(375)
    log = np.cumsum(rng.normal(.00008,.014,len(dates)))
    csv("history.csv",pd.DataFrame(dict(date=dates,close=100*np.exp(log-log[-1]))))
    policy = dict(version="SIM-1",as_of=date,source="Convention pédagogique non certifiée",
        history_start="2019-12-31",historical_count=len(dates),day_gap_max=4,sessions=[63,63,63,63],
        stress_window=21,stress_vol_quantile=.99,stress_tail=.01,quantiles=[.10,.50,.90],var_tail=.025,
        drift="historical_log",vev_bounds=[.005,.05,.12,.20,.30,.80],
        sri_matrix=[[max(i,j) for j in range(1,8)] for i in [1,1,3,5,5,6]],
        tolerances=dict(amount=.50,ratio=.00005,**{"class":0}),rounding=dict(amount=2,ratio=4))
    save("policy.json",policy)
    save("producer.json",dict(history_start="2020-06-01",as_of=date,payoff=terms["payoff"],
                               stress_window=21,protection=.7,reference_fair_value=9740.,seed=102,paths=10000))
    curves = pd.DataFrame(dict(as_of=date,t=[.25,.5,.75,1,2,3,5],r=[.03]*7,q=[.02]*7))
    csv("curves.csv",curves)
    t = np.array([.25,.5,1.,1.5,2.])
    end = t+np.array([.75,1.,2.,2.,3.])
    strike = np.exp(-.03*(end-t))
    prem = _bonds(Carry(curves,date),t,end,strike,.18,.012)
    csv("bonds.csv",pd.DataFrame(dict(as_of=date,expiry=t,end=end,strike=strike,premium=prem)))
    options = []
    for t in [.25,.5,.75,1.]:
        for k in np.linspace(-.24,.24,7):
            options.append(dict(as_of=date,t=t,strike=100*np.exp(.01*t+k),iv=.21-.07*k+.15*k*k+.005*t))
    csv("options.csv",pd.DataFrame(options))
    metrics = dict(category=3,stress=4900,unfavourable=10000,moderate=10200,favourable=10800,
        stress_return=-.51,unfavourable_return=0.,moderate_return=.0836,favourable_return=.08,
        mrm=3,sri=3,entry_cost=260.,exit_cost=0.,total_cost=260.,riy=.026)
    rows = [dict(metric=m,value=v,document="DIC fictif v1",page=1 if m=="category" else 3 if
            m in ("riy","total_cost","entry_cost","exit_cost") else 2,location="Rubrique "+m,as_of=date)
            for m,v in metrics.items()]
    csv("dic.csv",pd.DataFrame(rows))
    codes = [
        ("C01","category","Classer le produit","Méthode inadéquate","Lecture des termes","Appréciation manuelle"),
        ("C02","stress|unfavourable|moderate|favourable","Vérifier les remboursements",
         "Montants inexacts","Contrôle des quatre montants","Fenêtre non réconciliée"),
        ("C03","sri|mrm","Revoir le risque","Classe erronée","Lecture de la grille","CRM fourni"),
        ("C04","entry_cost|total_cost|riy","Vérifier les frais","Sous-estimation",
         "Rapprochement du prix","Juste valeur fournie par le fabricant")]
    csv("controls.csv",pd.DataFrame([dict(id=i,metrics=m,objective=o,risk=r,test=t,limits=l,
             evidence="checks.py",line=j+1) for j,(i,m,o,r,t,l) in enumerate(codes)]))
    (folder/"checks.py").write_text("assert category == 3\nassert min(amounts) > 0\n"
        "assert 1 <= sri <= 7\nassert total_cost == entry_cost + exit_cost\n",encoding="utf-8")


if __name__=="__main__":
    create(ROOT/"examples"/"priips_autocall")
