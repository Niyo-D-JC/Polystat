"""Restricted, transparent contract conventions for the one-year, single-index case."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def require(mapping, fields):
    """List all absent scalar or vector inputs before entering numerical code."""
    absent = [k for k in fields.split() if k not in mapping or mapping[k] is None
              or isinstance(mapping[k],str) and not mapping[k].strip()]
    if absent:
        raise ValueError("Champs manquants : "+", ".join(absent))


def checked(frame, columns, numeric="", date=None):
    """Require complete, finite quotes with one common reference date."""
    require(frame,columns)
    if frame.empty or frame[columns.split()].isna().any().any():
        raise ValueError("Série vide ou valeurs manquantes : "+columns)
    if numeric and not np.isfinite(frame[numeric.split()].to_numpy(float)).all():
        raise ValueError("Données non finies : "+numeric)
    if date is not None and not frame.as_of.astype(str).eq(date).all():
        raise ValueError("Cotations hors date de référence : "+date)


def classify_priip(facts):
    """Apply an explicit decision tree to documented screening facts, stopping on unknowns."""
    def flag(name):
        """Forbid truthy strings or inferred false values for missing screening answers."""
        require(facts,name)
        if not isinstance(facts[name],bool):
            raise ValueError("Réponse booléenne exigée pour "+name)
        return facts[name]
    if flag("loss_above_investment"):
        return 1,"Perte possible au-delà de la mise initiale."
    if flag("standalone_derivative"):
        return 1,"Dérivé autonome déclaré dans le périmètre de la catégorie 1."
    if flag("unobservable_factors"):
        return 4,"Valeur dépendant de facteurs non observables sur le marché."
    if not flag("sufficient_history_or_proxy"):
        return 1,"Historique insuffisant sans référence de substitution admissible déclarée."
    if flag("linear_or_constant_leverage"):
        return 2,"Exposition linéaire ou à levier constant avec historique exploitable."
    return 3,"Remboursement non linéaire sur facteurs observables, historique disponible."


@dataclass(frozen=True)
class Autocall:
    """Single currency, fixed cumulative redemption premia and European downside barrier."""
    as_of: str
    spot: float
    nominal: float
    times: np.ndarray
    levels: np.ndarray
    premia: np.ndarray
    protection: float
    dates: tuple

    @classmethod
    def parse(cls,terms):
        """Validate issuance at par and a one-year tenor, preserving contractual observation dates."""
        require(terms,"as_of index currency spot nominal issue_price observations protection payoff terms_source")
        if terms["payoff"]!="european_autocall_cumulative_v1":
            raise ValueError("Payoff hors périmètre du contrat pris en charge.")
        date = pd.Timestamp(terms["as_of"])
        obs = terms["observations"]
        if not isinstance(obs,list) or len(obs)<2:
            raise ValueError("Au moins une date de rappel et une échéance requises.")
        for row in obs:
            require(row,"date level premium")
        dates = pd.DatetimeIndex([r["date"] for r in obs])
        if (dates[-1]!=date+pd.DateOffset(years=1) or dates[0]<=date or
                not dates.is_monotonic_increasing or not dates.is_unique or dates.hasnans):
            raise ValueError("Calendrier strictement croissant à un an exigé.")
        times = np.asarray((dates-date).days,float)/(dates[-1]-date).days
        levels,premia = (np.array([r[k] for r in obs],float) for k in ("level","premium"))
        spot,nominal,issue,protection = (float(terms[k]) for k in ("spot","nominal","issue_price","protection"))
        if (not np.isfinite([spot,nominal,issue,protection,*levels,*premia]).all() or
                min(spot,nominal)<=0 or issue!=nominal or not 0<protection<=min(1,levels[-1])
                or np.any(levels<=0) or np.any(premia<0)):
            raise ValueError("Vérifier nominal au pair, niveaux, primes et protection.")
        return cls(terms["as_of"],spot,nominal,times,levels,premia,protection,
                   tuple(str(v.date()) for v in dates))

    def redeem(self,ratios):
        """Pay once at the first qualifying observation, otherwise apply the final protection test."""
        ratios = np.asarray(ratios,float)
        if (ratios.ndim!=2 or ratios.shape[1]!=len(self.times) or
                not np.isfinite(ratios).all() or np.any(ratios<0)):
            raise ValueError("Niveaux relatifs invalides ou incomplets.")
        hit = ratios>=self.levels
        first = np.where(hit.any(axis=1),hit.argmax(axis=1),len(self.times)-1)
        breached = (first==len(self.times)-1)&(ratios[:,-1]<self.protection)
        cash = np.where(hit.any(axis=1),1+self.premia[first],np.where(breached,ratios[:,-1],1.))
        return cash*self.nominal,first,breached


class Carry:
    """Interpolate cumulative zero rates and dividend yields using linear log discount factors."""
    def __init__(self,data,as_of):
        """Require observed coverage of the full horizon and unique positive tenor nodes."""
        checked(data,"as_of t r q","t r q",as_of)
        nodes = data.sort_values("t")
        t = nodes.t.to_numpy(float)
        if t[0]<=0 or t[-1]<1 or np.any(np.diff(t)<=0):
            raise ValueError("Courbes incomplètes ou échéances dupliquées.")
        self.t = np.r_[0.,t]
        self.r = np.r_[0.,t*nodes.r.to_numpy(float)]
        self.q = np.r_[0.,t*nodes.q.to_numpy(float)]

    def __call__(self,t):
        """Return integrals of rates and dividend yields over [0,t]."""
        if np.any(np.asarray(t)>self.t[-1]+1e-10) or np.any(np.asarray(t)<0):
            raise ValueError("Extrapolation de courbe interdite.")
        return np.interp(t,self.t,self.r),np.interp(t,self.t,self.q)
