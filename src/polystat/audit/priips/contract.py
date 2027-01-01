"""Restricted, transparent contract conventions for the one-year, single-index case."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def require(mapping, fields):
    """List all absent scalar or vector inputs before entering numerical code.

    Parameters
    ----------
    mapping : mapping
        Input record to check for completeness.
    fields : sequence of str
        Required scalar or array keys.
    """
    absent = [k for k in fields.split() if k not in mapping or mapping[k] is None
              or isinstance(mapping[k],str) and not mapping[k].strip()]
    if absent:
        raise ValueError("Champs manquants : "+", ".join(absent))


def checked(frame, columns, numeric="", date=None):
    """Require complete, finite quotes with one common reference date.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows under analysis, indexed in observation order.
    columns : sequence of str
        Names of the variables to use, in design order.
    numeric : sequence of str, default=''
        Field names of numeric quote inputs to check for finite values.
    date : date-like, optional
        Reference date expected on every quote.
    """
    require(frame,columns)
    if frame.empty or frame[columns.split()].isna().any().any():
        raise ValueError("Série vide ou valeurs manquantes : "+columns)
    if numeric and not np.isfinite(frame[numeric.split()].to_numpy(float)).all():
        raise ValueError("Données non finies : "+numeric)
    if date is not None and not frame.as_of.astype(str).eq(date).all():
        raise ValueError("Cotations hors date de référence : "+date)


def classify_priip(facts):
    """Apply an explicit decision tree to documented screening facts, stopping on unknowns.

    Parameters
    ----------
    facts : dict
        Explicit screening answers about loss, payoff structure, observability and history.

    Returns
    -------
    tuple
        Product category and reason for the decision based on the submitted screening answers.
    """
    def flag(name):
        """Forbid truthy strings or inferred false values for missing screening answers.

        Parameters
        ----------
        name : str
            Human-readable identifier used in tables and diagnostic messages.
        """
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
    """Single currency, fixed cumulative redemption premia and European downside barrier.

    Attributes
    ----------
    as_of : str
        Information cutoff. Exclude data that became available after this date.
    spot : float
        Initial index level, denominator for all contractual observation ratios.
    nominal : float
        Invested face amount in the contract currency.
    times : numpy.ndarray
        Observation times expressed as year fractions from inception.
    levels : numpy.ndarray
        Ordered set of category labels in the analysis.
    premia : numpy.ndarray
        Cumulative call premiums as fractions of nominal, one per observation date.
    protection : float
        European downside barrier as a fraction of initial spot, assessed at maturity.
    dates : tuple
        Contractual observation dates in chronological order.
    """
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
        """Validate issuance at par and a one-year tenor, preserving contractual observation dates.

        Parameters
        ----------
        terms : dict
            Dated contractual terms and product facts supplied in the dossier.

        Returns
        -------
        Autocall
            Validated note with observation dates converted to year fractions.
        """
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
        """Pay once at the first qualifying observation, otherwise apply the final protection test.

        Parameters
        ----------
        ratios : 2D array-like
            Index level divided by initial spot, with paths in rows and observation dates in
            columns.

        Returns
        -------
        tuple
            Cash amount per path, zero-based settlement observation index and final protection
            breach flag. A noncalled path settles at the last observation.
        """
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
    """Interpolate cumulative zero rates and dividend yields using linear log discount factors.

    Parameters
    ----------
    data : pandas.DataFrame
        Input observations. Column roles refer to names in this table.
    as_of : date-like
        Information cutoff. Exclude data that became available after this date.
    """
    def __init__(self,data,as_of):
        """Require observed coverage of the full horizon and unique positive tenor nodes.

        Parameters
        ----------
        data : pandas.DataFrame
            Input observations. Column roles refer to names in this table.
        as_of : date-like
            Information cutoff. Exclude data that became available after this date.
        """
        checked(data,"as_of t r q","t r q",as_of)
        nodes = data.sort_values("t")
        t = nodes.t.to_numpy(float)
        if t[0]<=0 or t[-1]<1 or np.any(np.diff(t)<=0):
            raise ValueError("Courbes incomplètes ou échéances dupliquées.")
        self.t = np.r_[0.,t]
        self.r = np.r_[0.,t*nodes.r.to_numpy(float)]
        self.q = np.r_[0.,t*nodes.q.to_numpy(float)]

    def __call__(self,t):
        """Return integrals of rates and dividend yields over [0,t].

        Parameters
        ----------
        t : float or array-like
            Time from the reference date in years.
        """
        if np.any(np.asarray(t)>self.t[-1]+1e-10) or np.any(np.asarray(t)<0):
            raise ValueError("Extrapolation de courbe interdite.")
        return np.interp(t,self.t,self.r),np.interp(t,self.t,self.q)
