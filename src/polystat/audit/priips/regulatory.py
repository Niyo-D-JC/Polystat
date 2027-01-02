"""Offline, parameterised PRIIPs working calculations for the scoped one-year category 3 note.

The internal convention file and its annex references must be checked against the
applicable consolidated text. No pricing-model scenario enters these functions.
"""
from ...acceleration.kernels import gather
from ...acceleration.runtime import accelerated
import numpy as np
import pandas as pd

from .contract import checked, require


def risk_class(vev,bounds,crm,matrix):
    """Interpolate no risk classes. Use left-closed VEV intervals and an explicit CRM × MRM table.

    Parameters
    ----------
    vev : float
        Annual volatility-equivalent measure as a decimal fraction.
    bounds : array-like
        Ordered volatility thresholds defining the market risk classes.
    crm : int
        Credit risk class supplied for the product.
    matrix : 2D array-like
        Explicit credit-by-market risk lookup for the summary indicator.

    Returns
    -------
    tuple
        Market risk class followed by the summary class from the supplied credit and market risk
        matrix.
    """
    b,grid = np.asarray(bounds,float),np.asarray(matrix,float)
    if (b.shape!=(6,) or not np.isfinite(b).all() or b[0]<=0 or np.any(np.diff(b)<=0)
            or not np.isfinite(vev) or vev<0):
        raise ValueError("Grille de volatilité ou VEV invalide.")
    mrm = int(np.searchsorted(b,vev,side="right")+1)
    if (grid.shape!=(6,7) or not np.isin(grid,np.arange(1,8)).all()
            or np.any(np.diff(grid,axis=1)<0) or np.any(np.diff(grid,axis=0)<0)
            or crm not in range(1,7)):
        raise ValueError("Matrice de risque ou classe de crédit invalide.")
    return mrm,int(grid[int(crm)-1,mrm-1])


def costs(terms,moderate):
    """Compute entry spread, total monetary cost and one-year yield reduction at par.

    Embedded entry costs are already in the subscription price. Other charges in this
    restricted convention are debited once upon redemption. No interim fees or coupons.

    Parameters
    ----------
    terms : dict
        Dated contractual terms and product facts supplied in the dossier.
    moderate : float
        Intermediate scenario redemption amount in the product currency.

    Returns
    -------
    dict
        Cost components and one-year return reduction under the supplied terms.
    """
    require(terms,"nominal reference_fair_value fair_value_source redemption_fee")
    n,value,fee = (float(terms[k]) for k in ("nominal","reference_fair_value","redemption_fee"))
    if not np.isfinite([n,value,fee]).all() or not 0<value<=n or not 0<=fee<n:
        raise ValueError("Juste valeur de référence ou frais incompatibles avec le contrat.")
    spread = n-value
    # Counterfactual: invest the whole subscription in identical fair-value units.
    result = dict(entry_cost=spread,exit_cost=fee,total_cost=spread+fee)
    if moderate is not None:
        gross = (moderate+fee)*n/value
        result["riy"] = (gross-moderate)/n
    return result


@accelerated
def _paths(residuals,counts,drift,paths,seed):
    """Bootstrap daily log innovations with replacement, keeping the observation grid in bounded memory.

    Parameters
    ----------
    residuals : array-like
        Centered daily log returns to resample.
    counts : array-like
        Trading-day counts for the successive observation intervals.
    drift : float or array-like
        Deterministic return component for the simulated increments.
    paths : int
        Number of simulated paths in the scenario or pricing calculation.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.
    """
    rng = np.random.default_rng(seed)
    sums = np.empty((paths,len(counts)))
    for j,k in enumerate(counts):
        for start in range(0,paths,2048):
            part = sums[start:start+2048,j]
            part[:] = gather(residuals, rng.integers(len(residuals),size=(len(part),k)))
    return np.exp(sums.cumsum(axis=1)+drift)


def regulatory_case(note,history,carry,terms,policy,paths,seed):
    """Resample physical, stressed and risk-neutral paths under the supplied dated convention.

    Return the four closest empirical observations with actual payment dates, the
    discounted lower tail for market risk and all transformations required to replay.

    Parameters
    ----------
    note : Autocall
        Validated payment schedule and protection terms.
    history : pandas.DataFrame
        Dated index history supplied for the reference period.
    carry : Carry
        Integrated interest and dividend curves for the reference date.
    terms : dict
        Dated contractual terms and product facts supplied in the dossier.
    policy : dict
        Explicit calculation conventions and thresholds supplied for the reference date.
    paths : int
        Number of simulated paths in the scenario or pricing calculation.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    tuple
        Recomputed items, underlying calculation table and diagnostics under the supplied dated
        convention.
    """
    require(policy,"history_start sessions historical_count stress_window stress_vol_quantile "
            "stress_tail quantiles var_tail vev_bounds drift day_gap_max")
    require(terms,"redemption_fee")
    checked(history,"date close","close")
    dates = pd.DatetimeIndex(pd.to_datetime(history.date))
    if (dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique
            or dates[-1]!=pd.Timestamp(note.as_of) or dates[0]!=pd.Timestamp(policy["history_start"])
            or dates[0]>dates[-1]-pd.DateOffset(years=2)
            or len(dates)!=policy["historical_count"]
            or (dates[1:]-dates[:-1]).days.max()>policy["day_gap_max"]):
        raise ValueError("Historique quotidien incomplet, dupliqué ou hors fenêtre.")
    prices = history.close.to_numpy(float)
    if np.any(prices<=0) or not np.isclose(prices[-1],note.spot,atol=1e-8,rtol=0):
        raise ValueError("Historique non positif ou fixing initial incohérent.")
    counts = np.asarray(policy["sessions"],float)
    fee = float(terms["redemption_fee"])
    window = policy["stress_window"]
    levels = np.asarray(policy["quantiles"],float)
    if (counts.shape!=note.times.shape or not np.isfinite(counts).all() or np.any(counts<1)
            or counts.sum()>366 or np.any(counts!=counts.astype(int)) or not isinstance(window,int)
            or not 2<=window<len(prices)-1 or not 0<policy["stress_vol_quantile"]<1
            or not 0<policy["stress_tail"]<1 or not 0<policy["var_tail"]<.5
            or levels.shape!=(3,) or not 0<levels[0]<levels[1]<levels[2]<1
            or policy["drift"] not in ("historical_log","historical_arithmetic")
            or not 0<=fee<note.nominal or paths<10000):
        raise ValueError("Calendrier, frais, paramètres de simulation ou nombre de tirages invalides.")
    logs = np.diff(np.log(prices))
    mean,sigma = logs.mean(),logs.std(ddof=0)
    if sigma<=1e-12:
        raise ValueError("Historique sans volatilité exploitable.")
    windows = np.lib.stride_tricks.sliding_window_view(logs,window)
    stress = np.quantile(windows.std(axis=1),policy["stress_vol_quantile"])
    r,q = carry(note.times)
    sessions = counts.cumsum()
    history_drift = (mean if policy["drift"]=="historical_log"
                     else np.log(np.exp(logs).mean())-.5*sigma**2)
    def generate(vol,drift):
        """Use common draws for the three measures, applying the corresponding drift only once.

        Parameters
        ----------
        vol : float
            Volatility assumption applied to the resampled innovations.
        drift : float or array-like
            Deterministic return component for the simulated increments.
        """
        ratios = _paths((logs-mean)*(vol/sigma),counts.astype(int),drift,paths,seed)
        return note.redeem(ratios)[:2]
    base,t = generate(sigma,history_drift*sessions)
    severe,ts = generate(stress,r-q-.5*stress**2*sessions)
    risk,tr = generate(sigma,r-q-.5*sigma**2*sessions)
    rows,results = [],{}
    for metric,quantile,payments,when in [
            ("unfavourable",levels[0],base,t),("moderate",levels[1],base,t),
            ("favourable",levels[2],base,t),("stress",policy["stress_tail"],severe,ts)]:
        k = int(round(quantile*(paths-1)))
        idx = np.argsort(payments,kind="stable")[k]
        amount = max(float(payments[idx]-fee),0.)
        j = when[idx]
        results[metric] = amount
        results[metric+"_return"] = (amount/note.nominal)**(1/note.times[j])-1
        rows.append(dict(metric=metric,quantile=quantile,order=k+1,draw=int(idx)+1,
                         gross=payments[idx],net=amount,paid_on=note.dates[j],
                         annual_return=results[metric+"_return"],early=j<len(note.times)-1))
    ratio = np.quantile(risk*np.exp(-r[tr])/note.nominal,policy["var_tail"],method="nearest")
    if ratio<=0:
        raise ValueError("Queue de distribution nulle, VEV non calculable.")
    vev = max(0.,np.sqrt(max(0.,3.842-2*np.log(ratio)))-1.96)
    b = np.asarray(policy["vev_bounds"],float)
    if b.shape!=(6,) or not np.isfinite(b).all() or b[0]<=0 or np.any(np.diff(b)<=0):
        raise ValueError("Bornes MRM invalides.")
    results.update(vev=vev,mrm=int(np.searchsorted(b,vev,side="right")+1))
    stats = dict(start=str(dates[0].date()),end=note.as_of,n_returns=len(logs),mean_log=mean,
                 daily_sigma=sigma,daily_stress=stress,var_ratio=ratio,paths=paths,seed=seed,
                 stress_order_warning=results["stress"]>results["unfavourable"])
    return results,pd.DataFrame(rows),stats
