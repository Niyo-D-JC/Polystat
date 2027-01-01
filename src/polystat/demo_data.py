"""Deterministic synthetic examples; no real client or patient records."""
import numpy as np
import pandas as pd
from .common import rng,DEFAULT_RANDOM_STATE

def credit_demo(n=1200,random_state=DEFAULT_RANDOM_STATE):
    """Generate a seeded synthetic credit sample with financial predictors and a binary default
    indicator.

    Parameters
    ----------
    n : int, default=1200
        Number of observations.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    tuple
        Synthetic predictors, binary default labels and observation dates aligned by position.
    """
    g=rng(random_state); income=g.lognormal(10.5,.55,n); balance=g.lognormal(8.7,.85,n); delinquency=g.poisson(.7,n); tenure=g.uniform(1,15,n)
    sector=g.choice(["Commerce","Services","Industry","Other"],n,p=[.35,.35,.2,.1])
    ratio=balance/income; logit=-2.65+2.7*ratio+.72*delinquency-.07*tenure+.35*(sector=="Commerce")+.45*np.linspace(0,1,n)
    p=1/(1+np.exp(-logit)); y=g.binomial(1,p)
    X=pd.DataFrame({"income":income,"balance":balance,"debt_ratio":ratio,"delinquencies":delinquency,"tenure_years":tenure,"sector":sector})
    X.loc[g.random(n)<.07,"income"]=np.nan
    X.loc[g.random(n)<.04,"sector"]=None
    return X,pd.Series(y,name="default"),pd.date_range("2020-01-01",periods=n,freq="D")

def credit_risk_demo(n=4800, random_state=DEFAULT_RANDOM_STATE):
    """Six synthetic annual cohorts. Conditional outcomes are observed only on defaults.

    Parameters
    ----------
    n : int, default=4800
        Number of observations.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    pandas.DataFrame
        Simulated annual cohorts, drawn and available balances, default flags and conditional loss
        observations.
    """
    from scipy.special import expit
    g = rng(random_state)
    year = 2018 + np.arange(n) * 6 // n
    product = g.choice(["Particuliers", "Professionnels", "Entreprises"], n)
    limit = np.round(g.lognormal(9.9, .65, n), 2)
    utilization = g.beta(2., 2., n)
    drawn = np.round(limit * utilization, 2)
    overdue = g.poisson(.55, n)
    coverage = g.uniform(0., 1., n)
    p = expit(-3.9 + 2. * utilization + .8 * overdue + .3 * (product == "Professionnels"))
    default = g.random(n) < p
    lgd = expit(.5 + .4 * overdue - 2. * coverage + g.normal(0., .6, n))
    ccf = expit(-1.3 + 1.8 * utilization + .3 * overdue + g.normal(0., .6, n))
    ead = drawn + (limit - drawn) * ccf
    return pd.DataFrame({"year": year, "segment": product, "limit": limit, "drawn": drawn,
                         "usage": utilization, "overdue": overdue, "coverage": coverage,
                         "default": default.astype(int), "lgd": np.where(default, lgd, np.nan),
                         "ead": np.where(default, ead, np.nan)})


def survival_demo(n=300,random_state=DEFAULT_RANDOM_STATE):
    """Generate synthetic covariates, right-censored follow-up and observed event flags using a local
    seed.

    Parameters
    ----------
    n : int, default=300
        Number of observations.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    tuple
        Synthetic predictors and a paired follow-up duration and event matrix for censored
        estimation.
    """
    g=rng(random_state); age=g.normal(60,9,n); bio=g.normal(size=n); history=g.poisson(1.7,n); treatment=g.binomial(1,.5,n)
    marker=bio+g.normal(0,.5,n); rate=.045*np.exp(.035*(age-60)+.65*bio+.21*history-.4*treatment)
    event=g.exponential(1/rate); censor=g.uniform(5,45,n)
    X=pd.DataFrame({"patient__age":age,"patient__treatment":treatment,"history__episodes":history,"measure__marker":marker,"measure__baseline":bio})
    X.loc[g.random(n)<.08,"measure__marker"]=np.nan
    y=pd.DataFrame({"duration":np.minimum(event,censor),"event":(event<=censor).astype(int)})
    return X,y
def longitudinal_demo(n=80,random_state=DEFAULT_RANDOM_STATE):
    """Create artificial entity and visit tables including observations after the landmark for
    leakage tests.

    Parameters
    ----------
    n : int, default=80
        Number of observations.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    tuple
        Master records and repeated visits joined by the synthetic entity identifier.
    """
    g=rng(random_state); base=pd.DataFrame({"id":np.arange(n),"landmark":99})
    rows=[]
    for i in range(n):
        level=g.normal(); slope=g.normal(.01,.008)
        for t in (0,15,30,58,87,99,110):
            if g.random()>.12: rows.append((i,t,level+slope*t+g.normal(0,.15)))
    return base,pd.DataFrame(rows,columns=["id","day","value"])


def market_demo(n=500, random_state=DEFAULT_RANDOM_STATE):
    """Artificial daily OHLCV series, with no network or market data.

    Parameters
    ----------
    n : int, default=500
        Number of observations.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    pandas.DataFrame
        Simulated dated opening, high, low and closing prices with volume.
    """
    g = rng(random_state)
    days = pd.bdate_range("2023-01-02", periods=n, name="date")
    close = 100*np.exp(np.cumsum(g.normal(.0003, .013, n)))
    opening = np.r_[100, close[:-1]] * np.exp(g.normal(0, .003, n))
    return pd.DataFrame({
        "open":opening, "high":np.maximum(opening, close)*(1+g.uniform(0, .012, n)),
        "low":np.minimum(opening, close)*(1-g.uniform(0, .012, n)), "close":close,
        "volume":g.integers(100000, 900000, n),
    }, index=days)


def portfolio_demo(n=1000, random_state=DEFAULT_RANDOM_STATE):
    """Four synthetic assets and an index with fixed daily target weights.

    Parameters
    ----------
    n : int, default=1000
        Number of observations.
    random_state : int, default=102
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    tuple
        Synthetic component price panel and corresponding benchmark index levels.
    """
    g = rng(random_state)
    factor = g.normal(.00025,.008,(n,1))
    noise = g.normal(size=(n,4))*[.009,.003,.012,.006]
    returns = factor*[1.,.1,.65,-.25]+noise+[.0002,.00012,.0003,.00022]
    dates = pd.bdate_range("2020-01-02",periods=n,name="date")
    frame = pd.DataFrame(returns,columns=["Alpha","Bêta","Gamma","Delta"],index=dates)
    index = (1+frame @ [.45,.30,.20,.05]).cumprod()*100
    return (1+frame).cumprod()*100, index.rename("Indice")


def option_demo():
    """European options, continuous rate 3%, spot 100 and known volatility smiles.

    Returns
    -------
    pandas.DataFrame
        Option premiums by spot S, strike K and expiry T in years. C and P denote call and put
        premiums.
    """
    from .pricing import black_scholes
    strike, maturity = np.meshgrid(np.arange(80.,121.,5.),[.25,.5,1.,2.])
    k, t = strike.ravel(), maturity.ravel()
    vol = .18+.02*t+.9*np.log(k/100)**2
    calls = black_scholes(100,k,t,.03,vol)
    puts = black_scholes(100,k,t,.03,vol,"put")
    return pd.DataFrame({"S":100.,"K":k,"T":t,"C":calls,"P":puts,
                         "callBid":calls*.995,"callAsk":calls*1.005,
                         "putBid":puts*.995,"putAsk":puts*1.005})
