"""Deterministic synthetic examples; no real client or patient records."""
import numpy as np
import pandas as pd
from .common import rng,DEFAULT_RANDOM_STATE

def credit_demo(n=1200,random_state=DEFAULT_RANDOM_STATE):
    g=rng(random_state); income=g.lognormal(10.5,.55,n); balance=g.lognormal(8.7,.85,n); delinquency=g.poisson(.7,n); tenure=g.uniform(1,15,n)
    sector=g.choice(["Commerce","Services","Industry","Other"],n,p=[.35,.35,.2,.1])
    ratio=balance/income; logit=-2.65+2.7*ratio+.72*delinquency-.07*tenure+.35*(sector=="Commerce")+.45*np.linspace(0,1,n)
    p=1/(1+np.exp(-logit)); y=g.binomial(1,p)
    X=pd.DataFrame({"income":income,"balance":balance,"debt_ratio":ratio,"delinquencies":delinquency,"tenure_years":tenure,"sector":sector})
    X.loc[g.random(n)<.07,"income"]=np.nan
    X.loc[g.random(n)<.04,"sector"]=None
    return X,pd.Series(y,name="default"),pd.date_range("2020-01-01",periods=n,freq="D")

def survival_demo(n=300,random_state=DEFAULT_RANDOM_STATE):
    g=rng(random_state); age=g.normal(60,9,n); bio=g.normal(size=n); history=g.poisson(1.7,n); treatment=g.binomial(1,.5,n)
    marker=bio+g.normal(0,.5,n); rate=.045*np.exp(.035*(age-60)+.65*bio+.21*history-.4*treatment)
    event=g.exponential(1/rate); censor=g.uniform(5,45,n)
    X=pd.DataFrame({"patient__age":age,"patient__treatment":treatment,"history__episodes":history,"measure__marker":marker,"measure__baseline":bio})
    X.loc[g.random(n)<.08,"measure__marker"]=np.nan
    y=pd.DataFrame({"duration":np.minimum(event,censor),"event":(event<=censor).astype(int)})
    return X,y
def longitudinal_demo(n=80,random_state=DEFAULT_RANDOM_STATE):
    g=rng(random_state); base=pd.DataFrame({"id":np.arange(n),"landmark":99})
    rows=[]
    for i in range(n):
        level=g.normal(); slope=g.normal(.01,.008)
        for t in (0,15,30,58,87,99,110):
            if g.random()>.12: rows.append((i,t,level+slope*t+g.normal(0,.15)))
    return base,pd.DataFrame(rows,columns=["id","day","value"])


def market_demo(n=500, random_state=DEFAULT_RANDOM_STATE):
    """Artificial daily OHLCV series, with no network or market data."""
    g = rng(random_state)
    days = pd.bdate_range("2023-01-02", periods=n, name="date")
    close = 100*np.exp(np.cumsum(g.normal(.0003, .013, n)))
    opening = np.r_[100, close[:-1]] * np.exp(g.normal(0, .003, n))
    return pd.DataFrame({
        "open":opening, "high":np.maximum(opening, close)*(1+g.uniform(0, .012, n)),
        "low":np.minimum(opening, close)*(1-g.uniform(0, .012, n)), "close":close,
        "volume":g.integers(100000, 900000, n),
    }, index=days)
