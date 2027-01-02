"""Calibration and pricing for independent autocall sensitivities, never PRIIPs scenarios."""
from ...acceleration.kernels import product as _product
from ...acceleration.kernels import step as _log_step
from ...acceleration.runtime import accelerated
import json
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import least_squares
from scipy.special import ndtr

from ...pricing.vanilla import black_scholes,greeks
from ...progress import track
from .contract import checked

MODELS = ("Black-Scholes","Dupire","Heston","Bates","SABR","LSV","Hull-White")


@lru_cache(maxsize=1)
def _quadrature():
    """Reuse the fixed integration grid throughout the calibration."""
    return np.polynomial.legendre.leggauss(80)


def _fourier(k,t,p):
    """Undiscounted call divided by forward, using Lewis inversion and a compensated jump CF.

    Parameters
    ----------
    k : float or array-like
        Log strike relative to the forward, zero at the money.
    t : float or array-like
        Time from the reference date in years.
    p : array-like
        Candidate parameters in the current pricing model’s calibration order.
    """
    kappa,theta,xi,rho,v0 = p[:5]
    x,g = _quadrature()
    # A quadratic mapping resolves the rapid change of the Lewis kernel at the origin.
    u = 150*((x+1)/2)**2
    z = u-.5j
    t = np.asarray(t)[:,None]
    b = kappa-1j*rho*xi*z
    d = np.sqrt(b*b+xi*xi*(z*z+1j*z))
    h = (b-d)/(b+d)
    e = np.exp(-d*t)
    log_phi = (kappa*theta*((b-d)*t-2*np.log((1-h*e)/(1-h)))+v0*(b-d)*(1-e)/(1-h*e))/xi**2
    if len(p)==8:
        intensity,mu,width = p[5:]
        compensator = np.expm1(mu+.5*width**2)
        log_phi += intensity*t*(np.exp(1j*z*mu-.5*z*z*width**2)-1-1j*z*compensator)
    integral = (_product(np.exp(log_phi-1j*u*k[:,None]).real/(u*u+.25), 75*(x+1)*g))
    return 1-np.exp(.5*k)*integral/np.pi


def _sabr(k,t,p):
    """Hagan lognormal volatility for beta fixed to one, including the removable ATM limit.

    Parameters
    ----------
    k : float or array-like
        Log strike relative to the forward, zero at the money.
    t : float or array-like
        Time from the reference date in years.
    p : array-like
        Candidate parameters in the current pricing model’s calibration order.
    """
    alpha,rho,nu = p
    z = -nu*k/alpha
    x = np.log((np.sqrt(1-2*rho*z+z*z)+z-rho)/(1-rho))
    ratio = np.divide(z,x,out=np.ones_like(z),where=abs(z)>1e-8)
    return alpha*ratio*(1+t*(rho*nu*alpha/4+(2-3*rho*rho)*nu**2/24))


def _int_var(t,a,sigma):
    """Variance of the integrated zero-mean OU factor starting at zero.

    Parameters
    ----------
    t : float or array-like
        Time from the reference date in years.
    a : float
        Mean reversion speed per year in the short-rate process.
    sigma : float
        Annualized volatility of the short-rate factor.
    """
    return sigma**2/a**2*(t+2*np.expm1(-a*t)/a-np.expm1(-2*a*t)/(2*a))


def _bonds(carry,t,end,strike,a,sigma):
    """Hull–White European zero-coupon bond call under the curve-consistent initial shift.

    Parameters
    ----------
    carry : Carry
        Integrated interest and dividend curves for the reference date.
    t : float or array-like
        Time from the reference date in years.
    end : float or array-like
        Underlying bond maturity in years from valuation.
    strike : float or array-like
        Bond option strike per unit of face value.
    a : float
        Mean reversion speed per year in the short-rate process.
    sigma : float
        Annualized volatility of the short-rate factor.
    """
    pt,pu = np.exp(-carry(t)[0]),np.exp(-carry(end)[0])
    sd = sigma*(-np.expm1(-a*(end-t)))/a*np.sqrt(-np.expm1(-2*a*t)/(2*a))
    h = np.log(pu/(strike*pt))/sd+.5*sd
    return pu*ndtr(h)-strike*pt*ndtr(h-sd)


def _rates(bonds,carry,note,bump):
    """Fit mean reversion and volatility from same-day bond-option premiums on unit face.

    Parameters
    ----------
    bonds : pandas.DataFrame
        Same-date bond options for the interest-rate calibration.
    carry : Carry
        Integrated interest and dividend curves for the reference date.
    note : Autocall
        Validated payment schedule and protection terms.
    bump : float
        Calibration quote perturbation for the parameter stability check.
    """
    if bonds is None:
        raise ValueError("Cotations d’options sur zéro-coupon absentes.")
    checked(bonds,"as_of expiry end strike premium","expiry end strike premium",note.as_of)
    t,end,k,y = bonds[["expiry","end","strike","premium"]].to_numpy(float).T
    if len(t)<3 or np.any((end<=t)|(t<=0)|(k<=0)|(y<=0)):
        raise ValueError("Options de taux insuffisantes ou invalides.")
    target = y*(1+10*bump)
    def errors(p):
        """Scale errors for numerical conditioning.

        Parameters
        ----------
        p : array-like
            Candidate parameters in the current pricing model’s calibration order.
        """
        return 10000*(_bonds(carry,t,end,k,*p)-target)
    fit = least_squares(errors,[.15,.01],bounds=([.01,.0001],[2.,.20]))
    if not fit.success or np.linalg.matrix_rank(fit.jac)<2:
        raise ValueError("Paramètres de taux non identifiés.")
    return (*fit.x,float(np.sqrt(np.mean(fit.fun**2))))


class _Surface:
    """Differentiate total variance at constant log-forward moneyness, with flat edge extrapolation.

    Parameters
    ----------
    t : float or array-like
        Time from the reference date in years.
    k : float or array-like
        Log strike relative to the forward, zero at the money.
    iv : array-like
        Observed annual implied volatilities in decimal form.
    """
    def __init__(self,t,k,iv):
        """Regrid quotes to their common log-moneyness support and check the local variance.

        Parameters
        ----------
        t : float or array-like
            Time from the reference date in years.
        k : float or array-like
            Log strike relative to the forward, zero at the money.
        iv : array-like
            Observed annual implied volatilities in decimal form.
        """
        times = np.unique(t)
        if len(times)<3 or any(sum(t==d)<4 for d in times):
            raise ValueError("Dupire exige au moins trois échéances et quatre strikes chacune.")
        left = max(k[t==d].min() for d in times)
        right = min(k[t==d].max() for d in times)
        if not left<0<right or times[-1]<1:
            raise ValueError("Surface sans couverture commune de la monnaie et de la maturité.")
        grid = np.linspace(left,right,min(sum(t==d) for d in times))
        variances = np.stack([d*np.interp(grid,k[t==d],iv[t==d])**2 for d in times])
        if np.any(np.diff(variances,axis=0)<=0):
            raise ValueError("Arbitrage calendaire sur la surface.")
        self.spline = RectBivariateSpline(np.r_[0.,times],grid,
                          np.vstack([np.zeros(len(grid)),variances]),kx=2,ky=3,s=0)
        self.left,self.right = left,right
        for d in times:
            self.local(d,grid)

    def local(self,t,k):
        """Evaluate Dupire's density denominator, rejecting non-positive or unstable results.

        Parameters
        ----------
        t : float or array-like
            Time from the reference date in years.
        k : float or array-like
            Log strike relative to the forward, zero at the money.
        """
        k = np.clip(k,self.left,self.right)
        t = np.full_like(k,max(t,1e-5),dtype=float)
        w = self.spline.ev(t,k)
        wt = self.spline.ev(t,k,dx=1)
        wk = self.spline.ev(t,k,dy=1)
        wkk = self.spline.ev(t,k,dy=2)
        den = (1-k*wk/(2*w))**2-.25*(1/w+.25)*wk**2+.5*wkk
        if np.any((w<=0)|(den<=0)|(wt<=0)) or not np.isfinite(den+wt).all():
            raise ValueError("Variance locale non admissible.")
        return np.sqrt(wt/den)


def _fit(model,note,carry,quotes,bonds,bump=0.):
    """Calibrate at one snapshot. Return parameters, fit error, surface and solver diagnostics.

    Parameters
    ----------
    model : str
        Name of the independent pricing specification.
    note : Autocall
        Validated payment schedule and protection terms.
    carry : Carry
        Integrated interest and dividend curves for the reference date.
    quotes : pandas.DataFrame
        Dated index option quotes with strike, maturity and annual implied volatility. Keep units
        consistent with the spot and forward curves.
    bonds : pandas.DataFrame
        Same-date bond options for the interest-rate calibration.
    bump : float, default=0.0
        Calibration quote perturbation for the parameter stability check.
    """
    t,K,iv = quotes[["t","strike","iv"]].to_numpy(float).T
    iv = iv+bump
    r,q = carry(t)
    k = np.log(K/note.spot)-r+q
    ref = black_scholes(note.spot,K,t,r/t,iv,q=q/t)
    vega = greeks(note.spot,K,t,r/t,iv,q=q/t)["vega"]
    vega = np.maximum(vega,.01*note.spot)
    at = float(np.median(iv))
    local,fit,rate_error = None,None,np.nan
    if model in ("Black-Scholes","Hull-White"):
        extra = 0.
        params = {}
        if model=="Hull-White":
            a,sigma,rate_error = _rates(bonds,carry,note,bump)
            params.update(a=a,sigma_r=sigma,rho_sr=0.)
            extra = _int_var(t,a,sigma)/t
        fit = least_squares(lambda p:np.sqrt(p[0]**2+extra)-iv,[at],bounds=([.0001],[4.]))
        params["sigma"] = fit.x[0]
    elif model=="SABR":
        fit = least_squares(lambda p:_sabr(k,t,p)-iv,[at,-.25,.4],
                            bounds=([.001,-.98,.001],[3.,.98,3.]))
        params = dict(zip(("alpha","rho","nu"),fit.x),beta=1.)
    else:
        if model in ("Dupire","LSV"):
            local = _Surface(t,k,iv)
        if model=="Dupire":
            # Use spline volatilities at quote points for the in-domain calibration error.
            inside = (k>=local.left)&(k<=local.right)
            residual = np.sqrt(local.spline.ev(t[inside],k[inside])/t[inside])-iv[inside]
            params = dict(min_iv=iv.min(),max_iv=iv.max(),quotes=len(t))
        else:
            names = ["kappa","theta","xi","rho","v0"]
            initial = [1.5,at**2,.35,-.4,at**2]
            lower,upper = [.05,.0001,.01,-.98,.0001],[10.,2.,3.,.98,2.]
            if model=="Bates":
                names += ["intensity","mu","jump_sd"]
                initial += [.2,-.08,.1]
                lower += [.001,-.55,.01]
                upper += [4.,.35,.8]
            if len(t)<=len(names):
                raise ValueError("Cotations insuffisantes pour une calibration surdéterminée.")
            def errors(p):
                """Match quoted calls using vega-scaled premiums.

                Parameters
                ----------
                p : array-like
                    Candidate parameters in the current pricing model’s calibration order.
                """
                return (note.spot*np.exp(-q)*_fourier(k,t,p)-ref)/vega
            fit = least_squares(errors,initial,bounds=(lower,upper),max_nfev=180)
            params = dict(zip(names,fit.x))
    if fit is not None:
        if not fit.success or not np.isfinite(fit.x).all():
            raise ValueError("Optimisation non convergente.")
        residual = fit.fun
    return (params,local,float(np.sqrt(np.mean(residual**2))*1e4),rate_error,
            bool(fit is not None and np.any(fit.active_mask)))

@accelerated
def _simulate(model,note,carry,quotes,p,local,paths,steps,seed,pilot=None):
    """Simulate discounted cash flows on an event-aligned grid. Use a separate LSV leverage pilot.

    Parameters
    ----------
    model : str
        Name of the independent pricing specification.
    note : Autocall
        Validated payment schedule and protection terms.
    carry : Carry
        Integrated interest and dividend curves for the reference date.
    quotes : pandas.DataFrame
        Dated index option quotes with strike, maturity and annual implied volatility. Keep units
        consistent with the spot and forward curves.
    p : array-like
        Candidate parameters in the current pricing model’s calibration order.
    local : object
        Calibrated local-volatility surface evaluated on the simulation grid.
    paths : int
        Number of simulated paths in the scenario or pricing calculation.
    steps : int
        Time subdivisions for simulation before alignment to observation dates.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.
    pilot : object, optional
        Auxiliary sample or settings for estimating the leverage function separately.
    """
    rng = np.random.default_rng(seed)
    qtimes = quotes.t.to_numpy(float)
    strikes = quotes.strike.to_numpy(float)
    grid = np.unique(np.round(np.r_[np.linspace(0,1,steps+1),note.times,qtimes],12))
    obs = np.searchsorted(grid,np.round(note.times,12))
    quote_points = np.searchsorted(grid,np.round(qtimes,12))
    r,q = carry(grid)
    x = np.zeros(paths)
    v = np.full(paths,p.get("v0",0.))
    alpha = np.full(paths,p.get("alpha",0.))
    rate = np.zeros(paths)
    total = np.zeros(paths)
    fixings = np.empty((paths,len(obs)))
    dfs = np.empty_like(fixings)
    vanilla = np.empty(len(quotes))
    leverage,edges = [],0
    for j,dt in enumerate(np.diff(grid),1):
        s,t = grid[j-1:j+1]
        z,z2 = rng.standard_normal((2,paths))
        dw = np.sqrt(dt)*z
        dr = r[j]-r[j-1]
        if model=="Hull-White":
            a,sigma = p["a"],p["sigma_r"]
            b = -np.expm1(-a*dt)/a
            var = -sigma*sigma*np.expm1(-2*a*dt)/(2*a)
            cov = .5*sigma**2*b*b
            integral = rate*b+cov/np.sqrt(var)*z2
            integral += np.sqrt(max(0.,_int_var(dt,a,sigma)-cov**2/var))*rng.standard_normal(paths)
            dr += integral+.5*(_int_var(t,a,sigma)-_int_var(s,a,sigma))
            rate = rate*np.exp(-a*dt)+np.sqrt(var)*z2
        total += dr
        jumps = 0.
        vol = p.get("sigma")
        if local is not None:
            log_k = x-r[j-1]+q[j-1]
            edges += np.count_nonzero((log_k<local.left)|(log_k>local.right))
            vol = local.local(s,log_k)
        if "rho" in p:
            driver = p["rho"]*dw+np.sqrt((1-p["rho"]**2)*dt)*z2
        if model=="SABR":
            vol = alpha
            alpha = alpha*np.exp(p["nu"]*driver-.5*p["nu"]**2*dt)
        if model in ("Heston","Bates","LSV"):
            positive = np.maximum(0.,v)
            if model=="LSV":
                if pilot is None:
                    # Quantile bins on independent particles estimate E[v | log-forward moneyness].
                    groups = np.array_split(np.argsort(log_k),min(24,max(1,paths//100)))
                    centers = np.array([log_k[g].mean() for g in groups])
                    conditional = np.array([positive[g].mean() for g in groups])
                    if np.ptp(centers)==0:
                        centers,conditional = centers[:1],np.array([positive.mean()])
                    leverage.append((centers,conditional))
                else:
                    centers,conditional = pilot[j-1]
                estimate = np.interp(log_k,centers,conditional)
                if np.any(estimate<=0):
                    raise ValueError("Levier LSV non identifié dans une classe de particules.")
                vol *= np.sqrt(positive/estimate)
            else:
                vol = np.sqrt(positive)
            # Full truncation Euler retains the unprojected state for the next update.
            v = v+p["kappa"]*(p["theta"]-positive)*dt+p["xi"]*np.sqrt(positive)*driver
            if model=="Bates":
                n = rng.poisson(p["intensity"]*dt,size=paths)
                jumps = n*p["mu"]+np.sqrt(n)*p["jump_sd"]*rng.standard_normal(paths)
                jumps -= p["intensity"]*np.expm1(p["mu"]+.5*p["jump_sd"]**2)*dt
        x += _log_step(dr-(q[j]-q[j-1]), vol, dw, jumps, dt)
        if j in obs:
            col = np.searchsorted(obs,j)
            fixings[:,col],dfs[:,col] = np.exp(x),np.exp(-total)
        quote_ids = np.flatnonzero(quote_points == j)
        if quote_ids.size:
            discount, levels = np.exp(-total), note.spot*np.exp(x)
            for h in quote_ids:
                vanilla[h] = np.mean(discount*np.maximum(levels-strikes[h],0.))
    cash,index,breach = note.redeem(fixings)
    pv = cash*dfs[np.arange(paths),index]
    if not np.isfinite(pv).all() or not np.isfinite(vanilla).all():
        raise ValueError("Simulation non finie.")
    return pv,index,breach,vanilla,leverage,edges/paths/(len(grid)-1)


def challenge_model(model,note,carry,quotes,bonds,paths,steps,seed):
    """Fit, bump and reprice with independent coarse and refined Monte Carlo runs.

    Parameters
    ----------
    model : str
        Name of the independent pricing specification.
    note : Autocall
        Validated payment schedule and protection terms.
    carry : Carry
        Integrated interest and dividend curves for the reference date.
    quotes : pandas.DataFrame
        Dated index option quotes with strike, maturity and annual implied volatility. Keep units
        consistent with the spot and forward curves.
    bonds : pandas.DataFrame
        Same-date bond options for the interest-rate calibration.
    paths : int
        Number of simulated paths in the scenario or pricing calculation.
    steps : int
        Time subdivisions for simulation before alignment to observation dates.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    tuple
        Calibration and valuation record, event probabilities and numerical checks for this model
        only.
    """
    if model not in MODELS:
        raise ValueError("Modèle hors périmètre.")
    checked(quotes,"as_of t strike iv","t strike iv",note.as_of)
    quotes = quotes.sort_values(["t","strike"])
    if (quotes.duplicated(["t","strike"]).any() or (quotes[["t","strike","iv"]]<=0).any().any()
            or quotes.t.max()>1 or quotes.iv.max()>3 or len(quotes)<4):
        raise ValueError("Surface d’options invalide, dupliquée ou insuffisante.")
    t,k,iv = quotes[["t","strike","iv"]].to_numpy(float).T
    r,q = carry(t)
    reference = black_scholes(note.spot,k,t,r/t,iv,q=q/t)
    p,local,error,rate_error,boundary = _fit(model,note,carry,quotes,bonds)
    stability,message = np.nan,""
    try:
        perturbed = _fit(model,note,carry,quotes,bonds,bump=.0001)[0]
        stability = max(abs(v-perturbed[name])/max(abs(v),1e-4) for name,v in p.items())
    except (ValueError,FloatingPointError) as exc:
        message = "Recalibration perturbée indisponible : "+str(exc)
    def run(n,m,key):
        """Freeze an independent LSV pilot before pricing to preserve conditional sampling errors.

        Parameters
        ----------
        n : int
            Number of observations.
        m : int
            Resolution of the simulation grid.
        key : int
            Random seed identifying this simulation stream.
        """
        pilot = None
        if model=="LSV":
            pilot = _simulate(model,note,carry,quotes,p,local,max(n,2400),m,key+2)[4]
        return _simulate(model,note,carry,quotes,p,local,n,m,key,pilot)
    coarse = run(paths//2,steps//2,seed+1)[0]
    pv,index,breach,repriced,_,edge = run(paths,steps,seed)
    mean = float(pv.mean())
    se = float(pv.std(ddof=1)/np.sqrt(paths))
    delta = mean-coarse.mean()
    combined = np.sqrt(se**2+coarse.var(ddof=1)/len(coarse))
    condition = 2*p["kappa"]*p["theta"]-p["xi"]**2 if "xi" in p else np.nan
    record = dict(model=model,status="calculé",parameters=json.dumps(p,sort_keys=True),
        fit_bp=error,rate_rmse_bp=rate_error,boundary=boundary,relative_shift=stability,
        feller_margin=condition,feller=bool(condition>=0) if np.isfinite(condition) else None,
        price_rmse=float(np.sqrt(np.mean((repriced-reference)**2))),edge_share=edge,
        fair_value=mean,implicit_cost=note.nominal-mean,ci_low=mean-1.96*se,ci_high=mean+1.96*se,
        se=se,early_probability=np.mean(index<len(note.times)-1),loss_barrier_probability=breach.mean(),
        coarse=coarse.mean(),difference=delta,converged=bool(abs(delta)<=1.96*combined),
        paths=paths,steps=steps,seed=seed,detail=message)
    probs = [dict(model=model,date=date,probability=np.mean(index==j),
                  event="échéance" if j==len(note.times)-1 else "rappel") for j,date in enumerate(note.dates)]
    checks = pd.DataFrame(dict(model=model,t=t,strike=k,market=reference,repriced=repriced,
                               gap=repriced-reference))
    return record,probs,checks


def challenge_models(models,note,carry,quotes,bonds,paths,steps,seed):
    """Keep calibration failures visible without substituting a simpler model.

    Parameters
    ----------
    models : sequence
        Names of independent pricing models to run.
    note : Autocall
        Validated payment schedule and protection terms.
    carry : Carry
        Integrated interest and dividend curves for the reference date.
    quotes : pandas.DataFrame
        Dated index option quotes with strike, maturity and annual implied volatility. Keep units
        consistent with the spot and forward curves.
    bonds : pandas.DataFrame
        Same-date bond options for the interest-rate calibration.
    paths : int
        Number of simulated paths in the scenario or pricing calculation.
    steps : int
        Time subdivisions for simulation before alignment to observation dates.
    seed : int
        Seed for reproducible random draws with unchanged data and settings.

    Returns
    -------
    tuple
        Model-level pricing results, barrier or call probabilities and supporting numerical
        diagnostics. Interpret dispersion as model sensitivity.
    """
    records,probabilities,checks = [],[],[]
    for name in track(models,"Valorisations indépendantes"):
        try:
            with np.errstate(over="raise",invalid="raise",divide="raise"):
                result,probs,vanilla = challenge_model(name,note,carry,quotes,bonds,paths,steps,seed)
            records.append(result)
            probabilities.extend(probs)
            checks.append(vanilla)
        except (ValueError,TypeError,FloatingPointError,OverflowError,np.linalg.LinAlgError) as exc:
            records.append(dict(model=name,status="indisponible",detail=str(exc),seed=seed))
    return pd.DataFrame(records),pd.DataFrame(probabilities),pd.concat(checks) if checks else pd.DataFrame()
