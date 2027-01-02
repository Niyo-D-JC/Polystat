"""Single-curve valuation. Times are year fractions measured from valuation."""
from ..acceleration.kernels import product as _product
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from .vanilla import _scalar


def _nodes(times, values, min_size=1):
    """Validate and order maturity knots with their aligned values and required minimum sample size.

    Parameters
    ----------
    times : float or array-like
        Time to maturity in years from the valuation date.
    values : array-like
        Quoted rates or factors paired with the tenor nodes.
    min_size : int, default=1
        Minimum number of distinct usable nodes.
    """
    t, y = np.asarray(times, float), np.asarray(values, float)
    if t.ndim != 1 or t.shape != y.shape or len(t) < min_size:
        raise ValueError(f"Expected matching vectors with at least {min_size} points.")
    if not (np.isfinite(t).all() and np.isfinite(y).all()) or np.any(t <= 0):
        raise ValueError("Positive times and finite observations required.")
    order = np.argsort(t)
    if np.any(np.diff(t[order]) <= 0):
        raise ValueError("Duplicate maturities.")
    return t[order], y[order]


def _loadings(t, decay):
    """Evaluate Nelson–Siegel level, slope and curvature basis functions at maturities t for the
    chosen decay.

    Parameters
    ----------
    t : float or array-like
        Time to maturity in years from the valuation date.
    decay : float
        Positive Nelson–Siegel decay parameter controlling the location of the curvature loading.
    """
    t = np.asarray(t, float)
    if not np.isfinite(decay) or decay <= 0 or np.any(t < 0) or not np.isfinite(t).all():
        raise ValueError("Nonnegative times and strictly positive decay scale required.")
    x = t/decay
    level = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
    return np.stack((np.ones_like(x), level, level-np.exp(-x)), axis=-1)


def nelson_siegel(tau, beta0, beta1, beta2, lamb):
    """Nelson–Siegel zero rates with a positive time scale in years.

    Parameters
    ----------
    tau : float or array-like
        Time to maturity in years from the valuation date.
    beta0 : float
        Asymptotic long rate.
    beta1 : float
        Slope loading added to the long rate at the short end.
    beta2 : float
        Curvature loading governing the intermediate-maturity hump or trough.
    lamb : float
        Positive Nelson–Siegel decay parameter controlling the location of the curvature loading.

    Returns
    -------
    float or array-like
        Fitted annual zero rate at each input tenor, in decimal form.
    """
    return _scalar(_product(_loadings(tau, lamb), np.array([beta0,beta1,beta2])))


def fit_nelson_siegel(maturities, rates):
    """Profile least squares over log decay, solving coefficients by linear regression.

    Parameters
    ----------
    maturities : float or array-like
        Time to maturity in years from the valuation date.
    rates : array-like
        Annual zero rates in decimal units at the specified maturities.

    Returns
    -------
    tuple
        Level, slope, curvature and positive decay parameter, in the order expected by
        nelson_siegel.
    """
    t, y = _nodes(maturities, rates, 4)
    def fit(x):
        """Fit the conditional curve coefficients at the trial decay parameter.

        Parameters
        ----------
        x : float
            Candidate decay setting used to fit linear loadings.
        """
        a = _loadings(t, np.exp(x))
        beta = np.linalg.lstsq(a, y, rcond=None)[0]
        return np.sum((_product(a, beta)-y)**2), beta
    grid = np.linspace(np.log(t[0]/10), np.log(t[-1]*10), 80)
    i = int(np.argmin([fit(x)[0] for x in grid]))
    bounds = grid[max(0,i-1)], grid[min(i+1,len(grid)-1)]
    solution = minimize_scalar(lambda x: fit(x)[0], bounds=bounds, method="bounded",
                               options={"xatol":1e-12})
    if not solution.success:
        raise RuntimeError("Nelson–Siegel fit failed.")
    return (*map(float, fit(solution.x)[1]), float(np.exp(solution.x)))


class ZeroCurve:
    """Continuous annual decimal zero rates. Beyond the last point, opt in explicitly.

    Parameters
    ----------
    maturities : float or array-like
        Time to maturity in years from the valuation date.
    rates : array-like
        Continuously compounded zero rates paired with maturities. A decimal rate of 0.03 means 3%
        per year.
    method : str, default='log_discount'
        Curve construction rule, log_discount, linear, log_rate or nelson_siegel.
    extrapolate : bool, default=False
        Allow evaluation beyond the observed quote or maturity range.
    """
    def __init__(self, maturities, rates, *, method="log_discount", extrapolate=False):
        """Construct a continuously compounded zero curve from dated annual rates, interpolation rule
        and explicit extrapolation policy.

        Parameters
        ----------
        maturities : float or array-like
            Time to maturity in years from the valuation date.
        rates : array-like
            Continuously compounded zero rates paired with maturities. A decimal rate of 0.03 means
            3% per year.
        method : str, default='log_discount'
            Curve construction rule, log_discount, linear, log_rate or nelson_siegel.
        extrapolate : bool, default=False
            Allow evaluation beyond the observed quote or maturity range.
        """
        self.times, self.rates = _nodes(maturities, rates)
        if method not in ("log_discount","linear","log_rate","nelson_siegel"):
            raise ValueError("Unknown curve method.")
        if method == "log_rate" and np.any(self.rates <= -1):
            raise ValueError("log_rate requires rates above -1.")
        self.method = method
        self.extrapolate = extrapolate
        self.parameters = fit_nelson_siegel(self.times, self.rates) if method == "nelson_siegel" else None

    @classmethod
    def from_discounts(cls, maturities, discounts, **kwargs):
        """Convert strictly positive discount factors to continuously compounded zero rates and build
        a curve.

        Parameters
        ----------
        maturities : float or array-like
            Time to maturity in years from the valuation date.
        discounts : array-like
            Present values of a unit payment at each maturity.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.

        Returns
        -------
        ZeroCurve
            Term structure represented internally by continuously compounded zero rates.
        """
        t, d = np.asarray(maturities, float), np.asarray(discounts, float)
        if t.ndim != 1 or d.shape != t.shape or np.any(d <= 0):
            raise ValueError("Positive discount factors and matching times required.")
        if (t == 0).sum() > 1 or not np.allclose(d[t == 0],1.):
            raise ValueError("The initial discount factor must equal one.")
        t, d = t[t != 0], d[t != 0]
        return cls(t, -np.log(d)/t, **kwargs)

    @classmethod
    def from_par(cls, maturities, par_rates, **kwargs):
        """Bootstrap par swaps sharing the same schedule, one quote per payment date.

        Parameters
        ----------
        maturities : float or array-like
            Time to maturity in years from the valuation date.
        par_rates : array-like
            Annual coupon rates giving a price of par, in decimal form.
        **kwargs : dict
            Named arguments forwarded to the underlying operation.

        Returns
        -------
        ZeroCurve
            Term structure represented internally by continuously compounded zero rates.
        """
        t, rates = _nodes(maturities, par_rates)
        factors = []
        annuity = 0.
        for dt, coupon in zip(np.diff(np.r_[0.,t]), rates):
            if 1+coupon*dt <= 0:
                raise ValueError("Inconsistent par rate.")
            df = (1-coupon*annuity)/(1+coupon*dt)
            if df <= 0:
                raise ValueError("Par quotes imply a nonpositive discount factor.")
            factors.append(df)
            annuity += dt*df
        return cls.from_discounts(t, factors, **kwargs)

    def zero_rate(self, t):
        """Return the interpolated annual zero rate at the requested maturity or maturities in years.

        Parameters
        ----------
        t : float or array-like
            Time to maturity in years from the valuation date.

        Returns
        -------
        float or array-like
            Continuously compounded annual zero rate at each requested maturity.
        """
        t = np.asarray(t, float)
        if not np.isfinite(t).all() or np.any(t < 0):
            raise ValueError("Nonnegative finite time required.")
        if not self.extrapolate and np.any(t > self.times[-1]+1e-12):
            raise ValueError("Time outside the curve. Supply longer maturities or enable extrapolation.")
        if self.parameters:
            return nelson_siegel(t, *self.parameters)
        if self.method == "linear":
            return _scalar(np.interp(t, self.times, self.rates))
        if self.method == "log_rate":
            return _scalar(np.expm1(np.interp(t, self.times, np.log1p(self.rates))))
        v = np.interp(t, np.r_[0.,self.times], np.r_[0.,self.times*self.rates])
        y = np.divide(v, t, out=np.full_like(t,self.rates[0]), where=t > 0)
        return _scalar(np.where(t > self.times[-1], self.rates[-1], y))

    def discount(self, t):
        """Return present-value multipliers at the requested year fractions from the curve's zero
        rates.

        Parameters
        ----------
        t : float or array-like
            Time to maturity in years from the valuation date.

        Returns
        -------
        float or array-like
            Current value of one currency unit payable at time t. A value of 0.95 prices 100 at 95
            today.
        """
        return _scalar(np.exp(-np.asarray(t)*self.zero_rate(t)))

    def forward_rate(self, start, end):
        """Simply compounded FRA rate for [start, end].

        Parameters
        ----------
        start : float
            Starting and ending times of the accrual interval in years.
        end : float
            Starting and ending times of the accrual interval in years.

        Returns
        -------
        float
            Simple annualized forward rate implied by the ratio of start and end discount factors.
        """
        if not 0 <= start < end:
            raise ValueError("Expected 0 <= start < end.")
        return (self.discount(start)/self.discount(end)-1)/(end-start)

    def swap_rate(self, maturity, interval=.5, *, start=0.):
        """Par fixed rate, for a spot or forward-starting swap.

        Parameters
        ----------
        maturity : float
            Contract maturity in years from valuation.
        interval : float, default=0.5
            Accrual or coupon spacing in years. Use 0.5 for semiannual payments.
        start : float, default=0.0
            Starting and ending times of the accrual interval in years.

        Returns
        -------
        float
            Fixed annual coupon rate making the two swap legs equal in present value.
        """
        t, dt = _schedule(maturity, interval, start)
        return float((self.discount(start)-self.discount(maturity))/(_product(dt, self.discount(t))))

    def swap_value(self, fixed_rate, maturity, interval=.5, *, start=0., notional=1., payer=True):
        """PV before or at swap start. Payer pays fixed and receives floating.

        Parameters
        ----------
        fixed_rate : float
            Annual rate on the fixed swap leg in decimal form.
        maturity : float
            Contract maturity in years from valuation.
        interval : float, default=0.5
            Accrual or coupon spacing in years. Use 0.5 for semiannual payments.
        start : float, default=0.0
            Starting and ending times of the accrual interval in years.
        notional : float, default=1.0
            Contract reference amount in currency units.
        payer : bool, default=True
            True for paying fixed and receiving floating. False reverses the value sign.

        Returns
        -------
        float
            Net value in notional currency from the selected payer or receiver perspective.
        """
        t, dt = _schedule(maturity, interval, start)
        if not np.isfinite([fixed_rate,notional]).all() or notional <= 0:
            raise ValueError("Invalid fixed rate or notional.")
        floating = self.discount(start)-self.discount(maturity)
        return float((1 if payer else -1)*notional*(floating-fixed_rate*(_product(dt, self.discount(t)))))

    def bond_cashflows(self, maturity, coupon_rate=0., *, face=100., interval=1.):
        """New issue, annual coupon rate, prorated last stub, no accrued interest.

        Parameters
        ----------
        maturity : float
            Contract maturity in years from valuation.
        coupon_rate : float, default=0.0
            Annual contractual coupon rate as a decimal fraction of principal.
        face : float, default=100.0
            Face amount repaid at maturity in instrument currency.
        interval : float, default=1.0
            Accrual or coupon spacing in years. Use 0.5 for semiannual payments.

        Returns
        -------
        pandas.DataFrame
            Payment times, year fractions, cash amounts, discount factors and present values.
            Summing pv gives the price.
        """
        t, dt = _schedule(maturity, interval)
        if not np.isfinite([face,coupon_rate]).all() or face <= 0:
            raise ValueError("Positive face and finite coupon required.")
        cash = face*coupon_rate*dt
        cash[-1] += face
        df = self.discount(t)
        return pd.DataFrame(dict(time=t, accrual=dt, cashflow=cash, discount=df, pv=cash*df))

    def bond_price(self, maturity, coupon_rate=0., **kwargs):
        """Discount principal and optional coupon payments using the curve and the supplied bond
        schedule conventions.

        Parameters
        ----------
        maturity : float
            Contract maturity in years from valuation.
        coupon_rate : float, default=0.0
            Annual contractual coupon rate as a decimal fraction of principal.
        **kwargs : dict
            Additional face amount and payment interval arguments passed to bond_cashflows.

        Returns
        -------
        float
            Present value of all scheduled coupons and principal in face-value currency.
        """
        return float(self.bond_cashflows(maturity, coupon_rate, **kwargs).pv.sum())

    def bond_metrics(self, maturity, coupon_rate=0., **kwargs):
        """Fisher–Weil duration and convexity under a parallel continuous rate shift.

        Parameters
        ----------
        maturity : float
            Contract maturity in years from valuation.
        coupon_rate : float, default=0.0
            Annual contractual coupon rate as a decimal fraction of principal.
        **kwargs : dict
            Additional face amount and payment interval arguments passed to bond_cashflows.

        Returns
        -------
        dict
            Price, continuous yield, duration and convexity. Duration measures first-order relative
            price sensitivity to yield.
        """
        f = self.bond_cashflows(maturity, coupon_rate, **kwargs)
        price = f.pv.sum()
        if price <= 0 or (f.cashflow < 0).any():
            raise ValueError("Yield and duration require nonnegative cash flows and positive price.")
        duration = _product(f.time, f.pv)/price
        def error(y):
            """Return the difference between the trial yield's present value and the target bond
            price.

            Parameters
            ----------
            y : float
                Trial yield used to reconcile the bond cash flows with its present value.
            """
            return _product(f.cashflow, np.exp(-y*f.time))-price
        rates = np.asarray(self.zero_rate(f.time))
        ytm = brentq(error, rates.min()-1/maturity, rates.max()+1/maturity)
        return dict(price=float(price), yield_continuous=float(ytm), duration=float(duration),
                    convexity=float(_product(f.time**2, f.pv)/price), dv01=float(duration*price*.0001))


def _schedule(end, interval, start=0.):
    """Generate payment dates between start and end at the stated year interval, including the final
    maturity.

    Parameters
    ----------
    end : float
        Starting and ending times of the accrual interval in years.
    interval : float
        Accrual or coupon spacing in years. Use 0.5 for semiannual payments.
    start : float, default=0.0
        Starting and ending times of the accrual interval in years.
    """
    if not np.isfinite([start,end,interval]).all() or not 0 <= start < end or interval <= 0:
        raise ValueError("Invalid payment schedule.")
    n = math.ceil((end-start)/interval-1e-12)
    dates = np.r_[start+np.arange(1,n)*interval, end]
    return dates, np.diff(np.r_[start,dates])


class Zero_Coupons:
    """Adapter for the original percent-quoted notebook. Prefer ZeroCurve for new code.

    Parameters
    ----------
    pas : float, default=0.5
        Grid spacing for interpolated maturities.
    """
    nelson_siegel = staticmethod(nelson_siegel)

    def __init__(self, pas=.5):
        """Set the legacy zero-coupon interpolation grid spacing in years.

        Parameters
        ----------
        pas : float, default=0.5
            Grid spacing for interpolated maturities.
        """
        if not np.isfinite(pas) or pas <= 0:
            raise ValueError("pas must be positive.")
        self.pas = pas

    @staticmethod
    def interpolation_loglin(t1, t2, r1, r2, t):
        """Interpolate the zero rate at t between two known nodes through log discount factors.

        Parameters
        ----------
        t1 : float
            Lower and upper bounding maturities respectively, in years.
        t2 : float
            Lower and upper bounding maturities respectively, in years.
        r1 : float
            Zero rates at the corresponding bounding maturities.
        r2 : float
            Zero rates at the corresponding bounding maturities.
        t : float or array-like
            Time to maturity in years from the valuation date.

        Returns
        -------
        float
            Interpolated rate after back-transforming the logarithm of one plus the rate.
        """
        if not t1 <= t <= t2 or t2 <= t1 or min(r1,r2) <= -1:
            raise ValueError("Invalid interpolation interval or rate.")
        return float(np.expm1(np.interp(t, [t1,t2], np.log1p([r1,r2]))))

    @staticmethod
    def objective_function_nelson_siegel(params, tau, rates):
        """Evaluate the Nelson–Siegel fitting loss for the observed maturities and zero rates.

        Parameters
        ----------
        params : array-like
            Nelson–Siegel level, slope, curvature and decay parameters.
        tau : float or array-like
            Time to maturity in years from the valuation date.
        rates : array-like
            Annual zero rates in decimal units at the specified maturities.

        Returns
        -------
        float
            Sum of squared rate errors across the supplied maturities.
        """
        return float(np.sum((nelson_siegel(tau, *params)-np.asarray(rates))**2))

    @staticmethod
    def encadrer_reel(nombre):
        """Locate the adjacent grid points surrounding the requested maturity.

        Parameters
        ----------
        nombre : float
            Value to bracket between adjacent grid nodes.

        Returns
        -------
        tuple
            Integer floor and ceiling, identical when the value is integral.
        """
        return math.floor(nombre), math.ceil(nombre)

    def interpoler_taux_by_loglin(self, maturites, taux_zc):
        """Build grid zero rates using log-linear discount interpolation between supplied maturities.

        Parameters
        ----------
        maturites : float or array-like
            Time to maturity in years from the valuation date.
        taux_zc : array-like
            Annual zero rates in decimal units at the specified maturities.

        Returns
        -------
        tuple
            Constructed time grid and fitted zero rates at those points.
        """
        c = ZeroCurve(maturites, np.asarray(taux_zc)/100, method="log_rate")
        grid = np.arange(c.times[0], c.times[-1], self.pas)
        t = np.r_[grid[grid < c.times[-1]-1e-12], c.times[-1]]
        return t, c.zero_rate(t)

    def interpoler_taux_by_nelson_siegel(self, maturites, taux_zc):
        """Fit a Nelson–Siegel term structure and evaluate its annual rates on the requested grid.

        Parameters
        ----------
        maturites : float or array-like
            Time to maturity in years from the valuation date.
        taux_zc : array-like
            Annual zero rates in decimal units at the specified maturities.

        Returns
        -------
        tuple
            Constructed time grid and fitted zero rates at those points.
        """
        c = ZeroCurve(maturites, taux_zc, method="nelson_siegel")
        t = np.linspace(c.times[0], c.times[-1], 100)
        return t, c.zero_rate(t)

    @staticmethod
    def _curve(rates, factors=None):
        """Construct a ZeroCurve from legacy rate or discount-factor tables.

        Parameters
        ----------
        rates : array-like
            Annual zero rates in decimal units at the specified maturities.
        factors : array-like, optional
            Present values of a unit payment at each maturity.
        """
        if isinstance(rates, ZeroCurve):
            return rates
        if isinstance(rates, pd.DataFrame):
            times = rates["Maturity"]
            rates = rates["Rate"]
        else:
            times = np.arange(1, len(rates)+1)
        if factors is not None:
            return ZeroCurve.from_discounts(times, factors)
        return ZeroCurve(times, np.asarray(rates)/100)

    def pricer_obligation_flexible(self, coupon, principal, amplitude_echeances, maturite, taux_zero_coupons):
        """Price coupon and principal payments on the given zero curve at the requested payment
        interval and maturity.

        Parameters
        ----------
        coupon : float
            Cash coupon per payment date in the same currency as principal. The adapter divides it
            by principal times the accrual fraction.
        principal : float
            Face amount repaid at maturity in instrument currency.
        amplitude_echeances : float
            Accrual or coupon spacing in years. Use 0.5 for semiannual payments.
        maturite : float
            Contract maturity in years from valuation.
        taux_zero_coupons : array-like
            Annual zero rates in decimal units at the specified maturities.

        Returns
        -------
        float
            Present value of all scheduled coupons and principal in face-value currency.
        """
        curve = self._curve(taux_zero_coupons)
        if principal <= 0 or amplitude_echeances <= 0:
            raise ValueError("Positive principal and payment interval required.")
        return curve.bond_price(maturite, coupon/(principal*amplitude_echeances),
                                face=principal, interval=amplitude_echeances)

    def calculate_fixed_swap_rate_flexible(self, tx_zero_coupon, discount_factors, delta, maturities):
        """Compute the fixed par swap rate from the supplied accrual interval and maturity discount
        factors.

        Parameters
        ----------
        tx_zero_coupon : array-like
            Annual zero rates in decimal units at the specified maturities.
        discount_factors : array-like
            Present values of a unit payment at each maturity.
        delta : float
            Accrual or coupon spacing in years. Use 0.5 for semiannual payments.
        maturities : float
            Time to the final swap payment in years.

        Returns
        -------
        float
            Annualized decimal rate implied by the supplied term structure.
        """
        return self._curve(tx_zero_coupon, discount_factors).swap_rate(maturities, delta)

    swap_rate_flexible = calculate_fixed_swap_rate_flexible

    def calculate_FRA(self, tx_zero_coupon, discount_factors, T, delta, t=0):
        """Compute a forward rate over the indicated accrual period from zero-coupon discount
        factors.

        Parameters
        ----------
        tx_zero_coupon : array-like
            Annual zero rates in decimal units at the specified maturities.
        discount_factors : array-like
            Present values of a unit payment at each maturity.
        T : float
            Contract start in years measured from the same origin as t.
        delta : float
            Accrual or coupon spacing in years. Use 0.5 for semiannual payments.
        t : float, default=0
            Current valuation time on the contract time axis.

        Returns
        -------
        float
            Annualized decimal rate implied by the supplied term structure.
        """
        return self._curve(tx_zero_coupon, discount_factors).forward_rate(T-t, T+delta-t)
