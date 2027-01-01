"""Option quote diagnostics and interpolation of total implied variance."""
from ..progress import track
import numpy as np
import pandas as pd

from ..yahoo import option_chain
from .vanilla import black_scholes, greeks, implied_volatility


def _candidates(row, price):
    """Yield usable quote candidates in the requested price-source order for implied-volatility
    inversion.

    Parameters
    ----------
    row : mapping
        One option quote containing the available call and put premium fields.
    price : str
        Quote policy. Use mid for valid bid/ask midpoints, last for last trades or auto for
        fallback.
    """
    for side, code in (("call","C"), ("put","P")):
        bid, ask = row.get(side+"Bid", np.nan), row.get(side+"Ask", np.nan)
        if price != "last" and np.isfinite([bid,ask]).all() and 0 < bid <= ask:
            yield (0, ask-bid, side, (bid+ask)/2, "mid")
        last = row.get(code, np.nan)
        if price != "mid" and np.isfinite(last) and last > 0:
            spread = row.get(code+" bid-ask", np.nan)
            if np.isfinite([bid,ask]).all() and 0 < bid <= ask:
                spread = ask-bid
            yield (1, spread if np.isfinite(spread) and spread >= 0 else np.inf, side, last, "last")


def compute_iv(data, r=.03, q=0., *, price="auto"):
    """Keep all rows. Prefer valid two-sided mids and then last trades, tightest spread first.

    Parameters
    ----------
    data : pandas.DataFrame
        Option chain with spot S, strike K and expiry T in years, plus quoted premiums or implied
        volatility.
    r : float or array-like, default=0.03
        Continuously compounded annual risk-free rate as a decimal.
    q : float or array-like, default=0.0
        Continuous annual dividend yield as a decimal.
    price : str, default='auto'
        Quote policy. Use mid for valid bid/ask midpoints, last for last trades or auto for
        fallback.

    Returns
    -------
    pandas.DataFrame
        Input quotations with implied annual volatility, chosen option side and inversion status.
        Check iv_status before retaining a quote.
    """
    if not isinstance(data, pd.DataFrame) or not {"S","K","T"}.issubset(data) or not data.columns.is_unique:
        raise ValueError("Option table requires unique columns including S, K, T.")
    if price not in ("mid","last","auto") or not np.isfinite([r,q]).all():
        raise ValueError("Invalid price source or rates.")
    result = data.copy()
    fields = ["S","K","T","C","P","callBid","callAsk","putBid","putAsk","C bid-ask","P bid-ask"]
    numeric = data[[c for c in fields if c in data]].apply(pd.to_numeric, errors="coerce").astype(float)
    records = []
    for row in track(numeric.to_dict("records"), "Volatilités implicites"):
        S, K, T = row["S"], row["K"], row["T"]
        status = "no_quote"
        if not np.isfinite([S,K,T]).all() or min(S,K) <= 0:
            status = "invalid_contract"
        elif T <= 0:
            status = "expired" if T < 0 else "zero_time"
        else:
            for _, _, kind, quote, source in sorted(_candidates(row, price)):
                try:
                    iv = implied_volatility(quote, S, K, T, r, kind, q)
                except ValueError:
                    if status != "at_bound":
                        status = "out_of_bounds"
                    continue
                status = "ok" if iv > 0 else "at_bound"
                selected = (iv,kind,quote,source,status)
                if iv > 0:
                    break
        if status in ("ok","at_bound"):
            records.append(selected)
        else:
            records.append((np.nan, None, np.nan, None, status))
    columns = ["IV","option_type","market_price","quote_source","iv_status"]
    result[columns] = pd.DataFrame(records, columns=columns, index=data.index)
    return result


class VolatilitySurface:
    """Piecewise interpolation in log strike and linear interpolation of variance × T.

    Parameters
    ----------
    data : pandas.DataFrame
        Option chain with spot S, strike K and expiry T in years, plus quoted premiums or implied
        volatility.
    """
    def __init__(self, data):
        """Build a strike and maturity interpolation surface from the supplied valid option
        observations.

        Parameters
        ----------
        data : pandas.DataFrame
            Option chain with spot S, strike K and expiry T in years, plus quoted premiums or
            implied volatility.
        """
        z = data[["K","T","IV"]].astype(float)
        z = z[np.isfinite(z).all(axis=1) & (z > 0).all(axis=1)]
        if z.empty or z.duplicated(["K","T"]).any():
            raise ValueError("Provide valid, unique strike/maturity pairs for one underlying.")
        self.data = z.sort_values(["T","K"])
        self.times = self.data["T"].unique()

    def volatility(self, K, T, *, extrapolate=False):
        """Interpolate implied volatility at strike K and expiry T in years using total variance
        across maturities. Extrapolation requires explicit opt-in.

        Parameters
        ----------
        K : float or array-like
            Exercise price per unit of the underlying.
        T : float or array-like
            Remaining time to expiry in years. A quarter year is 0.25.
        extrapolate : bool, default=False
            Allow evaluation beyond the observed quote or maturity range.

        Returns
        -------
        float
            Implied annual volatility as a decimal at the requested strike and expiry.
        """
        if not np.isfinite([K,T]).all() or min(K,T) <= 0:
            raise ValueError("Strike and time must be positive and finite.")
        if not extrapolate and not self.times[0] <= T <= self.times[-1]:
            raise ValueError("Maturity outside quoted maturities.")
        j = min(np.searchsorted(self.times, T), len(self.times)-1)
        i = j if T >= self.times[j] else max(j-1, 0)
        def variance(t):
            """Compute total variance at one quoted maturity for the requested strike.

            Parameters
            ----------
            t : float or array-like
                Time to maturity in years from the valuation date.
            """
            z = self.data[self.data["T"] == t]
            if not extrapolate and not z.K.min() <= K <= z.K.max():
                raise ValueError("Strike outside one of the bracketing smiles.")
            return np.interp(np.log(K), np.log(z.K), z.IV**2*t)
        a, b = self.times[i], self.times[j]
        if a == b:
            return float(np.sqrt(variance(a)/a))
        return float(np.sqrt(np.interp(T, [a,b], [variance(a), variance(b)])/T))

    def price(self, S, K, T, r, option_type="call", q=0., *, extrapolate=False):
        """Price a European call or put using interpolated volatility, spot S, annual rate r and
        continuous dividend yield q.

        Parameters
        ----------
        S : float or array-like
            Spot price of one underlying unit, in the same currency as the strike.
        K : float or array-like
            Exercise price per unit of the underlying.
        T : float or array-like
            Remaining time to expiry in years. A quarter year is 0.25.
        r : float or array-like
            Continuously compounded annual risk-free rate as a decimal.
        option_type : str, default='call'
            Exercise direction, call for upside or put for downside.
        q : float or array-like, default=0.0
            Continuous annual dividend yield as a decimal.
        extrapolate : bool, default=False
            Allow evaluation beyond the observed quote or maturity range.

        Returns
        -------
        tuple
            European option premium per unit followed by the interpolated annual volatility used in
            pricing.
        """
        vol = self.volatility(K, T, extrapolate=extrapolate)
        return black_scholes(S, K, T, r, vol, option_type, q), vol


class Pricing:
    """Option notebook interface. Construct with data or explicitly call get_data.

    Parameters
    ----------
    ticker : str, optional
        Market symbol of the underlying asset.
    data : pandas.DataFrame, optional
        Option chain with spot S, strike K and expiry T in years, plus quoted premiums or implied
        volatility.
    """
    black_scholes = staticmethod(black_scholes)
    implied_volatility = staticmethod(implied_volatility)

    def __init__(self, ticker=None, *, data=None):
        """Retain the optional ticker or a local option chain for later calibration, pricing and
        sensitivity calculations.

        Parameters
        ----------
        ticker : str, optional
            Market symbol of the underlying asset.
        data : pandas.DataFrame, optional
            Option chain with spot S, strike K and expiry T in years, plus quoted premiums or
            implied volatility.
        """
        self.ticker = ticker
        self.data = None if data is None else data.copy()
        self.price = None
        if data is not None and "S" in data and data.S.nunique() == 1:
            self.price = float(data.S.dropna().iloc[0])

    def get_data(self, ticker_symbol=None, **options):
        """Retrieve an option chain for the selected symbol with caller-provided filtering options.

        Parameters
        ----------
        ticker_symbol : str, optional
            Market symbol of the underlying asset.
        **options : dict
            Additional quote retrieval settings forwarded to the chain provider.

        Returns
        -------
        pandas.DataFrame
            Retrieved quotes, also retained as the working option chain.
        """
        ticker = ticker_symbol or self.ticker
        if not ticker:
            raise ValueError("Provide a ticker.")
        self.data = option_chain(ticker, **options)
        self.ticker, self.price = ticker, float(self.data.S.iloc[0])
        return self.data

    def compute_iv(self, r=.03, q=0., *, price="auto"):
        """Invert eligible option quotes using annual continuously compounded rates and the chosen
        quote source.

        Parameters
        ----------
        r : float or array-like, default=0.03
            Continuously compounded annual risk-free rate as a decimal.
        q : float or array-like, default=0.0
            Continuous annual dividend yield as a decimal.
        price : str, default='auto'
            Quote policy. Use mid for valid bid/ask midpoints, last for last trades or auto for
            fallback.

        Returns
        -------
        pandas.DataFrame
            Input quotations with implied annual volatility, chosen option side and inversion
            status. Check iv_status before retaining a quote.
        """
        if self.data is None:
            self.get_data()
        self.data = compute_iv(self.data, r, q, price=price)
        return self.data

    def price_option_by_interpolation(self, K_target, T_target, S=None, r=.03, option_type="call",
                                      q=0., *, extrapolate=False):
        """Estimate an option price at a target strike and year fraction from the chain's calibrated
        volatility surface.

        Parameters
        ----------
        K_target : float or array-like
            Exercise price per unit of the underlying.
        T_target : float or array-like
            Remaining time to expiry in years. A quarter year is 0.25.
        S : float or array-like, optional
            Spot price of one underlying unit, in the same currency as the strike.
        r : float or array-like, default=0.03
            Continuously compounded annual risk-free rate as a decimal.
        option_type : str, default='call'
            Exercise direction, call for upside or put for downside.
        q : float or array-like, default=0.0
            Continuous annual dividend yield as a decimal.
        extrapolate : bool, default=False
            Allow evaluation beyond the observed quote or maturity range.

        Returns
        -------
        tuple
            European option premium per unit followed by the interpolated annual volatility used in
            pricing.
        """
        if self.data is None or "IV" not in self.data:
            self.compute_iv(r, q)
        spot = self.price if S is None else S
        if spot is None:
            raise ValueError("Provide a spot to reprice the option.")
        return VolatilitySurface(self.data).price(spot, K_target, T_target, r, option_type, q,
                                                   extrapolate=extrapolate)

    @staticmethod
    def compute_greeks(K, T, S, sigma, r=.03, option_type="call", q=0.):
        """Compute Black–Scholes sensitivities using annual rates and volatility expressed as
        decimals.

        Parameters
        ----------
        K : float or array-like
            Exercise price per unit of the underlying.
        T : float or array-like
            Remaining time to expiry in years. A quarter year is 0.25.
        S : float or array-like
            Spot price of one underlying unit, in the same currency as the strike.
        sigma : float or array-like
            Annualized volatility in decimals. A value of 0.20 denotes 20% per square root year.
        r : float or array-like, default=0.03
            Continuously compounded annual risk-free rate as a decimal.
        option_type : str, default='call'
            Exercise direction, call for upside or put for downside.
        q : float or array-like, default=0.0
            Continuous annual dividend yield as a decimal.

        Returns
        -------
        dict
            Price and sensitivities with annual theta and derivatives per unit change in volatility
            and rate.
        """
        return greeks(S, K, T, r, sigma, option_type, q)

    def delta_greek(self, *args, **kwargs):
        """Return the first spot derivative for the supplied option parameters.

        Parameters
        ----------
        *args : sequence
            Positional inputs to compute_greeks in order K, T, S, sigma, r, option_type and q.
        **kwargs : dict
            Named inputs to compute_greeks using annual rates and volatility in decimals.

        Returns
        -------
        float or array-like
            Price change per unit change in spot to first order.
        """
        return self.compute_greeks(*args, **kwargs)["delta"]

    def gamma_greek(self, *args, **kwargs):
        """Return the second spot derivative for the supplied option parameters.

        Parameters
        ----------
        *args : sequence
            Positional inputs to compute_greeks in order K, T, S, sigma, r, option_type and q.
        **kwargs : dict
            Named inputs to compute_greeks using annual rates and volatility in decimals.

        Returns
        -------
        float or array-like
            Change in delta per unit change in spot.
        """
        return self.compute_greeks(*args, **kwargs)["gamma"]

    def theta_greek(self, *args, **kwargs):
        """Return the option's calendar-time sensitivity under the convention of compute_greeks.

        Parameters
        ----------
        *args : sequence
            Positional inputs to compute_greeks in order K, T, S, sigma, r, option_type and q.
        **kwargs : dict
            Named inputs to compute_greeks using annual rates and volatility in decimals.

        Returns
        -------
        float or array-like
            First-order price change per elapsed year with other inputs held fixed.
        """
        return self.compute_greeks(*args, **kwargs)["theta"]

    def vega_greek(self, *args, **kwargs):
        """Return the volatility sensitivity using the scale of compute_greeks.

        Parameters
        ----------
        *args : sequence
            Positional inputs to compute_greeks in order K, T, S, sigma, r, option_type and q.
        **kwargs : dict
            Named inputs to compute_greeks using annual rates and volatility in decimals.

        Returns
        -------
        float or array-like
            Price derivative per unit volatility. Multiply by 0.01 for a one percentage point
            change.
        """
        return self.compute_greeks(*args, **kwargs)["vega"]

    def rho_greek(self, *args, **kwargs):
        """Return the interest-rate sensitivity using the scale of compute_greeks.

        Parameters
        ----------
        *args : sequence
            Positional inputs to compute_greeks in order K, T, S, sigma, r, option_type and q.
        **kwargs : dict
            Named inputs to compute_greeks using annual rates and volatility in decimals.

        Returns
        -------
        float or array-like
            Price derivative per unit rate. Multiply by 0.0001 for a one basis point change.
        """
        return self.compute_greeks(*args, **kwargs)["rho"]

    def calculate_greeks(self, r=.03, option_type=None, q=0.):
        """Use the selected side for each quote, unless explicitly overridden.

        Parameters
        ----------
        r : float or array-like, default=0.03
            Continuously compounded annual risk-free rate as a decimal.
        option_type : str, optional
            Exercise direction, call for upside or put for downside.
        q : float or array-like, default=0.0
            Continuous annual dividend yield as a decimal.

        Returns
        -------
        pandas.DataFrame
            Option-level prices and sensitivities using the specified or inferred option side.
        """
        if self.data is None or "IV" not in self.data:
            self.compute_iv(r, q)
        z = self.data
        cols = ["Price","Delta","Gamma","Vega","Theta","Rho"]
        values = np.full((len(z),len(cols)), np.nan)
        numeric = z[["S","K","T","IV"]].apply(pd.to_numeric,errors="coerce").astype(float)
        sides = z["option_type"].to_numpy() if "option_type" in z else ["call"]*len(z)
        for i,(S,K,T,vol) in enumerate(track(numeric.to_numpy(), "Sensibilités")):
            if not np.isfinite([S,K,T,vol]).all() or min(S,K,T,vol) <= 0:
                continue
            g = greeks(S, K, T, r, vol, option_type or sides[i], q)
            values[i] = [g[c.lower()] for c in cols]
        z[cols] = values
        return z
