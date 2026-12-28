"""Option quote diagnostics and interpolation of total implied variance."""
import numpy as np
import pandas as pd

from ..yahoo import option_chain
from .vanilla import black_scholes, greeks, implied_volatility


def _candidates(row, price):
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
    """Keep all rows. Prefer valid two-sided mids and then last trades, tightest spread first."""
    if not isinstance(data, pd.DataFrame) or not {"S","K","T"}.issubset(data) or not data.columns.is_unique:
        raise ValueError("Option table requires unique columns including S, K, T.")
    if price not in ("mid","last","auto") or not np.isfinite([r,q]).all():
        raise ValueError("Invalid price source or rates.")
    result = data.copy()
    fields = ["S","K","T","C","P","callBid","callAsk","putBid","putAsk","C bid-ask","P bid-ask"]
    numeric = data[[c for c in fields if c in data]].apply(pd.to_numeric, errors="coerce").astype(float)
    records = []
    for row in numeric.to_dict("records"):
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
    """Piecewise interpolation in log strike and linear interpolation of variance × T."""
    def __init__(self, data):
        z = data[["K","T","IV"]].astype(float)
        z = z[np.isfinite(z).all(axis=1) & (z > 0).all(axis=1)]
        if z.empty or z.duplicated(["K","T"]).any():
            raise ValueError("Provide valid, unique strike/maturity pairs for one underlying.")
        self.data = z.sort_values(["T","K"])
        self.times = self.data["T"].unique()

    def volatility(self, K, T, *, extrapolate=False):
        if not np.isfinite([K,T]).all() or min(K,T) <= 0:
            raise ValueError("Strike and time must be positive and finite.")
        if not extrapolate and not self.times[0] <= T <= self.times[-1]:
            raise ValueError("Maturity outside quoted maturities.")
        j = min(np.searchsorted(self.times, T), len(self.times)-1)
        i = j if T >= self.times[j] else max(j-1, 0)
        def variance(t):
            z = self.data[self.data["T"] == t]
            if not extrapolate and not z.K.min() <= K <= z.K.max():
                raise ValueError("Strike outside one of the bracketing smiles.")
            return np.interp(np.log(K), np.log(z.K), z.IV**2*t)
        a, b = self.times[i], self.times[j]
        if a == b:
            return float(np.sqrt(variance(a)/a))
        return float(np.sqrt(np.interp(T, [a,b], [variance(a), variance(b)])/T))

    def price(self, S, K, T, r, option_type="call", q=0., *, extrapolate=False):
        vol = self.volatility(K, T, extrapolate=extrapolate)
        return black_scholes(S, K, T, r, vol, option_type, q), vol


class Pricing:
    """Option notebook interface. Construct with data or explicitly call get_data."""
    black_scholes = staticmethod(black_scholes)
    implied_volatility = staticmethod(implied_volatility)

    def __init__(self, ticker=None, *, data=None):
        self.ticker = ticker
        self.data = None if data is None else data.copy()
        self.price = None
        if data is not None and "S" in data and data.S.nunique() == 1:
            self.price = float(data.S.dropna().iloc[0])

    def get_data(self, ticker_symbol=None, **options):
        ticker = ticker_symbol or self.ticker
        if not ticker:
            raise ValueError("Provide a ticker.")
        self.data = option_chain(ticker, **options)
        self.ticker, self.price = ticker, float(self.data.S.iloc[0])
        return self.data

    def compute_iv(self, r=.03, q=0., *, price="auto"):
        if self.data is None:
            self.get_data()
        self.data = compute_iv(self.data, r, q, price=price)
        return self.data

    def price_option_by_interpolation(self, K_target, T_target, S=None, r=.03, option_type="call",
                                      q=0., *, extrapolate=False):
        if self.data is None or "IV" not in self.data:
            self.compute_iv(r, q)
        spot = self.price if S is None else S
        if spot is None:
            raise ValueError("Provide a spot to reprice the option.")
        return VolatilitySurface(self.data).price(spot, K_target, T_target, r, option_type, q,
                                                   extrapolate=extrapolate)

    @staticmethod
    def compute_greeks(K, T, S, sigma, r=.03, option_type="call", q=0.):
        return greeks(S, K, T, r, sigma, option_type, q)

    def delta_greek(self, *args, **kwargs):
        return self.compute_greeks(*args, **kwargs)["delta"]

    def gamma_greek(self, *args, **kwargs):
        return self.compute_greeks(*args, **kwargs)["gamma"]

    def theta_greek(self, *args, **kwargs):
        return self.compute_greeks(*args, **kwargs)["theta"]

    def vega_greek(self, *args, **kwargs):
        return self.compute_greeks(*args, **kwargs)["vega"]

    def rho_greek(self, *args, **kwargs):
        return self.compute_greeks(*args, **kwargs)["rho"]

    def calculate_greeks(self, r=.03, option_type=None, q=0.):
        """Use the selected side for each quote, unless explicitly overridden."""
        if self.data is None or "IV" not in self.data:
            self.compute_iv(r, q)
        z = self.data
        cols = ["Price","Delta","Gamma","Vega","Theta","Rho"]
        values = np.full((len(z),len(cols)), np.nan)
        numeric = z[["S","K","T","IV"]].apply(pd.to_numeric,errors="coerce").astype(float)
        sides = z["option_type"].to_numpy() if "option_type" in z else ["call"]*len(z)
        for i,(S,K,T,vol) in enumerate(numeric.to_numpy()):
            if not np.isfinite([S,K,T,vol]).all() or min(S,K,T,vol) <= 0:
                continue
            g = greeks(S, K, T, r, vol, option_type or sides[i], q)
            values[i] = [g[c.lower()] for c in cols]
        z[cols] = values
        return z
