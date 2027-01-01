"""Optional data adapter. Importing Polystat never connects to a data provider."""
from .progress import track
import numpy as np
import pandas as pd


def _provider():
    """Import the optional market-data provider lazily and report how to install it if unavailable."""
    try:
        import yfinance
    except ImportError as exc:
        raise ImportError("Install polystat[yahoo] to use Yahoo Finance.") from exc
    return yfinance


def _tickers(symbols):
    """Normalize a symbol or iterable of symbols into a validated list of market identifiers.

    Parameters
    ----------
    symbols : sequence
        Asset tickers requested from the market provider.
    """
    names = [symbols] if isinstance(symbols, str) else list(symbols)
    names = [s.strip().upper() for s in names]
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Provide unique nonempty tickers.")
    return names


def download_prices(symbols, start, end=None, *, adjusted=True):
    """Yahoo closing prices in the requested order. End date is exclusive.

    Parameters
    ----------
    symbols : sequence
        Asset tickers requested from the market provider.
    start : date-like
        Beginning and end of the price request respectively.
    end : date-like, optional
        Beginning and end of the price request respectively.
    adjusted : bool, default=True
        Adjust price history for corporate actions when supported by the provider.

    Returns
    -------
    pandas.DataFrame
        Dated market prices with a column for each requested instrument.
    """
    names = _tickers(symbols)
    df = _provider().download(names, start=start, end=end, progress=False, auto_adjust=adjusted,
                              group_by="column", threads=False, multi_level_index=True)
    if df is None or df.empty:
        raise ValueError("No price history returned.")
    if isinstance(df.columns, pd.MultiIndex):
        level = next((i for i in (0,1) if "Close" in df.columns.get_level_values(i)), None)
        if level is None:
            raise ValueError("Missing Close field.")
        prices = df.xs("Close", level=level, axis=1)
    else:
        if len(names) != 1 or "Close" not in df:
            raise ValueError("Unexpected pricing data format.")
        prices = df[["Close"]].rename(columns={"Close":names[0]})
    prices = prices.reindex(columns=names).sort_index()
    missing = list(prices.columns[prices.isna().all()])
    if missing:
        raise ValueError(f"No data for {missing}")
    return prices


def option_chain(ticker, *, expiries=None, max_expiries=None, day_count=365.25):
    """Fetch a current snapshot with raw bids, asks, last prices and volumes.

    Parameters
    ----------
    ticker : str
        Underlying symbol for the option chain.
    expiries : sequence, optional
        Specific expiration dates to retrieve.
    max_expiries : int, optional
        Cap on the number of option maturities requested.
    day_count : float, default=365.25
        Days per year used to convert days to expiry into a year fraction.

    Returns
    -------
    pandas.DataFrame
        Observed option quotations for the selected expirations and underlying symbol.
    """
    if not np.isfinite(day_count) or day_count <= 0:
        raise ValueError("day_count must be positive.")
    if max_expiries is not None and (not isinstance(max_expiries, int) or max_expiries < 1):
        raise ValueError("max_expiries must be a positive integer.")
    obj = _provider().Ticker(ticker)
    history = obj.history(period="5d", auto_adjust=False)
    if history is None or "Close" not in history or history.Close.dropna().empty:
        raise ValueError("Spot unavailable.")
    spot = float(history.Close.dropna().iloc[-1])
    today = pd.Timestamp.now(tz=history.index.tz or "UTC").date()
    dates = list(obj.options) if expiries is None else ([expiries] if isinstance(expiries,str) else list(expiries))
    frames = []
    for expiry in track(dates[:max_expiries], "Échéances"):
        pair = obj.option_chain(expiry)
        sides = []
        for table, prefix, side in [(pair.calls,"C","call"), (pair.puts,"P","put")]:
            fields = {"strike":"K", "lastPrice":prefix, "volume":prefix+"-volume",
                      "bid":side+"Bid", "ask":side+"Ask"}
            table = pd.DataFrame(table).reindex(columns=list(fields)).rename(columns=fields)
            table[prefix+" bid-ask"] = table[side+"Ask"]-table[side+"Bid"]
            sides.append(table)
        joined = sides[0].merge(sides[1], how="outer", on="K", validate="one_to_one")
        if not joined.empty:
            joined["Maturity"] = expiry
            joined["T"] = (pd.Timestamp(expiry).date()-today).days/day_count
            joined["S"] = spot
            frames.append(joined)
    if not frames:
        raise ValueError("No option quotes returned.")
    result = pd.concat(frames, ignore_index=True)
    result.attrs.update(ticker=ticker, as_of=str(today), spot_date=str(history.Close.dropna().index[-1]))
    return result
