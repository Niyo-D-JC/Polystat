"""Read-only public market data. No order placement or account access."""
from dataclasses import dataclass, replace
import json
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
from websockets.sync.client import connect

from .analysis import MarketAnalysis, OHLC, _bars, analyze_market, market_indicators

INTERVALS = {1:"1min", 5:"5min", 15:"15min", 30:"30min", 60:"1h", 240:"4h", 1440:"1day"}


class MarketDataError(RuntimeError):
    """Feed unavailable or unusable. Never silently substitute synthetic data."""


@dataclass
class MarketSnapshot:
    """Bundle the latest market observations, source metadata and quotation status for one
    instrument.

    Attributes
    ----------
    analysis : MarketAnalysis
        Daily indicators, forecasts and out-of-sample diagnostics for one instrument.
    chart : pandas.DataFrame
        Display bars at the selected interval, separate from the daily estimation history.
    provider : str
        External quote source, kraken or twelve. Fetching requires network access.
    interval : int
        Chart interval in minutes, one of 1, 5, 15, 30, 60, 240 or 1440. Estimation uses daily
        closes.
    received : pandas.Timestamp
        Local receipt timestamp of the most recent quote.
    status : str
        Data freshness or connection information to display.
    """
    analysis: MarketAnalysis
    chart: pd.DataFrame
    provider: str
    interval: int
    received: pd.Timestamp
    status: str

    @property
    def symbol(self):
        """Return the instrument identifier attached to the current snapshot.

        Returns
        -------
        str
            Symbol of the associated daily analysis.
        """
        return self.analysis.symbol


def _now():
    """Return the current UTC time for provider response and staleness tracking."""
    return pd.Timestamp.now(tz="UTC")


def _request(url, params, headers=None):
    """Request a provider payload with explicit query parameters and optional HTTP headers, reporting
    transport or response failures.

    Parameters
    ----------
    url : str
        Provider endpoint to contact.
    params : mapping
        Query parameters sent with the request.
    headers : mapping, optional
        HTTP request headers.
    """
    request = Request(url+"?"+urlencode(params), headers=headers or {})
    try:
        with urlopen(request, timeout=12) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise MarketDataError(f"Flux indisponible (HTTP {exc.code}). Vérifier les droits et quotas.") from None
    except (URLError, OSError, ValueError):
        raise MarketDataError("Flux indisponible ou réponse illisible.") from None
    if not isinstance(result, dict):
        raise MarketDataError("Réponse inattendue du fournisseur.")
    return result


def _kraken(symbol, interval):
    """Retrieve and normalize Kraken candlesticks for a symbol at the requested bar interval.

    Parameters
    ----------
    symbol : str
        Instrument identifier used for the series and display labels.
    interval : int
        Chart interval in minutes, one of 1, 5, 15, 30, 60, 240 or 1440. Estimation uses daily
        closes.
    """
    if not re.fullmatch(r"[A-Z0-9]+/[A-Z0-9]+", symbol):
        raise ValueError("Paire Kraken attendue, par exemple BTC/USD.")
    pair = symbol.replace("BTC", "XBT").replace("/", "")
    response = _request("https://api.kraken.com/0/public/OHLC", {"pair":pair, "interval":interval})
    if response.get("error"):
        raise MarketDataError("Requête Kraken refusée. Vérifier la paire et le quota.")
    try:
        rows, = (v for k,v in response["result"].items() if k != "last")
        raw = pd.DataFrame(rows, columns=["date", *OHLC, "vwap", "volume", "count"])
        raw["date"] = pd.to_datetime(raw.date, unit="s", utc=True)
        return _bars(raw, daily=False)
    except (TypeError, KeyError, ValueError, AttributeError):
        raise MarketDataError("Bougies Kraken manquantes ou invalides.") from None


def _twelve(symbol, interval, api_key):
    """Fetch Twelve Data bars using the caller's API key and convert them to a market snapshot.

    Parameters
    ----------
    symbol : str
        Instrument identifier used for the series and display labels.
    interval : int
        Chart interval in minutes, one of 1, 5, 15, 30, 60, 240 or 1440. Estimation uses daily
        closes.
    api_key : str
        Provider credential, supplied privately when required.
    """
    key = api_key or os.getenv("TWELVE_DATA_API_KEY")
    if not key:
        raise MarketDataError("Définir TWELVE_DATA_API_KEY pour Twelve Data.")
    response = _request("https://api.twelvedata.com/time_series",
                        {"symbol":symbol, "interval":INTERVALS[interval], "outputsize":500,
                         "order":"asc", "timezone":"UTC", "adjust":"splits"},
                        {"Authorization":"apikey "+key})
    if response.get("status") == "error":
        raise MarketDataError(f"Twelve Data a refusé la requête ({response.get('code')}). Vérifier symbole, droits et quota.")
    try:
        raw = pd.DataFrame(response["values"]).rename(columns={"datetime":"date"})
        if interval == 1440:
            # Daily labels are local session dates, even when UTC was requested.
            meta = response["meta"]
            defaults = {"Physical Currency":"Australia/Sydney", "Digital Currency":"UTC"}
            zone = ZoneInfo(meta.get("exchange_timezone") or defaults[meta["type"]])
            raw["date"] = pd.to_datetime(raw.date).dt.tz_localize(zone)
        else:
            raw["date"] = pd.to_datetime(raw.date, utc=True)
        if "volume" in raw and raw.volume.isna().all():
            raw = raw.drop(columns="volume")
        bars = _bars(raw.sort_values("date"), daily=False)
        bars.attrs["asset_type"] = response.get("meta", {}).get("type")
        return bars
    except (TypeError, ValueError, KeyError, AttributeError, ZoneInfoNotFoundError):
        raise MarketDataError("Bougies ou fuseau Twelve Data invalides.") from None


def fetch_market(symbol="BTC/USD", *, provider="kraken", interval=15, api_key=None):
    """Fetch a chart and separately model only confirmed daily closes.

    Parameters
    ----------
    symbol : str, default='BTC/USD'
        Instrument identifier used for the series and display labels.
    provider : str, default='kraken'
        External quote source, kraken or twelve. Fetching requires network access.
    interval : int, default=15
        Chart interval in minutes, one of 1, 5, 15, 30, 60, 240 or 1440. Estimation uses daily
        closes.
    api_key : str, optional
        Provider credential, supplied privately when required.

    Returns
    -------
    MarketSnapshot
        Latest display bars and separately computed analysis of confirmed daily closes.
    """
    symbol = symbol.strip().upper()
    if interval not in INTERVALS or not symbol or len(symbol) > 60:
        raise ValueError("Symbole ou intervalle invalide.")
    if provider == "kraken":
        daily = _kraken(symbol, 1440)
        if daily.index[-1].normalize() != _now().normalize():
            raise MarketDataError("Dernière bougie Kraken périmée ou horloge incorrecte.")
        closed = daily.iloc[:-1]  # Kraken always includes an unfinished candle.
        chart = daily if interval == 1440 else _kraken(symbol, interval)
        if _now() - chart.index[-1] > pd.Timedelta(minutes=interval, seconds=90):
            raise MarketDataError("Graphique intrajournalier Kraken périmé.")
        calendar, status = "24/7", "Kraken · instantané REST"
    elif provider == "twelve":
        daily = _twelve(symbol, 1440, api_key)
        now = _now()
        # A local calendar day may already be tomorrow in Sydney while today's
        # FX bar still changes. Require both the UTC and local dates to pass.
        cutoff = min(now.date(), now.tz_convert(daily.index.tz).date())
        closed = daily[daily.index.date < cutoff]
        chart = daily if interval == 1440 else _twelve(symbol, interval, api_key)
        calendar = "24/7" if daily.attrs.get("asset_type") == "Digital Currency" else "sessions"
        status = "Twelve Data · délai possible selon le contrat et les horaires de marché"
        if now - chart.index[-1] > pd.Timedelta(minutes=2*interval+2):
            status += " · dernière bougie ancienne ou marché fermé"
    else:
        raise ValueError("Fournisseur inconnu. Choisir kraken ou twelve.")
    if len(chart) < 2:
        raise MarketDataError("Au moins deux bougies sont nécessaires au graphique.")
    analysis = analyze_market(closed, symbol, calendar=calendar)
    return MarketSnapshot(analysis, market_indicators(chart), provider, interval, _now(), status)


def _merge(snapshot, candle):
    """Kraken sends cumulative OHLCV for the interval. Replace, never sum.

    Parameters
    ----------
    snapshot : MarketSnapshot
        Last chart and daily analysis received for the instrument.
    candle : object
        New intraday bar to append or merge by timestamp.
    """
    t = pd.Timestamp(candle["interval_begin"]).tz_convert("UTC")
    last = snapshot.chart.index[-1]
    if t < last:
        return snapshot
    if t > last + pd.Timedelta(minutes=snapshot.interval) or t.date() != last.date():
        # Re-fetch missed intervals and roll the daily forecasting origin.
        return fetch_market(snapshot.symbol, interval=snapshot.interval)
    raw = snapshot.chart[OHLC+["volume"]].copy()
    raw.loc[t] = [float(candle[c]) for c in raw.columns]
    return replace(snapshot, chart=market_indicators(raw.tail(721)), received=_now(),
                   status="Kraken · WebSocket · mise à jour sur transaction")


def _socket(snapshot):
    """Consume live socket updates associated with the starting market snapshot.

    Parameters
    ----------
    snapshot : MarketSnapshot
        Last chart and daily analysis received for the instrument.
    """
    with connect("wss://ws.kraken.com/v2", open_timeout=10, close_timeout=3) as ws:
        ws.send(json.dumps({"method":"subscribe", "params":{"channel":"ohlc",
                            "interval":snapshot.interval, "symbol":[snapshot.symbol], "snapshot":True}}))
        while True:
            msg = json.loads(ws.recv(timeout=35))
            if msg.get("success") is False:
                raise MarketDataError("Abonnement Kraken refusé.")
            if msg.get("channel") != "ohlc":
                continue
            candles = [v for v in msg["data"] if v["symbol"] == snapshot.symbol and v["interval"] == snapshot.interval]
            if candles:
                latest = max(candles, key=lambda v: pd.Timestamp(v["interval_begin"]))
                updated = _merge(snapshot, latest)
                if updated is not snapshot:
                    snapshot = updated
                    yield snapshot


def watch_market(symbol="BTC/USD", *, provider="kraken", interval=15, api_key=None, refresh=60):
    """Yield a REST snapshot then stream trade updates or poll Twelve Data.

    Parameters
    ----------
    symbol : str, default='BTC/USD'
        Instrument identifier used for the series and display labels.
    provider : str, default='kraken'
        External quote source, kraken or twelve. Fetching requires network access.
    interval : int, default=15
        Chart interval in minutes, one of 1, 5, 15, 30, 60, 240 or 1440. Estimation uses daily
        closes.
    api_key : str, optional
        Provider credential, supplied privately when required.
    refresh : float, default=60
        Seconds between provider polls, at least 15 for watch_market.

    Yields
    ------
    MarketSnapshot
        Updated chart bars and analysis for the requested instrument. Close the iterator when
        streaming is no longer needed.
    """
    if refresh < 15:
        raise ValueError("Le délai de lecture REST doit être d’au moins 15 secondes.")
    while True:
        snapshot = fetch_market(symbol, provider=provider, interval=interval, api_key=api_key)
        yield snapshot
        if provider == "kraken":
            yield from _socket(snapshot)
        else:
            time.sleep(refresh)
