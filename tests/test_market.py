"""Offline checks for market research, data boundaries and interactive exports."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import polystat as ps
from polystat.demo_data import market_demo
from polystat.market import feeds
from polystat.market.forecast import _design, _predict
from polystat.market.live import _state


def crypto():
    z = market_demo(300)
    z.index = pd.date_range("2024-01-01", periods=len(z), tz="UTC", name="date")
    return z


class MarketAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = market_demo(320)
        cls.result = ps.analyze_market(cls.data)

    def test_calendar_and_uncertainty(self):
        for result, h in [(self.result,[1,5,21]), (ps.analyze_market(crypto(), calendar="24/7"),[1,7,30])]:
            f = result.forecasts
            self.assertEqual(f.Séances.tolist(), h)
            self.assertTrue((f.Bas80 <= f.Ensemble).all() and (f.Ensemble <= f.Haut80).all())
            self.assertTrue((f.Bas80 > 0).all())
            self.assertIn("conseils", str(result))
            scores = result.backtest
            self.assertEqual(len(scores), 15)
            self.assertTrue((scores.N == 120).all())
            self.assertEqual(scores.loc[scores.Modèle=="Ensemble","N80"].tolist(), [101-i for i in h])
            self.assertTrue(scores.loc[scores.Modèle=="Inchangé","Justesse"].isna().all())
            for length, error in zip(h, scores.loc[scores.Modèle=="Inchangé","MAE"]):
                expected = result.indicators.close.diff(length).tail(120).abs().mean()
                self.assertAlmostEqual(error, expected)

    def test_no_future_information(self):
        changed = self.data.copy()
        changed.iloc[201:, :4] *= 3
        pd.testing.assert_frame_equal(ps.market_indicators(changed).iloc[:201], self.result.indicators.iloc[:201])
        for h in (1,5,21,30):
            def predict(z):
                p = np.log(z.close.to_numpy())
                return _predict(p, _design(p), 200, h)
            np.testing.assert_array_equal(predict(self.data.iloc[:201]), predict(changed))

    def test_flat_and_missing_volume(self):
        flat = self.data.drop(columns="volume")*0+100
        result = ps.analyze_market(flat)
        self.assertEqual(result.indicators.rsi14.iloc[-1], 50)
        self.assertEqual(result.indicators.atr14.iloc[-1], 0)
        self.assertTrue(result.patterns.empty)
        np.testing.assert_allclose(result.forecasts.Ensemble, 100)
        np.testing.assert_allclose(result.backtest.MAE, 0)
        self.assertIsInstance(ps.market_plot(flat), go.Figure)

    def test_shapes_and_prior_levels(self):
        z = self.data.iloc[:60].copy()
        z.iloc[-3,:4] = [106, 107, 101, 102]
        z.iloc[-2,:4] = [101, 109, 100, 108]
        z.iloc[-1,:4] = [122, 200, 80, 122]
        y = ps.market_indicators(z)
        self.assertEqual(y.pattern.iloc[-2:].tolist(), ["Englobante haussière", "Doji"])
        self.assertEqual(y.resistance.iloc[-1], z.high.iloc[-21:-1].max())
        self.assertAlmostEqual(y.volume_ratio.iloc[-1], z.volume.iloc[-1]/z.volume.iloc[-21:-1].mean())
        self.assertAlmostEqual(y.sma20.iloc[-1], z.close.tail(20).mean())

    def test_validation(self):
        z = self.data
        for bad in [z.iloc[::-1], z[:149], z.reset_index(drop=True), z.assign(open=np.nan),
                    z.assign(low=0), z.assign(high=z.close*.99), z.assign(volume=-1),
                    pd.concat([z, z.tail(1)]), z.drop(columns="open")]:
            with self.assertRaises(ValueError):
                ps.analyze_market(bad)
        with self.assertRaises(ValueError):
            ps.analyze_market(z, calendar="24/7")
        with self.assertRaises(ValueError):
            ps.analyze_market(z, calendar="hourly")
        pd.testing.assert_frame_equal(ps.analyze_market(z.reset_index()).indicators,self.result.indicators)

    def test_offline(self):
        with tempfile.TemporaryDirectory() as td:
            out = ps.market_dashboard(self.result, Path(td)/"rapport.html")
            html = out.read_text(encoding="utf-8")
        self.assertIn(ps.DISCLAIMER, html)
        self.assertNotIn('<script src=', html)
        self.assertIn("Plotly.newPlot", html)
        self.assertEqual(ps.market_plot(self.data).data[0].type, "candlestick")


class FeedTests(unittest.TestCase):
    def setUp(self):
        self.daily = crypto()
        self.now = self.daily.index[-1]+pd.Timedelta(hours=2)

    def test_kraken_uses_closed_days_only(self):
        z = self.daily
        def payload(frame):
            rows = [[int(i.timestamp()), r.open, r.high, r.low, r.close, 0, r.volume, 10]
                    for i,r in frame.iterrows()]
            return {"result":{"last":0,"XXBTZUSD":rows}, "error":[]}
        with patch.object(feeds, "_now", return_value=self.now), patch.object(feeds,"_request") as get:
            get.return_value = payload(z)
            s = ps.fetch_market(interval=1440)
            self.assertEqual(len(s.analysis.indicators),len(z)-1)
            z.iloc[-1,:4] *= 10
            get.return_value = payload(z)
            other = ps.fetch_market(interval=1440)
            pd.testing.assert_frame_equal(s.analysis.forecasts, other.analysis.forecasts)
            self.assertNotEqual(other.chart.close.iloc[-1], s.chart.close.iloc[-1])
            self.assertEqual(get.call_args.args[1]["pair"], "XBTUSD")
        with patch.object(feeds, "_now", return_value=self.now+pd.Timedelta(days=1)), patch.object(feeds, "_request", return_value=payload(z)):
            with self.assertRaisesRegex(ps.MarketDataError, "périmée"):
                ps.fetch_market(interval=1440)

    def test_stream_replaces_open_candle(self):
        with patch.object(feeds, "_now", return_value=self.now), patch.object(feeds, "_kraken", return_value=self.daily):
            s = ps.fetch_market(interval=1440)
        update = dict(symbol=s.symbol, interval=1440, interval_begin=str(self.daily.index[-1]),
                      open=11, high=13, low=9, close=12, volume=23)
        with patch.object(feeds,"connect") as con:
            ws = con.return_value.__enter__.return_value
            ws.recv.side_effect = [json.dumps({"channel":"heartbeat"}),
                                   json.dumps({"channel":"ohlc","data":[update]})]
            updated = next(feeds._socket(s))
            self.assertEqual(updated.chart.volume.iloc[-1],23)
            self.assertEqual(len(updated.chart),len(s.chart))
            self.assertIs(updated.analysis, s.analysis)
            self.assertIn("WebSocket", updated.status)
        same = json.loads(_state(updated, "Hors ligne", updated.received.isoformat(), 90))
        self.assertNotIn("plot", same)
        self.assertEqual(same["error"], "Hors ligne")
        with patch.object(feeds, "fetch_market", return_value=s) as refresh:
            feeds._merge(s, dict(update, interval_begin=str(self.now.normalize()+pd.Timedelta(days=1))))
            refresh.assert_called_once()

    def test_twelve_session_zone_and_auth(self):
        df = market_demo(240).drop(columns="volume")
        values = df.reset_index().rename(columns={"date":"datetime"}).to_dict("records")
        data = {"meta":{"exchange_timezone":"America/New_York"}, "values":values[::-1]}
        with patch.object(feeds, "_request",return_value=data) as get, patch.object(feeds, "_now") as now:
            now.return_value = df.index[-1].tz_localize("UTC") + pd.Timedelta(hours=23)
            s = ps.fetch_market("AAPL", provider="twelve", api_key="fixture", interval=1440)
            self.assertEqual(get.call_args.args[2], {"Authorization":"apikey fixture"})
            self.assertEqual(s.analysis.indicators.index[-1], df.index[-2])
            self.assertNotIn("fixture", _state(s,"","",90))
            self.assertNotIn("volume",s.chart)
            self.assertIn("délai", s.status)

    def test_feed_failures(self):
        with patch.dict("os.environ", {"TWELVE_DATA_API_KEY":""}):
            with self.assertRaises(ps.MarketDataError):
                ps.fetch_market("AAPL", provider="twelve")
        with patch.object(feeds,"_request", return_value={"error":["invalid pair"]}):
            with self.assertRaises(ps.MarketDataError):
                ps.fetch_market()
        with self.assertRaises(ValueError):
            ps.fetch_market(interval=7)
        with self.assertRaises(ValueError):
            next(ps.watch_market(refresh=0))

    def test_forex_without_exchange_timezone(self):
        df = market_demo(240).drop(columns="volume")
        rows = df.reset_index().rename(columns={"date":"datetime"}).to_dict("records")
        payload = {"meta":{"type":"Physical Currency"}, "values":rows}
        with patch.object(feeds, "_request", return_value=payload), patch.object(feeds, "_now") as now:
            now.return_value = df.index[-1].tz_localize("UTC") + pd.Timedelta(hours=18)
            s = ps.fetch_market("EUR/USD", provider="twelve", api_key="fixture", interval=1440)
            self.assertEqual(str(s.chart.index.tz), "Australia/Sydney")
            self.assertEqual(s.analysis.indicators.index[-1], df.index[-2])
