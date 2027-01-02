"""Local read-only market dashboard. The browser never receives an API key."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Event, Thread

from websockets.exceptions import WebSocketException

from ..dashboard import Dashboard, safe_json
from .analysis import DISCLAIMER, analyze_market
from .feeds import INTERVALS, MarketDataError, fetch_market, watch_market
from .report import add_market_section, market_dashboard, _live_info, _live_plot


_CLIENT = """
<script>
const statusLine = document.querySelector('#connection');
let lastSeen = '';
let paused = false;
document.querySelector('#pause').onclick = e => {
  paused = !paused;
  e.target.textContent = paused ? 'Reprendre' : 'Pause';
  if (paused) statusLine.textContent = 'Affichage en pause';
};
async function refreshMarket() {
  try {
    if (paused || document.hidden) return;
    const result = await fetch('/state?since=' + encodeURIComponent(lastSeen), {cache:'no-store'});
    if (!result.ok) throw new Error();
    const update = await result.json();
    if (paused) return;
    if (update.origin !== document.getElementById('stream').dataset.origin) {
      location.reload();
      return;
    }
    const age = Math.max(0, Math.floor((Date.now() - Date.parse(update.received))/1000));
    statusLine.textContent = (update.error || (age > update.limit ? 'Pas de mise à jour récente' : update.status))
      + ' · dernière réception il y a ' + age + ' s';
    if (!update.plot) return;
    const chart = document.getElementById('p0g0');
    // Keep the user's zoom and legend choices across incoming candles.
    await Plotly.react(chart, update.plot.data, update.plot.layout,
      {responsive:true, displaylogo:false, scrollZoom:true});
    document.querySelectorAll('#p0 .kpi strong').forEach((el,i) => el.textContent = update.values[i]);
    document.querySelector('#p0 .sectiontitle p').textContent = update.info;
    lastSeen = update.received;
  } catch {
    statusLine.textContent = 'Connexion locale interrompue · dernière observation conservée';
  } finally {
    setTimeout(refreshMarket, 1000);
  }
}
refreshMarket();
</script>
"""


def _origin(snapshot):
    """Identify the market feed associated with a snapshot for presentation.

    Parameters
    ----------
    snapshot : MarketSnapshot
        Last chart and daily analysis received for the instrument.
    """
    return str(snapshot.analysis.indicators.index[-1].date())


def _page(snapshot):
    """Render the local monitoring page with the initial snapshot and its refresh controls.

    Parameters
    ----------
    snapshot : MarketSnapshot
        Last chart and daily analysis received for the instrument.
    """
    studio = Dashboard("Polystat | Marchés", DISCLAIMER)
    html = add_market_section(studio, snapshot).to_html()
    banner = (f'<div id="stream" data-origin="{_origin(snapshot)}" style="padding:10px 4%;'
              'background:#dbf3ee;color:#124c44"><button class="download" id="pause">Pause</button> '
              '<span id="connection" role="status">Connexion…</span></div>')
    return html.replace("</header>", "</header>"+banner, 1).replace(
        "Client-side analytical report · Generated from caller data. No network requests.",
        "Suivi local · données du fournisseur sélectionné.", 1
    ).removesuffix("</html>") + _CLIENT + "</html>"


def _state(snapshot, error, since, limit):
    """Serialize recent price updates, source status and any provider error for a bounded client
    refresh.

    Parameters
    ----------
    snapshot : MarketSnapshot
        Last chart and daily analysis received for the instrument.
    error : str
        Most recent provider error to surface in the local display.
    since : object
        Timestamp of the latest change to the live state.
    limit : int
        Maximum number of chart observations to include.
    """
    t = snapshot.received.isoformat()
    result = dict(origin=_origin(snapshot), received=t, status=snapshot.status, error=error, limit=limit)
    if since != t:
        facts, info = _live_info(snapshot)
        result.update(values=list(facts.values()), info=info+"\n"+DISCLAIMER,
                      plot=json.loads(_live_plot(snapshot).to_json()))
    return safe_json(result)


def _handler(state, limit):
    """Build an HTTP request handler closing over the live state and its response size limit.

    Parameters
    ----------
    state : object
        Shared stream state read by the local HTTP handler.
    limit : int
        Maximum number of chart observations to include.
    """
    from urllib.parse import parse_qs, urlsplit

    class Handler(BaseHTTPRequestHandler):
        """Serve the local dashboard and bounded state responses from the shared market monitor."""
        def do_GET(self):
            """Process a dashboard or state request and return the appropriate payload or an HTTP
            error.
            """
            if self.headers.get("Host") not in {f"127.0.0.1:{self.server.server_port}",
                                                f"localhost:{self.server.server_port}"}:
                self.send_error(403)
                return
            url = urlsplit(self.path)
            snapshot, error = state[0]
            if url.path == "/":
                body, kind = _page(snapshot), "text/html"
            elif url.path == "/state":
                since = parse_qs(url.query).get("since", [""])[0]
                body, kind = _state(snapshot, error, since, limit), "application/json"
            else:
                self.send_error(404)
                return
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", kind+"; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            """Control request logging for the embedded market server.

            Parameters
            ----------
            *args : sequence
                Standard HTTP access-log arguments, deliberately ignored by the local handler.
            """
            pass

    return Handler


def serve_market(symbol="BTC/USD", *, provider="kraken", interval=15, port=8765, refresh=60):
    """Serve on loopback until interrupted. Recover the full history on reconnect.

    Parameters
    ----------
    symbol : str, default='BTC/USD'
        Instrument identifier used for the series and display labels.
    provider : str, default='kraken'
        External quote source, kraken or twelve. Fetching requires network access.
    interval : int, default=15
        Chart interval in minutes, one of 1, 5, 15, 30, 60, 240 or 1440. Estimation uses daily
        closes.
    port : int, default=8765
        Local loopback port for the dashboard.
    refresh : float, default=60
        Seconds between provider polls, at least 15 for watch_market.
    """
    options = dict(provider=provider, interval=interval, refresh=refresh)
    stream = watch_market(symbol, **options)
    state = [(next(stream), "")]
    stop = Event()

    def update():
        """Refresh shared market state from the configured stream and retain the latest provider
        failure for display.
        """
        events = stream
        delay = 15
        while not stop.is_set():
            try:
                for snapshot in events:
                    if stop.is_set():
                        return
                    state[0] = (snapshot, "")
                    delay = 15
            except (MarketDataError, OSError, WebSocketException, ValueError, KeyError, TypeError):
                state[0] = (state[0][0], "Flux interrompu · nouvelle tentative automatique")
            if stop.wait(delay):
                return
            delay = min(300, delay*2)
            events = watch_market(symbol, **options)

    limit = 90 if provider == "kraken" else refresh+30
    with ThreadingHTTPServer(("127.0.0.1", port), _handler(state, limit)) as server:
        Thread(target=update, daemon=True).start()
        print(f"Polystat · http://127.0.0.1:{server.server_port} · Ctrl+C pour arrêter", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()


def main():
    """Parse command-line feed, demo, export and local server options and run the selected market
    workflow.
    """
    parser = argparse.ArgumentParser(description=(
        "Analyze market data in a local dashboard or export an HTML snapshot. "
        "Statistical estimates only. Forecasts are uncertain and do not constitute investment advice."
    ))
    parser.add_argument("symbol", nargs="?", default="BTC/USD", help="Instrument symbol (default: BTC/USD)")
    parser.add_argument("--provider", choices=("kraken","twelve"), default="kraken")
    parser.add_argument("--interval", type=int, choices=INTERVALS, default=15, help="Minutes per chart candle")
    parser.add_argument("--port", type=int, default=8765, help="Local dashboard port (default: 8765)")
    parser.add_argument("--refresh", type=int, default=60, help="Seconds between Twelve Data requests")
    parser.add_argument("--export", metavar="HTML", help="Save a standalone HTML snapshot")
    parser.add_argument("--demo", action="store_true", help="Use synthetic data offline with --export")
    args = parser.parse_args()
    print(DISCLAIMER)
    try:
        if args.demo:
            from ..demo_data import market_demo
            if not args.export:
                parser.error("--demo requires --export")
            result = analyze_market(market_demo(), "Démo synthétique")
        elif args.export:
            result = fetch_market(args.symbol, provider=args.provider, interval=args.interval)
        else:
            return serve_market(args.symbol, provider=args.provider, interval=args.interval,
                                port=args.port, refresh=args.refresh)
        print(market_dashboard(result, args.export))
    except (MarketDataError, OSError, ValueError) as exc:
        parser.error(str(exc))
