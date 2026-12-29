"""Optional local browser QA of the generated demo dashboard."""
from pathlib import Path
import shutil, os
from threading import Thread
from http.server import ThreadingHTTPServer
from dataclasses import replace
import pandas as pd
from polystat import analyze_market, market_indicators, MarketSnapshot
from polystat.demo_data import market_demo
from polystat.market.live import _handler
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    executable = shutil.which("chromium") or shutil.which("google-chrome")
    if os.name == "nt":
        executable = next((str(path) for path in [
            Path(os.environ["ProgramFiles"])/"Google/Chrome/Application/chrome.exe",
            Path(os.environ["ProgramFiles(x86)"])/"Microsoft/Edge/Application/msedge.exe"
        ] if path.exists()), None)
    browser=p.chromium.launch(executable_path=executable,headless=True)
    page=browser.new_page(viewport={"width":1440,"height":1080},device_scale_factor=1)
    errors=[];page.on("pageerror",lambda e: errors.append(str(e)))
    requests=[]
    page.on("request", lambda r: requests.append(r.url) if r.url.startswith("http") else None)
    page.goto((ROOT/"reports/Polystat_Model_Studio.html").as_uri())
    page.wait_for_selector("#p0t0 tbody tr")
    assert page.locator("#p0t0 tbody tr").count()==3
    page.locator("#p0t0search").fill("OOT");assert page.locator("#p0t0 tbody tr").count()==1
    page.locator("#p0t0search").fill("")
    page.locator("#p0t0 th").nth(1).click()
    with page.expect_download() as info: page.locator('[data-table="p0t0"]').click()
    print("CSV download OK",info.value.suggested_filename)
    page.locator("#p0chartselect").select_option("Gini")
    assert page.locator("#p0chartbars .barrow").count()==3
    page.wait_for_selector("#p0g0 .main-svg")
    assert page.locator("#p0 .plot.js-plotly-plot").count() == 6
    page.evaluate("Plotly.relayout('p0g0', {'xaxis.range':[0.2,0.6]})")
    assert page.evaluate("document.getElementById('p0g0').layout.xaxis.range[0]") == .2
    page.locator("#p0g1 .legendtoggle").first.click()
    page.wait_for_function("document.getElementById('p0g1').data[0].visible === 'legendonly'")
    page.mouse.move(0,0)
    page.evaluate("window.scrollTo(0,0)")
    page.locator(".plotly-notifier").first.wait_for(state="hidden",timeout=10000)
    page.screenshot(path=str(ROOT/"reports/preview/studio_desktop.png"))
    page.get_by_role("button",name="Survival robustness").click()
    assert page.locator("#p1.active").count()==1
    assert page.locator("#p1chartbars .barrow").count()>2
    page.screenshot(path=str(ROOT/"reports/preview/studio_survival.png"))
    page.get_by_role("button",name="Data diagnostics").click()
    assert page.locator("#p2.active").count()==1
    page.get_by_role("button", name="Démo synthétique · Marchés").click()
    page.wait_for_selector("#p3g0 .main-svg")
    assert page.evaluate("document.getElementById('p3g0').data[0].type") == "candlestick"
    assert page.locator("#p3t0 tbody tr").count() == 3
    assert page.locator("#p3t1 tbody tr").count() == 15
    page.locator("#p3g0 .updatemenu-button").first.click()
    page.wait_for_function("document.getElementById('p3g0').layout.xaxis4.autorange === false")
    page.locator("#p3g0").screenshot(path=str(ROOT/"reports/preview/market.png"))
    page.set_viewport_size({"width":390,"height":844})
    page.wait_for_function("document.querySelector('#p3g0 .main-svg').getBoundingClientRect().width <= 390")
    assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
    page.locator("#p3g0").screenshot(path=str(ROOT/"reports/preview/market_mobile.png"))
    page.set_viewport_size({"width":390,"height":844});page.get_by_role("button",name="Credit risk").click()
    page.screenshot(path=str(ROOT/"reports/preview/studio_mobile.png"))
    assert not requests,requests
    assert not errors,errors
    print("Offline desktop/mobile, tabs, filter, sorting, metric selector, CSV, zoom, legend, candlesticks: PASS")
    page.set_viewport_size({"width":1366,"height":920})
    page.goto((ROOT/"reports/Polystat_Finance.html").as_uri())
    page.wait_for_selector("#p0g0 .main-svg")
    page.locator("#p0g0 .updatemenu-header").first.click()
    page.locator("#p0g0 .updatemenu-dropdown-button").filter(has_text="Delta").click()
    page.wait_for_function("document.getElementById('p0g0').data[1].visible === true")
    page.mouse.move(0,0)
    page.locator("#p0g0 .updatemenu-dropdown-button").first.wait_for(state="hidden")
    assert page.locator("#p0 .plot.js-plotly-plot").count() == 4
    page.screenshot(path=str(ROOT/"reports/preview/pricing.png"))
    page.get_by_role("button", name="Gestion de portefeuille").click()
    page.wait_for_selector("#p1g1 .main-svg")
    assert page.locator("#p1 .plot.js-plotly-plot").count() == 3
    assert page.locator("#p1t0 tbody tr").count() == 4
    page.screenshot(path=str(ROOT/"reports/preview/asset_management.png"))
    page.set_viewport_size({"width":390,"height":844})
    page.wait_for_function("document.querySelector('#p1g0 .main-svg').getBoundingClientRect().width <= 390")
    assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
    assert not errors,errors
    assert not requests,requests
    print("Pricing selector, asset management, offline mobile layout: PASS")
    page.set_viewport_size({"width":1366,"height":920})
    page.goto((ROOT/"reports/Polystat_Credit.html").as_uri())
    page.wait_for_selector("#p0g0 .main-svg")
    assert page.evaluate("document.getElementById('p0g0').data[0].error_y.symmetric === false")
    assert page.locator("#p0t0 tbody tr").count() == 5
    page.get_by_role("button", name="Exposition et pertes").click()
    page.wait_for_selector("#p1g0 .main-svg")
    assert page.evaluate("document.getElementById('p1g0').data[0].type") == "heatmap"
    page.locator("#p1chartselect").select_option("Perte avec marge PD")
    assert page.locator("#p1chartbars .barrow").count() == 3
    page.screenshot(path=str(ROOT/"reports/preview/credit_risk.png"))
    page.get_by_role("button", name="Conservatisme").click()
    page.wait_for_selector("#p2g0 .main-svg")
    assert page.evaluate("document.getElementById('p2g0').data.length") == 3
    page.get_by_role("button", name="IFRS 9", exact=True).click()
    page.wait_for_selector("#p3g1 .main-svg")
    assert page.evaluate("document.getElementById('p3g0').data.length") == 3
    assert page.locator("#p3t0 tbody tr").count() == 6
    assert page.locator("#p3t1 tbody tr").count() == 18
    page.screenshot(path=str(ROOT/"reports/preview/ifrs9.png"))
    page.get_by_role("button", name="Recouvrements", exact=True).click()
    page.wait_for_selector("#p4g0 .main-svg")
    assert page.locator("#p4t0 tbody tr").count() == 1
    page.get_by_role("button", name="Migrations et RWA").click()
    page.wait_for_selector("#p5g1 .main-svg")
    assert page.evaluate("document.getElementById('p5g0').data[0].type") == "heatmap"
    assert page.locator("#p5t1 tbody tr").count() == 6
    page.set_viewport_size({"width":390,"height":844})
    page.wait_for_function("document.querySelector('#p5g0 .main-svg').getBoundingClientRect().width <= 390")
    assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
    page.get_by_role("button", name="Conservatisme").click()
    page.wait_for_function("document.querySelector('#p2g0 .main-svg').getBoundingClientRect().width <= 390")
    assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
    assert not errors,errors
    assert not requests,requests
    print("Credit risk, calibration, loss scenarios, MoC and offline mobile layout: PASS")
    print("IFRS 9 scenarios, recoveries, migrations and capital: PASS")
    page.set_viewport_size({"width":1366,"height":920})
    page.goto((ROOT/"reports/Polystat_ESG.html").as_uri())
    page.wait_for_selector("#p0g1 .main-svg")
    assert page.evaluate("document.getElementById('p0g1').data[1].error_y.symmetric === false")
    page.get_by_role("button", name="Homogénéité", exact=True).click()
    assert page.locator("#p1t2 tbody tr").count() > 0
    page.get_by_role("button", name="Climat et ESG", exact=True).click()
    page.wait_for_selector("#p2g1 .main-svg")
    assert page.evaluate("document.getElementById('p2g1').data.length") == 4
    page.mouse.move(0,0)
    page.screenshot(path=str(ROOT/"reports/preview/esg.png"))
    page.set_viewport_size({"width":390,"height":844})
    page.get_by_role("button", name="Impacts financiers", exact=True).click()
    page.wait_for_selector("#p3g0 .main-svg")
    page.locator("#p3chartselect").select_option("delta_el")
    assert page.locator("#p3chartbars .barrow").count() == 4
    assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
    assert not errors and not requests,(errors, requests)
    print("Frozen classes, ESG pillars, physical and transition risk, portfolio stress: PASS")
    page.set_viewport_size({"width":1366,"height":920})
    page.goto((ROOT/"reports/Polystat_Risques.html").as_uri())
    page.wait_for_selector("#p0g1 .main-svg")
    assert page.locator("#p0t0 tbody tr").count() > 5
    page.screenshot(path=str(ROOT/"reports/preview/risk_review.png"))
    page.get_by_role("button", name="Compétition", exact=True).click()
    page.wait_for_selector("#p4g0 .main-svg")
    assert page.evaluate("document.getElementById('p4g0').data[0].type") == "heatmap"
    page.get_by_role("button", name="Attribution", exact=True).click()
    page.wait_for_selector("#p5g0 .main-svg")
    assert page.evaluate("document.getElementById('p5g0').data[0].type") == "waterfall"
    page.set_viewport_size({"width":390,"height":844})
    page.get_by_role("button", name="Scénarios", exact=True).click()
    page.wait_for_selector("#p6g0 .main-svg")
    assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
    assert not errors and not requests,(errors, requests)
    print("Independent validation, competition, financial attribution, scenario bridge: PASS")
    data = market_demo()
    snapshot = MarketSnapshot(analyze_market(data[:-1], "Démo"), market_indicators(data),
                              "fixture", 1440, pd.Timestamp.now(tz="UTC"), "Données simulées")
    state = [(snapshot, "")]
    with ThreadingHTTPServer(("127.0.0.1", 0), _handler(state, 90)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            page.set_viewport_size({"width":1280, "height":920})
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.wait_for_function("lastSeen !== ''")
            page.locator("#pause").click()
            page.wait_for_function("paused")
            before = page.locator("#p0 .kpi strong").first.inner_text()
            data.iloc[-1,:4] *= 1.05
            state[0] = (replace(snapshot, chart=market_indicators(data),
                                received=pd.Timestamp.now(tz="UTC")), "")
            page.locator("#pause").click()
            page.wait_for_function("v => document.querySelector('#p0 .kpi strong').textContent !== v",arg=before)
            state[0] = (state[0][0], "Flux interrompu")
            page.wait_for_function("document.querySelector('#connection').textContent.includes('Flux interrompu')")
            assert not errors,errors
            print("Local server with simulated stream, pause, price update, interruption: PASS")
        finally:
            server.shutdown()
    browser.close()
