"""Optional local browser QA of the generated demo dashboard."""
from pathlib import Path
import shutil, os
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
    page.screenshot(path=str(ROOT/"reports/preview/studio_desktop.png"))
    page.get_by_role("button",name="Survival robustness").click()
    assert page.locator("#p1.active").count()==1
    assert page.locator("#p1chartbars .barrow").count()>2
    page.screenshot(path=str(ROOT/"reports/preview/studio_survival.png"))
    page.get_by_role("button",name="Data diagnostics").click()
    assert page.locator("#p2.active").count()==1
    page.set_viewport_size({"width":390,"height":844});page.get_by_role("button",name="Credit risk").click()
    page.screenshot(path=str(ROOT/"reports/preview/studio_mobile.png"))
    assert not requests,requests
    assert not errors,errors
    print("Desktop/mobile, tabs, filter, sorting, metric selector, CSV: PASS")
    browser.close()
