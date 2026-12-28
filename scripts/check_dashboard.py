"""Optional local browser QA of the generated demo dashboard."""
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path="/usr/bin/chromium",headless=True,args=["--no-sandbox","--disable-dev-shm-usage"])
    page=browser.new_page(viewport={"width":1440,"height":1080},device_scale_factor=1)
    errors=[];page.on("pageerror",lambda e: errors.append(str(e)))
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
    page.screenshot(path=str(ROOT/"reports/preview/studio_desktop.png"))
    page.get_by_role("button",name="Survival robustness").click()
    assert page.locator("#p1.active").count()==1
    assert page.locator("#p1chartbars .barrow").count()>2
    page.screenshot(path=str(ROOT/"reports/preview/studio_survival.png"))
    page.get_by_role("button",name="Data diagnostics").click()
    assert page.locator("#p2.active").count()==1
    page.set_viewport_size({"width":390,"height":844});page.get_by_role("button",name="Credit risk").click()
    page.screenshot(path=str(ROOT/"reports/preview/studio_mobile.png"))
    assert not errors,errors
    print("Desktop/mobile, tabs, filter, sorting, metric selector, CSV: PASS")
    browser.close()
