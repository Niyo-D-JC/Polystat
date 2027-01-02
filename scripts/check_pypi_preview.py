"""Check both local presentations in offline Chromium, including keyboard and touch sizing."""
from pathlib import Path
import os
import shutil
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts"
if __name__=="__main__":
    exe=shutil.which("chromium") or shutil.which("google-chrome")
    if os.name=="nt":
        exe=next((str(p) for p in (Path(os.environ["ProgramFiles"])/"Google/Chrome/Application/chrome.exe",
                   Path(os.environ["ProgramFiles(x86)"])/"Microsoft/Edge/Application/msedge.exe") if p.is_file()),None)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=exe,headless=True,timeout=12000,
                                    args=["--disable-background-networking","--no-first-run"])
        for mode,width,height in (("desktop",1440,1030),("mobile",375,840)):
            page=browser.new_page(viewport={"width":width,"height":height},offline=True,reduced_motion="reduce")
            page.set_default_timeout(6000)
            errors=[]
            page.on("pageerror",lambda e: errors.append(str(e)))
            page.on("request",lambda r: errors.append(r.url) if r.url.startswith("http") else None)
            page.goto((OUT/"polystat-pypi.html").as_uri())
            page.wait_for_function("document.images.length===7 && [...document.images].every(i=>i.complete&&i.naturalWidth>0)")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert page.locator("article img.animation").count()==3
            page.screenshot(path=OUT/f"pypi-{mode}.png")
            page.locator("#replay").click()
            page.wait_for_function("document.querySelector('.animation').src.startsWith('data:image/gif')")
            page.locator("#motion").click()
            page.wait_for_function("[...document.querySelectorAll('.animation')].every(i=>i.src.startsWith('data:image/png'))")
            page.locator("article a[href='#demo']").first.click()
            demo=page.frame_locator("#demo iframe")
            assert demo.locator("#loss").inner_text()=="€800"
            demo.locator("#stress").click()
            assert demo.locator("#loss").inner_text()=="€1,600"
            page.locator("#close").click()
            assert not page.locator("#demo").is_visible()
            page.goto((ROOT/"docs/expected-loss.html").as_uri())
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.screenshot(path=OUT/f"expected-loss-{mode}.png",full_page=True)
            page.locator("#stress").click()
            page.locator("#pin").click()
            page.locator("#lgd").press("ArrowRight")
            assert page.locator("#loss").inner_text()=="€1,640"
            assert page.locator("#change").inner_text()=="€40 above baseline"
            assert "pd=0.0400, lgd=0.41" in page.locator("#snippet").inner_text()
            page.locator("#ead").press("Home")
            assert page.locator("#loss").inner_text()=="€0"
            page.locator("#pin").click()
            assert "NaN" not in page.locator("main").inner_html()
            page.locator("#reset").click()
            assert page.locator("#loss").inner_text()=="€800"
            assert not errors,errors
            print(mode,"OK")
            page.close()
        browser.close()
