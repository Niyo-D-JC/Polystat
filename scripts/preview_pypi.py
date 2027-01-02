"""Build a self-contained, approximate PyPI preview using only local files.

Run with Python 3.11+ and the local release tools. The actual index controls its
own styles and image proxy. Only the Markdown in README.md ships as metadata.
"""
import base64
from html import escape
from pathlib import Path
import re
import tomllib

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import BashLexer, PythonLexer
from readme_renderer.clean import clean

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts"/"polystat-pypi.html"
RAW="https://raw.githubusercontent.com/Niyo-D-JC/Polystat/master/"
SITE="https://github.com/Niyo-D-JC/Polystat"
DEMO=SITE+"/raw/refs/heads/master/docs/expected-loss.html"


def image_uri(path):
    """Embed a generated image in the offline preview without fetching its remote URL."""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return "data:image/"+path.suffix[1:]+";base64,"+encoded


def render(project):
    """Render the release Markdown, validate the local targets and mark preview-only controls."""
    source=(ROOT/"README.md").read_text("utf-8")
    markdown=MarkdownIt("commonmark",{"html":False}).enable(["table","strikethrough"])
    doc=BeautifulSoup(clean(markdown.render(source)),"html.parser")
    if len(doc.select("img")) != 7:
        raise ValueError("Check the wordmark, four badges and two diagrams.")
    badge_text = {
        "release.png": "Release " + project["version"],
        "python.png": "Python " + project["requires-python"].removeprefix(">=") + " or later",
    }
    for image in doc.select("img"):
        url=image["src"]
        if not url.startswith(RAW) or not image.get("alt"):
            raise ValueError(f"Undocumented or external visual {url}")
        path=ROOT/url.removeprefix(RAW)
        if path.name in badge_text and image["alt"] != badge_text[path.name]:
            raise ValueError(f"Refresh {path.name} and its alternative text for this release.")
        image["src"]=image_uri(path)
        if path.suffix==".gif":
            image["data-still"]=image_uri(path.with_suffix(".png"))
            image["class"]="animation"
    for link in doc.select("a[href]"):
        url=link["href"]
        if url==DEMO:
            link["href"]="#demo"
        elif url.startswith(RAW):
            link["href"]=image_uri(ROOT/url.removeprefix(RAW))
            link["download"]=url.rsplit("/",1)[1]
        elif url.startswith(SITE+"/"):
            target, _, section = re.sub(r"^/(blob|tree)/master/","",url.removeprefix(SITE)).partition("#")
            if not target or target.startswith("/") or not (ROOT/target).exists():
                raise FileNotFoundError(target)
            if section and target.endswith(".md"):
                headings = re.findall(r"^#+ (.+)$", (ROOT/target).read_text("utf-8"), re.M)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                if section not in anchors:
                    raise ValueError(f"Missing section in {url}")
    fmt=HtmlFormatter(nowrap=True,style="friendly")
    for pre in doc.select("pre"):
        text=pre.get_text()
        lexer=PythonLexer() if "import polystat" in text else BashLexer()
        colored=BeautifulSoup("<pre><code>"+highlight(text,lexer,fmt)+"</code></pre>","html.parser")
        pre.replace_with(colored.pre)
    return str(doc),fmt.get_style_defs("pre")


STYLE="""
*{box-sizing:border-box}body{margin:0;color:#393939;background:#fff;font:16px/1.58 system-ui,-apple-system,'Segoe UI',sans-serif}
header{background:#006da9;color:#fff}.wrap{max-width:1140px;padding-inline:25px;margin:auto}
header .wrap,.tools,.actions{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header .wrap{padding-block:26px 8px}header b{font-weight:550;font-size:32px;letter-spacing:-.7px}header small{font-size:14px}
header .summary{font-size:17px;padding-bottom:24px;line-height:1.55}header code{font-size:16px;color:#fff;border:1px dashed #9fdafa;background:none;padding:7px 12px;font-weight:600}
nav{background:#f1f1f1;border-bottom:1px solid #d5d5d5}
.tools{min-height:56px;padding-block:8px}.tools strong{display:flex;gap:9px;align-items:center;font-size:15px;color:#006da9;font-weight:550}
button,.demo{border:none;cursor:pointer;background:none;color:#006da9;font:inherit;font-weight:550;font-size:14px;padding:5px 8px;border-radius:4px}
button:hover,button:focus-visible{background:#dfedf6}
main{display:grid;grid-template-columns:minmax(0,780px) minmax(210px,250px);gap:56px;padding-bottom:45px}
article{min-width:0}article>p:first-child{margin:21px 0 28px;border-bottom:1px solid #b9b9b9;padding:5px 0 19px}
article>p:first-child img{display:block}
article img{max-width:100%;height:auto;vertical-align:middle}
article .animation{display:block;width:100%}
h1,h2,h3{line-height:1.3;font-weight:640;color:#373737}
h1{font-size:25px;letter-spacing:-.35px;margin:0 0 19px}
h2{font-size:21px;margin:31px 0 11px}p{margin:15px 0}article p:has(img:not(.animation)){line-height:2.1}
a{color:#006ca8;text-decoration:none}a:hover{text-decoration:underline}
code{font:14px/1.6 Consolas,'Courier New',monospace;background:#eff4f7;border-radius:3px;padding:2px 4px;overflow-wrap:anywhere}
pre{background:#f4f6f8;border:1px solid #e1e6eb;padding:15px 18px;font-size:15px;overflow:auto;line-height:1.55;border-radius:4px}
pre code{font-size:15px;padding:0;background:none;white-space:pre}
table{width:100%;border-collapse:collapse;font-size:15px}th,td{text-align:left;padding:10px 12px;border:1px solid #d1d1d1;vertical-align:top}
th{background:#f4f4f4}td:first-child{width:27%;font-weight:550}ul{padding-left:23px}li{margin:10px 0}
aside{padding:9px 0}aside h3{margin:24px 0 12px;font-size:17px}
.panel{padding:15px 17px;border:1px solid #d1d1d1;background:#f8f8f8;font-size:15px}
.panel a{display:flex;align-items:center;gap:11px;padding:4px 0;font-weight:500}.panel svg{flex-shrink:0}
.panel p{margin:2px 0 12px}.panel p:last-child{margin:0}
.demo{background:#2952ee;color:white;border:1px solid #2340be;padding:11px 16px}
.note{font-size:13px;color:#596575;margin-top:12px}
dialog{width:min(1140px,96vw);height:94vh;height:94dvh;padding:0;border:0;border-radius:12px;overflow:hidden}
dialog::backdrop{background:#081737af}
dialog .actions{padding:7px 18px;justify-content:end;background:white;border-bottom:1px solid #ddd}
iframe{width:100%;height:calc(100% - 49px);border:0}
@media(max-width:900px){main{grid-template-columns:100%;gap:12px}.wrap{max-width:800px}aside{padding-top:0}}
@media(max-width:540px){.wrap{padding-inline:16px}article>p:first-child{padding-bottom:13px;margin:10px 0 19px}
header .wrap{padding-top:16px}header .summary{font-size:15px}header small{font-size:12px}header b{font-size:25px}header code{font-size:14px}
h1{font-size:22px}h2{font-size:19px}body{font-size:15px}.tools{gap:4px}.tools strong{font-size:14px}
.actions{gap:2px}td,th{padding:7px;overflow-wrap:anywhere}table{font-size:14px}td:first-child{width:32%}
pre{padding:12px}pre code{font-size:13px}button{padding-inline:3px}aside{padding-bottom:10px}}
"""


def main():
    """Bundle the preview, the three GIFs and the interactive HTML without a network dependency."""
    project = tomllib.loads((ROOT/"pyproject.toml").read_text("utf-8"))["project"]
    article,syntax = render(project)
    icon = ('<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" '
            'stroke-width="1.5" aria-hidden="true"><path d="M5 8v-4h7v7H8M5 11l7-7"/>'
            '<path d="M3 5H1v10h10v-2"/></svg>')
    links = "".join(f'<a href="{escape(url)}">{icon}{escape(key)}</a>' for key,url in project["urls"].items())
    simulator=escape((ROOT/"docs/expected-loss.html").read_text("utf-8"),quote=True)
    layout = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Polystat · Local package preview</title><style>{STYLE}{syntax}</style></head>
<body><header><div class="wrap"><b>{project['name']} {project['version']}</b>
<code>pip install polystat</code><small>Local PyPI preview</small></div>
<div class="wrap summary">{escape(project['description'])}</div></header>
<nav><div class="tools wrap"><strong>Project description</strong>
<div class="actions"><button id="motion">Pause animations</button><button id="replay">Replay</button></div></div></nav>
<main class="wrap"><article>{article}</article>
<aside><h3>Project links</h3><div class="panel">{links}</div>
<h3>Package details</h3><div class="panel"><p><b>Requires Python</b><br>{escape(project['requires-python'])}</p>
<p><b>Version</b><br>{project['version']}</p></div>
<h3>Interactive example</h3><p>Change the loan assumptions and reproduce your scenario in Python.</p>
<button class="demo" id="open">Explore expected loss</button>
<p class="note">This local preview includes playback controls and an embedded demo. The published Markdown links to the standalone demo. The package index controls page layout.</p></aside>
</main><dialog id="demo" aria-label="Expected loss calculator"><div class="actions"><button id="close">Close example ×</button></div>
<iframe title="Polystat expected loss" sandbox="allow-scripts" srcdoc="{simulator}"></iframe></dialog>"""
    layout += """
<script>
const motion=document.querySelector('#motion'),demo=document.querySelector('#demo');
const images=[...document.querySelectorAll('img.animation')];
let animate=!matchMedia('(prefers-reduced-motion: reduce)').matches;
for(const img of images){img.dataset.original=img.src;img.src=img.dataset.still}
function play(img){
 if(!animate||img.dataset.started)return;
 img.dataset.started='1';img.src=img.dataset.original+'#'+Date.now();
}
const observer=new IntersectionObserver(entries=>{
 for (const entry of entries) if(entry.isIntersecting) play(entry.target);
},{threshold:0.3});
function refresh(){
 motion.textContent=animate?'Use still images':'Animate diagrams';
 for(const img of images){observer.unobserve(img);delete img.dataset.started;img.src=img.dataset.still;
 if(animate)observer.observe(img)}
}
motion.onclick=()=>{animate=!animate;refresh()};
document.querySelector('#replay').onclick=()=>{animate=true;refresh()};
for(const el of document.querySelectorAll('a[href="#demo"],#open'))el.onclick=e=>{e.preventDefault();demo.showModal()};
document.querySelector('#close').onclick=()=>demo.close();
refresh();
</script></body></html>"""
    OUT.parent.mkdir(exist_ok=True,parents=True)
    OUT.write_text(layout,encoding="utf-8",newline="\n")
    print(OUT, OUT.stat().st_size,"bytes")


if __name__=="__main__":
    main()
