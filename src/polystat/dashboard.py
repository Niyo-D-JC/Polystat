"""Self-contained interactive HTML dashboard. No server, CDN or telemetry."""
from .progress import track
from dataclasses import dataclass,field
from pathlib import Path
import base64,html,io,json
from plotly.offline import get_plotlyjs
from plotly.graph_objects import Figure
import numpy as np
import pandas as pd

def esc(x):
    """Escape a value for insertion in an HTML text or attribute context.

    Parameters
    ----------
    x : object
        Value to escape, format or serialize for the dashboard.

    Returns
    -------
    str
        Escaped representation for insertion into HTML or a dashboard script respectively.
    """
    return html.escape(str(x),quote=True)
def safe_json(x):
    """Serialize figure or state data for embedding in an HTML script without terminating the
    surrounding tag.

    Parameters
    ----------
    x : object
        Value to escape, format or serialize for the dashboard.

    Returns
    -------
    str
        Escaped representation for insertion into HTML or a dashboard script respectively.
    """
    return json.dumps(x,ensure_ascii=False,allow_nan=False).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
def _value(x):
    """Format a scalar display value, treating missing values separately from numeric data.

    Parameters
    ----------
    x : object
        Value to escape, format or serialize for the dashboard.
    """
    if isinstance(x,(bool,np.bool_)): return bool(x)
    if isinstance(x,(int,np.integer)): return int(x)
    if isinstance(x,(float,np.floating)): return float(x) if np.isfinite(x) else None
    if x is None or x is pd.NA: return None
    return str(x)
def _table(t):
    """Render a labeled pandas table as an HTML fragment for a dashboard section.

    Parameters
    ----------
    t : pandas.DataFrame
        Table to render in the page.
    """
    if isinstance(t,pd.Series): t=t.to_frame()
    z=t.reset_index() if not isinstance(t.index,pd.RangeIndex) else t.copy()
    return {"columns":[str(c) for c in z.columns],"rows":[[_value(x) for x in row] for row in z.itertuples(index=False,name=None)]}
def _image(fig):
    """Encode a static figure for inline display in the exported dashboard.

    Parameters
    ----------
    fig : object
        Figure to embed as an image.
    """
    buf=io.BytesIO(); fig.savefig(buf,format="png",dpi=135,bbox_inches="tight",facecolor="white"); return base64.b64encode(buf.getvalue()).decode("ascii")

@dataclass
class DashboardSection:
    """Group a dashboard section title with its charts, data tables and narrative.

    Attributes
    ----------
    title : str
        Heading shown above the result.
    subtitle : str, default=''
        Context displayed below the main heading.
    facts : dict
        Short labeled values to emphasize in the report.
    charts : dict
        Named figures to embed in the report.
    tables : dict
        Named result tables, keyed by diagnostic or report section.
    interactive : pandas.DataFrame | None, optional
        Records used by the dashboard’s interactive controls.
    """
    title:str
    subtitle:str=""
    facts:dict=field(default_factory=dict)
    charts:dict=field(default_factory=dict)
    tables:dict=field(default_factory=dict)
    interactive:pd.DataFrame|None=None

class Dashboard:
    """Build analytical reports with interactive Plotly figures, optional Matplotlib previews and sortable tables.

    Parameters
    ----------
    title : str, default='Polystat · Model studio'
        Heading shown above the result.
    subtitle : str, default='Statistical validation and model interpretation'
        Context displayed below the main heading.
    """
    def __init__(self,title="Polystat · Model studio",subtitle="Statistical validation and model interpretation"):
        """Create a report container with display metadata and an empty collection of sections.

        Parameters
        ----------
        title : str, default='Polystat · Model studio'
            Heading shown above the result.
        subtitle : str, default='Statistical validation and model interpretation'
            Context displayed below the main heading.
        """
        self.title=title; self.subtitle=subtitle; self.sections=[]
    def add(self,title,subtitle="",facts=None,charts=None,tables=None,interactive=None):
        """Append a titled section of charts, tables and explanatory notes and return the dashboard
        for chaining.

        Parameters
        ----------
        title : str
            Heading shown above the result.
        subtitle : str, default=''
            Context displayed below the main heading.
        facts : dict, optional
            Short labeled values to emphasize in the report.
        charts : dict, optional
            Named figures to embed in the report.
        tables : dict, optional
            Named result tables, keyed by diagnostic or report section.
        interactive : pandas.DataFrame, optional
            Records used by the dashboard’s interactive controls.

        Returns
        -------
        Dashboard
            This instance with the updated state, suitable for chaining subsequent calls.
        """
        self.sections.append(DashboardSection(title,subtitle,facts or {},charts or {},tables or {},interactive)); return self
    def to_html(self):
        """Render the configured report, including plot data and interactive controls, into a
        complete HTML document.

        Returns
        -------
        str
            Complete HTML page with the configured interactive sections.
        """
        if not self.sections: raise ValueError("At least one section required.")
        payload=[]; panels=[]; nav=[]
        for i,s in enumerate(track(self.sections, "Sections du rapport")):
            k=f"p{i}"; nav.append(f'<button class="navbtn{" active" if i==0 else ""}" data-panel="{k}">{esc(s.title)}</button>')
            cards="".join(f'<div class="kpi"><span>{esc(n)}</span><strong>{esc(v)}</strong></div>' for n,v in s.facts.items())
            charts = []
            for j, (name, fig) in enumerate(s.charts.items()):
                if isinstance(fig, Figure):
                    cid = f"{k}g{j}"
                    payload.append({"id": cid, "plot": json.loads(fig.to_json())})
                    content = f'<div class="plot" id="{cid}" aria-label="{esc(name)}"></div>'
                    wide = "wide" if fig.layout.height and fig.layout.height >= 550 else ""
                else:
                    content = f'<img alt="{esc(name)}" src="data:image/png;base64,{_image(fig)}">'
                    wide = ""
                charts.append(f'<figure class="{wide}">{content}<figcaption>{esc(name)}</figcaption></figure>')
            charts = "".join(charts)
            tables=[]
            for j,(name,t) in enumerate(s.tables.items()):
                tid=f"{k}t{j}"; data=_table(t); payload.append({"id":tid,**data})
                tables.append(f'<section class="tablecard"><div class="tablehead"><div><h3>{esc(name)}</h3><span class="muted" id="{tid}count"></span></div><div class="controls"><input id="{tid}search" aria-label="Filter {esc(name)}" placeholder="Search rows…"><button class="download" data-table="{tid}">Export CSV</button></div></div><div class="tablewrap"><table id="{tid}"></table></div></section>')
            interactive=""
            if s.interactive is not None:
                tab=s.interactive.copy(); cols=[c for c in tab if pd.api.types.is_numeric_dtype(tab[c])]
                if cols:
                    iid=k+"chart"; payload.append({"id":iid,"series":{str(c):[_value(x) for x in tab[c]] for c in cols},"labels":[str(x) for x in tab.index]})
                    opts="".join(f'<option value="{esc(c)}">{esc(c)}</option>' for c in cols)
                    interactive=f'<section class="intercard"><div class="tablehead"><div><h3>Interactive comparison</h3><p class="muted">Select a metric or scenario</p></div><label>Metric <select id="{iid}select">{opts}</select></label></div><div class="bars" id="{iid}bars" role="img" aria-label="Interactive comparison"></div></section>'
            panels.append(f'<main id="{k}" class="panel{" active" if i==0 else ""}"><div class="sectiontitle"><h1>{esc(s.title)}</h1><p>{esc(s.subtitle)}</p></div><div class="kpis">{cards}</div>{interactive}<div class="chartgrid">{charts}</div>{"".join(tables)}</main>')
        css="""*{box-sizing:border-box}body{margin:0;background:#f2f6fa;color:#172c45;font:14px/1.5 system-ui,-apple-system,sans-serif}header{background:#142c45;color:#fff;padding:22px max(24px,calc((100vw - 1300px)/2));display:flex;align-items:center;justify-content:space-between;gap:15px}.brand{font-size:21px;font-weight:720;letter-spacing:-.4px}.sub{color:#c3d3e6;font-size:12px;margin-top:3px}.shell{max-width:1300px;margin:auto;padding:21px 24px 54px}.nav{display:flex;gap:8px;flex-wrap:wrap;padding:3px 0 16px}.navbtn{border:1px solid #d5e0eb;background:#fff;color:#35546c;border-radius:8px;padding:10px 15px;white-space:nowrap;font-weight:650;cursor:pointer}.navbtn.active{background:#2460a7;color:#fff;border-color:#2460a7}.panel{display:none}.panel.active{display:block}.sectiontitle{margin:4px 0 18px}.sectiontitle h1{font-size:29px;letter-spacing:-.8px;line-height:1.2;margin:0 0 6px}.sectiontitle p{margin:0;color:#435b70;line-height:1.75;overflow-wrap:anywhere}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:13px;margin:18px 0}.kpi{padding:16px 18px;border:1px solid #dce5ef;border-radius:12px;background:#fff;box-shadow:0 2px 6px #20344808}.kpi span{display:block;color:#62768b;font-size:12px;font-weight:600}.kpi strong{font-size:27px;font-weight:700;color:#1b537f;font-variant-numeric:tabular-nums;letter-spacing:-.6px}.chartgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px;margin-top:15px}figure,.tablecard,.intercard{margin:0;border:1px solid #dce5ef;border-radius:12px;background:#fff;box-shadow:0 2px 6px #20344808}figure{padding:12px;display:flex;flex-direction:column;justify-content:center;min-height:230px}figure{min-width:0}.plot{width:100%;min-width:0}.wide,figure:only-child{grid-column:1/-1}.sectiontitle p{white-space:pre-line}.kpi strong{overflow-wrap:anywhere}figure img{display:block;width:100%;height:auto;object-fit:contain}figcaption{padding:7px 10px 2px;border-top:1px solid #e8eff5;font-weight:600;color:#62768b;font-size:12px}.tablecard,.intercard{padding:18px;margin-top:16px}.tablehead{display:flex;justify-content:space-between;align-items:center;gap:15px;flex-wrap:wrap;margin-bottom:12px}h3{margin:0 0 2px;font-size:16px;letter-spacing:-.2px}.muted{color:#728398;font-size:12px;margin:0}.controls{display:flex;gap:8px;flex-wrap:wrap}input,select,button.download{border:1px solid #c9d7e5;background:#fff;border-radius:7px;padding:9px 11px;font:inherit;color:#223a52;min-width:0}button.download{background:#e8f2f8;font-weight:650;cursor:pointer}.tablewrap{overflow:auto;max-height:430px}table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}th,td{padding:10px 12px;border-bottom:1px solid #e5ecf2;text-align:left;font-variant-numeric:tabular-nums}th{position:sticky;top:0;background:#eaf1f7;cursor:pointer;color:#344f68;font-weight:650}tr:nth-child(even){background:#f8fafc}tr:hover td{background:#eaf4f5}td.num{text-align:right}.bars{display:grid;gap:9px;margin:16px 0 3px}.barrow{display:grid;grid-template-columns:minmax(90px,180px) minmax(100px,1fr) 68px;gap:12px;align-items:center}.barlabel{font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.track{height:13px;background:#edf3f7;border-radius:4px;position:relative;overflow:hidden}.track span{position:absolute;height:100%;background:#16857c;border-radius:4px}.barvalue{text-align:right;font-variant-numeric:tabular-nums;font-weight:650;color:#234862}footer{max-width:1300px;margin:auto;color:#62768b;padding:0 24px 24px;font-size:12px}button:focus-visible,input:focus-visible,select:focus-visible,th:focus-visible{outline:2px solid #2459a6;outline-offset:3px}@media(max-width:750px){.shell{padding:15px}.navbtn{font-size:12px;padding:8px 10px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.kpi{padding:12px}.chartgrid{grid-template-columns:1fr}.sectiontitle h1{font-size:23px}.barrow{grid-template-columns:minmax(60px,100px) 1fr 54px;gap:6px}.kpi strong{font-size:23px}header{padding:15px}}"""
        js=r"""const DATA=JSON.parse(document.getElementById('payload').textContent); const fmt=v=>v==null?'—':typeof v==='number'?(Number.isInteger(v)?String(v):Number(v.toPrecision(5)).toString()):String(v); function node(tag,text){let e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e}
document.querySelectorAll('.navbtn').forEach(b=>b.onclick=()=>{document.querySelectorAll('.navbtn').forEach(x=>x.classList.toggle('active',x===b));document.querySelectorAll('.panel').forEach(x=>x.classList.toggle('active',x.id===b.dataset.panel));drawCharts();});
const STATES={}; function drawTable(d){let state=STATES[d.id],q=document.getElementById(d.id+'search').value.toLowerCase(),rows=d.rows.filter(r=>r.some(v=>fmt(v).toLowerCase().includes(q)));if(state.column!==null){let c=state.column;rows.sort((a,b)=>{let x=a[c],y=b[c];if(x==null)return y==null?0:1;if(y==null)return -1;let r=typeof x==='number'&&typeof y==='number'?x-y:fmt(x).localeCompare(fmt(y));return r*state.dir;});}state.filtered=rows;document.getElementById(d.id+'count').textContent=rows.length+' of '+d.rows.length+' rows';let tab=document.getElementById(d.id);tab.replaceChildren();let head=node('thead'),hr=node('tr');d.columns.forEach((c,j)=>{let th=node('th',c+(state.column===j?(state.dir===1?' ↑':' ↓'):''));th.tabIndex=0;th.setAttribute('scope','col');let sort=()=>{state.dir=state.column===j?-state.dir:1;state.column=j;drawTable(d);};th.onclick=sort;th.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();sort();}};hr.append(th);});head.append(hr);tab.append(head);let body=node('tbody');rows.forEach(r=>{let tr=node('tr');r.forEach(v=>{let td=node('td',fmt(v));if(typeof v==='number')td.className='num';tr.append(td);});body.append(tr);});tab.append(body);}
function csvCell(v){let s=v==null?'':String(v);if(typeof v==='string'&&/^[=+@-]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"';}
DATA.filter(d=>d.columns).forEach(d=>{STATES[d.id]={column:null,dir:1,filtered:[]};document.getElementById(d.id+'search').oninput=()=>drawTable(d);drawTable(d);document.querySelector('[data-table="'+d.id+'"]').onclick=()=>{let csv=[d.columns,...STATES[d.id].filtered].map(r=>r.map(csvCell).join(',')).join('\n');let url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));let a=node('a');a.href=url;a.download='polystat_'+d.id+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);};});
function renderBars(d){let col=document.getElementById(d.id+'select').value,v=d.series[col],bar=document.getElementById(d.id+'bars');bar.replaceChildren();let arr=v.map((x,i)=>({x,i})).filter(a=>typeof a.x==='number').sort((a,b)=>b.x-a.x);let max=Math.max(0,...arr.map(a=>a.x)),min=Math.min(0,...arr.map(a=>a.x)),range=max-min||1;arr.forEach(a=>{let row=node('div');row.className='barrow';let label=node('div',d.labels[a.i]);label.className='barlabel';label.title=d.labels[a.i];let track=node('div');track.className='track';let fill=node('span');fill.style.left=100*(Math.min(0,a.x)-min)/range+'%';fill.style.width=100*Math.abs(a.x)/range+'%';if(a.x<0)fill.style.background='#bb4560';track.append(fill);let value=node('div',fmt(a.x));value.className='barvalue';row.append(label,track,value);bar.append(row);});}
DATA.filter(d=>d.series).forEach(d=>{document.getElementById(d.id+'select').onchange=()=>renderBars(d);renderBars(d);});
function drawCharts() {
  DATA.filter(d => d.plot).forEach(({id, plot}) => {
    const target = document.getElementById(id);
    if (!target.offsetWidth) return;
    if (target.data) { Plotly.Plots.resize(target); return; }
    Plotly.newPlot(target, plot.data, {...plot.layout, autosize:true}, {
      responsive:true, displaylogo:false, scrollZoom:true, doubleClick:"reset+autosize",
      toImageButtonOptions:{format:"png", filename:"polystat_"+id, scale:2}
    });
  });
}
drawCharts();"""
        library = f"<script>{get_plotlyjs()}</script>" if any("plot" in d for d in payload) else ""
        result=f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(self.title)}</title><style>{css}</style><header><div><div class="brand">{esc(self.title)}</div><div class="sub">{esc(self.subtitle)}</div></div><div class="sub">POLYSTAT / ANALYTICS</div></header><div class="shell"><nav class="nav" aria-label="Analysis sections">{"".join(nav)}</nav>{"".join(panels)}</div><footer>Polystat · Client-side analytical report · Generated from caller data. No network requests.</footer>{library}<script type="application/json" id="payload">{safe_json(payload)}</script><script>{js}</script></html>'
        return result

    def export(self, path):
        """Write the rendered dashboard to the requested file. The document may embed the underlying
        observation values.

        Parameters
        ----------
        path : str or Path
            Local file location, resolved from the working directory when relative.

        Returns
        -------
        str or Path
            Location of the generated HTML dashboard.
        """
        result = self.to_html()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result, encoding="utf-8")
        return path

def credit_dashboard(card,split,path,role="oot",repeats=5):
    """One-call report on a specified independent labeled partition.

    Parameters
    ----------
    card : Scorecard
        Fitted scoring model evaluated on the requested partition.
    split : DataPartitions
        Named training and evaluation samples with their column roles.
    path : str or Path
        Local file location, resolved from the working directory when relative.
    role : str, default='oot'
        Name of the partition to access.
    repeats : int, default=5
        Number of independent repetitions used to average random perturbations.

    Returns
    -------
    str or Path
        Location of the generated HTML dashboard.
    """
    from sklearn.metrics import roc_auc_score
    from .explain import grouped_permutation,ale
    from .diagnostics import profile
    from . import visuals as viz
    X,y=split.xy(role)
    if y is None: raise ValueError("An independent labeled partition is required for evaluation.")
    score=card.evaluate(X,y); grade=card.grade_report(X,y)
    imp=grouped_permutation(card.predict,X,y,roc_auc_score,repeats=repeats,random_state=card.random_state)
    reports={"Metrics":pd.DataFrame({role:score}).T,"Grade calibration":grade,"Importance":imp,"PSI":card.stability(X),"Model":card.summary().tables["Coefficients and information value"]}
    charts={"Discrimination":viz.roc_pr_plot(y,card.predict(X)),"Grade calibration":viz.bin_plot(grade,"grade"),"Permutation importance":viz.importance_plot(imp),"Data quality":viz.missingness(profile(X),top=min(15,X.shape[1]))}
    top=next((c for c in imp.feature if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique()>1),None)
    if top is not None: charts["Accumulated local effects"]=viz.ale_plot(ale(card.predict,X,top),top)
    return Dashboard("Polystat | Credit model studio").add("Credit evaluation",f"Partition: {role} · {len(X)} observations",{"AUC":f"{score['AUC']:.3f}","Gini":f"{score['Gini']:.1%}","KS":f"{score['KS']:.1%}","Brier":f"{score['Brier']:.3f}"},charts,reports,interactive=grade.set_index("grade")[["event_rate","mean_pd","frequency"]]).export(path)

def survival_dashboard(experiment,X,y,path,profile="robust",groups=None,n_resamples=100,repeats=5):
    """Build a survival performance report for a fitted experiment and an independently labeled
    evaluation sample.

    Parameters
    ----------
    experiment : RobustSurvivalExperiment
        Fitted survival study and its held-out diagnostics.
    X : pandas.DataFrame
        Predictor matrix with one row per observation. At scoring time keep the fitted column names
        and units.
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    path : str or Path
        Local file location, resolved from the working directory when relative.
    profile : str, default='robust'
        Name of the survival aggregation profile to display.
    groups : array-like, optional
        Group identifier for each row, keeping dependent observations together.
    n_resamples : int, default=100
        Number of bootstrap samples drawn with replacement.
    repeats : int, default=5
        Number of independent repetitions used to average random perturbations.

    Returns
    -------
    str or Path
        Location of the generated HTML dashboard.
    """
    from .explain import grouped_permutation
    from .survival import concordance
    from . import visuals as viz
    p=experiment.predict(X,profile); c=concordance(y,p); tab=experiment.summary().tables["Mean outer-fold C-index"]; boot=experiment.bootstrap(n_resamples)
    importance=grouped_permutation(lambda z:experiment.predict(z,profile),X,y,concordance,groups,repeats,random_state=experiment.config.random_state)
    charts={"Stress":viz.stress_heatmap(tab),"Conditional bootstrap":viz.survival_bootstrap_plot(boot),"KM risk groups":viz.km_by_risk(y,p),"Permutation importance":viz.importance_plot(importance)}
    return Dashboard("Polystat | Survival model studio").add("Survival evaluation",f"Independent holdout · {len(X)} observations",{"Holdout C-index":f"{c:.3f}","Profile":profile,"Outer folds":experiment.config.outer_folds},charts,{"Outer folds":tab,"Bootstrap":boot,"Permutation importance":importance,"Recipes":experiment.choices_},interactive=tab).export(path)
