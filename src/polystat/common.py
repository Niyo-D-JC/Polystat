"""Shared contracts, reproducible randomness, and R-style printable results."""
from dataclasses import dataclass, field
import html
import numpy as np
import pandas as pd

DEFAULT_RANDOM_STATE = 102
def rng(seed=DEFAULT_RANDOM_STATE):
    return np.random.default_rng(seed)
def finite(a, ndim=None):
    a=np.asarray(a,float)
    if (ndim is not None and a.ndim!=ndim) or not np.isfinite(a).all():
        raise ValueError("Expected a finite numeric array of the specified dimension.")
    return a
def binary(y):
    a=finite(y,1)
    if not np.isin(a,[0,1]).all() or len(np.unique(a))<2:
        raise ValueError("Binary response must have both 0 and 1.")
    return a.astype(int)
def survival_target(y):
    a=finite(y,2)
    if a.shape[1]!=2 or not len(a) or (a[:,0]<=0).any() or not np.isin(a[:,1],[0,1]).all():
        raise ValueError("Survival target: positive duration and 0/1 event, in that order.")
    return a[:,0],a[:,1].astype(bool)
def bh(p):
    p=np.asarray(p,float); out=np.full(len(p),np.nan); idx=np.flatnonzero(np.isfinite(p))
    if len(idx):
        order=idx[np.argsort(p[idx])]; ranks=np.arange(1,len(idx)+1)
        out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(idx)/ranks)[::-1])[::-1])
    return out
def significance(p):
    return "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "." if p<.1 else " " if np.isfinite(p) else "NA"

@dataclass
class StatisticalSummary:
    title:str
    statistics:dict=field(default_factory=dict)
    tables:dict=field(default_factory=dict)
    notes:list=field(default_factory=list)
    def __str__(self):
        header=[self.title,"="*len(self.title)]
        header += [f"{k:<28} {v:.6g}" if isinstance(v,(float,np.floating)) else f"{k:<28} {v}" for k,v in self.statistics.items()]
        for name,table in self.tables.items():
            header += ["",name,table.to_string(index=True,float_format=lambda x:f"{x:.5g}")]
        if self.notes: header += ["","Notes:",*["- "+n for n in self.notes]]
        return "\n".join(header)
    def to_html(self):
        parts=[f"<h2>{html.escape(self.title)}</h2>","<dl>"]
        parts.extend(f"<dt>{html.escape(str(k))}</dt><dd>{html.escape(str(v))}</dd>" for k,v in self.statistics.items())
        parts.append("</dl>")
        for name,table in self.tables.items(): parts.extend([f"<h3>{html.escape(name)}</h3>",table.to_html(escape=True,float_format=lambda x:f"{x:.5g}")])
        parts.extend(f"<p>{html.escape(n)}</p>" for n in self.notes)
        return "\n".join(parts)
    def _repr_html_(self): return self.to_html()

def save_model(model,path):
    """Persist a fitted object locally. Do not load untrusted joblib files."""
    import joblib
    from pathlib import Path
    p=Path(path); joblib.dump(model,p); return p

def load_model(path,expected_type=None):
    """Only for files you trust: joblib deserialization can execute code."""
    import joblib
    m=joblib.load(path)
    if expected_type is not None and not isinstance(m,expected_type): raise TypeError("Unexpected serialized model type.")
    return m
