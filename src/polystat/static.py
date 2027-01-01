"""Publication charts; a consistent, accessible light analytical theme."""
from contextlib import contextmanager
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,average_precision_score

COLORS={"ink":"#172c45","muted":"#65758b","blue":"#2459a6","teal":"#16857c","gold":"#c88a24","rose":"#bb4560","grid":"#e6edf4","paper":"#ffffff","navy":"#132f47"}
PALETTE=[COLORS["blue"],COLORS["teal"],COLORS["gold"],COLORS["rose"],"#7b64ad"]
@contextmanager
def theme():
    """Apply Polystat's Matplotlib typography and color settings to subsequent plots."""
    with mpl.rc_context({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":15,"axes.titleweight":"bold","axes.labelsize":10,"axes.labelcolor":COLORS["ink"],"axes.edgecolor":COLORS["grid"],"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.facecolor":"white","figure.facecolor":"white","text.color":COLORS["ink"],"xtick.color":COLORS["muted"],"ytick.color":COLORS["muted"],"grid.color":COLORS["grid"],"grid.linewidth":.8,"legend.frameon":False,"figure.dpi":125,"savefig.dpi":160,"axes.prop_cycle":mpl.cycler(color=PALETTE)}):
        yield
def _ax(title,xlabel="",ylabel="",figsize=(8,4.4)):
    """Create a Matplotlib figure and axis with the requested dimensions, title and axis labels.

    Parameters
    ----------
    title : str
        Heading shown above the result.
    xlabel : str, default=''
        Labels for the horizontal and vertical axes respectively.
    ylabel : str, default=''
        Labels for the horizontal and vertical axes respectively.
    figsize : pair, default=(8, 4.4)
        Figure width and height in inches.
    """
    fig,ax=plt.subplots(figsize=figsize,constrained_layout=True)
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel); ax.set_axisbelow(True); ax.grid(axis="x" if ylabel=="" else "y"); return fig,ax
def missingness(profile_table,top=20):
    """Plot the highest missing-value shares from a profile table using Matplotlib.

    Parameters
    ----------
    profile_table : pandas.DataFrame
        Per-variable counts and missing fractions produced by profile.
    top : int, default=20
        Maximum number of ranked entries to display.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    z=profile_table.sort_values("missing_fraction",ascending=False).head(top).sort_values("missing_fraction")
    with theme():
        fig,ax=_ax("Data quality · missing or invalid values","Share of observations",figsize=(8,max(3,top*.23)))
        ax.barh(z.index.astype(str),z.missing_fraction,color=COLORS["teal"],height=.58)
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.set_xlim(0,max(.05,z.missing_fraction.max()*1.25)); ax.bar_label(ax.containers[0],labels=[f"{v:.1%}" for v in z.missing_fraction],padding=4,color=COLORS["ink"],fontsize=9)
        return fig
def importance_plot(table,top=15):
    """Render the leading importance estimates as a static Matplotlib chart.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    top : int, default=15
        Maximum number of ranked entries to display.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    z=table.head(top).sort_values("mean_drop")
    with theme():
        fig,ax=_ax("Permutation importance","Held-out metric decrease",figsize=(8,max(3,len(z)*.4+1)))
        x=z.mean_drop.to_numpy(); ax.barh(z.feature.astype(str),x,color=[COLORS["teal"] if i>=0 else COLORS["rose"] for i in x],height=.57)
        ax.errorbar(x,np.arange(len(z)),xerr=z["std"],fmt="none",ecolor=COLORS["muted"],capsize=3,lw=1)
        ax.axvline(0,color=COLORS["ink"],lw=.8); return fig
def coefficient_plot(table,top=18,odds=False):
    """Display coefficient estimates and confidence limits, optionally exponentiated to odds ratios.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    top : int, default=18
        Maximum number of ranked entries to display.
    odds : bool, default=False
        Show exponentiated coefficients and confidence limits on the odds-ratio scale.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    key="odds_ratio" if odds else "estimate"; lo="OR_lower" if odds else "CI_lower"; hi="OR_upper" if odds else "CI_upper"
    z=table.loc[table.estimate.abs().nlargest(top).index].sort_values("estimate")
    with theme():
        fig,ax=_ax("Coefficient intervals","Odds ratio (log scale)" if odds else "Coefficient",figsize=(8,max(3,len(z)*.36+1.5)))
        y=np.arange(len(z)); x=z[key].to_numpy(); color=[COLORS["teal"] if v>=0 else COLORS["rose"] for v in z.estimate]
        ax.hlines(y,z[lo],z[hi],color=COLORS["muted"],linewidth=2); ax.scatter(x,y,c=color,s=42,zorder=3); ax.set_yticks(y,z.index.astype(str))
        ax.axvline(1 if odds else 0,color=COLORS["muted"],linestyle="--")
        if odds: ax.set_xscale("log")
        return fig
def roc_pr_plot(y,p):
    """Draw ROC and precision–recall curves from paired binary outcomes and event probabilities.

    Parameters
    ----------
    y : array-like
        Response in the same row order as X. Exclude it from the predictors.
    p : array-like
        Event probabilities in observation order. Larger values indicate higher risk.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    with theme():
        fig,axes=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
        for ax in axes: ax.grid(); ax.set_axisbelow(True); ax.set_aspect("equal",adjustable="box"); ax.set_xlim(0,1); ax.set_ylim(0,1.02)
        f,t,_=roc_curve(y,p); pr,re,_=precision_recall_curve(y,p)
        axes[0].plot(f,t,lw=2.6,color=COLORS["blue"],label=f"AUC {roc_auc_score(y,p):.3f}"); axes[0].plot([0,1],[0,1],"--",color=COLORS["muted"]); axes[0].set(title="ROC",xlabel="False positive rate",ylabel="True positive rate")
        axes[1].step(re,pr,where="post",lw=2.6,color=COLORS["teal"],label=f"AP {average_precision_score(y,p):.3f}"); axes[1].axhline(np.mean(y),ls="--",color=COLORS["muted"]); axes[1].set(title="Precision–recall",xlabel="Recall",ylabel="Precision")
        for ax in axes: ax.legend(loc="lower right")
        return fig
def bin_plot(table,bin_col,title="Risk grade profile"):
    """Plot observed volumes and event rates by the selected risk bin.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    bin_col : str
        Name of the group or grade field on the categorical axis.
    title : str, default='Risk grade profile'
        Heading shown above the result.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    z=table.copy()
    with theme():
        fig,axes=plt.subplots(2,1,figsize=(8,5.6),sharex=True,gridspec_kw={"height_ratios":[1,1.2]},constrained_layout=True)
        x=np.arange(len(z)); labels=z[bin_col].astype(str)
        axes[0].bar(x,z.frequency,color=COLORS["blue"],width=.58); axes[0].set(ylabel="Portfolio share",title=title); axes[0].yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
        axes[1].errorbar(x,z.event_rate,yerr=np.maximum(0,np.array([z.event_rate-z.ci_lower,z.ci_upper-z.event_rate])),fmt="o-",lw=2.2,capsize=4,color=COLORS["teal"],label="Observed ± Wilson CI");
        if "mean_pd" in z:
            axes[1].plot(x,z.mean_pd,marker="s",linestyle="--",color=COLORS["gold"],label="Mean predicted PD"); axes[1].legend(loc="upper right")
        axes[1].set(ylabel="Observed event rate",xlabel="Grade"); axes[1].yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); axes[1].set_xticks(x,labels,rotation=25 if len(z)>8 else 0)
        for ax in axes: ax.grid(axis="y"); ax.set_axisbelow(True)
        return fig
def stability_plot(table,bin_col):
    """Trace period-by-period risk-bin changes on static axes.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    bin_col : str
        Name of the group or grade field on the categorical axis.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    with theme():
        fig,ax=_ax("Observed default rate by period","Period","Observed rate",figsize=(9,4.7))
        for i,(label,z) in enumerate(table.groupby(bin_col,sort=True)):
            z=z.sort_values("period"); ax.plot(z.period,z.event_rate,marker="o",lw=1.8,color=PALETTE[i%len(PALETTE)],label=str(label))
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.tick_params(axis="x",rotation=40); ax.legend(ncol=min(4,table[bin_col].nunique()),loc="upper center",bbox_to_anchor=(.5,-.35)); return fig
def survival_bootstrap_plot(table):
    """Display concordance estimates with their bootstrap uncertainty in a static figure.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    z=table.sort_values("score")
    with theme():
        fig,ax=_ax("Survival discrimination · conditional bootstrap","C-index",figsize=(8,max(3,len(z)*.42+1.5)))
        y=np.arange(len(z)); ax.hlines(y,z.CI_lower,z.CI_upper,color="#88b8bb",linewidth=2.8); ax.scatter(z.score,y,color=COLORS["teal"],s=52,zorder=3); ax.set_yticks(y,z.index); ax.axvline(.5,ls="--",color=COLORS["muted"])
        return fig
def stress_heatmap(table):
    """Render the model-by-scenario performance table as a labeled Matplotlib heat map.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    z=table.copy(); vals=z.to_numpy(float)
    with theme():
        fig,ax=plt.subplots(figsize=(max(6,z.shape[1]*1.3+2),max(3,z.shape[0]*.43+1.3)),constrained_layout=True)
        img=ax.imshow(vals,cmap="YlGnBu",vmin=.4,vmax=max(.8,np.nanmax(vals)),aspect="auto")
        ax.set(title="Robustness across predefined scenarios"); ax.set_xticks(range(len(z.columns)),z.columns,rotation=30,ha="right"); ax.set_yticks(range(len(z)),z.index)
        for i in range(len(z)):
            for j in range(len(z.columns)):
                v=vals[i,j]; ax.text(j,i,f"{v:.3f}" if np.isfinite(v) else "NA",ha="center",va="center",color="white" if v>.67 else COLORS["ink"],fontsize=9)
        fig.colorbar(img,ax=ax,label="Mean held-out C-index",shrink=.82); return fig
def ale_plot(table,feature):
    """Plot the accumulated local effect of the named predictor against its observed scale.

    Parameters
    ----------
    table : pandas.DataFrame
        Input table with the labels used to locate columns.
    feature : str
        Original predictor whose marginal influence is summarized.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    with theme():
        fig,ax=_ax(f"Accumulated local effects · {feature}",feature,"Centered effect")
        ax.plot(table.value,table.ALE,color=COLORS["teal"],lw=2.5,marker="o"); ax.axhline(0,color=COLORS["muted"],ls="--"); return fig
def km_by_risk(y,risk,groups=4):
    """Estimate and draw Kaplan–Meier curves by quantile groups of the supplied risk score.

    Parameters
    ----------
    y : 2D array-like
        Two columns in order, positive follow-up duration and event flag (1 observed, 0
        right-censored).
    risk : array-like
        Predicted risk in outcome order. Higher values indicate earlier events.
    groups : int, default=4
        Number of risk strata used to display the survival curves.

    Returns
    -------
    matplotlib.figure.Figure
        Static figure ready for display or export with savefig.
    """
    from .common import survival_target
    t,e=survival_target(y); z=pd.qcut(np.asarray(risk),groups,duplicates="drop")
    with theme():
        fig,ax=_ax("Kaplan–Meier by predicted risk group","Time","Estimated survival")
        for i,label in enumerate(z.categories):
            mask=z==label; tt=t[mask]; ee=e[mask]; u=np.unique(tt); n=np.array([(tt>=x).sum() for x in u]); d=np.array([((tt==x)&ee).sum() for x in u])
            s=np.cumprod(1-d/n); ax.step(np.r_[0,u],np.r_[1,s],where="post",lw=2.2,color=PALETTE[i%len(PALETTE)],label=f"Risk group {i+1} (n={len(tt)})")
        ax.set_ylim(0,1.03); ax.legend(); return fig
