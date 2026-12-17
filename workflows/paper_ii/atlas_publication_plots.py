"""Render the publication figures from the compact JSON tables."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import numpy as np

WIDTH = 508/72.27
COLOURS = ["#176296", "#bf5100", "#00775c", "#904782"]
PHASES = ["ph018", "ph019"]
LABELS = ["λ₁", "λ₂", "λ₃", r"$\delta$", r"$q$"]
plt.rcParams.update({"font.family":"DejaVu Serif", "mathtext.fontset":"dejavuserif",
                     "font.size":9, "axes.labelsize":9.5, "xtick.labelsize":8.5,
                     "ytick.labelsize":8.5, "legend.fontsize":8.5, "legend.frameon":False,
                     "axes.linewidth":.65, "pdf.fonttype":42, "lines.linewidth":1.15,
                     "xtick.direction":"in", "ytick.direction":"in", "xtick.top":True,
                     "ytick.right":True, "figure.facecolor":"white"})


def finish(fig, folder, stem):
    for ax in fig.axes:
        ax.tick_params(which="both", top=True, right=True, width=.6)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        if not ax.containers:
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    fig.savefig(folder/(stem+".pdf"))
    fig.savefig(folder/(stem+".png"), dpi=180)
    plt.close(fig)


def reliability(folder, data):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 5.08), sharex=True, sharey=True)
    fig.subplots_adjust(left=.115, right=.985, top=.865, bottom=.106, wspace=.09, hspace=.1)
    values = np.array([data[p]["reliability"] for p in PHASES])
    lo = max(0, np.floor((values[..., :2].min()-.012)*20)/20)
    hi = np.ceil((values[..., :2].max()+.012)*20)/20
    for i, j in np.ndindex(2, 3):
        ax = axes[i,j]
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        ax.plot([lo,hi],[lo,hi],"--",color=".35",lw=.9)
        for k, (left,right) in enumerate(zip(data["edges"],data["edges"][1:])):
            ax.plot(*values[i,k,j,:,:2].T, color=COLOURS[k], marker="os^D"[k],
                    ms=3.7, ls=["-",":","-.",(0,(4,1,1,1,1,1))][k],
                    markeredgewidth=.65, mfc="white" if k%2 else COLOURS[k],
                    label=f"{left:.2f}–{right:.2f}")
        ax.text(.055,.94,f"({chr(97+i*3+j)})  {LABELS[j]}",transform=ax.transAxes,va="top")
        ax.xaxis.set_major_locator(MaxNLocator(5,prune="both"))
        ax.yaxis.set_major_locator(MaxNLocator(5,prune="both"))
        if j == 0:
            ax.set_ylabel(f"Mock {i+1}",labelpad=3)
    fig.text(.018,.49,"RMSE of posterior mean",rotation=90,va="center",fontsize=9.5)
    fig.text(.55,.017,"RMS posterior standard deviation",ha="center",fontsize=9.5)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=4,
               title="Redshift interval",columnspacing=1.35)
    finish(fig,folder,"posterior-uncertainty-reliability")


def contraction(folder, data):
    fig, axes = plt.subplots(1,5,figsize=(WIDTH,2.95),sharey=True)
    fig.subplots_adjust(left=.092,right=.99,bottom=.24,top=.82,wspace=.065)
    for j,ax in enumerate(axes):
        ax.axhline(0,color=".4",ls="--",lw=.8)
        for k,ph in enumerate([*PHASES,"Loa"]):
            low, median, high = np.array(data[ph]["contraction"])[:,j].T
            ax.errorbar(np.arange(4)+[.0,.23,-.23][k],median,yerr=[median-low,high-median],
                        fmt="osD"[k],color=[COLOURS[0],COLOURS[1],"#171717"][k],
                        ms=4.2 if k==2 else 3.6, mfc="black" if k==2 else "white",
                        lw=1.15 if k==2 else .9,capsize=1.7,label=["Mock 1","Mock 2","Loa"][k])
        ax.set(xlim=(-.55,3.55),xticks=range(4),xticklabels=["0.13","0.30","0.40","0.50"])
        ax.tick_params(axis="x",labelsize=8)
        ax.set_title(f"({chr(97+j)})  {LABELS[j]}",fontsize=9)
    axes[0].set_ylabel("Posterior contraction")
    axes[0].margins(y=.075)
    fig.text(.54,.045,"Redshift interval midpoint",ha="center",fontsize=9.5)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="upper center")
    finish(fig,folder,"posterior-contraction")


def shear(folder, data):
    fig = plt.figure(figsize=(WIDTH,6.55))
    grid = fig.add_gridspec(2,3,left=.103,right=.986,bottom=.397,top=.9,wspace=.27,hspace=.105)
    limits = [(-.55,2.8),(.06,1.18),(-.4,.53)]
    names = [r"Density contrast $\delta$",r"Shear $q$","Residual shear"]
    for i, j in np.ndindex(2,3):
        ax = fig.add_subplot(grid[i,j])
        item = data[PHASES[i]][j]
        x, web, counts = np.array(item["bins"]).T[:3]
        lim = limits[j]
        ax.set(xlim=lim,ylim=lim)
        if j==2:
            ax.axhline(0,c=".65",lw=.6)
        ax.plot(lim,lim,ls="--",lw=.8,color=".42")
        ax.plot(x,web,"o-",ms=3.4,color=COLOURS[0],label="WebNet")
        ax.plot(x,counts,"s:",ms=3.4,mfc="white",mew=.8,color=COLOURS[1],label="Neighbour counts")
        ax.text(.055,.945,f"({chr(97+i*3+j)})",transform=ax.transAxes,va="top")
        for k, value in enumerate(item["r2"]):
            ax.plot(.075,.775-.11*k,marker="os"[k],ms=3.4,color=COLOURS[k],
                    mfc="white" if k else COLOURS[k],transform=ax.transAxes)
            ax.text(.123,.815-.11*k,f"R² = {value:.3f}",color=".12",
                    transform=ax.transAxes,va="top",fontsize=8.5)
        if i==0:
            ax.set_title(names[j],fontsize=9.5,pad=5)
            ax.tick_params(labelbottom=False)
        if j==0:
            ax.set_ylabel(f"Mock {i+1}",labelpad=3)
        if i==j==0:
            fig.legend(*ax.get_legend_handles_labels(),ncol=2,loc="upper center",
                       bbox_to_anchor=(.54,1.006))
        ax.xaxis.set_major_locator(MaxNLocator(4,prune="both"))
        ax.yaxis.set_major_locator(MaxNLocator(4,prune="both"))
    fig.text(.014,.65,"Mean prediction",rotation=90,va="center",fontsize=9.5)
    fig.text(.54,.337,"Mean true value",ha="center",fontsize=9.5)
    lower = fig.add_gridspec(1,2,left=.103,right=.986,bottom=.068,top=.255,wspace=.105)
    for i,ph in enumerate(PHASES):
        ax = fig.add_subplot(lower[0,i])
        r2 = data["angular"]["phases"][ph]["all"]["r2"]
        for k,label in enumerate(["Radial counts","Counts + scrambled angles","Counts + original angles"]):
            ax.bar(np.arange(3)+(k-1)*.245,r2[k],.224,color=[".72","#ecac6c","#297795"][k],
                   edgecolor=".2",lw=.5,hatch=["","///",""][k],label=label)
        ax.set(ylim=(0,.99),yticks=np.arange(0,1,.2),xticks=range(3),
               xticklabels=[r"Density $\delta$",r"Shear $q$","Residual shear"])
        ax.text(.04,.954,f"({chr(103+i)})  Mock {i+1}",va="top",transform=ax.transAxes)
        if i==0:
            ax.set_ylabel("Galaxy-level R²")
            fig.legend(*ax.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.533,.324),
                       ncol=3,columnspacing=1.25,handlelength=1.6,fontsize=8.5)
        else:
            ax.tick_params(labelleft=False)
    finish(fig,folder,"tidal-shear-and-geometry")


if __name__=="__main__":
    folder = Path(sys.argv[1])
    data = json.loads((folder/"posterior.json").read_text())
    reliability(folder,data)
    contraction(folder,data)
    shear(folder,json.loads((folder/"shear.json").read_text()))
