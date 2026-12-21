"""MNRAS plots from measurements.csv. No bin selection from measured values."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from paper_style import WIDTH, TEAL, REDSHIFT, CLASSES, apply, panel

CENTRES = (.04,.06,.16)
LABELS = {"excess":"Quenching excess (%)","efficiency":"Environmental quenching efficiency (%)",
          "fractions":"Quenched fraction (%)"}
MASS = r"$\log_{10}(M_\star/M_\odot)$"
MARKS = "os^"
STYLES = ["-","--","-."]


def values(group,key):
    return np.array([float(g[key]) for g in group])


def points(ax,group,x,key,col,mark,style="-",label=None):
    y = values(group,key)
    err = values(group,key+"_se")
    line = ax.errorbar(x,100*y,yerr=100*err,marker=mark,ms=3.2,linestyle=style,
                       color=col,elinewidth=.95,capsize=2,lw=1,label=label)
    np.testing.assert_array_equal(line.lines[0].get_ydata(),100*y)
    bars = line.lines[2][0].get_segments()
    np.testing.assert_allclose([b[1,1]-b[0,1] for b in bars],200*err)


def mass_panels(fig,grid,rows,offset):
    axes = [fig.add_subplot(grid[-1,:2]),fig.add_subplot(grid[-1,2:])]
    for j,(a,key) in enumerate(zip(axes,("excess","efficiency"))):
        for k,z in enumerate(CENTRES):
            group = [r for r in rows if r["mass_plot"]=="True" and float(r["z"])==z]
            x = (values(group,"mass_lo")+values(group,"mass_hi"))/2
            points(a,group,x+(k-1)*.028,key,REDSHIFT[k],MARKS[k],STYLES[k])
        a.set_title(panel(offset+j,LABELS[key]),loc="left")
        a.set(xlabel=MASS,xlim=(9,11.55),xticks=np.arange(9,11.51,.5))
        a.set_ylim(bottom=min(0,a.get_ylim()[0]))
        a.yaxis.set_major_locator(MaxNLocator(5))
    handles = [Line2D([],[],color=REDSHIFT[k],marker=MARKS[k],ls=STYLES[k],ms=4,
                      label=f"{z-.01:.2f} ≤ z < {z+.01:.2f}") for k,z in enumerate(CENTRES)]
    fig.legend(handles=handles,ncol=3,loc="lower center",borderaxespad=.15)


def plot(out):
    apply()
    with (out/"measurements.csv").open() as f:
        rows = list(csv.DictReader(f))
    for key,name,h in [("excess","fixed-mass-quenching-A",6.58),
                       ("efficiency","fixed-mass-quenching-B",4.02),
                       ("fractions","fixed-mass-quenched-fractions",4.24),
                       ("mass","quenching-versus-mass",2.72)]:
        fig = plt.figure(figsize=(WIDTH,h))
        extended = key=="excess"
        heights = [1.36] if key=="mass" else ([1,1,1.42] if extended else [1,1])
        grid = fig.add_gridspec(len(heights),4,height_ratios=heights,
                left=.098 if key!="mass" else .065,right=.987,
                top=.89 if key=="fractions" else 1-.225/h,
                bottom=(.63 if extended or key=="mass" else .49)/h,
                hspace=.55 if extended else .415,wspace=.21)
        if key!="mass":
            axes = []
            for i,letter in enumerate("abcdefgh"):
                a = fig.add_subplot(grid[i//4,i%4],sharey=axes[0] if axes else None)
                axes.append(a)
                group = [r for r in rows if r["panel"]==letter]
                x = values(group,"z")
                if key=="fractions":
                    for c,m,ls,col in [("knot","^","-",CLASSES[-1]),("void","o","--",CLASSES[0])]:
                        points(a,group,x,c,col,m,ls,c.title())
                else:
                    points(a,group,x,key,TEAL,"D")
                    a.axhline(0,c=".45",ls=":",lw=.7)
                if i==7:
                    a.set_xlim(0,.55)
                    a.set_xticks([0,.2,.4])
                else:
                    a.set_xlim(0,max(.06,np.ceil((x.max()+.01)*20)/20))
                    a.xaxis.set_major_locator(MaxNLocator(3,prune="upper"))
                a.tick_params(labelleft=i%4==0)
                a.set_title(panel(i,group[0]["slice"].replace("-","–")),loc="left")
            if key=="fractions":
                axes[0].set_ylim(0,100)
                fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,
                           borderaxespad=.1)
            fig.text(.012,.70 if extended else .51,LABELS[key],rotation=90,va="center",fontsize=8.5)
            fig.text(.54,.417 if extended else .022,"Observed redshift",ha="center",fontsize=8.5)
        if extended or key=="mass":
            mass_panels(fig,grid,rows,8 if extended else 0)
        for ax in fig.axes:
            for series in ax.containers:
                for bars in series.lines[2]:
                    for seg in bars.get_segments():
                        if len(seg):
                            assert np.all(seg>=np.array([ax.get_xlim()[0],ax.get_ylim()[0]]))
                            assert np.all(seg<=np.array([ax.get_xlim()[1],ax.get_ylim()[1]]))
        fig.savefig(out/(name+".pdf"))
        plt.close(fig)


if __name__=="__main__":
    plot(Path(sys.argv[1]))
