"""Render two independent slices through the observer at common physical scale."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from paper_style import apply, WIDTH, CLASSES
from loa_fan import ANGLE, RADIUS, ROOT, select, read

OUT = ROOT/"docs/figures/paper_ii_loa_double_fan_print"
INK = "#111c2b"
LABEL = "#263849"


def sector(ax, sign, data):
    x,y,score,meta = data
    def xy(r,t):
        return sign*r*np.sin(np.deg2rad(t)),sign*r*np.cos(np.deg2rad(t))

    for r in range(200,int(RADIUS)+1,200):
        ax.plot(*xy(r,np.linspace(-ANGLE,ANGLE,500)),color="#b9c5d0",lw=.45)
        ax.text(*xy(r,-ANGLE-3),str(r),ha="right" if sign==1 else "left",
                va="top" if sign==1 else "bottom",color=LABEL)
    for t in range(-60,61,20):
        ax.plot(*xy(np.array([0,RADIUS]),t),color="#c9d2db",lw=.4)
        ax.text(*xy(1460,t),f"{-t:+d}°" if t else "0°",ha="center",va="center",color=LABEL)
    for t in (-ANGLE,ANGLE):
        ax.plot(*xy(np.array([0,RADIUS]),t),color="#68809b",lw=.6)
    palette=LinearSegmentedColormap.from_list("tide",CLASSES)
    order=np.random.default_rng(428).permutation(len(score))
    return ax.scatter(sign*x[order],sign*y[order],c=score[order],vmin=0,vmax=3,
                      s=.68,cmap=palette,linewidths=0,rasterized=True,zorder=3)


def render(north,south,folder=OUT):
    apply()
    fig=plt.figure(figsize=(WIDTH,7.42),facecolor="none")
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(-1460,1460),ylim=(-1540,1540),aspect="equal")
    ax.axis("off")
    dots=sector(ax,1,north)
    sector(ax,-1,south)
    for sign,name,data in [(1,"North Galactic Cap",north),(-1,"South Galactic Cap",south)]:
        ax.text(-1380,sign*1390,name,fontsize=9,weight="bold",color=INK,va="center")
        ax.text(-1380,sign*1300,f"{data[3]['plotted']:,} galaxies",color=LABEL,va="center")
    ax.text(1380,1390,"DESI  /  Loa",ha="right",fontsize=9,weight="bold",color=INK)
    ax.text(1380,1300,"BGS Bright",ha="right",color=LABEL)
    ax.text(1380,-1300,"20 Mpc slices",ha="right",color=LABEL)
    ax.text(1380,-1390,"Comoving distance [Mpc]",ha="right",color=LABEL)
    ax.scatter([0],[0],s=11,color=INK,zorder=4)
    ax.text(-345,0,"Observer",ha="right",va="center",color=LABEL)
    ax.text(910,112,"Posterior mean web type",ha="center",color=INK,fontsize=8)
    bar=fig.colorbar(dots,cax=fig.add_axes([.654,.498,.313,.014]),orientation="horizontal",ticks=[0,1,2,3])
    bar.ax.set_xticklabels(["0  Void","1  Sheet","2  Filament","3  Knot"])
    bar.ax.tick_params(colors=INK,length=0,pad=4,labelsize=8)
    bar.outline.set_visible(False)
    fig.savefig(folder/"loa-double-fan.pdf",dpi=500,transparent=True)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    north=select()
    south=select("SGC",10.,-10.)
    original=read(ROOT/"docs/figures/paper_ii_loa_fan/manifest.json")
    assert north[3]["targetid_sha256"]==original["targetid_sha256"]
    previous=read(ROOT/"docs/figures/paper_ii_loa_double_fan/manifest.json")
    for cap,data in [("NGC",north),("SGC",south)]:
        assert data[3] == previous[cap]
    render(north,south)
    meta=dict(NGC=north[3],SGC=south[3],marker_area_pt2=.68, font="DejaVu Sans", label_pt=8, heading_pt=9, transparent=True,
              orientation="NGC east left, SGC east right, independent observer-centred planes",
              selection="Southern centre chosen from footprint locator before reading environment scores")
    (OUT/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    missing=sum(d[3]["unavailable"] for d in (north,south))
    caption=rf"""\caption{{The cosmic web inferred from DESI Loa BGS Bright galaxies in the North and South Galactic Caps. The two fans share an observer and scale. Each shows a separate 20 comoving Mpc thick slice containing the local east direction and centred on $(\mathrm{{RA}},\mathrm{{Dec}})=(185^\circ,25^\circ)$ above and $(10^\circ,-10^\circ)$ below. Angles increase eastwards from each central sightline. Arcs mark projected Planck18 comoving distance in 200 Mpc steps. Each dot represents one galaxy. Colour gives the posterior mean number of tidal eigenvalues above 0.2 at $7\,h^{{-1}}\,\mathrm{{Mpc}}$ smoothing. The integer labels mark the four web classes. Different class probabilities can yield the same mean. Both slices include every supported galaxy in the sectors, with {missing:,} targets lacking posteriors omitted in total. Blank areas have no plotted tracer.}}
\label{{fig:loa-double-fan}}
"""
    (OUT/"caption.tex").write_text(caption)
    print(north[3]["plotted"],south[3]["plotted"],missing)
