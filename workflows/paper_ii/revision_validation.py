"""Descriptive blind diagnostics and the independent old-slice audit."""
import numpy as np
import matplotlib.pyplot as plt
from figures import grid,title,BLUE,RED,PH,read,KNOT,SHELL
from revision_maps import CACHE, OUT
COLS = ("Void", "Sheet", "Filament", "Knot")

from paper_style import MOCKS

STYLES=[dict(color=BLUE,ls="-",marker="o"),dict(color=RED,ls="--",marker="s")]


def calibration():
    r=read(OUT/"blind_readout.json");fig,axes=grid(2,2,4.65)
    edges=np.array(r["bins"]);expected=np.histogram(np.arange(257)/256,edges)[0]/257
    coords=[r"$\lambda_1$",r"$\mathrm{softplus}^{-1}(\lambda_2-\lambda_1)$",r"$\mathrm{softplus}^{-1}(\lambda_3-\lambda_2)$"]
    t=axes.flat[3];t.plot([0,1],[0,1],c=".55",ls=":")
    for j,ph in enumerate(PH):
        d=np.load(CACHE/f"{ph}_cal.npz")
        for i,(a,h) in enumerate(zip(axes.flat,d["hist"])):
            if j==0:a.stairs(expected*100,edges,baseline=None,ls=":",color=".5",label="Uniform discrete rank")
            a.stairs(h/h.sum()*100,edges,baseline=None,color=STYLES[j]["color"],ls=STYLES[j]["ls"],label=ph)
            title(a,i,coords[i]);a.set(xlabel="Fraction of draws below truth",ylabel="Galaxies per bin [%]",xlim=(0,1))
        t.plot(d["alpha"],d["ecp"],ls=STYLES[j]["ls"],c=STYLES[j]["color"],label=ph)
    title(t,3,"Joint TARP coverage");t.set(xlabel="Nominal coverage",ylabel="Empirical coverage",xlim=(0,1),ylim=(0,1))
    fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=3,loc="outside upper center")
    cap=r"Blind validation against true mock eigenvalues. Panels (a)--(c) show unweighted ranks from 256 draws in the registered coordinates \citep{Cook2006,Talts2018}. Dotted steps give the descriptive uniform reference for the discrete ranks. The strict KS criterion failed in both phases. The largest mean-rank shift in ph018 is upward in the first gap (0.5072). In ph019 the first gap shifts down (0.4969). Panel (d) compares joint empirical and nominal coverage using random reference points \citep{Lemos2023}. We replay the first 10,000 eligible rows per phase in their frozen order with equal weights. The checkpoint standardises the three target coordinates. TARP then rescales each coordinate by its truth range and uses Euclidean distance to one uniform unit-cube reference per galaxy (seed 42, no bootstrap). The largest signed departures are $-0.0171$ at 0.789 in ph018 and $+0.0129$ at 0.590 in ph019, both within the registered 0.05 tolerance. The diagonal is an identity reference. Galaxies share spatial structure. No independent-galaxy uncertainty bands are shown."
    return fig,cap,dict(source="blind_readout.json")


def reliability(source=OUT/"blind_readout.json"):
    data=read(source)["phases"]
    fig=plt.figure(figsize=(508/72.27,5.75),layout="constrained")
    gs=fig.add_gridspec(2,2);handles=[]
    for i,name in enumerate(COLS):
        sub=gs[i//2,i%2].subgridspec(2,1,height_ratios=[2.4,1],hspace=.035)
        a=fig.add_subplot(sub[0]);b=fig.add_subplot(sub[1],sharex=a)
        a.plot([0,1],[0,1],c=".5",ls=":")
        for j,ph in enumerate(PH):
            rows=data[ph]["reliability"][name]
            n=np.array([r["n"] for r in rows]);x=np.array([r["p"] for r in rows],float);y=np.array([r["frequency"] for r in rows],float)
            s=STYLES[j]
            line,=a.plot(x,y,ls=s["ls"],c=s["color"],label=MOCKS[j])
            for small in (False,True):
                keep=(n>0)&((n<=20)==small)
                a.scatter(x[keep],y[keep],marker=s["marker"],s=11,edgecolors=s["color"],facecolors="white" if small else s["color"],lw=.7,zorder=4)
            b.plot(np.arange(.05,1,.1)+(j-.5)*.018,n,**s,ms=3,mfc="white" if j else BLUE,lw=.8)
            if i==0:handles.append(plt.Line2D([],[],**s,ms=4))
        a.tick_params(labelbottom=False);a.set(xlim=(-.025,1.025),ylim=(-.04,1.04),ylabel="Observed fraction")
        b.set(yscale="symlog",ylim=(-.1,40000),yticks=[0,10,1000],yticklabels=["0","10","1000"],xlabel="Assigned class probability",ylabel="Rows")
        title(a,i,name)
    fig.legend(handles,MOCKS,loc="outside upper center",ncol=2)
    return fig,r"Reliability of the four class probabilities in the frozen blind samples. Each point compares the natural-weight mean assigned probability with the natural-weight frequency of the true class. The diagonal denotes equality. Both phases use the same ten probability bins, with unity included in the last bin. Open points denote 1--20 galaxies. Empty bins have no frequency estimate. Lower strips give unweighted counts, including zero, with small horizontal offsets to distinguish phases.",dict(source="blind_readout.json")


def shell(source=SHELL):
    fig,axs=grid(1,3,2.25,sharey=True);d=read(source)
    for i,a in enumerate(axs):
        a.axhline(0,color=".5",ls=":")
        for ph,s in zip(PH,STYLES):
            edges=np.array(d[ph]["shell_z"])
            a.errorbar(edges.mean(1),d[ph]["v2"][f"l{i+1}"]["shell_mean_bias"],xerr=np.diff(edges).ravel()/2,**s,label=MOCKS[PH.index(ph)],ms=4)
        title(a,i,rf"Physical $\lambda_{i+1}$");a.set_xlabel("Observed redshift")
    axs[0].set_ylabel("Mean posterior − truth");fig.legend(*axs[0].get_legend_handles_labels(),loc="outside upper center",ncol=2)
    return fig,r"Post-readout localisation in physical eigenvalue coordinates. Each point gives the natural-weight mean of posterior mean minus true mock eigenvalue. Horizontal bars span the registered redshift shells. All three posterior means are displaced downward in the outer shell of Mock 2. This measures mock bias. Coverage in DESI remains unknown.",dict(source=str(SHELL))


def recall():
    fig,a=plt.subplots(figsize=(84/25.4,2.45),layout="constrained");d=read(KNOT)
    a.axvline(.2,ls=":",color=".35")
    for ph,s in zip(PH,STYLES):
        rows=d[ph]["true_knots_by_truth_l1"];a.plot([r["l1"][0] for r in rows],[r["recall"] for r in rows],**s,label=MOCKS[PH.index(ph)],ms=4)
    a.set(xlabel=r"True $\lambda_1$ (bin lower edge)",ylabel="Knot recall",ylim=(0,1));a.legend()
    return fig,r"Recovery of true mock knots by the most probable class. Points give natural-weight recall in bins with edges 0.2, 0.25, 0.3, 0.4, 0.6 and 9. The dotted line marks the knot threshold.",dict(source=str(KNOT))


def old_slice():
    d=np.load(CACHE/"old.npz");fig,axes=grid(2,2,4.45)
    a,b,c,e=axes.flat
    a.stairs(d["nr"],d["edges"],baseline=None,color=BLUE);a.set(ylabel="Randoms per degree",xlabel="Right ascension [deg]")
    for key,col,ls in [("parent",".2","-"),("quality",BLUE,"--"),("supported",RED,":")]:
        b.stairs(d[key],d["edges"],baseline=None,color=col,ls=ls,label=key.capitalize())
    b.set(ylabel="Galaxies per degree",xlabel="Right ascension [deg]");b.legend()
    ok=d["ok"];c.scatter(d["ra"][ok],d["z"][ok],s=2,lw=0,rasterized=True,c=BLUE);c.scatter(d["ra"][~ok],d["z"][~ok],s=6,marker="x",lw=.6,c=".4")
    c.axhspan(.155,.156,color=RED,alpha=.4);c.set(xlabel="Right ascension [deg]",ylabel="Observed redshift")
    for h,col,ls,lab in zip(d["zh"],[".5",RED,BLUE],[":","-","--"],["−10 to −9°","−9 to −8°","−8 to −7°"]):
        e.stairs(h,d["zz"],baseline=None,color=col,ls=ls,label=lab)
    e.set(xlim=(.147,.165),xticks=[.148,.153,.158,.163],xlabel="Observed redshift",ylabel="Rows per Δz = 0.001");e.legend()
    for i,(ax,lab) in enumerate(zip(axes.flat,["Random footprint","Selection stages","Original strip","Neighbouring strips"])):title(ax,i,lab)
    return fig,r"Audit of the previous Loa slice, $130^\circ\le {\rm RA}<150^\circ$, $-9^\circ\le {\rm Dec}<-8^\circ$, $0.10\le z<0.25$. Random counts sum the 18-catalogue angular map by pixel centre. Parent counts require a Bright target with a redshift in the interval. The spectroscopic-quality cut leaves 1,749 of 1,764. All lie on supported target pixels. For 81 targets (crosses) the containing cell centre falls outside angular support. The highlighted redshift bin contains 43 distinct catalogue redshifts. The northern neighbouring strip also shows an excess there. The southern strip contains just six galaxies across the full redshift interval. A common rounded value cannot explain the feature. Its physical origin remains ambiguous.",dict(source="old_slice.json")
