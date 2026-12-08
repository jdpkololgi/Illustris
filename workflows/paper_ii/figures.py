"""Draw Paper II manuscript panels. Run build.sh inside an approved allocation."""
import argparse
import hashlib
import json
from pathlib import Path
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from prepare import ROOT, B, VAC, CFG, DEV, TABLE, CK, BLIND, PH, read, digest, example, ranks, slice_data, verify_knot

OUT = ROOT/"docs/figures/paper_ii"
OBS = ROOT.parents[1]/"GraphWeb_DESI"
NZ = ROOT/"docs/figures/astra_bgs_nz_20261130/counts.json"
SHELL = B/"p12a_blind_shell_diag/SHELL_DIAG.json"
KNOT = B/"p12a_knot_diag/KNOT_DIAG.json"
SSFR = OBS/"docs/figures/loa_v2_ssfr_v2/SSFR_ENV_V2.json"
RECEIPT = VAC/"FULL_VAC_COMPLETE.json"
WIDTH = 508/72.27
BLUE, RED = "#12668a", "#af481b"
COL = [BLUE, RED]
CLS = ["#6a5391", "#419079", BLUE, RED]
plt.rcParams.update({"font.size":8, "axes.titlesize":8, "axes.labelsize":8, "legend.fontsize":8,
                     "xtick.labelsize":8, "ytick.labelsize":8,"pdf.fonttype":42,
                     "font.family":"DejaVu Sans","mathtext.fontset":"dejavusans","axes.linewidth":.6,
                     "lines.linewidth":1.15,"axes.spines.top":False,"axes.spines.right":False,
                     "legend.frameon":False,"savefig.dpi":480,"xtick.major.width":.6,"ytick.major.width":.6})


def grid(rows, cols, height, **kwargs):
    return plt.subplots(rows, cols, figsize=(WIDTH,height),layout="constrained",**kwargs)


def title(ax, i, label):
    ax.set_title(f"({string.ascii_lowercase[i]})  {label}",loc="left")


def fig1():
    e,p,t,meta = example()
    fig,(a,b) = grid(1,2,2.45)
    a.scatter(e[:,0],e[:,1],s=7,c=BLUE,alpha=.55,linewidths=0)
    a.plot(t[0],t[1],marker="*",ms=11,color=RED,mec="black",mew=.5,label="Simulated tide")
    a.axvline(.2,c=".3",ls="--"); a.axhline(.2,c=".3",ls=":")
    a.set(xlabel=r"$\lambda_1$",ylabel=r"$\lambda_2$",aspect="equal")

    title(a,0,"Joint draws")
    b.bar(["Void","Sheet","Filament","Knot"],p,color=CLS,width=.65)
    b.set(ylabel="Class probability",ylim=(0,1))
    for i,v in enumerate(p):
        b.text(i,v+.03,f"{round(v*len(e))}/{len(e)}",ha="center")
    title(b,1,"Full-triplet classification")
    cap = rf"Joint tidal-eigenvalue draws for development galaxy {meta['parent_node_id']} in ph012. The star marks the simulated tide. The lines mark $\lambda_{{\rm th}}=0.2$. Draws to the right of the vertical line are knots. Draws on or to its left and above the horizontal line are filaments. Below the horizontal line, $\lambda_3$ distinguishes sheets from voids. Bars give the fraction of all {len(e)} complete triplets in each class."
    return fig,cap,[DEV/"PREPARED.json",DEV/"DEPLOYMENT_RESULT.json",DEV/"ph012_rows.npz",TABLE,CK,CFG,meta["shard"]],dict(**meta,probabilities=p.tolist(),truth=t.tolist(),all_draw_shards=str(DEV/"draws/adopted_fold_rank*.npz"),selection="ph012 adopted/fold, both probabilities in [0.25,0.65], minimum parent_node_id then cap then table index; truth read after selection",weights="equal draws")


def fig2():
    fig,a=grid(1,1,2.05)
    a.set(xlim=(0,1),ylim=(0,1)); a.axis("off")
    x=[.105,.365,.625,.89]
    def box(cx,cy,s,c):
        a.add_patch(FancyBboxPatch((cx-.100,cy-.091),.200,.182,boxstyle="round,pad=0.005,rounding_size=0.01",facecolor=c,edgecolor=".4",lw=.65))
        a.text(cx,cy,s,ha="center",va="center")
    def arrow(x1,y1,x2,y2,ls="-"):
        a.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="-|>",lw=.8,ls=ls,color=".23",shrinkA=0,shrinkB=0))
    for y,l,labels,color in [(.74,"(a)  Simulations",["Redshift-space counts\nand survey response","Encoder fitted on\nother phases","Omitted-phase tide\nestimate + response","Fit conditional\nposterior"],"#e2eff4"),
                             (.19,"(b)  Loa",["Observed counts\nand randoms","Response + fold encoder\nassigned by spatial core","Evaluate frozen\nposterior","Draws, quantiles and\nclass probabilities"],"#f5e9e0")]:
        a.text(.004,y+.132,l,fontweight="bold")
        for i,label in enumerate(labels):
            box(x[i],y,label,color)
            if i: arrow(x[i-1]+.108,y,x[i]-.109,y)
    a.text(.89,.021,"Indexed by TARGETID",ha="center")
    a.text(.88,.972,"Same-galaxy real-space tide",ha="center")
    arrow(.89,.92,.89,.845)
    arrow(.365,.64,.365,.294,"--")
    a.text(.376,.472,"Fixed weights",va="center")
    arrow(.885,.637,.632,.296,"--")
    a.text(.82,.455,"Frozen fit",ha="left")
    return fig,r"Construction and application of the per-galaxy estimator. Each mock galaxy pairs an omitted-phase prediction and survey-response descriptors with a real-space tidal label. Dashed arrows show the trained transformations carried to Loa, where each spatial core receives a fixed fold encoder. The observed counts and footprint determine the inputs to the catalogue posterior.",[CFG,RECEIPT],dict(selection="schematic of frozen deployment")


def fig3():
    d=read(NZ); edges=np.array(d["edges"])
    fig,ax=grid(2,2,3.35,sharex=True,sharey="row",gridspec_kw={"height_ratios":[1.6,1]})
    for i,(cap,area) in enumerate(zip(d["cap_order"],d["area_deg2"])):
        loa,mock=[np.array(d["counts"][n][i]) for n in ("Loa","Our post-FA")]
        for v,lab,c,ls in [(loa,"Loa",".2","-"),(mock,"Kibo ph000",BLUE,"--")]:
            ax[0,i].stairs(v/(area*np.diff(edges)),edges,baseline=None,label=lab,color=c,ls=ls)
        ax[1,i].axhline(1,c=".45",ls=":")
        ax[1,i].stairs(mock/loa,edges,baseline=None,color=BLUE)
        ax[1,i].set(xlabel="Observed redshift",xlim=(.01,.55))
        title(ax[0,i],i,cap);title(ax[1,i],i+2,cap)
    ax[0,0].legend(); ax[0,0].set_ylabel(r"$\mathrm{d}N/(\mathrm{d}z\,\mathrm{d}\Omega)$ [deg$^{-2}$]")
    ax[1,0].set_ylabel("Mock / Loa")
    caption=r"Observed BGS Bright surface density per unit redshift in Loa and the assigned DA2 Kibo AltMTL ph000 production mock. Counts have unit weight in bins of $\Delta z=0.01$. Both catalogues use the same random-supported HEALPix pixels ($N_{\rm side}=256$) with matching cap and photometric system, covering %.1f and %.1f deg$^2$ in the SGC and NGC, respectively. Loa uses Bright targets with galaxy spectra, ZWARN zero and $\Delta\chi^2\ge25$. Lower panels give the assigned-mock to Loa count ratio." % tuple(d["area_deg2"])
    return fig,caption,[NZ],{k:d[k] for k in ("mask_sha256","selections","split_type","files","phase","area_deg2","footprint_method")}


def fig4():
    data,row_hash=ranks(); shell=read(SHELL)
    fig,ax=grid(2,3,3.75,sharey="row")
    coords=[r"$\lambda_1$",r"$\mathrm{softplus}^{-1}(\lambda_2-\lambda_1)$",r"$\mathrm{softplus}^{-1}(\lambda_3-\lambda_2)$"]
    for j in range(3):
        a,b=ax[:,j]; a.axhline(0,c=".5",ls=":"); b.axhline(0,c=".5",ls=":")
        for i,ph in enumerate(PH):
            vals=np.arange(257)/256
            ecdf=np.searchsorted(np.sort(data[ph][:,j]),vals,side="right")/len(data[ph])
            # Each jump has two one-sided ECDF-minus-uniform values.
            u=np.repeat(vals,2)
            v=np.column_stack((np.r_[0.,ecdf[:-1]],ecdf)).ravel()-u
            a.plot(u,v,color=COL[i],ls=["-","--"][i],lw=.8,label=ph)
            ends=np.array(shell[ph]["shell_z"])
            b.errorbar(ends.mean(axis=1),shell[ph]["v2"][f"l{j+1}"]["shell_mean_bias"],xerr=np.diff(ends).ravel()/2,
                       color=COL[i],marker=["o","s"][i],mfc=["white",RED][i],ms=3,ls=["-","--"][i],lw=.8)
        title(a,j,coords[j]); title(b,j+3,rf"$\lambda_{j+1}$")
        a.set(xlabel="Posterior rank",xlim=(0,1)); b.set(xlabel="Observed redshift",xlim=(0,.56))
    ax[0,0].set_ylabel("Rank CDF − uniform");ax[1,0].set_ylabel("Mean posterior − truth")
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc="outside upper center",ncol=2)
    return fig,r"Blind posterior ranks in ph018 and ph019. Upper panels show the empirical rank CDF minus uniform for the three registered softplus coordinates, using equal weight per eligible galaxy. Both phases failed the registered rank criterion. Lower panels show the later shell diagnostic in physical eigenvalues, averaging posterior mean minus truth with natural weights. Horizontal bars span the redshift bins. All three means shift down in the outer shell of ph019.",[BLIND/"readout/BLIND_RESULT.json",BLIND/"predictions/BOTH_PHASES_FROZEN.json",BLIND/"truth/TRUTH_JOIN_COMPLETE.json",SHELL,CFG,CK],dict(sorted_targetid_int64_le_sha256=row_hash,rows={ph:len(r) for ph,r in data.items()},selection="registered truth-eligible, row identities checked against prediction seal; unweighted ranks, natural-weight physical biases")


def fig5():
    d=read(KNOT); counts={ph:verify_knot(ph,d[ph]) for ph in PH}; fig,ax=grid(2,2,3.45,sharex="col",gridspec_kw={"height_ratios":[2,1]})
    ax[0,0].plot([0,1],[0,1],ls=":",color=".45")
    ax[0,1].axvline(.2,ls=":",color=".45")
    for i,ph in enumerate(PH):
        kw=dict(color=COL[i],marker=["o","s"][i],ls=["-","--"][i],ms=3,mfc=["white",RED][i],label=ph)
        rel=d[ph]["knot_reliability"]; rec=d[ph]["true_knots_by_truth_l1"]
        x=[r["mean_p"] for r in rel]
        ax[0,0].plot(x,[r["observed"] for r in rel],**kw)
        ax[1,0].plot(x,[r["n"] for r in rel],**kw)
        x=[r["l1"][0] for r in rec]
        ax[0,1].plot(x,[r["recall"] for r in rec],**kw)
        ax[1,1].plot(x,[100*r["share_of_knots"] for r in rec],**kw)
    for i,(a,s) in enumerate(zip(ax.flat,["Knot reliability","True knots","Reliability-bin population","Share of true knots"])):
        title(a,i,s)
    ax[0,0].legend();ax[0,0].set_ylabel("Observed knot frequency");ax[0,1].set_ylabel("Argmax knot recall")
    ax[1,0].set(xlabel="Assigned knot probability",ylabel="Galaxies",yscale="log")
    ax[1,1].set(xlabel=r"True $\lambda_1$ (bin lower edge)",ylabel="Weighted share [%]")
    for a in ax[0]: a.set_ylim(-.04,1.04)
    ax[1,1].set_xticks([.2,.3,.4,.5,.6])
    return fig,r"Reliability of assigned knot probabilities (left) and recovery of true knots by the most probable class (right) in the frozen blind samples. The diagonal denotes perfect reliability. Points at right mark lower edges of true-$\lambda_1$ bins with edges 0.2, 0.25, 0.3, 0.4, 0.6 and 9. The vertical line marks the class threshold. Lower panels show unweighted counts in probability bins of width 0.1 and the natural-weight share of true knots in each eigenvalue bin. Reliability and recall use the original natural weights.",[KNOT,BLIND/"truth/TRUTH_JOIN_COMPLETE.json",BLIND/"predictions/BOTH_PHASES_FROZEN.json"],dict(true_knot_bin_counts=counts,selection="eligible blind rows, original bins, probability bins retained at n>20",weights="natural")


def fig6():
    d=slice_data(); ok=d["support"]
    fig,ax=grid(1,2,2.8,sharex=True,sharey=True)
    for i,(a,k,lab,cm) in enumerate(zip(ax,["p","width"],["Filament probability",r"$Q_{84}(\lambda_1)-Q_{16}(\lambda_1)$"],["viridis","magma"])):
        a.scatter(d["ra"][~ok],d["z"][~ok],s=6,marker="x",color=".52",linewidths=.55,rasterized=True)
        vmax=1 if i==0 else d[k][ok].max()
        m=a.scatter(d["ra"][ok],d["z"][ok],s=2.4,c=d[k][ok],cmap=cm,vmin=0,vmax=vmax,linewidths=0,rasterized=True)
        fig.colorbar(m,ax=a,location="top",shrink=.88,pad=.06,label=lab)
        a.set(xlabel="Right ascension [deg]",xlim=(130,150),ylim=(.10,.25))
        a.set_xticks([130,135,140,145,150]); a.set_yticks([.10,.15,.20,.25])
        title(a,i,"NGC")
    ax[0].set_ylabel("Observed redshift")
    cap=rf"The same {len(ok):,} NGC Loa galaxies in observed redshift and right ascension, coloured by filament probability and by the full width of the central 68 per cent marginal interval for $\lambda_1$. The strip spans $130^\circ\leq\mathrm{{RA}}<150^\circ$, $-9^\circ\leq\mathrm{{Dec}}<-8^\circ$ (one degree thick) and $0.10\leq z<0.25$. All targets in the slice are displayed. Of these, {int((~ok).sum()):,} lack posterior support and are shown as grey crosses."
    return fig,cap,[RECEIPT,VAC/read(RECEIPT)["catalogue"]],dict(selection="NGC RA [130,150), z [0.10,0.25); lowest integer one-degree Dec bin from -20 to 79 with at least 500 galaxies and five unsupported: [-9,-8); all rows, no weights or thinning",n=len(ok),unsupported=int((~ok).sum()),id_sha256=hashlib.sha256(np.sort(d["ids"]).astype("<i8").tobytes()).hexdigest())


def fig7():
    from quenching import JOIN, pooled_errors
    d=read(SSFR); errors=pooled_errors(d);fig,ax=grid(2,4,3.8,sharex=False,sharey=True)
    fig.get_layout_engine().set(wspace=.09)
    for i,(key,vals) in enumerate(d["slices"].items()):
        a=ax.flat[i]; v=vals["Knot"]
        artist=a.errorbar(v["z"],v["pp"],yerr=v["err"],marker="o",ms=3,c=RED if i==6 else BLUE,capsize=2)
        np.testing.assert_array_equal(artist.lines[0].get_ydata(),v["pp"])
        segments=artist.lines[2][0].get_segments()
        np.testing.assert_allclose([s[1,1]-s[0,1] for s in segments],2*np.array(v["err"]))
        right = max(.06,np.ceil((max(v["z"])+.01)*20)/20)
        a.set_xlim(0,right); a.xaxis.set_major_locator(plt.MaxNLocator(3,prune="upper"))
        title(a,i,key.replace("-","–"))
    a=ax.flat[7]; pooled=d["raw_vs_matched"]
    z=[sum(map(float,k.split("-")))/2 for k in pooled]
    a.errorbar(z,[v["matched_pp"] for v in pooled.values()],yerr=errors,color=".2",marker="D",ms=3,capsize=2)
    title(a,7,"Pooled")
    a.set_xlim(0,.55); a.set_xticks([0,.2,.4])
    for a in ax.flat:
        a.axhline(0,c=".5",ls=":",lw=.7)
    fig.supxlabel("Observed redshift",fontsize=8)
    fig.supylabel("Knot − void quenched fraction [percentage points]",fontsize=8)
    return fig,r"Mass-matched knot-minus-void difference in quenched fraction for the Loa--Zou CIGALE join, with quenching defined by $\log_{10}(\mathrm{sSFR}/\mathrm{yr}^{-1})<-11$. Panels (a)--(g) give $\log_{10}(M_\star/M_\odot)$ intervals, using class-probability weights and matching in 0.05-dex mass cells. Adjacent $\Delta z=0.02$ bins are shown where the whole slice is complete and the sample passes the population cut. Error bars are 48-region spatial jackknife uncertainties. Panel (g) isolates the highest mass slice. Panel (h) pools complete masses above the rising floor in wider adjacent bins. Its error bars use the same jackknife, recomputed from the joined catalogue.",[SSFR,JOIN,JOIN.with_name("JOIN.json"),OBS/"workflows/presentation/loa_v2_ssfr_env_v2.py"],dict(mass_complete_z_ranges={key:[round(min(v["Knot"]["z"])-.01,2),round(max(v["Knot"]["z"])+.01,2)] for key,v in d["slices"].items()},selection="saved slices.Knot and raw_vs_matched.matched_pp",weights="P_WEB, population-weighted matched mass cells",errors="48 spatial regions, delete one; all archived fixed-slice estimates/errors and pooled estimates replayed",pooled_errors_pp=errors)
