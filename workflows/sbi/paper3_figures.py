"""Reproduce Paper III artwork from frozen products. Run from the repository root."""
import hashlib
import json
import os
import string
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from astropy.io import fits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from workflows.sbi.e2e_coupled_coordinates import sky_mpc_h, redshift
from workflows.abacus_tweb.p3br_build_random_response import galactic_cap

A = Path("/pscratch/sd/d/dkololgi/abacus")
F = A / "e2e_field_v3"
B = F / "lowz_cfm_blind_confirmation_v1"
E = REPO / "docs/evidence"
AUDIT = E / "paper3_audit_20261128"
OUT = REPO / "docs/figures/paper3_rasti"
FULL = 508 / 72.27
TEAL, RUST, BLUE, GREY = "#006c67", "#aa4926", "#445f92", "#626776"
FIELDS = [r"$\rho/\bar\rho$", r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$"]
UNIT = r"$h^{-1}$ Mpc"
PHASES = ["ph006", "ph012", "ph013", "ph018", "ph019"]
manifest = {}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 8, "pdf.fonttype": 42, "axes.linewidth": .6,
                     "lines.linewidth": 1.1, "lines.markersize": 4,
                     "xtick.major.width": .6, "ytick.major.width": .6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 500,
                     "figure.constrained_layout.w_pad": .04,
                     "figure.constrained_layout.h_pad": .04})


def read(path):
    return json.loads(path.read_text())


def title(ax, i, label):
    ax.set_title(f"({string.ascii_lowercase[i]})  {label}", loc="left")


def field_image(ax, data, extent, norm, cmap):
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad("#cfcfcf")
    return ax.imshow(data.T, origin="lower", extent=extent, cmap=palette,
                     norm=norm, interpolation="nearest", aspect="equal")


def loa():
    base = F / "lowz_loa_response_61911856/NGC"
    maps = base / "map_62099144"
    receipt = read(maps / "MAP_COMPLETE.json")
    assert receipt["passed"] and len(receipt["receipts"]) == 32
    release = read(REPO/"configs/lowz_cfm_confirmation_release_v1.json")
    assert read(base/"predictions/draw_000/INPUTS.json")["method"] == release["method_sha256"]
    draw = base / "predictions/draw_001/density"
    assert hashlib.sha256((draw / "COMPLETE.json").read_bytes()).hexdigest() == receipt["receipts"][1][0]
    with h5py.File(maps / "CAP_MAP.h5") as src, h5py.File(draw / "FIELD.h5") as other:
        origin = src.attrs["origin_mpc_h"]
        dx = src.attrs["cell_mpc_h"]
        np.testing.assert_allclose(origin, other.attrs["origin_mpc_h"])
        assert src.attrs["class_order"] == "void,sheet,filament,knot"
        assert (src.attrs["draws"], src.attrs["threshold"], src.attrs["smoothing_mpc_h"]) == (32, .2, 7)
        # Fixed physical anchor toward the low-redshift northern sky, before reading any fields.
        start = np.floor(([-340., -65., 110.] - origin) / dx).astype(int)
        ix, iy, iz = start
        sl = (slice(ix, ix+32), slice(iy, iy+32), iz)
        lower = origin + start*dx
        upper = lower + dx*np.array([32, 32, 1])
        mask = src["shell"][sl] >= 0
        imgs = [src["rho_draw0"][sl], other["rho"][(0, *sl)], src["web_probability"][(*sl, 2)]]
        assert mask.any() and np.all(imgs[2][mask]*32 == np.rint(imgs[2][mask]*32))
    obs = F / "lowz_loa_preparation_61911547/OBSERVED.fits"
    positions = []
    # Maximum radius at a box corner bounds the FITS preselection exactly.
    zmax = redshift(np.linalg.norm(np.maximum(abs(lower), abs(upper))))
    with fits.open(obs, memmap=True) as hdus:
        rows = hdus[1].data
        for off in range(0, len(rows), 200000):
            chunk = rows[off:off+200000]
            z = chunk["Z"]
            take = (z >= .01) & (z < .55) & (z <= zmax)
            ra, dec = chunk["RA"][take], chunk["DEC"][take]
            xyz = sky_mpc_h(ra, dec, z[take])
            inside = ((xyz >= lower) & (xyz < upper)).all(1) & galactic_cap(ra, dec).astype(bool)
            xy = xyz[inside, :2]
            indices = np.floor((xy-lower[:2])/dx).astype(int)
            positions.append(xy[mask[tuple(indices.T)]])
    xy = np.concatenate(positions)
    assert len(xy)
    extent = [lower[0], upper[0], lower[1], upper[1]]
    fig, axs = plt.subplots(2, 2, figsize=(FULL, 6.55), layout="constrained", sharex=True, sharey=True)
    a,b,c,d = axs.ravel()
    field_image(a, np.where(mask, 1., np.nan), extent, Normalize(0,1), "Greys_r")
    a.scatter(*xy.T, s=.8, linewidths=0, color="#21242a", rasterized=True)
    for ax, label, i in zip(axs.flat, ["BGS_BRIGHT galaxies","Matter draw 0","Matter draw 1","Filament probability"], range(4)):
        title(ax,i,label)
    limits = np.quantile(np.concatenate([im[mask] for im in imgs[:2]]), [.01,.99])
    for ax, im in zip([b,c], imgs[:2]):
        artist = field_image(ax,np.where(mask,im,np.nan),extent,Normalize(*limits),"viridis")
    pr = field_image(d,np.where(mask,imgs[2],np.nan),extent,Normalize(0,1),"magma")
    # Put colour scales below the maps in separate columns.
    fig.colorbar(artist,ax=c,location="bottom",shrink=.8,label=r"Matter density  $\rho/\bar\rho$",extend="both",pad=.12)
    fig.colorbar(pr,ax=d,location="bottom",shrink=.8,label="Fraction classified as filament",pad=.12)
    for ax in (a,c): ax.set_ylabel(f"Y ({UNIT})")
    for ax in (c,d): ax.set_xlabel(f"X ({UNIT})")
    manifest[1] = dict(a=str(obs), b=str(maps/"CAP_MAP.h5")+":rho_draw0", c=str(draw/"FIELD.h5")+":rho",
                       d=str(maps/"CAP_MAP.h5")+":web_probability[...,2]", cap="Loa NGC", draw_ids=[0,1],
                       vote_ids=list(range(32)), support="shell >= 0 in CAP_MAP", selected_by="fixed Cartesian anchor (-340,-65,110), snapped down to grid; 32 x 32 x 1 cells",
                       lower=lower.tolist(),upper=upper.tolist(), galaxies=len(xy), density_limits=limits.tolist(),
                       units="Mpc/h; R7 rho/mean; probability",display="nearest cell; pooled supported 1st/99th percentiles")
    return fig


def counts():
    path = REPO/"docs/figures/lowz_loa_transfer_61911856/counts.json"
    data = pd.DataFrame(read(path))
    fig, axes = plt.subplots(2,2,figsize=(FULL,3.5),sharex=True,sharey="row",layout="constrained")
    for j,cap in enumerate(["NGC","SGC"]):
        ax,ratio = axes[:,j]
        for i,(ph,color,marker) in enumerate(zip(PHASES[:3],[TEAL,RUST,BLUE],["o","s","^"])):
            rows=data[(data.phase==ph)&(data.cap==cap)]
            edges=np.array(rows.z.tolist())
            x=edges.mean(1)
            np.testing.assert_allclose(rows.loa/rows.mock,rows.ratio)
            if i==0:
                obs=rows.loa.to_numpy()
                ax.stairs(obs/1e6,np.r_[edges[:,0],edges[-1,1]],baseline=None,color="black",label="Loa")
            np.testing.assert_array_equal(obs,rows.loa)
            ax.plot(x,rows.mock/1e6,marker=marker,ls=["-","--",":"][i],color=color,label=ph)
            ratio.plot(x,rows.ratio,marker=marker,ls=["-","--",":"][i],color=color)
        title(ax,j,cap)
        title(ratio,2+j,cap)
        ratio.axhline(1,color="0.4",ls="--",lw=.7)
        ratio.set_xlabel("Observed redshift")
        ratio.set_xticks([.01,.15,.25,.35,.45,.55])
    axes[0,0].set_ylabel("Galaxies per bin (millions)")
    axes[1,0].set_ylabel("Loa / mock count")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside upper center",ncol=4)
    manifest[2]=dict(inputs=str(path),panels="a,c NGC; b,d SGC",phases=PHASES[:3],support="common NSIDE 256 random-0 occupied cap/photometric-system pixels",aggregation="unweighted counts per original shell; individual phases; phase-specific ratios")
    return fig


def schematic():
    fig,ax=plt.subplots(figsize=(FULL,1.70),layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    boxes=[(.12,.75,"Observed counts\n+ random response"),(.42,.75,"Coarse density\non shared cap grid"),(.80,.75,"Conditional fine density\nfixed coarse-block mass"),
           (.80,.25,"Learned exterior\ncompletion"),(.42,.25,"Tidal tensor\n"+r"$\lambda_1\leq\lambda_2\leq\lambda_3$"),(.12,.25,"Web class\n"+r"count $\lambda_i>0.2$")]
    for x,y,label in boxes:
        ax.text(x,y,label,ha="center",va="center",bbox=dict(boxstyle="round,pad=.45",facecolor="#ecf4f2",edgecolor=TEAL,lw=.8))
    for begin,end in [((.235,.75),(.305,.75)),((.54,.75),(.685,.75)),((.80,.59),(.80,.405)),((.685,.25),(.525,.25)),((.325,.25),(.215,.25))]:
        ax.annotate("",xy=end,xytext=begin,arrowprops=dict(arrowstyle="-|>",color=TEAL,lw=1))
    ax.text(.42,.98,"Independent coarse noise ↓",ha="center",va="top")
    ax.text(.80,.98,"Independent fine noise ↓",ha="center",va="top")
    ax.text(.57,.63,"+ counts and response",ha="center",va="top")
    ax.text(.80,.035,"↑ Exterior noise",ha="center",va="bottom")
    manifest[3]=dict(inputs=["configs/lowz_cfm_confirmation_release_v1.json","docs/paper3_lowz_cfm_development.md"],phase="one seed-17 member in either cap",panels="single deployed pathway; arrows follow the same member")
    return fig


def blind():
    path=E/"lowz_cfm_blind_score_table.json"
    complete = B/"blind_score_61911489/SCORES_COMPLETE.json"
    assert read(complete)["passed"]
    assert read(path)["score_receipt"] == hashlib.sha256(complete.read_bytes()).hexdigest()
    rows=pd.DataFrame(read(path)["rows"])
    fig,axes=plt.subplots(2,2,figsize=(FULL,3.55),layout="constrained",sharex=True,sharey="row")
    x=np.arange(4)
    for j,ph in enumerate(PHASES[-2:]):
        subset=rows[(rows.phase==ph)&(rows.cap=="all")&(rows.shell=="all")&(rows.support=="all")&(rows.weighting=="cells")].set_index("method")
        assert set(subset.index)=={"baseline","cfm"} and (subset.cells==[109144,121818][j]).all()
        for i,(metric,scale) in enumerate([("fair_crps",1),("coverage90",100)]):
            ax=axes[i,j]
            for m,offset,color,mk,label in [("cfm",-.09,TEAL,"o","GenWebNet"),("baseline",.09,RUST,"s","Count baseline")]:
                ax.plot(x+offset,np.array(subset.loc[m,metric])*scale,mk,color=color,label=label)
            title(ax,i*2+j,ph)
            ax.set(xlim=(-.45,3.45),xticks=x,xticklabels=FIELDS)
        axes[1,j].axhline(90,color=GREY,ls="--",lw=.8,label="Nominal 90%")
    axes[0,0].set_ylabel("Fair CRPS")
    axes[1,0].set_ylabel("Interval coverage (%)")
    fig.legend(*axes[1,0].get_legend_handles_labels(),loc="outside upper center",ncol=3)
    manifest[4]=dict(inputs=str(path),panels="a,c ph018; b,d ph019. Top fair_crps; bottom coverage90",support="all registered supported cells, both caps, 0.01 <= z < 0.55",draw_ids="0-31 per cap and phase; 32 matched count-reference members",aggregation="one vote per cell; empirical 5th to 95th percentiles")
    return fig


def spatial():
    geometry = B / "GEOMETRY_FROZEN.json"
    row = read(geometry)["phases"]["ph018"]["pairs"][0]
    shape = (32,16,16)
    cap, pair = row["cap"], row["pair_id"]
    ref = B / "matched_reference_v1" / f"ph018_{cap}.h5"
    mask = np.zeros(shape,bool)
    with h5py.File(ref) as src:
        for shell in src[pair].values():
            mask.flat[shell["flat_cell"][:]] = True
    truthpath = B/"blind_score_61911489/ph018_truth.npy"
    truth = np.load(truthpath,mmap_mode="r")[0].reshape(*shape,4)[:,:,8,0]
    start = np.array(row["grid"]["origin_mpc_h"])+(np.array(row["center"])-16)*3.383
    ensemble = []
    index = read(E/"lowz_blind_cfm_prediction_index.json")
    release = REPO/"configs/lowz_cfm_confirmation_release_v1.json"
    assert index["release"] == hashlib.sha256(release.read_bytes()).hexdigest()
    hashes = {j: density for ph,c,j,_,density,_ in index["rows"] if ph=="ph018" and c==cap}
    for j in range(32):
        path = B/"ph018"/cap/"predictions"/f"draw_{j:03d}/density/FIELD.h5"
        assert hashlib.sha256((path.parent/"COMPLETE.json").read_bytes()).hexdigest() == hashes[j]
        with h5py.File(path) as src:
            loc=(start-src.attrs["origin_mpc_h"])/6.766
            np.testing.assert_allclose(loc,np.rint(loc),atol=1e-6)
            x,y,z=np.rint(loc).astype(int)
            ensemble.append(src["rho"][0,x:x+32,y:y+16,z+8])
    support=mask[:,:,8]
    fields=[truth,ensemble[0],np.mean(ensemble,axis=0)]
    limits=np.quantile(np.concatenate([v[support] for v in fields]),[.01,.99])
    fig=plt.figure(figsize=(FULL,4.0),layout="constrained")
    grid=fig.add_gridspec(2,6,height_ratios=[1,1.1])
    for i,(v,name) in enumerate(zip(fields,["Mock truth","Conditional draw 0","Mean of 32 draws"])):
        ax=fig.add_subplot(grid[0,2*i:2*i+2])
        im=field_image(ax,np.where(support,v,np.nan),[0,32*6.766,0,16*6.766],Normalize(*limits),"viridis")
        ax.set_box_aspect(.5)
        ax.set_xticks([0,100,200])
        ax.set_xlabel(f"Local X ({UNIT})")
        if i==0: ax.set_ylabel(f"Local Y ({UNIT})")
        title(ax,i,name)
    fig.colorbar(im,ax=fig.axes[:3],location="top",shrink=.45,aspect=45,label=r"R7 matter density  $\rho/\bar\rho$",extend="both")
    axes=[fig.add_subplot(grid[1,:3]),fig.add_subplot(grid[1,3:])]
    powerdir=F/"blind_local_power_62103650"
    handoff=[[[1.111,.841],[.990,.724],[1.054,.662],[1.029,.646],[.983,.664]],
             [[.970,.868],[1.002,.761],[1.050,.636],[.987,.619],[.939,.627]]]
    for j,ph in enumerate(PHASES[-2:]):
        spec=read(powerdir/f"{ph}.json")
        edges=np.asarray(spec["edges"])
        array=np.asarray([r["draws"] for r in spec["records"]])
        assert array.shape==(16,32,5,2)
        calc=np.median(array.mean(axis=1),axis=0)
        np.testing.assert_allclose(calc,handoff[j],atol=.00051)
        for k,ax in enumerate(axes):
            ax.plot((edges[1:]+edges[:-1])/2,calc[:,k],["o-","s--"][j],color=[TEAL,BLUE][j],label=ph)
            ax.set_xlabel(r"Wavenumber $k$ ($h$ Mpc$^{-1}$)")
            if j==0:
                ax.axhline(1,lw=.6,color=GREY,ls=":",zorder=0)
    title(axes[0],3,"Draw / truth auto-power")
    title(axes[1],4,"Normalised draw–truth cross-power")
    axes[0].set_ylabel("Power ratio")
    axes[1].set_ylabel("Correlation")
    axes[1].legend(ncol=2,loc="upper right")
    manifest[5]=dict(a=str(truthpath),bc=str(B/"ph018"/cap/"predictions/draw_{000..031}/density/FIELD.h5"),de=str(powerdir/"{ph018,ph019}.json"),
                     geometry=str(geometry),support=str(ref)+":"+pair,selected_by="first registered ph018 pair, local z index 8, member 0",origin=start.tolist(),
                     slice_z=[start[2]+8*6.766,start[2]+9*6.766],pair=pair,density_limits=limits.tolist(),units="R7 rho/mean, length Mpc/h; k h/Mpc",
                     aggregation="32 draws averaged then median over 16 registered 32x16x16 windows/phase; mean removed on support, zero fluctuation elsewhere",edges=edges.tolist())
    return fig


def filament():
    paths=[AUDIT/"regions.csv.gz",AUDIT/"heldout_regions.csv.gz"]
    rows=pd.concat([pd.read_csv(path) for path in paths])
    scores=pd.read_csv(AUDIT/"all_phase_scores.csv")
    primary=rows[(rows.m==20)&(rows.subset==0)]
    fig,axes=plt.subplots(2,5,figsize=(FULL,3.5),sharex=True,sharey="row",layout="constrained")
    for i,ph in enumerate(PHASES):
        ax,diff=axes[:,i]
        for m,label,color,style in [("cfm","GenWebNet",TEAL,"o-"),("ecc","Residual ranks",RUST,"s--"),
                                     ("shuffle711","Shuffled",GREY,"^:"),("baseline","Residual library",BLUE,"x-.")]:
            data=primary[(primary.phase==ph)&(primary.method==m)]
            grouped=data.groupby("lag")
            assert (grouped.size()==16).all()
            avg=grouped.empirical.mean()
            expected=scores[(scores.phase==ph)&(scores.method==m)&(scores.m==20)&(scores.subset==0)].sort_values("lag")
            np.testing.assert_allclose(avg,expected.empirical,atol=1e-12)
            ax.plot(avg.index,avg*1000,style,color=color,label=label,ms=3)
            if m=="ecc":
                for lag,part in grouped:
                    gain=part.sort_values("pair").gain_emp.to_numpy()*1000
                    diff.scatter(lag+np.linspace(-.14,.14,len(gain)),gain,s=6,color=RUST,alpha=.6,lw=0)
                    diff.scatter(lag,gain.mean(),s=14,color="black",marker="D")
        title(ax,i,ph+"\n"+("Development" if i<3 else "Held-out"))
        title(diff,i+5,ph)
        for panel in (ax,diff):
            panel.set_facecolor("#f1f4fa" if i>=3 else "white")
        diff.axhline(0,color=GREY,lw=.6)
        diff.set(xticks=[1,2,4],xlim=(.55,4.45))
    axes[0,0].set_ylabel(r"Empirical CRPS ($\times10^{-3}$)")
    axes[1,0].set_ylabel(r"Paired difference ($\times10^{-3}$)")
    fig.supxlabel("Separation of filament-membership indicators (grid cells)",fontsize=8)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside upper center",ncol=4)
    manifest[6]=dict(inputs=list(map(str,paths+[AUDIT/"all_phase_scores.csv",AUDIT/"heldout_protocol.md",AUDIT/"replay_bundle.zip"])),panels="columns ph006/012/013/018/019; top mean empirical CRPS; bottom residual rank minus coherent within region",draw_ids=list(range(20)),shuffle_seed=711,units="dimensionless filament-indicator covariance; 6.766 Mpc/h per cell",aggregation="equal weights over 16 paired regions per phase, same supported endpoints; positive axial lags 1,2,4")
    return fig


def sampling():
    ref=A/"cfm_thinning_refinement_62605993/COMPLETE.json"
    replay=A/"cfm_tensor_replay_62608228/COMPLETE.json"
    thin=read(ref)
    tide=read(replay)
    jade=A/"cfm_jade_test_62626515/ph006_NGC_s3_interior_00_scores32.json"
    data=read(jade)
    assert data==read(E/"cfm_jade_ph006_ngc_scores32.json")
    assert len(list(jade.parent.glob("*_draw*.npz")))==data["draws"]==32
    assert read(A/"cfm_jade_test_62610486/LINKAGE.json")["passed"]
    assert read(F/"cfm_challenger_calibration_62603783/PAIRED.json")["independent_units"]==PHASES[:3]
    draws=[]
    for member in range(32):
        with np.load(jade.parent/f"{data['pair']}_draw{member:02d}.npz") as saved:
            assert hashlib.sha256(saved["cells"].tobytes()).hexdigest()==data["cell_sha"]
            if member==0:
                truth=saved["truth"]
            np.testing.assert_array_equal(saved["truth"],truth)
            draws.append(saved["pred"])
    samples=np.stack(draws)
    for i,score in enumerate(data["scores"]):
        pred=samples[:,i]
        low,high=np.quantile(pred,[.05,.95],axis=0)
        np.testing.assert_allclose(((truth>=low)&(truth<=high)).mean(0),score["coverage"])
        np.testing.assert_allclose((pred.mean(0)-truth).mean(0),score["bias"])
    assert thin["cells"]==tide["cells"]==5779 and thin["draws"]==8
    fig,axes=plt.subplots(1,3,figsize=(FULL,2.9),layout="constrained")
    x=np.arange(4)
    ax=axes[0]
    for model,offset,marker,color,label in [("baseline",-.09,"o",TEAL,"Frozen"),("challenger",.09,"s",RUST,"Challenger")]:
        rec=thin["scores"][model]
        np.testing.assert_allclose(rec["thinning_shift"][1:],tide["result"][model]["total"])
        np.testing.assert_allclose(np.mean(rec["draw_level_shifts"],axis=0),rec["thinning_shift"])
        ax.errorbar(x+offset,rec["thinning_shift"],yerr=rec["shift_mcse"],fmt=marker,color=color,label=label,capsize=2)
    ax.axhline(0,color=GREY,ls=":",lw=.7)
    ax.set_ylabel("Uniform minus parent")
    ax.legend(loc="upper left", bbox_to_anchor=(0,1.02),borderaxespad=0)
    title(ax,0,"Boundary • 8 pairs")
    for i,(profile,name,color,marker) in enumerate([("training","Training-like",GREY,"^"),("Loa_shape_training_total","Equal total",BLUE,"s"),("Loa","Loa-like",TEAL,"o")]):
        rec=data["scores"][data["profiles"].index(profile)]
        for j,(metric,scale) in enumerate([("bias",1),("coverage",100)]):
            axes[j+1].plot(x+(i-1)*.13,np.array(rec[metric])*scale,marker,color=color,label=name)
    axes[1].axhline(0,color=GREY,ls=":",lw=.7)
    axes[2].axhline(90,color=GREY,ls="--",lw=.7)
    axes[1].set_ylabel("Mean prediction minus truth")
    axes[2].set_ylabel("Interval coverage (%)")
    title(axes[1],1,"Interior • 32 draws")
    title(axes[2],2,"Interior • 32 draws")
    axes[1].legend(loc="lower right",fontsize=8)
    for ax in axes: ax.set(xticks=x,xticklabels=FIELDS,xlim=(-.45,3.45))
    manifest[7]=dict(a=[str(ref),str(replay)],bc=str(jade),qualification="two separate one-window ph006 NGC illustrations; matched response only; no stale-response or long radial mode score",
                     a_region=thin["region"],a_cells=thin["cells"],a_z=thin["z"],a_draws=list(range(8)),a_units="paired prediction shift, mean over identical cells; error bars draw MCSE",
                     bc_region=data["pair"],bc_cell_sha=data["cell_sha"],bc_cells=data["cells"],bc_draws=list(range(32)),bc_units="dimensionless mean error and percent central 90% coverage; fixed thinning seed 27183",bc_intervention="0.45 <= z < 0.55 only; regional cell aggregate",unthinned_comparison=str(F/"cfm_challenger_calibration_62603783/PAIRED.json"))
    return fig



def proof_and_checks():
    # A local PyMuPDF installation is sufficient; artwork generation uses cosmic_env.
    if os.environ.get("PAPER3_PYMUPDF_PATH"):
        sys.path.insert(0, os.environ["PAPER3_PYMUPDF_PATH"])
    import pymupdf
    report = {}
    with pymupdf.open() as proof:
        for i in range(1, 8):
            path = OUT / f"fig{i}.pdf"
            with pymupdf.open(path) as doc:
                assert len(doc) == 1
                page = doc[0]
                width, height = [v * 25.4 / 72 for v in (page.rect.width, page.rect.height)]
                assert abs(width - FULL * 25.4) < .01
                fonts = page.get_fonts()
                assert fonts and all(doc.extract_font(f[0])[3] for f in fonts)
                strokes = [d["width"] for d in page.get_drawings() if d["type"] in ("s", "fs")]
                assert min(strokes) >= .3
                dpi = []
                for im in page.get_image_info():
                    box = pymupdf.Rect(im["bbox"])
                    dpi.extend([72*im["width"]/box.width, 72*im["height"]/box.height])
                assert all(v >= 400 for v in dpi)
                proof.insert_pdf(doc)
                report[path.name] = dict(width_mm=round(width, 3), height_mm=round(height, 3),
                                         embedded_fonts=[f[3] for f in fonts],
                                         minimum_stroke_pt=round(min(strokes), 3),
                                         minimum_effective_dpi=round(min(dpi), 1) if dpi else None,
                                         sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        proof.save(OUT/"proof.pdf", garbage=4, deflate=True)
    with pymupdf.open(OUT/"proof.pdf") as proof:
        for i, name in enumerate(report):
            with pymupdf.open(OUT/name) as doc:
                assert proof[i].get_pixmap().samples == doc[0].get_pixmap().samples
                report[name]["proof_pixels_identical"] = True
    (OUT/"artwork_checks.json").write_text(json.dumps(report, indent=2)+"\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for i, make in enumerate([loa, counts, schematic, blind, spatial, filament, sampling], 1):
        fig = make()
        fig.savefig(OUT/f"fig{i}.pdf", dpi=500)
        plt.close(fig)
        print(f"Figure {i} complete", flush=True)
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    proof_and_checks()


if __name__ == "__main__":
    main()
