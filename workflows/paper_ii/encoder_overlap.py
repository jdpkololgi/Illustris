"""Compare joint frozen encoder predictions on common observed-galaxy support.

Inside cosmic_env on a CPU allocation: python workflows/paper_ii/encoder_overlap.py
"""
import csv
import json
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance

from prepare import B, BLIND, CFG, PH, ROOT, VAC, compute, digest, read

OUT = ROOT/"docs/figures/paper_ii_encoder_overlap"
NAMES = ("Loa", *PH)
PAIRS = list(combinations(range(3), 2))
SELECT = B/"p12a_lowz_20261029_v1/training_contract_v1/transforms/field/selection_manifest.json"
EDGES = np.array(read(CFG)["science_shell_edges"])
DT = np.dtype([("z","f8"), ("cap","i1"), ("distance","f4"), ("density","f4"),
               ("pred","f4",3), ("weight","f8")])


def collect():
    ready = read(VAC/"inputs/INPUTS_READY.json")
    receipt = read(VAC/"FULL_VAC_COMPLETE.json")
    assert digest(VAC/"inputs/INPUTS_READY.json")==receipt["input_sha256"]
    assert digest(SELECT)==ready["selection_sha256"]
    # Read row-aligned production shards to recover the actual fitted density.
    loa = []
    for c, meta in enumerate(ready["caps"]):
        name = meta["name"]
        path = VAC/"inputs"/(name+"_rows.npz")
        assert digest(path)==meta["rows_sha256"]
        with np.load(path) as f:
            ids, density = f["ids"], f["density"]
        offset = 0
        for k in range(16):
            root = VAC/f"part{k:02}"
            assert digest(root/"COMPLETE.json")==receipt["shard_receipts"][str(k)]
            p = root/(name+"_rows.npy")
            assert digest(p)==read(root/"COMPLETE.json")["artifacts"][p.name]
            a = np.load(p,mmap_mode="r")
            sl = slice(offset,offset+len(a))
            np.testing.assert_array_equal(ids[sl],a["TARGETID"])
            ok = a["SUPPORTED"]
            d = np.empty(ok.sum(), DT)
            d["z"],d["cap"],d["distance"],d["pred"] = (a[key][ok] for key in ("Z","CAP","DIST_MPC","BASE"))
            d["density"],d["weight"] = density[sl][ok],1.
            loa.append(d)
            offset += len(a)
        assert offset==len(ids)
    tables = [np.concatenate(loa)]
    assert len(tables[0])==receipt["supported"]
    seal = read(BLIND/"predictions/BOTH_PHASES_FROZEN.json")["artifacts"]
    for ph in PH:
        path = BLIND/f"inputs/{ph}.npz"
        assert digest(path)==read(BLIND/"inputs/ROWS_READY.json")["phases"][ph]["sample_sha256"]
        with np.load(path) as f:
            ids = f["targetid"]
            d = np.empty(len(ids), DT)
            for key,src in zip(("z","cap","distance","density","weight"),("z","cap","distance","density","w")):
                d[key] = f[src]
        for k in range(16):
            p = BLIND/f"predictions/{ph}_v2_{k}.npz"
            assert digest(p)==seal[p.name]
            with np.load(p) as f:
                np.testing.assert_array_equal(f["targetid"],ids[k::16])
                ctx=f["context"]
                d["pred"][k::16]=ctx[:,:3]
                np.testing.assert_allclose(ctx[:,3],d["z"][k::16],rtol=1e-7)
                np.testing.assert_allclose(ctx[:,4],np.log(d["density"][k::16]),atol=2e-6)
                np.testing.assert_array_equal(ctx[:,5],d["cap"][k::16])
                np.testing.assert_allclose(ctx[:,6],np.log1p(d["distance"][k::16]),atol=2e-6)
        tables.append(d)
    sel=read(SELECT)["selection"]
    for d in tables:
        assert np.isfinite(d["pred"]).all() and (np.diff(d["pred"],axis=1)>=0).all()
        b=np.searchsorted(sel["bin_edges"],d["z"],side="right")-1
        np.testing.assert_allclose(d["density"],np.asarray(sel["density"])[d["cap"],b],rtol=2e-6)
        assert (d["distance"]>=0).all() and (d["weight"]>0).all()
    return tables


def strata(d, dz, dd):
    # Equal cap and fitted radial bin imply exactly equal context density.
    b=np.searchsorted(read(SELECT)["selection"]["bin_edges"],d["z"],side="right")-1
    zbin=np.floor(d["z"]/dz).astype(int)
    dbin=np.floor(d["distance"]/dd).astype(int)
    keys=np.ravel_multi_index((d["cap"],b,zbin,dbin),(2,1024,256,8192))
    order=np.argsort(keys,kind="stable")
    vals,first=np.unique(keys[order],return_index=True)
    return dict(zip(vals,np.split(order,first[1:])))


def compare(tables, dz, dd, repeats, directions):
    groups=[strata(d,dz,dd) for d in tables]
    shared=sorted(set.intersection(*(set(g) for g in groups)))
    shared=[k for k in shared if min(len(g[k]) for g in groups)>=3]
    if not shared:
        raise ValueError("No common strata")
    keep=[np.concatenate([g[k] for k in shared]) for g in groups]
    coverage=[d["weight"][ix].sum()/d["weight"].sum() for ix,d in zip(keep,tables)]
    # The blind design weights are constant within each registered shell.
    for d in tables:
        assert np.unique(d["weight"]).size==1
    rng=np.random.default_rng(120910)
    ncell=np.array([min(len(g[k]) for g in groups) for k in shared])
    mass=np.array([len(groups[0][k]) for k in shared],dtype=float)
    mass/=mass.sum()
    weights=np.repeat(mass/ncell,ncell)
    out=[]; shifts=[]; balance=[]
    for _ in range(repeats):
        rows=[np.concatenate([rng.choice(g[k],n,replace=False) for k,n in zip(shared,ncell)]) for g in groups]
        x=[d["pred"][ix].astype(float) for d,ix in zip(tables,rows)]
        proj=[v@directions.T for v in x]
        means=[weights@v for v in x]
        out.append([np.mean([wasserstein_distance(a,b,weights,weights)
                            for a,b in zip(proj[i].T,proj[j].T)]) for i,j in PAIRS])
        shifts.append([means[i]-means[j] for i,j in PAIRS])
        balance.append([[wasserstein_distance(tables[i][q][rows[i]],tables[j][q][rows[j]],weights,weights)
                         for q in ("z","distance","density","cap")] for i,j in PAIRS])
    return dict(available=[len(d) for d in tables], common_fraction=coverage,
                matched_per_sky=int(ncell.sum()), effective_n=1/(weights@weights),
                cells=len(shared), repeats=repeats, draws=np.asarray(out).tolist(),
                W1=np.mean(out,axis=0).tolist(), signed_means=np.mean(shifts,axis=0).tolist(),
                covariate_W1=np.mean(balance,axis=0).tolist())



def render(data, folder=OUT):
    from paper_style import WIDTH, COLOURS, MARKERS, SAMPLES, PAIRS, apply, panel
    apply()
    records=data["shells"]
    y=np.arange(len(records))
    fig,(a,b)=plt.subplots(1,2,figsize=(WIDTH,3.65),layout="constrained",sharey=True)
    colors=PAIRS
    labels=("Loa vs Mock 1","Loa vs Mock 2","Mock 1 vs Mock 2")
    for j,(col,lab,mark) in enumerate(zip(colors,labels,("^","v","P"))):
        positions=y+(j-1)*.19
        for k,r in enumerate(records):
            vals=[r[m]["W1"][j] for m in ("primary","fine")]
            a.plot(vals,[positions[k]]*2,c=col,lw=1.1)
            a.scatter(vals[1],positions[k],c="white",edgecolors=col,s=20,marker=mark)
        a.scatter([r["primary"]["W1"][j] for r in records],positions,c=col,
                  label=lab,s=18,marker=mark)
    for j,idx in enumerate((2,0,1)):
        col,lab,mark=COLOURS[idx],SAMPLES[idx],MARKERS[idx]
        positions=y+(j-1)*.19
        for k,r in enumerate(records):
            vals=[100*r[m]["common_fraction"][j] for m in ("primary","fine")]
            b.plot(vals,[positions[k]]*2,c=col,lw=1.1)
            b.scatter(vals[1],positions[k],c="white",edgecolors=col,s=20,marker=mark)
        b.scatter([100*r["primary"]["common_fraction"][j] for r in records],positions,
                  c=col,label=lab,s=18,marker=mark)
    a.set(yticks=y,yticklabels=[f"{lo:.2f}–{hi:.2f}" for lo,hi in zip(EDGES,EDGES[1:])],
          ylabel="Redshift interval",xlabel="Sliced Wasserstein distance")
    a.invert_yaxis()
    b.set(xlim=(0,103),xlabel="Population retained (%)")
    for ax,title in zip((a,b),("Joint encoder predictions","Common sampling conditions")):
        ax.set_title(panel(int(ax is b),title),loc="left");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.21),
                                                  fontsize=8,ncol=1 if ax is a else 3,columnspacing=.7)
        ax.grid(axis="y",linewidth=.45,color=".88");ax.set_axisbelow(True)
    a.set_xlim(left=0)
    fig.savefig(folder/"joint-encoder-overlap.pdf")
    plt.close(fig)


def main():
    compute()
    OUT.mkdir(parents=True,exist_ok=True)
    tables=collect()
    rng=np.random.default_rng(4018)
    dirs=rng.normal(size=(64,3));dirs/=np.linalg.norm(dirs,axis=1)[:,None]
    result=dict(sky_order=NAMES,pair_order=[(NAMES[i],NAMES[j]) for i,j in PAIRS],
                metric="mean 1-Wasserstein distance over 64 fixed isotropic directions in physical encoder eigenvalue units",
                selection="all supported frozen observed rows before truth linkage; Loa unit weights and frozen natural-population weights on mocks",
                files=[str(VAC/"FULL_VAC_COMPLETE.json"),str(BLIND/"predictions/BOTH_PHASES_FROZEN.json"),str(SELECT)],
                shell_edges=EDGES.tolist(),directions=dirs.tolist(),balance_order=["z","boundary_Mpc","density_Mpc^-3","cap"],
                strata="exact cap and fitted radial bin; primary dz=.01, dD=10 Mpc; fine dz=.005, dD=5 Mpc; minimum 3 per sky per cell",
                standardization="Loa natural population conditional on common cells; same per-cell sample counts and weights in each sky; 8 independent matched resamples, seed 120910",
                shells=[])
    for lo,hi in zip(EDGES,EDGES[1:]):
        d=[a[(a["z"]>=lo)&(a["z"]<hi)] for a in tables]
        r=dict(interval=[lo,hi])
        for mode,dz,dd in [("primary",.01,10.),("fine",.005,5.)]:
            r[mode]=compare(d,dz,dd,8,dirs)
        result["shells"].append(r)
    (OUT/"readout.json").write_text(json.dumps(result,indent=2)+"\n")
    with (OUT/"overlap.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["z_low","z_high","match","sky_a","sky_b","joint_W1","matched_rows_per_sky","effective_n",
                    "mass_fraction_a","mass_fraction_b","delta_lambda1","delta_lambda2","delta_lambda3",
                    "balance_z_W1","balance_distance_Mpc_W1","balance_density_W1","balance_cap_W1"])
        for r in result["shells"]:
            for mode in ("primary","fine"):
                m=r[mode]
                for k,(i,j) in enumerate(PAIRS):
                    w.writerow([*r["interval"],mode,NAMES[i],NAMES[j],m["W1"][k],m["matched_per_sky"],m["effective_n"],
                                m["common_fraction"][i],m["common_fraction"][j],*m["signed_means"][k],*m["covariate_W1"][k]])
    render(result)
    caption = r"""\caption{Joint distribution of the three frozen encoder eigenvalue predictions for supported Loa and blind mock galaxies. Left: mean one-dimensional Wasserstein distance along 64 common directions in the three-dimensional prediction space, in eigenvalue units. Smaller distances indicate closer distributions. Every pair uses the same galaxies, weights and directions for each sky involved. Within each redshift shell we match cap and fitted radial-density bin exactly, and match redshift and comoving distance to the survey boundary in bins. Filled symbols use widths of 0.01 and 10 Mpc; open symbols halve both widths. Connecting lines show sensitivity to this choice. Each point averages eight equal-size draws per sky, standardised to the Loa galaxy population in cells containing at least three galaxies in each sky. Right: fraction of each original, naturally weighted population in those cells. The Loa distances exceed the mock-pair reference in each of the three shells below $z=0.45$ for both matching choices. The highest shell has the least common support. The mock pair gives one observed sky-to-sky reference. The comparison measures overlap of encoder outputs under shared sampling conditions; the galaxy--matter relation in Loa remains untested.}
\label{fig:matched-encoder-overlap}
"""
    (OUT/"caption.tex").write_text(caption)


if __name__=="__main__":
    main()
