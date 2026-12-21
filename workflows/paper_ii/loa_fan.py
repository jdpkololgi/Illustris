"""Render the Paper II Loa fan from row-only frozen NGC catalogue shards."""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import Planck18
from matplotlib.colors import LinearSegmentedColormap, Normalize
from prepare import ROOT, VAC, read, digest

OUT = ROOT / "docs/figures/paper_ii_loa_fan"
RA, DEC = 185., 25.
ANGLE, RADIUS, WIDTH = 65., 1400., 20.


def select(cap="NGC", centre_ra=RA, centre_dec=DEC):
    receipt = read(VAC / "FULL_VAC_COMPLETE.json")
    assert receipt["class_order"] == ["void", "wall", "filament", "cluster"]
    zgrid = np.linspace(0, .55, 5501)
    radii = Planck18.comoving_distance(zgrid).value
    parts = []
    hashes = {}
    tilt = np.deg2rad(centre_dec)
    for part in range(16):
        folder = VAC / f"part{part:02}"
        assert digest(folder/"COMPLETE.json") == receipt["shard_receipts"][str(part)]
        path = folder/f"{cap}_rows.npy"
        hashes[folder.name] = read(folder/"COMPLETE.json")["artifacts"][path.name]
        rows = np.load(path)
        # A conservative angular preselection limits the trigonometry.
        a = rows[rows["Z"] < .36]
        radius = np.interp(a["Z"], zgrid, radii)
        ra = np.deg2rad(a["RA"]-centre_ra)
        dec = np.deg2rad(a["DEC"])
        u = radius*np.cos(dec)*np.cos(ra)
        v = radius*np.sin(dec)
        x = -radius*np.cos(dec)*np.sin(ra)
        y = u*np.cos(tilt)+v*np.sin(tilt)
        height = v*np.cos(tilt)-u*np.sin(tilt)
        mask = ((np.abs(height) < WIDTH/2) & (np.hypot(x,y) <= RADIUS)
                & (abs(np.arctan2(x,y)) <= np.deg2rad(ANGLE)))
        parts.append((a[mask],x[mask],y[mask]))
    a,x,y = [np.concatenate(v) for v in zip(*parts)]
    assert np.unique(a["TARGETID"]).size == len(a)
    ok = a["SUPPORTED"]
    p = a["P_WEB"][ok]
    np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    score = p @ np.arange(4.)
    metadata = dict(source=str(VAC), source_hashes_from_receipts=hashes,
                    targetid_sha256=hashlib.sha256(np.sort(a["TARGETID"][ok]).tobytes()).hexdigest(),
                    centre_ra_dec=[centre_ra,centre_dec], half_angle_deg=ANGLE, thickness_mpc=WIDTH,
                    projected_limit_mpc=RADIUS, z_range=[a["Z"].min(),a["Z"].max()],
                    total=len(a), plotted=int(ok.sum()), unavailable=int((~ok).sum()),
                    score="P(sheet) + 2 P(filament) + 3 P(knot)", cosmology="Planck18",
                    score_percentiles=np.percentile(score,[1,10,50,90,99]).tolist())
    return x[ok],y[ok],score,metadata


def draw(x,y,score):
    plt.rcParams.update({"pdf.fonttype":42,"font.size":8,"font.family":"DejaVu Sans"})
    bg = "#071529"
    fig = plt.figure(figsize=(508/72.27,4.68),facecolor=bg)
    ax = fig.add_axes([0,.122,1,.87])
    ax.set(xlim=(-1440,1440),ylim=(-110,1550),aspect="equal")
    ax.axis("off")
    angles = np.linspace(-ANGLE,ANGLE,600)
    def xy(r,t):
        return r*np.sin(np.deg2rad(t)),r*np.cos(np.deg2rad(t))
    for r in range(200,1401,200):
        ax.plot(*xy(r,angles),color="#405673",lw=.48,alpha=.85 if r==1400 else .55)
        ax.text(*xy(r,-ANGLE-2.5),f"{r}",ha="right",va="top",color="#cedbea")
    for t in range(-60,61,20):
        ax.plot(*xy(np.array([0,RADIUS]),t),color="#324861",lw=.42,alpha=.6)
        ax.text(*xy(1470,t),f"{-t:+d}°" if t else "0°",ha="center",va="center",color="#cedbea")
    for t in [-ANGLE,ANGLE]:
        ax.plot(*xy(np.array([0,RADIUS]),t),color="#68809b",lw=.65)
    cmap = LinearSegmentedColormap.from_list("tide",["#6172f9","#41caff","#62f5db","#fff6af","#ffac44","#ff5c45","#ff99d5"])
    order = np.random.default_rng(428).permutation(len(score))
    dots=ax.scatter(x[order],y[order],c=score[order],s=.68,zorder=3,cmap=cmap,norm=Normalize(0,3),
                    linewidths=0,rasterized=True)
    ax.text(-1360,1390,"DESI  /  Loa",fontsize=12,weight="bold",color="white")
    ax.text(-1360,1310,"North Galactic Cap",fontsize=8.5,color="#c6d5e9")
    ax.text(1360,1390,"20 Mpc slice",ha="right",fontsize=9,color="white")
    ax.text(1360,1310,"Comoving distance [Mpc]",ha="right",color="#c6d5e9")
    ax.scatter([0],[0],s=10,c="white")
    ax.text(0,-75,"Observer",ha="center",color="#cedbea")
    cb = fig.colorbar(dots,cax=fig.add_axes([.165,.075,.67,.022]),orientation="horizontal",ticks=[0,1,2,3])
    cb.ax.set_xticklabels(["0   Void","1   Sheet","2   Filament","3   Knot"])
    cb.ax.tick_params(colors="white",length=0,pad=4)
    cb.outline.set_visible(False)
    fig.savefig(OUT/"loa-fan.pdf",dpi=500)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    x,y,score,m = select()
    print(m["plotted"],m["unavailable"],m["score_percentiles"])
    m['marker_area_pt2'] = .68
    draw(x,y,score)
    (OUT/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
    caption = rf"""\caption{{The cosmic web inferred from DESI Loa BGS Bright galaxies. Each point marks one of {m['plotted']:,} galaxies with a reported posterior in a 20 comoving Mpc thick slice through the observer. The central sightline is $(\mathrm{{RA}},\mathrm{{Dec}})=(185^\circ,25^\circ)$ and the plane contains the local east direction. Angles measure offset along the great circle, positive eastwards. Arcs mark projected Planck18 comoving distance in 200 Mpc steps. Colour gives the posterior mean number of tidal eigenvalues above 0.2 at $7\,h^{{-1}}\,\mathrm{{Mpc}}$ smoothing. The labels mark the four integer class values. Different mixtures of class probabilities can give the same mean. We plot every supported galaxy in the sector, omitting {m['unavailable']:,} targets without posteriors. Blank regions have no plotted tracer. The radial decline in sampling reflects the survey selection.}}
\label{{fig:loa-fan}}
"""
    (OUT/"caption.tex").write_text(caption)

