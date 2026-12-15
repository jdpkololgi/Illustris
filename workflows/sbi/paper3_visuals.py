"""Loa illustration studies. Use cosmic_env from the Illustris checkout."""
import gzip
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm, Normalize
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/pscratch/sd/d/dkololgi/abacus/e2e_field_v3")
SKY = ROOT / "loa_web32_62101402"
BASE = ROOT / "lowz_loa_response_61911856"
OUT = Path(__file__).resolve().parents[2] / "docs/figures/paper3_visuals_v1"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.linewidth": .55, "xtick.major.width": .55, "ytick.major.width": .55,
                     "text.color": "#122033", "axes.labelcolor": "#122033"})
WIDTH = 508/72.27
DENSITY = LinearSegmentedColormap.from_list("matter",
    ["#030519","#101639","#372664","#752b6b","#bd4056","#fa8540","#ffe094","#fffbdc"])
PROB = LinearSegmentedColormap.from_list("votes",["#09152b","#125579","#22aca4","#e8f7aa"])
WEB = ListedColormap(["#101834","#4865a0","#f29443","#fff4bd"])
NORM = LogNorm(.25, 3.2, clip=True)
UNIT = r"$h^{-1}\,\mathrm{Mpc}$"
RHO = r"$\rho/\bar{\rho}$"
meta = {}


def read(path):
    return json.loads(path.read_text())


def sky_data(cap):
    folder = SKY/cap
    index = read(folder/"index.json")
    receipt = read(BASE/cap/"map_62099144/MAP_COMPLETE.json")
    assert receipt["passed"] and len(receipt["receipts"]) == 32
    assert receipt["output"]["sha256"] == index["source"]
    raw = np.frombuffer(gzip.decompress((folder/"90.gz").read_bytes()),"<u2").reshape(208,720,9)
    mask = raw[:,:,0] > 0
    assert np.all(raw[:,:,4:8].sum(2)[mask] == 32)
    codes = [raw[:,:,0]]
    for i in range(1,8):
        code = np.frombuffer(gzip.decompress((folder/f"d{i}/90.gz").read_bytes()),"<u2").reshape(208,720)
        assert np.array_equal(code > 0,mask)
        codes.append(code)
    return np.asarray(index["edges"]), raw, np.exp((np.asarray(codes,dtype=float)-32768)/2048)


def survey():
    # Plot at the actual sky-bin centres. No jitter of the observed counts.
    y,x = np.mgrid[650:-650:750j,-780:780:900j]
    r = np.hypot(x,y)
    angle = np.rad2deg(np.arctan2(y,x)) % 360
    layers = np.zeros((8,*r.shape),dtype=np.float32)
    prob = np.zeros_like(r)
    occupied = []
    for cap in ("NGC","SGC"):
        edges,raw,draws = sky_data(cap)
        ir = np.searchsorted(edges,r,side="right")-1
        ia = (angle*2).astype(int)%720
        aperture = np.abs((angle+90)%180-90) < 55
        good = aperture&(ir>=0)&(r<750)&(raw[ir,ia,0]>0)
        assert not np.any(layers[0,good])
        layers[:,good] = draws[:,ir[good],ia[good]]
        prob[good] = raw[ir[good],ia[good],6]/32
        radius = (edges[1:]+edges[:-1])/2
        k,j = np.where((np.abs(((np.arange(720)+.5)/2+90)%180-90)<55)&(raw[:,:,8]>0)&(raw[:,:,0]>0)&(radius[:,None]<750))
        theta = np.deg2rad((j+.5)/2)
        occupied.append((radius[k]*np.cos(theta),radius[k]*np.sin(theta),raw[k,j,8]))
    meta["survey"] = dict(source=str(SKY),caps=["NGC","SGC"],declination_deg=[0,1],
        radius_mpc_h=[edges[0],750],ra_sectors_deg=[[125,235],[-55,55]],ra_bin_deg=.5,radial_edges="index.json",member_ids=list(range(8)),
        mask="nonzero density code, CAP_MAP shell >= 0 at bin centre",galaxies="occupied observed BGS_BRIGHT bins; area increases with log count",
        zoom="NGC square centred at (-420, 60) Mpc/h; fixed low-z example",votes="filament channel 6 / 32",
        display="nearest sky bin in polar projection, logarithmic density clipped at 0.25 and 3.2")
    return layers,prob,occupied


def bar(fig,pos,cmap,norm,ticks,label):
    ax=fig.add_axes(pos)
    cb=fig.colorbar(matplotlib.cm.ScalarMappable(norm,cmap),cax=ax,orientation="horizontal")
    cb.set_ticks(ticks,labels=[f"{t:g}" for t in ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=2,pad=2)
    cb.ax.set_title(label,fontsize=8,pad=4)
    cb.solids.set_rasterized(False)


def panel(ax,values,cmap,norm,extent=None):
    ax.imshow(values,extent=extent,norm=norm,cmap=cmap,interpolation="nearest")
    ax.set_axis_off()


def overview(layers,prob,occupied):
    fig=plt.figure(figsize=(WIDTH,7.52))
    ax=fig.add_axes([.005,.335,.99,.655])
    extent=(-780,780,-650,650)
    mask=layers[0]>0
    panel(ax,np.where(mask,layers[0],np.nan),DENSITY,NORM,extent)
    for x,y,n in occupied:
        ax.scatter(x,y,s=.13+.24*np.log1p(n),lw=0,c="white",alpha=.63,rasterized=True)
    ax.set(xlim=(-780,780),ylim=(-650,650))
    for x,ha,cap in [(-760,"left","North Galactic Cap"),(760,"right","South Galactic Cap")]:
        ax.text(x,625,cap,ha=ha,va="top",weight="bold")
    ax.text(0,605,"(a)   DESI Loa   /   BGS_BRIGHT",ha="center",weight="bold")
    ax.text(0,548,"Matter draw 0 with observed galaxies",ha="center")
    ax.plot(0,0,"o",ms=3,color="#102037")
    ax.text(0,162,"Observer",ha="center")
    ax.plot([-100,100],[-470,-470],color="#122033",lw=1.3)
    ax.text(0,-535,"200 "+UNIT,ha="center")
    ax.add_patch(Rectangle((-550,-70),260,260,fill=False,ec="white",lw=.85))
    ax.text(0,315,"Declination 0° to 1°",ha="center")
    for i,field in enumerate([*layers[:3],prob]):
        detail=fig.add_axes([.018+i*.244,.081,.231,.216])
        panel(detail,np.where(mask,field,np.nan),DENSITY if i<3 else PROB,NORM if i<3 else Normalize(0,1),extent)
        detail.set(xlim=(-550,-290),ylim=(-70,190))
        detail.set_title(f"({chr(98+i)})  "+(f"Draw {i}" if i<3 else "Filament probability"),loc="left",fontsize=8,pad=4)
    bar(fig,[.088,.036,.552,.011],DENSITY,NORM,[.25,.5,1,2,3.2],"Matter density   "+RHO)
    bar(fig,[.752,.036,.224,.011],PROB,Normalize(0,1),[0,.5,1],"Fraction of 32 draws")
    fig.savefig(OUT/"fig1.pdf",transparent=True,dpi=450)
    plt.close(fig)


def stages():
    folder=BASE/"NGC"
    source=folder/"predictions/draw_000/density/FIELD.h5"
    maps=folder/"map_62099144/CAP_MAP.h5"
    # The aligned fine lattice has four fine cells per coarse axis.
    x,y,z=184,204,84
    region=(slice(x,x+64),slice(y,y+64),slice(z,z+4))
    plane=(*region[:2],z+2)
    with h5py.File(source) as src, h5py.File(maps) as cap:
        origin=src.attrs["origin_mpc_h"]
        np.testing.assert_allclose(origin,cap.attrs["origin_mpc_h"])
        block=src["rho"][(0,*region)]
        coarse=block.reshape(16,4,16,4,4).mean((1,3,4),dtype=float)
        coarse=coarse.repeat(4,0).repeat(4,1)
        fine=cap["rho_draw0"][plane]
        mask=(cap["shell"][plane]>=0)&np.isfinite(coarse)
        np.testing.assert_allclose(fine[mask],block[:,:,2][mask])
        lam=cap["lambda_draw0"][plane]
        cls=(lam>.2).sum(2)
        votes=cap["web_probability"][(*plane,2)]
        assert np.all(np.isfinite(lam[mask])) and np.all(votes[mask]*32==np.rint(votes[mask]*32))
    meta["stages"]=dict(inputs=[str(source),str(maps)],cap="NGC",draw=0,origin_mpc_h=origin.tolist(),
        start=[x,y,z],shape=[64,64,4],display_z_index=z+2,spacing_mpc_h=6.766,
        selection="fixed aligned interior box; central fine plane and its enclosing coarse layer",
        support="common shell >= 0 and complete 4 cubed density blocks",supported=int(mask.sum()),
        coarse="mean of stored float32 fine densities over each aligned 4x4x4 block",
        classes="count ordered lambda > 0.2",filament="32-member vote",time="stage endpoints only")
    return [np.where(mask,v,np.nan).T[::-1] for v in (coarse,fine,lam[:,:,1],cls,votes)]


def pipeline(fields):
    fig=plt.figure(figsize=(WIDTH,3.22))
    labels=["Coarse density","Fine density","Eigenvalue "+r"$\lambda_2$","Tidal web"]
    palettes=[DENSITY,DENSITY,"RdBu_r",WEB]
    norms=[NORM,NORM,Normalize(-.4,.4),Normalize(-.5,3.5)]
    for i in range(4):
        ax=fig.add_axes([.012+.252*i,.325,.22,.48])
        panel(ax,fields[i],palettes[i],norms[i])
        ax.set_title(f"({chr(97+i)})  "+labels[i],loc="left",fontsize=8,pad=5)
        if i<3:
            ax.annotate("",xy=(1.133,.5),xytext=(1.008,.5),xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>",lw=.9,color="#233749"))
    for x,label in [(.12,"Counts + response\nCoarse noise"),(.372,"Fixed block mass\nFine noise"),
                    (.626,"Exterior noise\nTidal tensor"),(.877,"All three eigenvalues\nThreshold 0.2")]:
        fig.text(x,.955,label,ha="center",va="top",linespacing=1.35)
    bar(fig,[.036,.175,.40,.026],DENSITY,NORM,[.25,.5,1,2,3.2],"Matter density   "+RHO)
    bar(fig,[.53,.175,.19,.026],plt.get_cmap("RdBu_r"),norms[2],[-.4,0,.4],r"$\lambda_2$")
    for i,label in enumerate(["Void","Wall","Filament","Knot"]):
        x=.768+.106*(i%2)
        y=.228-.089*(i//2)
        fig.add_artist(Rectangle((x,y),.014,.032,transform=fig.transFigure,fc=WEB(i),ec="#16223a",lw=.35))
        fig.text(x+.02,y+.016,label,va="center")
    fig.text(.5,.032,"Loa NGC     /     Draw 0     /     Field width 433 "+UNIT+"     /     Gaussian smoothing 7 "+UNIT,ha="center")
    fig.savefig(OUT/"fig3.pdf",transparent=True,dpi=450)
    plt.close(fig)



def movies(layers,prob,occupied,fields):
    font_path=matplotlib.font_manager.findfont("DejaVu Sans")
    regular=ImageFont.truetype(font_path,19)
    heading=ImageFont.truetype(font_path,25)

    def frame(values,cmap,norm,label,subtitle,galaxies=False):
        colors=cmap(norm(values),bytes=True)
        colors[~np.isfinite(values)]=0
        image=Image.new("RGB",(1120,900),"black")
        tile=Image.fromarray(colors)
        if tile.width==64:
            tile=tile.resize((704,704),Image.Resampling.NEAREST)
        left=(1120-tile.width)//2
        image.paste(tile,(left,72))
        draw=ImageDraw.Draw(image,"RGBA")
        if galaxies:
            for x,y,n in occupied:
                for px,py,count in zip(x,y,n):
                    u = left+round((px+780)*899/1560)
                    v = 72+round((650-py)*749/1300)
                    if label.endswith("Observed galaxies"):
                        draw.rectangle((u,v,u+1,v+1),fill=(255,255,255,min(255,155+20*int(count))))
                    else:
                        draw.point((u,v),fill=(255,255,255,min(245,110+15*int(count))))
            draw.text((162,90),"NGC",font=regular,fill="white")
            draw.text((898,90),"SGC",font=regular,fill="white")
        draw.text((560,33),label,font=heading,anchor="mm",fill="white")
        draw.text((560,858),subtitle,font=regular,anchor="mm",fill="#c6d4e5")
        return image

    def save(name,frames,times):
        path=OUT/f"{name}.webp"
        frames[0].save(path,save_all=True,append_images=frames[1:],duration=times,
                       loop=0,lossless=True,method=1)
        with Image.open(path) as result:
            assert result.n_frames==len(frames)
            for index in range(result.n_frames):
                result.seek(index)
                assert result.convert("RGB").getpixel((0,0))==(0,0,0)

    mask=layers[0]>0
    frames=[frame(np.where(mask,0.,np.nan),ListedColormap(["#000000"]),Normalize(0,1),
                  "DESI Loa   /   Observed galaxies","BGS_BRIGHT    •    Equatorial slice    •    0° ≤ Dec < 1°",True)]
    for i,layer in enumerate(layers):
        frames.append(frame(np.where(mask,layer,np.nan),DENSITY,NORM,
                            f"DESI Loa   /   Matter draw {i}","Fixed galaxies    •    ρ / mean density    •    0.25 to 3.2, logarithmic",True))
    frames.append(frame(np.where(mask,prob,np.nan),PROB,Normalize(0,1),
                        "Filament probability   /   All 32 draws","Dark blue to pale yellow    •    Fraction of draws from 0 to 1"))
    save("loa_draws",frames,[2200]+[1250]*8+[3200])
    steps=[
        (DENSITY,NORM,"Coarse density","Mass per coarse block recovered from the final draw"),
        (DENSITY,NORM,"Fine density","The fine stage distributes each block’s mass among 64 cells"),
        (plt.get_cmap("RdBu_r"),Normalize(-.4,.4),"Tidal tensor   /   Middle eigenvalue","After exterior completion    •    λ₂ from −0.4 to 0.4"),
        (WEB,Normalize(-.5,3.5),"Tidal web   /   Draw 0","Void  ·  wall  ·  filament  ·  knot    /    Number of eigenvalues above 0.2"),
        (PROB,Normalize(0,1),"Filament probability   /   32 draws","Same region    •    Dark blue to pale yellow    •    0 to 1")]
    stages_movie=[frame(field,cmap,norm,"Loa NGC   /   "+name,caption)
                  for field,(cmap,norm,name,caption) in zip(fields,steps)]
    save("loa_stages",stages_movie,[2200,2400,2300,2600,3200])


def main():
    layers,prob,occupied=survey()
    fields=stages()
    overview(layers,prob,occupied)
    pipeline(fields)
    movies(layers,prob,occupied,fields)
    (OUT/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()

