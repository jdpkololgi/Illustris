"""Paper III Loa fans. Run in cosmic_env on a compute node."""
from pathlib import Path
import json
import sys
import hashlib
import fitsio
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Rectangle
from PIL import Image
from paper3_visuals import BASE, ROOT, WIDTH, PROB, read

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workflows.sbi.e2e_coupled_coordinates import sky_mpc_h
from workflows.abacus_tweb.p3br_build_random_response import galactic_cap

OUT = Path(__file__).resolve().parents[2]/"docs/figures/paper3_visuals_v2"
OUT.mkdir(exist_ok=True,parents=True)
CAT = ROOT/"lowz_loa_preparation_61911547/OBSERVED.fits"
INK = "#122337"
MATTER = LinearSegmentedColormap.from_list("cosmos",
    ["#020413","#070d25","#13204a","#34316b","#753f82","#c85962","#ff9957","#ffedaf"])
SCALE = LogNorm(.32,3.8,clip=True)
H = .6766
CENTRES = {"NGC":(185.,25.),"SGC":(10.,-10.)}
EXTENT = [-1300,1300,0,1400]
BOX = [-510,-150,450,810]
plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,
                     "text.color":INK,"axes.linewidth":.45})


def basis(cap):
    a,d = np.deg2rad(CENTRES[cap])
    return np.array([[np.sin(a),-np.cos(a),0],
                     [np.cos(a)*np.cos(d),np.sin(a)*np.cos(d),np.sin(d)],
                     [-np.cos(a)*np.sin(d),-np.sin(a)*np.sin(d),np.cos(d)]])


def galaxies():
    selected = {cap:[] for cap in CENTRES}
    with fitsio.FITS(CAT) as hdus:
        for off in range(0,hdus[1].get_nrows(),250000):
            rows = hdus[1][off:off+250000]
            rows = rows[(rows["Z"]>=.01)&(rows["Z"]<.36)]
            north = galactic_cap(rows["RA"],rows["DEC"]).astype(bool)
            xyz = sky_mpc_h(rows["RA"],rows["DEC"],rows["Z"])/H
            for cap,ok in [("NGC",north),("SGC",~north)]:
                x,y,height = (xyz[ok]@basis(cap).T).T
                keep = (np.abs(height)<10)&(np.hypot(x,y)<1400)&(abs(np.arctan2(x,y))<np.deg2rad(65))
                selected[cap].append((x[keep],y[keep],rows["TARGETID"][ok][keep]))
    return {cap:tuple(np.concatenate(v) for v in zip(*parts)) for cap,parts in selected.items()}


def sample(cap,cat):
    folder=BASE/cap
    receipt=read(folder/"map_62099144/MAP_COMPLETE.json")
    assert receipt["passed"] and len(receipt["receipts"])==32
    x,y,ids=cat
    assert len(np.unique(ids))==len(ids)
    # Four midpoint samples through the 20 Mpc slab. Sample the same physical coordinates in every member.
    yy,xx=np.mgrid[1397.5:0:-5,-1297.5:1300:5]
    aperture=(np.hypot(xx,yy)<1400)&(abs(np.arctan2(xx,yy))<np.deg2rad(65))
    with h5py.File(folder/"map_62099144/CAP_MAP.h5") as src:
        origin=src.attrs["origin_mpc_h"]
        dx=src.attrs["cell_mpc_h"]
        coords=np.stack(np.broadcast_arrays(xx[...,None],yy[...,None],np.arange(-7.5,10,5)),axis=-1)
        index=np.floor((coords@basis(cap)*H-origin)/dx).astype(int)
        shape=np.array(src["shell"].shape)
        inside=((index>=0)&(index<shape)).all(-1)&aperture[...,None]
        lo=index[inside].min(0)
        hi=index[inside].max(0)+1
        sl=tuple(slice(i,j) for i,j in zip(lo,hi))
        idx=tuple(np.moveaxis(np.clip(index-lo,0,hi-lo-1),-1,0))
        valid=inside&(src["shell"][sl][idx]>=0)
        def project(v):
            a=v[idx]
            assert np.isfinite(a[valid]).all()
            n=valid.sum(-1)
            return np.divide(np.where(valid,a,0).sum(-1),n,out=np.full(xx.shape,np.nan),where=n>0)
        votes=project(src["web_probability"][(*sl,2)])
        layers=[project(src["rho_draw0"][sl])]
    for i in range(1,8):
        path=folder/f"predictions/draw_{i:03}/density"
        assert hashlib.sha256((path/"COMPLETE.json").read_bytes()).hexdigest()==receipt["receipts"][i][0]
        with h5py.File(path/"FIELD.h5") as src:
            np.testing.assert_array_equal(src.attrs["origin_mpc_h"],origin)
            layers.append(project(src["rho"][(0,*sl)]))
    counts=np.histogram2d(y,x,bins=[140,260],range=[[0,1400],[-1300,1300]])[0][::-1]
    assert counts.sum()==len(ids)
    info=dict(centre_ra_dec=CENTRES[cap],galaxies=len(ids),targetid_sha256=hashlib.sha256(np.sort(ids).tobytes()).hexdigest(),
              map=receipt["output"],draws=str(folder/"predictions/draw_{000..007}/density/FIELD.h5"))
    return dict(x=x,y=y,counts=counts,layers=layers,votes=votes,info=info)


def scale_bar(fig,box,cmap,norm,ticks,name,ink):
    ax=fig.add_axes(box)
    cb=fig.colorbar(matplotlib.cm.ScalarMappable(norm,cmap),cax=ax,orientation="horizontal")
    cb.set_ticks(ticks,labels=[str(v) for v in ticks])
    cb.ax.minorticks_off()
    cb.solids.set_rasterized(False)
    cb.ax.tick_params(length=0,pad=2,colors=ink)
    cb.ax.set_title(name,color=ink,fontsize=8,pad=3)
    cb.outline.set_edgecolor(ink)


def fan(data,layer,member=0,movie=False):
    ink="white" if movie else INK
    fig=plt.figure(figsize=(WIDTH,7.46),facecolor="black" if movie else "none",dpi=144)
    ax=fig.add_axes([0,0,1,1],xlim=(-1470,1470),ylim=(-1560,1560),aspect="equal")
    ax.axis("off")
    def label(x,y,txt,**kw):
        ax.text(x,y,txt,color=ink,va="center",**kw)
    for cap,sign,name in [("NGC",1,"North Galactic Cap"),("SGC",-1,"South Galactic Cap")]:
        d=data[cap]
        extent=np.array(EXTENT)*sign
        if member>=0:
            values=d["votes"] if member==8 else d["layers"][member]
            ax.imshow(values,extent=extent,interpolation="nearest",cmap=PROB if member==8 else MATTER,
                      norm=Normalize(0,1) if member==8 else SCALE,zorder=0)
        if layer in ("counts","both"):
            yy,xx=np.where(d["counts"]>0)
            n=d["counts"][yy,xx]
            ax.scatter(sign*(xx*10-1295),sign*(1395-yy*10),s=.16*n,marker="o",
                       facecolor="none",edgecolor="#60edff",lw=.36,alpha=.68,rasterized=True,zorder=2)
        if layer in ("positions","both"):
            ax.scatter(sign*d["x"],sign*d["y"],s=.14 if member>=0 else .3,
                       color="white",alpha=.66 if member>=0 else .95,lw=0,rasterized=True,zorder=3)
        def xy(radius,angle):
            radians=np.deg2rad(angle)
            return sign*radius*np.sin(radians),sign*radius*np.cos(radians)
        for r in range(200,1401,200):
            ax.plot(*xy(r,np.linspace(-65,65,400)),lw=.45,color="#a8c5dd",alpha=.33,zorder=1)
            label(*xy(r,-68),str(r),ha="right" if sign==1 else "left")
        for angle in range(-60,61,20):
            ax.plot(*xy(np.array([0,1400]),angle),lw=.4,color="#a8c5dd",alpha=.29,zorder=1)
            label(*xy(1465,angle),f"{-angle:+d}°" if angle else "0°",ha="center")
        for angle in [-65,65]:
            ax.plot(*xy(np.array([0,1400]),angle),lw=.5,color="#8199ae")
        label(-1400,sign*1415,name,weight="bold")
        label(-1400,sign*1320,f"{len(d['x']):,} galaxies")
    label(1390,1415,"DESI  /  Loa",ha="right",weight="bold")
    label(1390,1320,"BGS Bright",ha="right")
    label(1390,-1320,"20 Mpc slices",ha="right")
    label(1390,-1415,"Comoving distance [Mpc]",ha="right")
    ax.scatter([0],[0],s=9,c=ink,zorder=5)
    label(-285,0,"Observer",ha="right")
    if member>=0:
        if member==8:
            scale_bar(fig,[.70,.493,.27,.016],PROB,Normalize(0,1),[0,.5,1],"Filament probability",ink)
        else:
            scale_bar(fig,[.70,.493,.27,.016],MATTER,SCALE,[.4,1,2,3.5],r"Matter density  $\rho/\bar\rho$"+f"   ·   Draw {member}",ink)
    if layer in ("counts","both"):
        for i,n in enumerate([1,10,40]):
            ax.scatter(-1250+190*i,0,s=.16*n,facecolor="none",edgecolor="#00a0b8",lw=.45)
            label(-1200+190*i,0,str(n))
        label(-1380,92,"Galaxies per 10 Mpc bin")
    if not movie:
        ax.add_patch(Rectangle((BOX[0],BOX[2]),360,360,fill=False,ec="white",lw=.9,zorder=6))
    return fig


def render(data):
    for layer in ("positions","counts","both"):
        fig=fan(data,layer)
        fig.savefig(OUT/f"fig1_{layer}.pdf",transparent=True,dpi=450)
        plt.close(fig)
    frames=[]
    for member in range(-1,9):
        fig=fan(data,"positions" if member!=8 else "probability",member,True)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        plt.close(fig)
    frames[0].save(OUT/"loa_draws.webp",save_all=True,append_images=frames[1:],duration=[2100]+[1300]*8+[3000],
                   loop=0,lossless=True,method=1)
    fig=plt.figure(figsize=(WIDTH,2.31))
    d=data["NGC"]
    for i,v in enumerate([*d["layers"][:3],d["votes"]]):
        ax=fig.add_axes([.012+i*.248,.24,.23,.70])
        ax.imshow(v,extent=EXTENT,interpolation="nearest",cmap=MATTER if i<3 else PROB,
                  norm=SCALE if i<3 else Normalize(0,1))
        ax.set(xlim=BOX[:2],ylim=BOX[2:])
        ax.set_axis_off()
        ax.set_title(f"({chr(98+i)})  "+(f"Draw {i}" if i<3 else "Filament probability"),fontsize=8,loc="left",pad=3)
    scale_bar(fig,[.086,.092,.54,.029],MATTER,SCALE,[.4,1,2,3.5],r"Matter density  $\rho/\bar\rho$",INK)
    scale_bar(fig,[.765,.092,.205,.029],PROB,Normalize(0,1),[0,.5,1],"Mean vote fraction",INK)
    fig.savefig(OUT/"detail.pdf",transparent=True,dpi=450)
    plt.close(fig)


if __name__=="__main__":
    cat=galaxies()
    data={cap:sample(cap,cat[cap]) for cap in CENTRES}
    info=dict(catalogue=str(CAT),caps={k:v["info"] for k,v in data.items()},angular_half_width=65,
              radius_Mpc=1400,thickness_Mpc=20,cosmology="pinned c000 DESI, h=.6766",
              field="mean of supported native cells sampled at -7.5,-2.5,2.5,7.5 Mpc; 5 Mpc display grid",
              counts="all selected positions, 10 Mpc square bins, area proportional to count",
              cutout_Mpc=BOX,draws=list(range(8)),filament="slab average over the 32-draw probability")
    (OUT/"fans.json").write_text(json.dumps(info,indent=2))
    cache=ROOT/"paper3_replay_63239925"
    for cap,d in data.items():
        np.savez(cache/f"{cap}.npz",**{k:v for k,v in d.items() if k!="info"})
    render(data)

