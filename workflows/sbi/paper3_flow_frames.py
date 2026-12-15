"""Render the accepted Heun states of one verified SGC density trajectory."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from paper3_fans import OUT, MATTER, SCALE, WIDTH, BASE, scale_bar, INK

CLASSES = ListedColormap(["#111832","#477294","#ffa649","#fff0bd"])
CLASS_NORM = Normalize(-.5,3.5)


def trajectory(folder):
    record=json.loads((folder/"VERIFIED.json").read_text())
    assert record["endpoint_exact"]
    start=np.array(record["start"])
    shape=np.array(record["size"])
    index=tuple(slice(i,i+n) for i,n in zip(start,shape))
    plane=(*index[:2],start[2]+2)
    with h5py.File(BASE/"SGC/map_62099144/CAP_MAP.h5") as cap:
        support=cap["shell"][plane]>=0
        tide=cap["lambda_draw0"][plane]
        truth_check=cap["rho_draw0"][plane]
        origin=cap.attrs["origin_mpc_h"]+start*6.766
    record.update(display_offset=[32,32],display_shape=[64,64],selection="maximum supported fraction on coarse-aligned 64-square crops",display_supported=int(support[32:,32:].sum()),origin_mpc_h=origin.tolist(),supported=int(support.sum()),z_index=int(start[2]+2))
    coarse=[]
    fine=[]
    for step in range(33):
        logmass=np.load(folder/f"coarse_{step:02}.npy").astype(float)
        mass=np.exp(logmass*record["coarse_std"]+record["coarse_mean"])
        coarse.append(mass[:,:,0].repeat(4,0).repeat(4,1))
    for step in range(33):
        logres=np.load(folder/f"fine_{step:02}.npy").astype(float)*record["fine_std"]
        weights=np.exp(logres)
        average=weights.reshape(24,4,24,4,1,4).mean((1,3,5))
        rho=weights*(mass/average).repeat(4,0).repeat(4,1).repeat(4,2)
        np.testing.assert_allclose(rho.reshape(24,4,24,4,1,4).mean((1,3,5)),mass,rtol=1e-10)
        fine.append(rho[:,:,2])
    np.testing.assert_allclose(fine[-1][support],truth_check[support],rtol=1e-6)
    assert np.all(np.isfinite(tide[support]))
    def shown(field):
        return np.where(support,field,np.nan)[32:,32:].T[::-1]
    return [shown(v) for v in coarse],[shown(v) for v in fine],shown((tide>.2).sum(-1)),record


def figure(coarse,fine,web):
    fig=plt.figure(figsize=(WIDTH,4.84))
    for i,(name,seq) in enumerate([("Coarse flow",coarse),("Conditional fine flow",fine)]):
        fig.text(.013,.97-.435*i,name,weight="bold",va="top")
        fig.text(.987,.97-.435*i,["Counts + survey response","New noise, same coarse-block masses"][i],
                 va="top",ha="right")
        for j,t in enumerate([0,8,16,24,32]):
            ax=fig.add_axes([.013+.197*j,.611-.435*i,.186,.27])
            ax.imshow(seq[t],norm=SCALE,cmap=MATTER,interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(f"({chr(97+i*5+j)})   t = {t/32:g}",loc="left",fontsize=8,pad=3)
    scale_bar(fig,[.03,.065,.44,.023],MATTER,SCALE,[.4,1,2,3.5],r"Decoded density   $\rho/\bar{\rho}$",INK)
    fig.text(.52,.11,"Loa SGC   /   Draw 0",weight="bold",va="center")
    fig.text(.52,.061,r"Field width 433 $h^{-1}$ Mpc   ·   $R=7\,h^{-1}$ Mpc",va="center")
    fig.savefig(OUT/"fig3.pdf",transparent=True,dpi=450)
    plt.close(fig)


def movie(coarse,fine,web):
    font=matplotlib.font_manager.findfont("DejaVu Sans")
    big=ImageFont.truetype(font,28)
    small=ImageFont.truetype(font,20)
    frames=[]
    durations=[]
    def frame(field,name,caption,step=None):
        is_web=step is None
        img=Image.new("RGB",(1056,960),"black")
        draw=ImageDraw.Draw(img)
        color=CLASSES(CLASS_NORM(field),bytes=True) if is_web else MATTER(SCALE(field),bytes=True)
        color[~np.isfinite(field)]=0
        tile=Image.fromarray(color).resize((768,768),Image.Resampling.NEAREST)
        img.paste(tile,(144,86))
        draw.text((144,40),name,anchor="lm",font=big,fill="white")
        if not is_web:
            draw.text((912,40),f"t = {step/32:.3f}",anchor="rm",font=big,fill="white")
            draw.rectangle((144,68,912,71),fill="#313540")
            draw.rectangle((144,68,144+24*step,71),fill="#fcab65")
        draw.text((528,886),caption,anchor="mm",font=small,fill="white")
        draw.text((528,925),"Loa SGC   /   Draw 0   /   433 h⁻¹ Mpc",anchor="mm",font=small,fill="#a2b4c9")
        frames.append(img)
        durations.append(2800 if is_web else 1150 if step in [0,32] else 130)
    for i,v in enumerate(coarse):
        frame(v,"Coarse flow","Decoded log-density state   ·   ρ / mean density   ·   0.32 to 3.8",i)
    for i,v in enumerate(fine):
        frame(v,"Conditional fine flow","Fixed coarse-block masses   ·   ρ / mean density   ·   0.32 to 3.8",i)
    frame(web,"Tidal web after exterior completion","Void   /   Wall   /   Filament   /   Knot     ·     0 to 3 eigenvalues above 0.2")
    frames[0].save(OUT/"loa_flow.webp",save_all=True,append_images=frames[1:],duration=durations,
                   lossless=True,loop=0,method=1)


if __name__=="__main__":
    coarse,fine,web,meta=trajectory(Path(sys.argv[1]))
    figure(coarse,fine,web)
    movie(coarse,fine,web)
    (OUT/"flow.json").write_text(json.dumps(meta,indent=2))

