"""Maps drawn from the catalogue and the captured forward-pass tensor."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.patches import Rectangle,Polygon
from figures import grid,title,BLUE,RED
from prepare import ROOT, SCR, read
import hashlib

OUT = ROOT/"docs/figures/paper_ii_20261209"
CACHE = SCR/"paper_ii_revision_20261209"


def fingerprint(ids):
    return hashlib.sha256(np.asarray(np.sort(ids), dtype="<i8").tobytes()).hexdigest()



def locate(a,ra,dec):
    with np.load(CACHE/"locator.npz") as f:
        for key,col in (("sgc","#e2bda7"),("ngc","#a1c6d2")):
            a.scatter(*f[key],s=1.3,linewidths=0,color=col,rasterized=True)
    a.plot(ra,dec,marker="o",mfc="none",mec="#222",ms=9)
    a.text(22,-38,"SGC");a.text(175,66,"NGC")
    a.set(xlim=(0,360),ylim=(-45,85),xticks=[0,90,180,270,360],yticks=[-30,0,30,60],
          xlabel="Right ascension [deg]",ylabel="Declination [deg]")


def opening(thickness=10,size=3):
    with np.load(CACHE/"opening.npz") as f:d=dict(f)
    meta=read(OUT/"opening_selection.json")
    k=(d["north"]>=-thickness/2)&(d["north"]<thickness/2)
    good=k&d["ok"]; q=d["q"][good]
    lo,hi=np.quantile(q,[.005,.995]); norm=TwoSlopeNorm(vcenter=.2,vmin=lo,vmax=hi)
    cmap=LinearSegmentedColormap.from_list("tide",["#71b5ea","#807e79","#860d12"])
    fig,axes=grid(2,2,4.75)
    a=axes.flat[0];locate(a,meta["ra"],meta["dec"])
    a.plot([d["ra"][k].min(),d["ra"][k].max()],[meta["dec"]]*2,color=RED,lw=2)
    title(a,0,"Loa footprint and slab")
    for j,a in enumerate(axes.flat[1:]):
        m=a.scatter(d["east"][good],d["los"][good],c=q[:,j],s=size,linewidths=0,norm=norm,cmap=cmap,rasterized=True)
        a.scatter(d["east"][k&~good],d["los"][k&~good],marker="x",color=".55",s=size+1,lw=.5)
        a.set(xlim=(-90,90),ylim=(550,750),aspect="equal",xlabel="Transverse east [Mpc]",ylabel="Line of sight [Mpc]")
        title(a,j+1,rf"Median $\lambda_{j+1}$")
        cb=fig.colorbar(m,ax=a,shrink=.78,extend="both",ticks=[round(lo,1)+.1,.2,.6,round(hi,1)-.1])
        cb.ax.axhline(.2,color=".3",lw=.6)
    cap=rf"Loa tidal environments in a contiguous NGC volume centred on $(\mathrm{{RA}},\mathrm{{Dec}})=({meta['ra']}^\circ,{meta['dec']}^\circ)$. The locator marks its direction and angular span. Each map shows the same {k.sum():,} galaxies ({good.sum():,} supported), with no thinning, in Planck18 comoving coordinates projected along and east of the central sightline. The slab is {thickness} Mpc thick in the transverse north direction. Each dot gives a marginal posterior median. The training labels are tidal eigenvalues calculated from the simulation matter field at the galaxy position, with smoothing scale $7\,h^{{-1}}\,\mathrm{{Mpc}}$. The common colour scale crosses grey at the class threshold 0.2 and saturates at the pooled 0.5 and 99.5 percentiles. Empty sky carries no estimate. The catalogue contains 7,813,715 targets over $0.01\le z<0.55$, including 7,749,237 with 256 joint draws each."
    return fig,cap,dict(thickness_mpc=thickness,marker_area_pt2=size,targets=int(k.sum()),supported=int(good.sum()),selection_sha256=fingerprint(d["ids"][k]),limits=[lo,hi])


def rect(a,lo,hi,**kw):
    a.add_patch(Rectangle(lo,*(np.array(hi)-lo),fill=False,**kw))


def geometry():
    m=read(OUT/"encoder_manifest.json"); side=m["pitch_mpc"]; t=np.array(m["xyz"][:2])
    fig,axs=grid(1,3,2.65,gridspec_kw=dict(width_ratios=[1,1.28,1.25]))
    a,b,c=axs;locate(a,m["ra"],m["dec"]);title(a,0,"Query footprint")
    origin=np.array(m["grid"]["origin_mpc"])[:2]
    for core,key,col,style in [(m["core_lower"],"",BLUE,"--"),(m["neighbour_lower"],"neighbour_",RED,"-.")]:
        lower=origin+5*np.array(m[key+"patch_lo"][:2]);upper=origin+5*np.array(m[key+"patch_hi"][:2])
        rect(b,lower,upper,edgecolor=col,lw=.9,ls=style)
        p=np.array(core[:2]);rect(b,p,p+side,edgecolor=col,lw=1.3)
    b.plot(*t,marker="*",ms=8,c="black")
    b.autoscale();b.set_aspect("equal");b.set(xlabel="ICRS Cartesian X [Mpc]",ylabel="Y [Mpc]");title(b,1,"Adjacent output cores")
    c.set(xlim=(-.05,2.05),ylim=(-.62,1.35),aspect="equal");c.axis("off")
    c.add_patch(Polygon([(0,1.05),(2,.22),(2,1.15),(0,1.15)],color=".84"))
    for x in [0,1]:rect(c,[x,0],[x+1,1],edgecolor=".53",lw=.6)
    c.plot([0,2],[1.05,.22],c="black",lw=1.1);c.plot([1.13,1.13],[0,1.13],ls="--",c=BLUE)
    c.scatter([.5,1.5],[.5,.5],marker="x",s=28,c="black");c.scatter([.55,1.5],[.33,.22],s=20,c=BLUE)
    c.text(.41,-.09,"Posterior\nreported",ha="center",va="top")
    c.text(1.56,-.09,"Target retained;\nposterior\nunavailable",ha="center",va="top",fontsize=8)
    c.text(1.52,.83,"Unobserved",ha="center");title(c,2,"Footprint edge")
    cap=rf"Ownership and context for Loa TARGETID {m['query']}. In the Cartesian slice, solid blue and orange squares (cores {m['core']} and {m['neighbour']}) are adjacent $64\,h^{{-1}}\,\mathrm{{Mpc}}$ cores with unique galaxy ownership. The star belongs to the blue core. Dashed and dot-dashed outlines show their overlapping inputs. Cells are 5 comoving Mpc wide. Each side extends by 48 cells (240 Mpc) before outward alignment to multiples of eight cells and clipping to the cap grid. The schematic shows galaxies (dots) and cell centres (crosses). Both galaxies lie inside the observed footprint. The angular mask at the cell centre permits reporting for only the left galaxy. The dashed blue computational boundary marks ownership."
    return fig,cap,dict(core=m["core"],neighbour=m["neighbour"],query=m["query"])


def tensor():
    m=read(OUT/"encoder_manifest.json");v=np.load(CACHE/"tensor.npz")
    org=np.array(m["grid"]["origin_mpc"]);lo=org+5*np.array(m["patch_lo"]);hi=org+5*np.array(m["patch_hi"])
    extent=[lo[0],hi[0],lo[1],hi[1]]
    fig=plt.figure(figsize=(508/72.27,3.05))
    axs=[fig.add_axes([.066+.316*j,.34,.27,.59]) for j in range(3)]
    vals=v["vals"]; limits=[(float(vals[0].min()),float(np.quantile(vals[0],.995))),(-1,4),(0,1)]
    contrast=LinearSegmentedColormap.from_list("contrast",["#092558","#2471a1","#f7f7f7","#e49a64","#b53c16"])
    for j,(a,z,lab,cm) in enumerate(zip(axs,vals,["Standardised log count","Count contrast","Survey exposure"],["viridis",contrast,"cividis"])):
        lower,upper=limits[j]; norm=TwoSlopeNorm(0,lower,upper) if j==1 else Normalize(lower,upper)
        im=a.imshow(z.T,origin="lower",extent=extent,norm=norm,cmap=cm,interpolation="nearest",rasterized=True)
        if j==1:
            a.contour(lo[0]+5*(np.arange(z.shape[0])+.5),lo[1]+5*(np.arange(z.shape[1])+.5),v["valid"].T,levels=[.5],colors=["#242424"],linewidths=.65)
        c=np.array(m["core_lower"][:2]);rect(a,c,c+m["pitch_mpc"],edgecolor="#f39332",lw=1.35)
        a.plot(*m["xyz"][:2],marker="*",ms=8,mec="black",mfc="white",mew=.7)
        title(a,j,lab);a.set_xlabel("ICRS Cartesian X [Mpc]")
        if j: a.tick_params(labelleft=False)
        cb_ax=fig.add_axes([.066+.316*j,.135,.27,.032])
        fig.colorbar(im,cax=cb_ax,orientation="horizontal",extend=["max","max","neither"][j],label=["Log count [training SD]","Relative count contrast","Apodized exposure"][j])
    axs[0].set_ylabel("Y [Mpc]")
    z0,z1=m["plane_z_mpc"]
    cap=rf"The three fields supplied to the frozen encoder around Loa TARGETID {m['query']}, in network order. The 5 Mpc plane spans Cartesian $Z$ from {z0:.1f} to {z1:.1f} comoving Mpc. The star and orange square mark the same galaxy and output core in every map. Panel (a) preserves absolute tracer abundance through the standardised log count. Panel (b) compares counts with the fold-specific expectation. The black contour traces the valid contrast domain. Zero outside it is assigned by construction, whereas zero inside can indicate equal observed and expected counts. Panel (c) gives the smoothly tapered exposure. Saturation in (a,b) changes the display only."
    return fig,cap,dict(display_limits=limits,tensor_sha256=m["tensor_sha256"],core=m["core"],fold=m["fold"])
