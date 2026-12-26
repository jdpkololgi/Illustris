"""Observed tracer controls. Distances in comoving Mpc; no matter calibration."""
from quenching_robustness import *
from scipy import fft
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from astropy.cosmology import FlatLambdaCDM
import healpy as hp
from itertools import product

def reconstruct():
    compute()
    ang=SCR/'abacus/e2e_field_v3/lowz_loa_preparation_61911547/ANGULAR.npz'
    assert digest(ang)==read(VAC/'inputs/INPUTS_READY.json')['angular_sha256']
    support=np.load(ang)['support'].astype(bool)
    ns=hp.npix2nside(len(support))
    import fitsio
    t=fitsio.read(JOIN,columns=['TARGETID','RA','DEC','Z','SUPPORTED'])
    idx=np.flatnonzero(t['SUPPORTED']&(t['Z']>=.01)&(t['Z']<.55))
    t=t[idx]
    unit=hp.ang2vec(t['RA'],t['DEC'],lonlat=True)
    z=np.linspace(.01,.55,5401)
    chi=FlatLambdaCDM(H0=67.4,Om0=.315).comoving_distance(z).value
    dist=np.interp(t['Z'],z,chi)
    xyz=unit*dist[:,None]
    r5=cKDTree(xyz).query(xyz,k=[6],workers=24)[0].ravel()
    pix=np.flatnonzero(support)
    nb=hp.get_all_neighbours(ns,pix)
    edge=pix[((nb>=0)&~support[nb]).any(0)]
    v=hp.boundaries(ns,edge,step=8).transpose(0,2,1)
    mid=v+np.roll(v,-1,axis=1)
    mid/=np.linalg.norm(mid,axis=2)[:,:,None]
    centre=np.stack(hp.pix2vec(ns,edge),axis=1)
    outside=mid+.004*(mid-centre[:,None,:])
    boundary=mid[~support[hp.vec2pix(ns,*outside.transpose(2,0,1))]]
    chord=cKDTree(boundary).query(unit,workers=24)[0]
    rb=np.minimum.reduce([dist-chi[0],chi[-1]-dist,dist*chord*np.sqrt(1-chord**2/4)])
    rb[~support[hp.vec2pix(ns,*unit.T)]]=0
    N=640
    step=7.
    R=7/.674
    edges=chi[::100]
    density=np.histogram(dist,edges)[0]/(4*np.pi/3*np.diff(edges**3)*support.mean())
    print(len(idx),density,flush=True)
    coord=xyz/step+(N-1)/2
    c=np.floor(coord).astype(int)
    frac=coord-c
    grid=np.zeros((N,N,N),'f')
    for off in product([0,1],repeat=3):
        np.add.at(grid,tuple((c+off).T),np.prod(np.where(off,frac,1-frac),axis=1))
    assert np.isclose(grid.sum(dtype=float),len(c))
    x=(np.arange(N)-(N-1)/2)*step
    y,b=np.meshgrid(x,x,indexing='ij')
    for j,X in enumerate(x):
        rad=np.sqrt(X*X+y*y+b*b)
        mask=(rad>=edges[0])&(rad<edges[-1])&support[hp.vec2pix(ns,np.full_like(y,X),y,b)]
        grid[j,~mask]=0
        grid[j,mask]=grid[j,mask]/(density[np.searchsorted(edges,rad[mask],side='right')-1]*step**3)-1
    freq=2*np.pi*fft.fftfreq(N,step).astype('f')
    k2=freq[:,None,None]**2+freq[None,:,None]**2+freq[None,None,:N//2+1]**2
    k2[0,0,0]=1
    modes=fft.rfftn(grid,workers=24)
    modes[0,0,0]=0
    modes*=-np.exp(-.5*R*R*k2)/k2
    phi=fft.irfftn(modes,workers=24)
    c=np.rint(coord).astype(int)
    def at(off):return phi[tuple((c+off).T)]
    H=np.empty((len(c),3,3))
    for i,u in enumerate(np.eye(3,dtype=int)):
        H[:,i,i]=(at(u)-2*at(0)+at(-u))/step**2
        for j,v in enumerate(np.eye(3,dtype=int)[:i]):
            H[:,i,j]=H[:,j,i]=(at(u+v)-at(u-v)-at(-u+v)+at(-u-v))/(4*step**2)
    eig=np.linalg.eigvalsh(H)
    np.savez(SCR/'quench_web_63951238.npz',idx=idx,ids=t['TARGETID'],rb=rb,r5=r5,eig=eig,dist=dist,density=density,edges=edges)

if __name__=='__main__' and 'build' in sys.argv:
    reconstruct()

def compare():
    a=load()
    f=np.load(SCR/'quench_web_63951238.npz')
    ix=f['idx'];r=f['r5'];d=f['dist'];e=f['eig']
    np.testing.assert_array_equal(f['ids'],a['TARGETID'][ix])
    safe=(f['rb']>np.maximum(r,14/.674))&(r>0)
    p=a['P_WEB'][ix];z=a['Z'][ix];m=a['m15'][ix];q=a['ss15'][ix]<-11
    lab=regions(a['RA'][ix],a['DEC'][ix])
    depth=np.searchsorted(f['edges'],d,side='right')-1
    rho=3/np.pi/r**3/f['density'][depth]
    quart=np.zeros(len(r),int)
    for s in np.unique(depth):
        i=np.flatnonzero((depth==s)&safe)
        if len(i):quart[i]=np.digitize(rho[i],np.quantile(rho[i],[.25,.5,.75]))
    sets=[p,np.eye(4)[p.argmax(1)],np.eye(4)[(e>0).sum(1)],np.eye(4)[quart]]
    arms=['posterior','hard','galaxy','density']
    rows=[];deletes=[];corr=[];diff=[]
    for b in pd.read_csv(OUT/'measurements.csv').itertuples():
        if b.panel=='h':continue
        i=np.flatnonzero(safe&a['ok15'][ix]&(z>=b.z_lo)&(z<b.z_hi)&(m>=b.mass_lo)&(m<b.mass_hi))
        tag=dict(z=b.z,lo=b.mass_lo,hi=b.mass_hi,parent=b.n,safe=len(i))
        ranks=pd.DataFrame(dict(posterior=p[i]@np.arange(4),hard=p[i].argmax(1),galaxy=e[i].sum(1),density=rho[i])).corr(method='spearman')
        corr.append(dict(**tag,**{k+'_'+l:ranks.loc[k,l] for k in arms for l in arms if k<l}))
        def run(j):
            return [stats(m[j],s[j],q[j],lab[j],b.mass_lo,b.mass_hi) for s in sets]
        masks=np.logical_and.reduce([u[-1] for u in run(i)])
        cell=np.digitize(m[i],np.round(np.arange(b.mass_lo,b.mass_hi+1e-9,.05),3))-1
        j=i[masks[0,cell]]
        tag.update(common=len(j),lost=b.n-len(j))
        if not len(j):
            rows.extend(dict(**tag,arm=arm) for arm in arms)
            continue
        # Keep identical cells in every delete, even if a hard class loses support.
        results=run(j)
        for h in range(48):
            if np.any(masks[h+1]!=masks[0]):
                sub=i[(lab[i]!=h)&masks[h+1,cell]]
                for u,v in zip(results,run(sub)):
                    u[0][h+1]=v[0][0]
        for arm,(x,ne,sf,n,mask) in zip(arms,results):
            def measures(arr):
                return dict(zip(FIELDS,arr[0]))|dict(zip([k+'_se' for k in FIELDS],se(arr)))
            rows.append(dict(**tag,arm=arm,sf_neff=sf,**measures(x),**dict(zip([k+'_neff' for k in NAMES],ne))))
            diff.append(dict(**tag,arm=arm,**measures(x-results[0][0])))
            deletes.extend(dict(**tag,arm=arm,region=h,**dict(zip(FIELDS,v))) for h,v in enumerate(x[1:]))
    for name,t in [('environment',rows),('rank',corr),('environment_jk',deletes),('environment_diff',diff)]:
        pd.DataFrame(t).to_csv(DEST/(name+'.csv'),index=False)
    fr=pd.DataFrame(rows)
    print(fr.groupby('arm')[['parent','safe','common','excess']].sum())
if __name__=='__main__' and 'compare' in sys.argv:
    compare()
