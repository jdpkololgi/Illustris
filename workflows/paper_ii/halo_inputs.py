"""Raw linkage and photometric transport for the Paper II halo comparison."""
from tide_mock import controls
from tide_data import *
from prepare import BLIND
import fitsio, os
from multiprocessing import get_context
from astropy.cosmology import FlatLambdaCDM
GW=Path.home()/'GraphWeb_DESI'
sys.path.insert(0,str(GW/'workflows/p12a_vac'))
from photometry_recipe_fingerprint import k, OUT as KDIR
H=SCR/'paper2_halos_20261231'
P=H/'review'
phases=['ph006','ph012','ph013','ph018','ph019']
grid=np.linspace(0,1,50001)
cosmo=FlatLambdaCDM(H0=67.36,Om0=(.02237+.12+.0006442)/.6736**2,Tcmb0=0)
dl=cosmo.luminosity_distance(grid).value*cosmo.h
def dm(z):return 25+5*np.log10(np.interp(z,grid,dl))
def absolute(r,z,c):return r-dm(z)-k(z,c,'r')+.8*(z-.1)

def inverse(z,obs):
    # Invert piecewise in observed colour on dz=.001 planes.
    # Select nearest branch to observed colour in non-monotone regimes.
    c=np.linspace(-2,4,3001)
    rest=np.empty(len(z));mult=np.zeros(len(z),int)
    for key,ix in pd.Series(np.rint(z*1000)).groupby(np.rint(z*1000)).indices.items():
        y=c+k(key/1000,c,'g')-k(key/1000,c,'r')
        bounds=np.r_[0,np.where(np.diff(np.sign(np.diff(y))))[0]+1,len(c)-1]
        b=obs[ix];best=np.full(len(b),np.inf)
        rest[ix]=b
        for l,h in zip(bounds,bounds[1:]):
            x,t=y[l:h+1],c[l:h+1]
            if x[0]>x[-1]:x,t=x[::-1],t[::-1]
            sol=np.interp(b,x,t)
            ok=(b>=x[0])&(b<=x[-1])
            mult[ix]+=ok
            good=ok&(abs(sol-b)<best)
            rest[ix[good]]=sol[good];best[good]=abs(sol[good]-b[good])
    for _ in range(2):
        def fun(a):return a+k(z,a,'g')-k(z,a,'r')-obs
        grad=(fun(rest+.0001)-fun(rest-.0001))/.0002
        rest-=np.clip(fun(rest)/np.where(abs(grad)<.01,1,grad),-.05,.05)
    return rest,mult,fun(rest)

def save_mock(arg):
    ph,x,y,w,e,ids=arg
    if ph in phases[:3]:
        root=B/'p12a_lowz_20261029_v1'/ph
        src=Path(read(root/'p1_canonical/manifest.json')['parent'])
        row=np.load(TABLE)['parent_node_id'][ids]
        target=np.load(root.parent/'training_contract_v1/phases'/ph/'parent_targetid.npy')[row]
        t=fitsio.FITS(str(src))[1].read(rows=row)
        np.testing.assert_allclose(np.column_stack([t['LAMBDA'+str(l)] for l in [1,2,3]]),y,atol=1e-6)
    else:
        src=BLIND/'truth'/ph/'bright_parent.fits'
        target=ids
        pool=fitsio.read(str(src))
        row=np.searchsorted(pool['TARGETID'],ids)
        t=pool[row]
    np.testing.assert_array_equal(t['TARGETID'],target)
    raw=Path('/global/cfs/cdirs/desi/cosmosim/SecondGenMocks/AbacusSummit/CutSky/BGS/v0.1/z0.200')/f'cutsky_BGS_z0.200_AbacusSummit_base_c000_{ph}.fits'
    a=fitsio.FITS(str(raw))[1].read(rows=t['SOURCE_ROW'])
    for key in 'RA DEC Z Z_COSMO CEN RES HALO_MASS R_MAG_APP FILE_NUM HALO_INDEX'.split():
        np.testing.assert_allclose(t[key],a[key],atol=1e-6,rtol=0)
    np.testing.assert_allclose(x[:,0],a['Z'],atol=1e-6)
    assert len(np.unique(target))==len(y)
    b=pd.DataFrame({n:a[n].astype(float) for n in 'RA DEC Z Z_COSMO R_MAG_APP R_MAG_ABS G_R_OBS G_R_REST CEN RES HALO_MASS FILE_NUM HALO_INDEX BOX_INDEX'.split()})
    z=b.Z.values
    rest,mult,err=inverse(z,b.G_R_OBS.values)
    b['recovered']=absolute(b.R_MAG_APP.values,z,rest)
    b['multi']=mult;b['err']=err
    b['direct']=absolute(b.R_MAG_APP.values,z,b.G_R_REST.values)
    b['TARGETID']=target.astype('i8');b['source']=t['SOURCE_ROW'].astype('i8');b['row']=row.astype('i8');b['prediction_key']=ids.astype('i8')
    b['dt']=y.sum(1);b['qt']=np.sqrt(4.5*y.var(1))
    draws=np.stack([e.sum(2),np.sqrt(4.5*e.var(2))],axis=1)
    b['d'],b['q']=draws.mean(2).T
    b['cap']=x[:,2];b['w']=w/w.mean();b['sat']=1-b.CEN
    b['mass']=10+np.log10(b.HALO_MASS)
    b['M']=b.R_MAG_ABS
    b['host']=pd.factorize(pd.MultiIndex.from_arrays([b.RES,b.FILE_NUM,b.HALO_INDEX,b.BOX_INDEX>=0,b.HALO_MASS]))[0]
    assert np.isfinite(b.mass).all()
    b['sky']=regions(b.RA.values,b.DEC.values)
    b['sky']=b.groupby('host').sky.transform('first')
    print(ph,len(b),b.groupby(['CEN','RES']).size().to_dict(),b.R_MAG_APP.max(),np.percentile(abs(b.direct-b.M),[50,99,100]),np.percentile(abs(b.recovered-b.M),[50,99,100]))
    b.to_pickle(H/(ph+'.pkl'));np.save(H/(ph+'.npy'),draws.astype('f4'))
    b.groupby(['CEN','RES',np.digitize(z,[.15,.25,.35,.45])]).head(2).to_csv(P/(ph+'_trace.csv'),index=False)
    (P/(ph+'_join.json')).write_text(json.dumps(dict(raw=str(raw),source=str(src),rows=len(b),unmatched=0,
        raw_columns=list(a.dtype.names),raw_bytes=raw.stat().st_size,raw_mtime_ns=raw.stat().st_mtime_ns,
        row_sha256=hashlib.sha256(b[['TARGETID','source','row','prediction_key']].values.astype('<i8').tobytes()).hexdigest()),indent=2))

if __name__=='__main__':
    compute()
    P.mkdir(exist_ok=True,parents=True)
    for a in controls():
        if a[0] in sys.argv[1:]:save_mock(a)
