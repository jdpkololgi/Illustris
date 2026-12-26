"""Source and spectral diagnostics restricted to original eligible bins."""
from quenching_robustness import *
import fitsio
from concurrent.futures import ThreadPoolExecutor
root=Path('/global/cfs/cdirs/desi/vac/dr2/fastspecfit/loa/v1.0/catalogs')
cache=SCR/'quench_blocks_63951238.pkl'
def blocks(path,h,rows,cols):
    # Read whole contiguous FITS records in bounded chunks, not one seek per row.
    dtype=h.get_rec_dtype()[0]
    assert dtype.itemsize==h.read_header()['NAXIS1']
    out=np.empty(len(rows),dtype=[(k,dtype[k]) for k in cols])
    start=h.get_offsets()['data_start']
    with open(path,'rb') as stream:
        for i in range(0,h.get_nrows(),32768):
            a,b=np.searchsorted(rows,[i,i+32768])
            if b==a:continue
            stream.seek(start+i*dtype.itemsize)
            chunk=np.fromfile(stream,dtype,count=min(32768,h.get_nrows()-i))
            for k in cols:out[k][a:b]=chunk[k][rows[a:b]-i]
    if len(rows):
        verify=h.read(rows=rows[:10],columns=cols)
        for k in cols:
            if dtype[k].kind!='S':np.testing.assert_equal(out[k][:10],verify[k])
    return out
def selected(a):
    z=a['Z']; m=a['m15']
    code=np.full(len(z),-1)
    for r in pd.read_csv(OUT/'measurements.csv').itertuples():
        if r.panel!='h':
            code[(z>=r.z_lo)&(z<r.z_hi)&(m>=r.mass_lo)&(m<r.mass_hi)]=r.Index
    return code

def match():
    a=load()
    code=selected(a)
    i=np.flatnonzero((code>=0)&a['ok15']&a['ok5'])
    i=i[np.argsort(a['CIGALE_SOURCE_ROW'][i])]
    src=read(JOIN.with_name('JOIN.json'))['source']
    cols='TARGETID TARGET_RA TARGET_DEC Z MASS_CG_15 MASS_CG_5 SFR_CG_15 SFR_CG_5 FLUX_R FIBERFLUX_R MORPHTYPE SHAPE_R SERSIC FLUX_SCALE AV_CG_15 FAGN_CG_15 AGE_CG_15 AV_CG_5 FAGN_CG_5 AGE_CG_5 SNR_MED'.split()
    with fitsio.FITS(src) as hd:
        t=blocks(src,hd[1],a['CIGALE_SOURCE_ROW'][i],cols)
    for k in ('TARGETID','MASS_CG_15','MASS_CG_5','SFR_CG_15','SFR_CG_5'):
        np.testing.assert_array_equal(t[k],a[k][i])
    def frame(t):
        return pd.DataFrame({k:t[k].astype(str if t[k].dtype.kind=='S' else t[k].dtype.newbyteorder('=')) for k in t.dtype.names if t[k].ndim==1})
    f=frame(t)
    f['bin']=code[i];f['z']=a['Z'][i];f['m']=a['m15'][i]
    f['group']=np.select([(a['ss15'][i]<-11)&(a['ss5'][i]<-11),(a['ss15'][i]>=-11)&(a['ss5'][i]>=-11),a['ss15'][i]<-11],[0,1,2],default=3)
    f[NAMES]=a['P_WEB'][i]
    f['region']=regions(a['RA'][i],a['DEC'][i])
    f['fibre']=f.FIBERFLUX_R/f.FLUX_R
    f=f.sort_values('TARGETID').reset_index(drop=True)
    f.to_pickle(cache)
    print('CIGALE',len(f),f.group.value_counts(),flush=True)
    spectra()

def spectra():
    compute()
    f=pd.read_pickle(cache)
    def frame(t):
        return pd.DataFrame({k:t[k].astype(t[k].dtype.newbyteorder('=')) for k in t.dtype.names if t[k].ndim==1})
    ids=f.TARGETID.values
    def file(path):
        with fitsio.FITS(path) as h:
            b=blocks(path,h[1],np.arange(h[1].get_nrows()),['TARGETID','RA','DEC','Z'])
            ix=np.searchsorted(ids,b['TARGETID']).clip(max=len(ids)-1)
            j=np.flatnonzero((ids[ix]==b['TARGETID'])&(abs(b['Z']-f.z.values[ix])<.001)&(abs(b['DEC']-f.TARGET_DEC.values[ix])<.0003)&(abs(b['RA']-f.TARGET_RA.values[ix])<.0003))
            sp=frame(blocks(path,h[2],j,'TARGETID DN4000 DN4000_IVAR ABSMAG01_SDSS_U ABSMAG01_SDSS_R'.split()))
            lines='HALPHA HBETA NII_6584 OIII_5007'.split()
            ln=frame(blocks(path,h[3],j,['TARGETID','HALPHA_EW','HALPHA_EW_IVAR','SNR_R']+[k+s for k in lines for s in ('_FLUX','_FLUX_IVAR')]))
            np.testing.assert_array_equal(sp.TARGETID,ln.TARGETID)
            np.testing.assert_array_equal(sp.TARGETID,b['TARGETID'][j])
            piece=pd.concat([sp,ln.drop(columns='TARGETID')],axis=1)
            piece.to_pickle(SCR/('q63951238_'+path.stem+'.pkl'))
            print(path.name,len(piece),flush=True)
            return piece
    paths=sorted(root.glob('fastspec-loa-main-bright-nside1-hp*.fits'))
    if 'subset' in sys.argv:
        paths=[p for p in paths if p.stem[-2:] in {'00','03','05','07','08'}]
        assert len(paths)==5
    with ThreadPoolExecutor(6) as ex:
        sp=pd.concat(ex.map(file,paths))
    f=f.merge(sp,on='TARGETID',how='left',validate='1:1')
    f.to_pickle(SCR/('quench_sub_63951238.pkl' if 'subset' in sys.argv else 'quench_fast_63951238.pkl'))
    print(len(sp),flush=True)
if __name__=='__main__' and 'cached_subset' in sys.argv:
    f=pd.read_pickle(cache)
    paths=[SCR/f'q63951238_fastspec-loa-main-bright-nside1-hp{j:02}.pkl' for j in [0,3,5,7,8]]
    sp=pd.concat(map(pd.read_pickle,paths))
    f.merge(sp,on='TARGETID',how='left',validate='1:1').to_pickle(SCR/'quench_sub_63951238.pkl')
if __name__=='__main__' and 'spectra' in sys.argv:
    spectra()
if __name__=='__main__' and 'match' in sys.argv:
    match()

def analyse():
    compute()
    if 'archived' in sys.argv:
        f=pd.read_pickle(cache)
        data=np.load(SCR/'loa_nandi_20261225/joined.npz')['p']
        cols='TARGETID DN4000 DN4000_IVAR ABSMAG01_SDSS_U ABSMAG01_SDSS_R'.split()
        f=f.merge(pd.DataFrame({k:data[k].astype(data[k].dtype.newbyteorder('=')) for k in cols}),on='TARGETID',how='left',validate='1:1')
        for k in ['HALPHA_EW','HALPHA_EW_IVAR','SNR_R']+[x+y for x in ['HALPHA','HBETA','NII_6584','OIII_5007'] for y in ['_FLUX','_FLUX_IVAR']]:
            f[k]=np.nan
    else:
        f=pd.read_pickle(SCR/('quench_sub_63951238.pkl' if 'subset' in sys.argv else 'quench_fast_63951238.pkl'))
    f['flip']=f.group>=2
    f['cell']=np.floor(f.m*20)*100+np.floor(f.z*100)
    f['ur']=f.ABSMAG01_SDSS_U-f.ABSMAG01_SDSS_R
    f['dn']=f.DN4000.where(f.DN4000_IVAR>0)
    f['ew']=f.HALPHA_EW.where(f.HALPHA_EW_IVAR>0)
    for name in ['HALPHA','HBETA','NII_6584','OIII_5007']:
        iv=f[name+'_FLUX_IVAR']
        f[name+'_sn']=(f[name+'_FLUX']*np.sqrt(iv.clip(lower=0))).where(iv>0)
    pair=(f.HALPHA_sn>=3)&(f.HBETA_sn>=3)
    f['balmer']=(f.HALPHA_FLUX/f.HBETA_FLUX).where(pair)
    good=pair&(f.NII_6584_sn>=3)&(f.OIII_5007_sn>=3)
    x=np.log10((f.NII_6584_FLUX/f.HALPHA_FLUX).where(good))
    y=np.log10((f.OIII_5007_FLUX/f.HBETA_FLUX).where(good))
    f['bpt_sf']=((x<.05)&(y<.61/(x-.05)+1.3)).astype(float).where(good)
    f['exp']=(f.MORPHTYPE.str.strip()=='EXP').astype(float)
    trace=f[(f.group==2)&(f.m>=11)&(f.ew.notna()|('archived' in sys.argv))&f.dn.notna()].sort_values('TARGETID').head(10)
    assert len(trace)==10
    trace.drop(columns=['region','cell']).to_csv(DEST/'trace10.csv',index=False)
    g=f.groupby(['bin','group'])
    freq=g[NAMES].sum()
    for k in NAMES:freq[k]/=freq.groupby(level=0)[k].transform('sum')
    freq['n']=g.size()
    freq.join(pd.read_csv(OUT/'measurements.csv')[['z','mass_lo','mass_hi']],on='bin').to_csv(DEST/'groups.csv')
    features=['SHAPE_R','fibre','exp','SERSIC','FLUX_SCALE','AV_CG_15','AV_CG_5','AGE_CG_15','AGE_CG_5','FAGN_CG_15','FAGN_CG_5','SNR_R','ur','dn','ew','HALPHA_sn','HBETA_sn','balmer','bpt_sf']
    for k in ['SHAPE_R','fibre','FLUX_SCALE']:f.loc[f[k]<=0,k]=np.nan
    g=f.groupby('group')[features]
    g.median().T.join(g.count().T,rsuffix='_n').to_csv(DEST/'discriminants.csv')
    # Compare extreme quartiles within mass and redshift cells. Preserve ties.
    rows=[]
    for k in features+['z']:
        if not f[k].notna().any():continue
        group=f.cell if k!='z' else np.floor(f.m*20)
        v=f[k]
        if k in ['exp','bpt_sf']:
            low=v==0;high=v==1
        else:
            cuts=v.groupby(group).quantile([.25,.75]).unstack()
            l=group.map(cuts[.25]);h=group.map(cuts[.75])
            low=(v<=l)&(l<h);high=(v>=h)&(l<h)
        _,cell=np.unique(group,return_inverse=True)
        def hist(b):
            mat=np.bincount(48*cell[b]+f.region.values[b],minlength=48*(cell.max()+1)).reshape(-1,48)
            n=mat.sum(1,keepdims=True)
            return np.hstack((n,n-mat))
        a,b=hist(low),hist(high)
        weight=np.where((a>=20)&(b>=20),hist(v.notna().values),0)
        def avg(t,n):
            return (weight*hist(t&f.flip)/np.maximum(n,1)).sum(0)/weight.sum(0)
        u,w=avg(low,a),avg(high,b)
        rows.append(dict(feature=k,low=u[0],high=w[0],delta=w[0]-u[0],error=se(w-u),n=weight[:,0].sum()))
    pd.DataFrame(rows).to_csv(DEST/'aperture.csv',index=False)

if __name__=='__main__' and 'analyse' in sys.argv:
    analyse()
