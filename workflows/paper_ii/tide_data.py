"""Frozen Loa selection, archived replay and per-draw tidal statistics."""
from quenching_robustness import *
import json, h5py, hashlib
from prepare import B, DEV, TABLE, estimator, CFG, CK
W=SCR/'paper2_tidal_quenching_202612'
O=W/'review'
L=SCR/'Loa_TWeb_VAC_v2'
S=B/'shear_63360604'
G=SCR/'quench_web_63951238.npz'

def data():
    compute()
    O.mkdir(exist_ok=True,parents=True)
    a=load()
    t=fits.getdata(L/'LOA_TWEB.fits',1)
    meta=read(L/'manifest.json')
    orig=read(VAC/'FULL_VAC_COMPLETE.json')
    assert meta['class_order']==orig['class_order']==['void','wall','filament','cluster']
    assert meta['source_fits_sha256']==orig['sha256']
    np.testing.assert_array_equal(a['TARGETID'],t['TARGETID'])
    u=a['ok15']|a['ok5']
    sky=np.full(len(t),-1)
    sky[u]=regions(a['RA'][u],a['DEC'][u])
    arms={s:np.full(len(t),-1) for s in ('15','5')}
    old=pd.read_csv(DEST/'estimates.csv').query("regions=='original'")
    results=[]
    cov=pd.read_csv(OUT/'coverage.csv').query("panel!='h'").reset_index(drop=True)
    cov.to_csv(O/'intervals.csv')
    for k,r in cov.iterrows():
        iz=np.flatnonzero((a['Z']>=r.z_lo)&(a['Z']<r.z_hi))
        for s,name in [('15','A'),('5','C')]:
            m=a['m'+s]
            i=iz[a['ok'+s][iz]&(m[iz]>=r.mass_lo)&(m[iz]<r.mass_hi)]
            limit=max(a['lim'+s][round(100*r.z_lo)-1:round(100*r.z_hi)-1])
            if limit>r.mass_lo or len(i)<1500:continue
            assert (arms[s][i]==-1).all()
            arms[s][i]=k
            j=old[(old.arm==name)&(old.z==r.z)&(old.lo==r.mass_lo)].iloc[0]
            assert len(i)==j.n
            v=stats(m[i],a['P_WEB'][i],a['ss'+s][i]<-11,regions(t['RA'][i],t['DEC'][i]),j.lo,j.hi)[0]
            np.testing.assert_allclose(v[0],j[FIELDS].astype(float),atol=1e-12,rtol=0)
            np.testing.assert_allclose(se(v),j[[f+'_se' for f in FIELDS]].astype(float),atol=1e-12,rtol=0)
            results.append(dict(interval=k,arm=name,n=len(i),**dict(zip(FIELDS,v[0]))))
    pd.DataFrame(results).to_csv(O/'replay.csv',index=False)
    assert (arms['15']>=0).sum()==2395057
    i=np.flatnonzero((arms['15']>=0)|(arms['5']>=0))
    p=a['P_WEB'][i]
    np.testing.assert_array_equal(p,np.column_stack([t['P_'+x.upper()][i] for x in meta['class_order']]))
    b=pd.DataFrame({k:a[k][i] for k in ['TARGETID','Z','m15','m5','ss15','ss5','ok5']})
    b['A'],b['C'],b['sky']=arms['15'][i],arms['5'][i],sky[i]
    b['cap'],b['edge']=t['CAP'][i],t['DIST_MPC'][i]
    b[NAMES]=p
    g=np.load(G)
    print(len(i),g['idx'].shape,g['density'].shape)
    np.testing.assert_array_equal(a['TARGETID'][g['idx']],g['ids'])
    j=np.searchsorted(g['idx'],i)
    np.testing.assert_array_equal(g['idx'][j],i)
    b['local']=-3*np.log(g['r5'][j])
    b['safe']=g['rb'][j]>g['r5'][j]
    b['radial']=g['density'][np.digitize(g['dist'][j],g['edges'])-1]
    b['post']=t['POST_ROW'][i].astype('i8')
    b['edge']=b.edge.astype(float)
    assert (b.post>=0).all() and (np.diff(b.post)>0).all()
    b.to_pickle(W/'base.pkl')
    print('replayed',len(results))

def reference():
    rng=np.random.default_rng(721)
    parts=[]
    for path in sorted(S.glob('ph???.npz')):
        if path.stem in ('ph018','ph019','ph006','ph012','ph013'):continue
        f=np.load(path)
        i=rng.choice(len(f['w']),min(20000,len(f['w'])),replace=False)
        parts.append(np.column_stack([f[k][i] for k in ('x','y','w')]))
    assert len(parts)==20
    a=np.vstack(parts);y=a[:,7:10];w=a[:,10]
    d=y.sum(1);q=np.sqrt(4.5*y.var(1))
    curves=[]
    for g in range(8):
        ix=np.flatnonzero(4*a[:,2]+np.digitize(a[:,0],[.25,.35,.45])==g)
        ix=ix[np.argsort(d[ix])]
        curves.append(np.array([np.average(np.column_stack((d[j],q[j])),axis=0,weights=w[j]) for j in np.array_split(ix,100)]))
    return curves

def draws():
    b=pd.read_pickle(W/'base.pkl')
    curves=reference()
    f=h5py.File(L/'LOA_TWEB_POSTERIORS.h5','r')
    assert f.attrs['source_sha256']==read(L/'manifest.json')['source_fits_sha256']
    np.testing.assert_array_equal(f['TARGETID'][:][b.post],b.TARGETID)
    out=np.lib.format.open_memmap(W/'pairs.npy',mode='w+',dtype='f4',shape=(len(b),2,256))
    parts=[]
    for j in range(0,len(b),12000):
        t=b.iloc[j:j+12000]
        ix=t.post.values
        x=f['EIGENVALUE_SAMPLES'][ix[0]:ix[-1]+1][ix-ix[0]].astype(float)
        assert np.isfinite(x).all() and (np.diff(x,axis=2)>=0).all()
        c=(x>.2).sum(2)
        np.testing.assert_allclose(np.column_stack([(c==l).mean(1) for l in range(4)]),t[NAMES],atol=1/256)
        d=x.sum(2);q=np.sqrt(4.5*x.var(2))
        np.testing.assert_allclose(d.mean(1),x.mean(1).sum(1),atol=1e-12)
        out[j:j+len(t),0]=d;out[j:j+len(t),1]=q
        den=1+d
        h=dict(bad=(den<=0).sum(1),near=(abs(den)<.01).sum(1),minimum=den.min(1),
               cov=((d-d.mean(1)[:,None])*(q-q.mean(1)[:,None])).mean(1))
        r=q.copy()
        for g,curve in enumerate(curves):
            mask=(4*t.cap.values+np.digitize(t.Z,[.25,.35,.45])==g)
            r[mask]-=np.interp(d[mask],*curve.T)
        with np.errstate(divide='ignore',invalid='ignore'):
            h['alpha']=np.median(q/den,axis=1)
        h['res']=r.mean(1)
        for n,v in [('d',d),('q',q)]:
            h[n]=v.mean(1);h[n+'sd']=v.std(1)
            for l,a in zip([5,16,50,84,95],np.percentile(v,[5,16,50,84,95],axis=1)):
                h[n+str(l)]=a
        parts.append(pd.DataFrame(h))
        if j%240000==0:print(j)
    b=pd.concat([b,pd.concat(parts,ignore_index=True)],axis=1)
    print(b[['bad','near']].sum(),b.minimum.min(),b.local.notna().mean())
    b.to_pickle(W/'rows.pkl')
    b.drop(columns=['ss15','ss5']).to_parquet(W/'summaries.parquet')
    hashes={}
    for n in ['A','C']:
        s=b[n]>=0
        for name,mask in [(n,s),('shared',s&b.ok5)] if n=='A' else [(n,s)]:
            hashes[name]=hashlib.sha256(b.TARGETID.values[mask].astype('<i8').tobytes()).hexdigest()
    (O/'rows.json').write_text(json.dumps(hashes,indent=2))

if __name__=='__main__':
    data()
    draws()
