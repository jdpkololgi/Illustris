"""Loa CG15 population and mock-convention luminosity proxy."""
from halo_inputs import *
def project(ix):
    z,r,c=zz[ix],rr[ix],gg[ix]
    rest,multi,err=inverse(z,c)
    return np.column_stack((rest,multi,err,absolute(r,z,rest)))
def read_draw(j):
    i,h=blocks[j]
    with h5py.File(L/'LOA_TWEB_POSTERIORS.h5') as f:
        row=post[i:h]
        a=f['EIGENVALUE_SAMPLES'][row[0]:row[-1]+1][row-row[0]].astype(float)
        d=a.sum(2);q=np.sqrt(4.5*a.var(2))
        return np.column_stack([d.mean(1),q.mean(1),d.std(1),d[:,0],q[:,0]])
def loa():
    global zz,rr,gg,blocks,post
    a=load();t=fits.getdata(L/'LOA_TWEB.fits',1)
    np.testing.assert_array_equal(t['TARGETID'],a['TARGETID'])
    fg=fits.getdata(JOIN,1)['FLUX_G'].astype(float)
    union=a['ok15']|a['ok5']
    sky=np.full(len(t),-1);sky[union]=regions(a['RA'][union],a['DEC'][union])
    i=np.flatnonzero(a['ok15']&(fg>0)&(a['FLUX_R']>0)&np.isfinite(fg))
    post=t['POST_ROW'][i].astype(int)
    assert np.all(np.diff(post)>0)
    with h5py.File(L/'LOA_TWEB_POSTERIORS.h5') as f:
        np.testing.assert_array_equal(f['TARGETID'][:][post],a['TARGETID'][i])
    zz=a['Z'][i]
    rr=22.5-2.5*np.log10(a['FLUX_R'][i])-2.165*a['EBV'][i]
    gg=22.5-2.5*np.log10(fg[i])-3.214*a['EBV'][i]-rr
    b=pd.DataFrame({k:a[k][i] for k in ['TARGETID','Z','RA','DEC','FLUX_R','EBV','CIGALE_SOURCE_ROW','m15','ss15']})
    b['FLUX_G']=fg[i];b['sky']=sky[i];b['cap']=t['CAP'][i];b['post']=post
    b['r']=rr;b['obs']=gg;b['Y']=(b.ss15<-11).astype(float);b['w']=1.
    b['original']=np.isin(post,pd.read_pickle(W/'rows.pkl').query('A>=0').post)
    print(len(b),b.original.sum(),a['ok15'].sum(),flush=True)
    del a,t,fg
    with get_context('fork').Pool(12) as pool:
        b[['rest','multi','err','M']]=np.vstack(pool.map(project,np.array_split(np.arange(len(b)),32)))
    b['good']=(abs(b.err)<.001)&np.isfinite(b.M)
    b['selected']=b.good&(b.r<19.5)
    print(b.groupby(['good','selected','original']).size(),flush=True)
    b.to_pickle(H/'phot.pkl')
    complete()
def complete():
    global blocks,post
    b=pd.read_pickle(H/'phot.pkl')
    post=b.post.values
    blocks=[(j,min(j+16384,len(b))) for j in range(0,len(b),16384)]
    with get_context('fork').Pool(8) as pool:
        b[['d','q','dsd','draw_d','draw_q']]=np.vstack(pool.map(read_draw,range(len(blocks))))
    b['ml']=b.m15+.4*b.M
    b.to_pickle(H/'loa.pkl')
    trace=b[b.selected].groupby(['cap',np.digitize(b[b.selected].Z,[.05,.15,.25,.35,.45])]).head(2).copy()
    trace['dm']=dm(trace.Z.values);trace['kr']=k(trace.Z.values,trace.rest.values,'r')
    raw=fitsio.FITS(read(JOIN.with_name('JOIN.json'))['source'])[1].read(rows=trace.CIGALE_SOURCE_ROW.values)
    for key in ['TARGETID','FLUX_G','FLUX_R','EBV']:
        np.testing.assert_allclose(trace[key],raw[key],rtol=0,atol=1e-7)
    trace.to_csv(P/'loa_trace.csv',index=False)
    print('trace passed')
if __name__=='__main__':
    compute();loa()
