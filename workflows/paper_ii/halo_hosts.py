"""Verify candidate satellite hosts without matching on HALO_MASS."""
from halo_inputs import *
def hosts(ph):
    raw=Path(read(P/(ph+'_join.json'))['raw'])
    a=pd.read_pickle(H/(ph+'.pkl'))
    def key(res,file,index,box):
        return (res.astype('i8')*10000+(box>=0)*1000+file.astype('i8'))*2**32+index.astype('i8')
    s=a[a.sat==1].copy()
    u=key(s.RES.values,s.FILE_NUM.values,s.HALO_INDEX.values,s.BOX_INDEX.values)
    chunks=[]
    with fitsio.FITS(str(raw)) as f:
        for start in range(0,f[1].get_nrows(),2000000):
            c=f[1][start:start+2000000]
            ix=np.flatnonzero(c['CEN']==1)
            v=key(c['RES'][ix],c['FILE_NUM'][ix],c['HALO_INDEX'][ix],c['BOX_INDEX'][ix])
            keep=np.isin(v,u)
            chunks.append(pd.DataFrame(dict(key=v[keep],central=ix[keep]+start,cmass=c['HALO_MASS'][ix[keep]].astype(float))))
    r=pd.concat(chunks)
    test=pd.DataFrame(dict(key=u,source=s.source.values,RES=s.RES.values,mass=s.HALO_MASS.values))
    z=test.merge(r,on='key',how='left')
    z['match']=z.mass==z.cmass
    z.to_csv(P/(ph+'_hosts.csv'),index=False)
    print(ph,len(test),len(z),z.groupby('RES').match.agg(['size','sum']),z.cmass.isna().sum(),flush=True)
if __name__=='__main__':
    compute()
    with get_context('fork').Pool(3) as p:p.map(hosts,sys.argv[1:])
