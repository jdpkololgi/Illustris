"""Exploratory magnitude-selected analysis; never applied to Fig. 11."""
from quenching_robustness import *
from scipy.stats import beta
base=SCR/'loa_cigale_20261226'
prev=SCR/'loa_nandi_20261225'
def run():
    compute()
    sample=np.load(base/'sample_primary.npz')
    ids=sample['id']
    mr=sample['mr']
    q=sample['ssfr']<=-11
    m=sample['mass']
    regs=regions(sample['ra'],sample['dec'])
    rows=[]
    for lo in np.arange(10,12,.25):
        for val in [True,False]:
            i=(m>=lo)&(m<lo+.25)&(q==val)&sample['ok']
            rows.append(dict(lo=lo,quenched=val,n=i.sum(),too_bright=(i&(mr<-23)).sum(),
                             too_faint=(i&(mr>-21)).sum(),kept=(i&sample['use']).sum()))
    pd.DataFrame(rows).to_csv(DEST/'magnitude.csv',index=False)
    s=np.load(base/'selected.npz')
    ix=np.searchsorted(ids,s['id'])
    np.testing.assert_array_equal(ids[ix],s['id'])
    joined=np.load(prev/'joined.npz')
    d=joined['p'];order=np.argsort(d['TARGETID'])
    h=order[np.searchsorted(d['TARGETID'][order],s['id']).clip(max=len(order)-1)]
    ok=d['TARGETID'][h]==s['id']
    u=np.where(ok,d['ABSMAG01_SDSS_U'][h]-d['ABSMAG01_SDSS_R'][h],np.nan)
    dn=np.where(ok&(d['DN4000_IVAR'][h]>0),d['DN4000'][h],np.nan)
    refs=pd.read_csv(base/'numbers.csv').query("source=='primary'").copy()
    q5=np.load(base/'sample_cg5.npz')
    np.testing.assert_array_equal(ids,q5['id'])
    vals={};rows=[]
    for a in refs.itertuples():
        sel=(s['web']==['','sheet','filament','cluster'].index(a.environment))&(m[ix]>=a.lo)&(m[ix]<a.hi)
        assert sel.sum()==a.n and q[ix[sel]].sum()==a.y
        reg=regs[ix[sel]]
        def stat(x):
            v=x[sel];g=np.isfinite(v)
            n=np.bincount(reg[g],minlength=48);y=np.bincount(reg[g],weights=v[g],minlength=48)
            with np.errstate(invalid='ignore'):
                return np.r_[y.sum()/n.sum(),(y.sum()-y)/(n.sum()-n)]
        result=dict(bin=a.bin,class_name=a.environment,n=a.n,y=a.y,lo=a.lo,hi=a.hi,
                    lower=a.lower,upper=a.upper,match025=a.match_p025,match975=a.match_p975)
        for name,arr in [('CG15',q[ix]),('CG5',q5['ssfr'][ix]<=-11),('ur',u),('dn',dn)]:
            v=stat(arr)
            vals[a.bin,a.environment,name]=v
            result.update({name:v[0],name+'_se':se(v),name+'_n':np.isfinite(arr[sel]).sum()})
        rows.append(result)
    pd.DataFrame(rows).to_csv(DEST/'sdss.csv',index=False)
    rows=[]
    for k in ['CG15','CG5','ur','dn']:
        last=None
        for b in range(10):
            diff=vals[b,'cluster',k]-vals[b,'sheet',k]
            for label,v in [('cluster-sheet',diff),('sheet-prev',vals[b,'sheet',k]-vals.get((b-1,'sheet',k),np.nan)),('gap-prev',diff-(last if last is not None else np.nan))]:
                rows.append(dict(bin=b,metric=k,test=label,estimate=v[0],error=se(v)))
            last=diff
    pd.DataFrame(rows).to_csv(DEST/'sdss_tests.csv',index=False)
if __name__=='__main__':run()

def repeated_matches():
    compute()
    data=np.load(base/'sample_primary.npz')
    webfile=np.load(base/'primary.npz')
    i=webfile['idx']
    np.testing.assert_array_equal(i,np.flatnonzero(data['use']))
    m=data['mass'][i]
    q=data['ssfr'][i]<=-11
    web=webfile['web']
    rho=webfile['rho']
    safe=(webfile['rb']>webfile['r5'])&(web>0)
    pools=[]
    fine=np.floor((m-10)*100).astype(int)
    for j in np.unique(fine):
        ix=np.flatnonzero(safe&(fine==j))
        cells=[ix[web[ix]==k] for k in [1,2,3]]
        n=min(map(len,cells))
        if n:pools.extend((c,n) for c in cells)
    refs=pd.read_csv(base/'numbers.csv').query("source=='primary' and environment=='sheet'")
    edges=np.r_[refs.lo,refs.hi.iloc[-1]]
    rng=np.random.default_rng(20261226)
    rows=[]
    for rep in range(100):
        pick=np.concatenate([c if n==len(c) else rng.choice(c,n,replace=False) for c,n in pools])
        low=max(rho[pick[web[pick]==k]].min() for k in [1,2,3])
        high=min(rho[pick[web[pick]==k]].max() for k in [1,2,3])
        pick=pick[(rho[pick]>=low)&(rho[pick]<=high)]
        code=np.digitize(m[pick],edges)*3+web[pick]-1
        n=np.bincount(code,minlength=36)[3:33].reshape(10,3)
        y=np.bincount(code,weights=q[pick],minlength=36)[3:33].reshape(10,3)
        v=y/np.where(n,n,np.nan)
        for b in range(10):
            rows.append(dict(draw=rep,bin=b,n_sheet=n[b,0],sheet=v[b,0],gap=v[b,2]-v[b,0],
                             sheet_change=v[b,0]-v[b-1,0] if b else np.nan))
    out=pd.DataFrame(rows)
    np.testing.assert_allclose(out.groupby('bin').sheet.median(),refs.match_median)
    out.to_csv(DEST/'rematches.csv',index=False)
    print(out[out.bin==9].quantile([.025,.5,.975]))
if __name__=='__main__':repeated_matches()
