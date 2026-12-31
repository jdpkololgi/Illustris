"""Growth and radial extensions of halo_null.py on the same strict target."""
from halo_null import (mz,profile,counts,cell,width,thirds,balance,loa_rates,summary,
                       least_squares, H,P,pd,np,compute)
from assembly_hosts import D,get_context

def solve(x,g,w,c,base,rates,valid):
    wt=counts(c,len(rates),w)
    use=valid&(wt>0)
    norm=np.sqrt(wt[use]/wt[use].sum())
    def means(p):
        return counts(c,len(rates),p*w)[use]/wt[use]
    def fun(b,jac=False):
        p,h,_=profile(x@b,g,w,base)
        if not jac:return norm*(means(p)-rates[use])
        den=counts(g,len(base),w*h).clip(1.e-18)
        return np.array([norm*means(h*(v-(counts(g,len(base),w*h*v)/den)[g]))
                         for v in x.T]).T
    ans=least_squares(fun,[.5]*x.shape[1],jac=lambda b:fun(b,True),
                      bounds=([-8,0,0]+[-8]*(x.shape[1]-3),8),gtol=1e-10)
    assert ans.success
    return profile(x@ans.x,g,w,base)[0],ans.x,np.linalg.norm(ans.fun)

def one(task):
    i,j,test=task
    keep=b.sky.values!=j-1
    if test.startswith('ph'):keep &= b.phase.values!=test
    if test=='resolved':keep &= (b.N.values>=200)&(b.f8.values>0)
    m,s,w=(b[key].values[keep].astype(float) for key in ['mass','sat','w'])
    g,c=group[keep],cid[keep]
    k=common[keep]
    pick=k>=0
    k=k[pick]
    l=thirds(k,b.q.values[keep][pick])
    wt=balance(k,l,w[pick],1,tab.target.values)
    sign=(l-1)*wt/wt[l==0].sum()
    x=np.array([s,(1-s)*(m-13),s*(m-13)]).T
    r=b.inward.values[keep]
    age=b.age.values[keep]
    out=dict(loa=i,mock=j,variant=test,n=int((wt>0).sum()),target=wt.sum()/3/tab.target.sum())
    for key,xx in [('host',x),('radius',np.c_[x,r]),('age',np.c_[x,age]),
                   ('both',np.c_[x,r,age]),('recent',np.c_[x,b.recent.values[keep]])]:
        p,coef,err=solve(xx,g,w,c,base[i],rates[i],valid)
        out[key]=sign@p[pick]
        out['rms_'+key]=err
        out['change_'+key]=out[key]-out['host']
        if key=='both':out.update(inward_beta=coef[3],growth_beta=coef[4])
        if key=='host':
            # Explicitly counteract noisy ecological calibration: illustrative
            # 3:1 odds change from lowest to highest formation percentile.
            for a,arm in [(age,'older'),(-age,'younger'),(r,'inner')]:
                pred=profile(x@coef+np.log(3)*a,g,w,base[i])[0]
                out[arm]=sign@pred[pick]
                out['change_'+arm]=out[arm]-out[key]
    for t,label in [(0,'cen'),(1,'sat')]:
        use=(s[pick]==t)&(b.f8.values[keep][pick]>0)
        if t:use &= np.isfinite(b.radius.values[keep][pick])
        # Retain shear thirds, enforce overlap at fixed 0.2 dex host mass.
        code=k[use]*100+np.floor(m[pick][use]*5).astype(int)
        v=balance(code,l[use],w[pick][use],3)
        a=v*(l[use]-1)/v[l[use]==0].sum()
        out[label+'_n']=int((v>0).sum())
        out[label+'_f8']=a@b.f8.values[keep][pick][use]
        out[label+'_rank']=a@age[pick][use]
        if t:out['dr']=a@b.radius.values[keep][pick][use]
    return out

def main():
    global b,group,cid,base,rates,valid,common,tab
    b=pd.read_pickle(D/'centres.pkl')
    links=pd.read_csv(D/'links.csv')
    b=b.merge(links[['phase','source','N','f8','f5']],how='left',on=['phase','source'],validate='1:1')
    for name,col in [('age','f8'),('recent','f5'),('inward','radius')]:
        v=b[col].where(b[col]>0)
        rank=v.groupby([b.phase,b.sat,np.floor(b.mass*10)]).rank(ascending=name!='inward')
        size=v.groupby([b.phase,b.sat,np.floor(b.mass*10)]).transform('count')
        b[name]=((rank-.5)/size-.5).fillna(0)
    a=pd.read_pickle(H/'loa.pkl').query('selected')
    groups,group=np.unique(mz(b),return_inverse=True)
    keys,cid,n=np.unique(cell(b,width),return_inverse=True,return_counts=True)
    base,ng=loa_rates(groups,mz(a),a.sky.values,a.Y.values)
    base[ng==0]=.5
    rates,nc=loa_rates(keys,cell(a,width),a.sky.values,a.Y.values)
    del a
    valid=(n>=20)&(nc[0]>=20)
    tab=pd.read_csv(P/'common_cells.csv').query('strict').reset_index(drop=True)
    common=pd.Index(tab.key).get_indexer(keys[cid])
    print('strict',b[common>=0].groupby('sat')[['f8','radius','N']].agg(['size','count',lambda x:(x>0).sum()]))
    jobs=[(i,0,'all') for i in range(49)]+[(0,j,'all') for j in range(1,49)]
    jobs.extend((0,0,p) for p in ['ph006','ph012','ph013','resolved'])
    with get_context('fork').Pool(14) as pool:
        jk=pd.DataFrame(pool.map(one,jobs,chunksize=1))
    np.testing.assert_allclose(jk.host[0],-.011346923368650688,atol=1e-8)
    jk.to_csv(D/'assembly_jk.csv',index=False)
    dt=jk[jk.variant=='all']
    ans=summary(dt,dt.columns.difference(['variant','loa','mock']))
    out=pd.DataFrame([ans])
    out.to_csv(D/'assembly_summary.csv',index=False)
    print(out.T.to_string(),jk.tail(4)[['variant','host','both','older','younger','target']])

if __name__=='__main__':
    compute()
    main()
