"""Shared spatial deletions for cross-fitted Loa residual and conditional tests."""
from tide_fit import *
from scipy.stats import rankdata
D=np.arange(-1,5.01,.5)
Q=np.arange(0,2.01,.2)
M=np.arange(9,12.01,.25)

def code(*a):
    return np.unique(np.ravel_multi_index([v-v.min() for v in a],tuple(np.ptp(v)+1 for v in a)),return_inverse=True)[1].ravel()

def hist(ix,w=None,n=0):
    return np.bincount(ix,weights=w,minlength=n)

def cells(m,z,d,q,dm=.1,dz=.02,dd=.05):
    c=code(np.floor(m/dm+1e-9).astype(int),np.floor((z-.01)/dz+1e-9).astype(int),np.floor(d/dd).astype(int))
    order=np.lexsort((q,c))
    n=hist(c)
    rank=np.empty(len(c),int)
    rank[order]=np.arange(len(c))-np.repeat(n.cumsum()-n,n)
    return c,np.minimum(2,(3*rank)//n[c])

def init(arm):
    global b,y,m,z,d,q,sky,ps,pred,emp,conditional,groups,interval,coarse
    b=sample(arm)
    y,m,z,d,q,sky=[b[k].values for k in ['Y','m','Z','d','q','sky']]
    ps=b[NAMES].values.T
    pred=[np.load(W/f'{arm}{j}.npy',mmap_mode='r') for j in range(3)]
    emp=[code(np.floor(m*s).astype(int),np.floor((z-.01)*r).astype(int)) for s,r in [(20,100),(10,50)]]
    interval=(b.C if arm=='C' else b.A).values
    coarse=code(interval,np.floor(m*20).astype(int))
    conditional={'all':(np.arange(len(y)),*cells(m,z,d,q))}
    groups={'mass':(m,M),'density':(d,D),'shear':(q,Q)}
    if arm!='A':return
    for k,v in [('density',d),('shear',q),('alpha',b.alpha.values),('res',b.res.values)]:
        groups[k+'Rank']=(v,np.quantile(v,np.linspace(0,1,11)))
    conditional['fine']=(np.arange(len(y)),*cells(m,z,d,q,.05,.01,.025))
    for k,x in [('cap',b.cap.values),('width',b.dsd.values),('edge',b.edge.values),('radial',b.radial.values),('local',b.local.values)]:
        for l in range(2):
            mask=(x>(0 if k=='cap' else np.median(x)))==l
            if k=='local':mask&=b.safe.values
            i=np.flatnonzero(mask)
            conditional[k+str(l)]=(i,*cells(m[i],z[i],d[i],q[i]))
    for r in [.04,.10,.20,.30]:
        i=np.flatnonzero(abs(z-r)<.01)
        if len(i):conditional['z'+str(r)]=(i,*cells(m[i],z[i],d[i],q[i]))

def measure(j):
    use=sky!=j-1
    f,g,h=[a[j].astype(float) for a in pred]
    rows=[]
    def save(tag,lo,hi,w,values):
        n=(w>0).sum()
        if n==0:return
        r=dict(tag=tag,lo=lo,hi=hi,n=n,neff=w.sum()**2/(w@w))
        for k,v in values.items():r[k]=(w@v)/w.sum()
        rows.append(r)
    def baseline(c):
        k=c*6+sky%6
        n=hist(k,use,6*(c.max()+1)).reshape(-1,6)
        v=hist(k,use*y,n.size).reshape(-1,6)
        N=(n.sum(1)[:,None]-n).ravel()[k]
        F=(v.sum(1)[:,None]-v).ravel()[k]
        return np.divide(F,N,out=f.copy(),where=N>=30),N
    e,N=baseline(emp[0]);e2,_=baseline(emp[1])
    loss=lambda p:np.log(np.where(y,p,1-p).clip(1e-14))
    save('skill',0,1,use.astype(float),dict(y=y,log10=loss(g)-loss(f),log21=loss(h)-loss(g),
        br10=(y-f)**2-(y-g)**2,br21=(y-g)**2-(y-h)**2,fallback=(N<30).astype(float)))
    res=dict(y=y,m=m,z=z,d=d,q=q,m0=y-f,m1=y-g,emp=y-e,wide=y-e2)
    for name,(x,edges) in groups.items():
        ix=np.searchsorted(edges,x,side='right')
        ix[x==edges[-1]]=len(edges)-1
        for l,(lo,hi) in enumerate(zip(edges,edges[1:])):
            i=np.flatnonzero((ix==l+1)&use)
            if len(i)>=50:save(name,lo,hi,np.ones(len(i)),{k:v[i] for k,v in res.items()})
    # Independent exact 0.1 dex grid; reject any bin crossing an eligibility gap.
    if arm_name=='A':
        for l in range(90,120):
            i=np.flatnonzero((m>=l/10)&(m<(l+1)/10)&use&whole)
            if len(i)>=100:save('fineMass',l/10,(l+1)/10,np.ones(len(i)),{k:v[i] for k,v in res.items()})
        for k in np.unique(interval):
            i=np.flatnonzero((interval==k)&use)
            save('reliability',k,k+1,np.ones(len(i)),{a:v[i] for a,v in res.items()})
        for name,c in [('original',coarse),('standard',emp[0])]:
            n=hist(c,use)
            ws=np.array([hist(c,p*use) for p in ps])
            ok=(n>=50)&(ws>0).all(0)
            for l,p in enumerate(ps):
                wt=p*use*np.divide(n*ok,ws[l],out=np.zeros_like(n),where=ws[l]>0)[c]
                save(name,l,l+1,wt,res)
                if name=='original':save('simple',l,l+1,p*use,res)
        for l,p in enumerate(ps):
            for k in range(len(M)-1):
                i=np.flatnonzero(use&(m>=M[k])&(m<M[k+1]))
                if len(i):save('class'+str(l),M[k],M[k+1],p[i],{a:v[i] for a,v in res.items()})
            for k in np.unique(interval):
                i=np.flatnonzero((interval==k)&use)
                save('slice'+str(l),k,k+1,p[i],{a:v[i] for a,v in res.items()})
    for name,(i,c,l) in conditional.items():
        n=hist(c,use[i])
        count=hist(c*3+l,use[i],3*len(n))
        valid=(n>=30)&(count.reshape(-1,3).min(1)>0)
        if j==0:
            pd.DataFrame(dict(cell=c,m=m[i],z=z[i],d=d[i])).groupby('cell').agg(['min','max','size']).assign(common=valid).to_csv(O/f'{arm_name}_{name}_support.csv')
        take=use[i]&valid[c]
        idx=i[take];lev=l[take]
        w=n[c[take]]/count[(3*c+l)[take]]
        for a in range(3):
            mask=lev==a
            ii=idx[mask];wt=w[mask]
            save('cond_'+name,a,a+1,wt,{k:v[ii] for k,v in res.items()})
            if name!='all':continue
            for label,bounds,x in [('D',D,d),('M',M[::2],m)]:
                for lo,hi in zip(bounds,bounds[1:]):
                    s=(x[ii]>=lo)&(x[ii]<hi)
                    save(label+str(a),lo,hi,wt[s],{k:v[ii[s]] for k,v in res.items()})
    return pd.DataFrame(rows).assign(j=j)

def finish(a,name):
    ix=['tag','lo','hi']
    a.to_csv(O/(name+'_jk.csv.gz'),index=False)
    main=a[a.j==0].set_index(ix).drop(columns='j')
    r=a[a.j>0].groupby(ix)
    se=r.std(ddof=0)*np.sqrt(47)
    se.loc[r.size()!=48,:]=np.nan
    main.join(se.add_suffix('_se')).to_csv(O/(name+'.csv'))

def main(arm):
    global arm_name,whole
    arm_name=arm
    init(arm)
    if arm=='A':
        table=pd.read_csv(O/'intervals.csv')
        whole=np.zeros(len(y),bool)
        for _,r in table[table.eligible].groupby('z'):
            a=np.flatnonzero(np.isin(interval,r.index))
            lo=np.floor(m[a]*10)/10
            whole[a]=np.logical_and.reduce([np.logical_or.reduce([(lo+offset>=l)&(lo+offset<h) for l,h in zip(r.mass_lo,r.mass_hi)]) for offset in [.001,.099]])
    with get_context('fork').Pool(16) as pool:
        results=pool.map(measure,range(49),chunksize=1)
    finish(pd.concat(results),arm)
    print(arm,results[0].query("tag in ['skill','cond_all']").to_string(index=False))

if __name__=='__main__':
    compute()
    for arm in sys.argv[1:]:main(arm)
