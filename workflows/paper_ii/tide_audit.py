"""Validate the delete-one approximation and rerank matched thirds after deletion."""
from tide_score import *
import tide_fit as tf

def rerank(j):
    use=np.flatnonzero(sky!=j-1)
    c,l=cells(m[use],z[use],d[use],q[use])
    n=hist(c)
    cnt=hist(3*c+l)
    ok=n[c]>=30
    w=n[c]/cnt[3*c+l]
    x=[]
    for level in (0,2):
        i=(l==level)&ok
        x.append(np.average(y[use[i]],weights=w[i]))
    return x[1]-x[0]

def exact(task):
    level,f=task
    a=base[:,:ends[level]]
    mask=(sky%6!=f)&(sky!=0)
    x=a[mask];target=y[mask]
    beta=np.zeros(x.shape[1])
    for j in range(25):
        p=expit(x@beta)
        h=x.T@(x*(p*(1-p))[:,None])+np.eye(len(beta))
        step=np.linalg.solve(h,x.T@(target-p)-beta)
        beta+=step
        if abs(step).max()<1e-8:break
    assert j<24
    test=sky%6==f
    return level,f,expit(a[test]@beta)

def audit():
    global m,z,d,q,sky,y,base,ends
    b=sample('A')
    m,z,d,q,sky,y=[b[k].values for k in ['m','Z','d','q','sky','Y']]
    with get_context('fork').Pool(12) as pool:
        x=pool.map(rerank,range(49))
    print(x[0],se(np.array(x)))
    np.savetxt(O/'reranked.csv',x)
    # Reuse actual design, without rebuilding the stored fit.
    base,ends=tf.design(b)
    with get_context('fork').Pool(10) as pool:
        co=pool.map(exact,[(j,f) for j in range(3) for f in range(6)])
    rows=[]
    for level,f,p in co:
        err=p-np.load(W/f'A{level}.npy',mmap_mode='r')[1,sky%6==f]
        rows.append(dict(model=level,fold=f,mean_abs=abs(err).mean(),maximum=abs(err).max()))
    pd.DataFrame(rows).to_csv(O/'refit_check.csv',index=False)
    a=pd.read_csv(O/'A.csv').query("tag=='reliability'")
    x=a.merge(pd.read_csv(O/'intervals.csv',index_col=0),left_on='lo',right_index=True)
    x['margin']=x.mass_lo-x.limit
    x.to_csv(O/'reliability.csv',index=False)
    print(x[['m0','emp','margin']].describe())
    assert b.TARGETID.is_unique
    b.loc[b.bad>0,['TARGETID','minimum','alpha']].to_csv(O/'alpha_exceptions.csv',index=False)
    print(b.groupby('cap').size())

if __name__=='__main__':
    compute()
    audit()
