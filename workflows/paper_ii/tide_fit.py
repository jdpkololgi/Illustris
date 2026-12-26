"""Cross-fit nested spline logits; linearise delete-one fits around each fold."""
from tide_data import *
from scipy.special import expit
from multiprocessing import get_context

def spline(x):
    # Natural cubic with fixed marginal quantile knots, linear extrapolation
    k=np.quantile(x,[.01,.2,.5,.8,.99])
    u=(x-k[2])/(k[-1]-k[0])
    k=(k-k[2])/(k[-1]-k[0])
    def h(j):
        return (np.maximum(u-k[j],0)**3-np.maximum(u-k[-1],0)**3)/(k[-1]-k[j])
    v=np.column_stack([u]+[h(j)-h(-2) for j in range(3)])
    a,r=np.linalg.qr(v-v.mean(0))
    return a*np.sqrt(len(x))

def fit(task):
    level,f=task
    a=base[:,:ends[level]]
    train=fold!=f
    x=np.ascontiguousarray(a[train])
    y=Y[train]
    sky=skyid[train]
    beta=np.zeros(x.shape[1])
    ridge=np.eye(len(beta))
    for j in range(30):
        p=expit(x@beta)
        r=y-p
        g=x.T@r-beta
        h=x.T@(x*(p*(1-p))[:,None])+ridge
        step=np.linalg.solve(h,g)
        if abs(step).max()<1e-8:break
        beta+=step
    else:raise ArithmeticError('no convergence')
    coef=[beta]
    for i in range(48):
        use=sky==i
        v=x[use];w=p[use]
        coef.append(beta-np.linalg.solve(h-v.T@(v*(w*(1-w))[:,None]),v.T@r[use]))
    return level,f,np.array(coef)

def design(b):
    m,z,d,q=[spline(b[k].values) for k in ('m','Z','d','q')]
    def interaction(a,c):
        return (a[:,:2,None]*c[:,None,:2]).reshape(len(b),4)
    levels=[np.column_stack([np.ones(len(z)),m,z,interaction(m,z)]),
            np.column_stack([d,interaction(m,d),interaction(z,d)]),
            np.column_stack([q,interaction(m,q),interaction(z,q),interaction(d,q)])]
    ends=np.cumsum([x.shape[1] for x in levels])
    base=np.ascontiguousarray(np.column_stack(levels))
    return base,ends

def setup(b,arm):
    global base,ends,fold,skyid,Y
    base,ends=design(b)
    skyid=b.sky.values
    fold=skyid%6
    Y=b.Y.values
    with get_context('fork').Pool(12) as pool:
        co=pool.map(fit,[(j,f) for j in range(3) for f in range(6)])
    for j in range(3):
        a=np.lib.format.open_memmap(W/f'{arm}{j}.npy',mode='w+',dtype='f4',shape=(49,len(b)))
        for l,f,c in co:
            if j==l:
                u=fold==f
                a[:,u]=expit(base[u,:ends[j]]@c.T).T
        a.flush()
        print(arm,j,a[0].min(),a[0].max())

def sample(arm):
    b=pd.read_pickle(W/'rows.pkl')
    b=b[(b.C>=0) if arm=='C' else ((b.A>=0)&(b.ok5 if arm in ('B','shared') else True))].copy()
    b['m']=b.m5 if arm=='C' else b.m15
    b['Y']=((b.ss5 if arm in ('B','C') else b.ss15)<-11).astype(float)
    return b

if __name__=='__main__':
    compute()
    for arm in sys.argv[1:]: setup(sample(arm),arm)
