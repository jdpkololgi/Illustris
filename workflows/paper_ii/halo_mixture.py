"""Symmetric host-mix decomposition, residual control and permutation placebo."""
from halo_demo import *
def calc(args):
    arm,j=args
    d,q=('dt','qt') if arm=='A' else ('d','q')
    f=b if j<=0 else b[b.sky!=j-1]
    raw=cell(f,width,d);_,c,n=np.unique(raw,return_inverse=True,return_counts=True)
    lev=thirds(c,f[q].values if j>=0 else np.random.default_rng(3100-j).random(len(c)))
    w=f.w.values; mass=f.mass.values; sat=f.sat.values.astype(int)
    def agg(y):return np.bincount(c*6+lev*2+sat,w*y,minlength=len(n)*6).reshape(-1,3,2)
    count=agg(1)
    good=(n>=width[-1])&(count.min((1,2))>0)
    select=good[c]
    g=count[good];t=g.sum((1,2));m=agg(mass)[good]/g
    p=g[:,:,1]/g.sum(2)
    def avg(v):return np.average(v,weights=t)
    def diff(v):return v[:,2]-v[:,0]
    def mid(v):return (v[:,0]+v[:,2])/2
    change=avg(diff((g*m).sum(2)/g.sum(2)))
    mix=avg(diff(p)*mid(m[:,:,1]-m[:,:,0]))
    central=avg((1-mid(p))*diff(m[:,:,0]))
    satellite=avg(mid(p)*diff(m[:,:,1]))
    assert abs(change-mix-central-satellite)<1e-10
    row=dict(j=j,arm=arm,total=change,mix=mix,central=central,satellite=satellite,n=select.sum())
    for label,mask in [('all',n[c]>=width[-1]),('central',select&(sat==0)),('satellite',select&(sat==1))]:
        l=lev[mask];k=c[mask]
        v=balance(k,l,w[mask],1,np.bincount(c,w))
        X=f[['M','Z',d,'sat','mass']].values[mask]
        tot=np.bincount(k,v)
        z=X-np.column_stack([np.bincount(k,a*v)[k] for a in X.T])/tot[k,None]
        A=z[:,:3];beta=np.linalg.solve(A.T@(v[:,None]*A),A.T@(v[:,None]*z[:,3:]))
        dx=np.average(X[l==2],axis=0,weights=v[l==2])-np.average(X[l==0],axis=0,weights=v[l==0])
        for h,s in enumerate(['sat','mass']):
            row[label+'_'+s]=dx[3+h]
            row[label+'_'+s+'_adjusted']=dx[3+h]-dx[:3]@beta[:,h]
    return row
if __name__=='__main__':
    compute()
    b=pd.concat([get(ph) for ph in phases[:3]],ignore_index=True)
    with get_context('fork').Pool(14) as p:
        a=pd.DataFrame(p.map(calc,[(arm,j) for arm in 'AB' for j in range(-128,49)]))
    a.to_csv(P/'decomposition.csv',index=False)
    for arm,g in a.groupby('arm'):
        s=g.set_index('j').drop(columns='arm')
        print(arm,pd.DataFrame(dict(mean=s.loc[0],se=s.loc[1:].std(ddof=0)*np.sqrt(47),null=s.loc[:-1].mean(),std=s.loc[:-1].std())).round(5))
