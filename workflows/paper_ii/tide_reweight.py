"""Exact within-cell restandardisation of joint draw histograms in every deletion."""
from tide_score import *

def counts(j):
    ix=np.flatnonzero(sky==j)
    size=ncell*62*100
    a=np.zeros((2,size),dtype='i4')
    for k in range(0,len(ix),5000):
        i=ix[k:k+5000]
        v=pairs[rows[i]]
        d=np.searchsorted(np.linspace(-1,5,61),v[:,0])
        t=np.minimum((v[:,1]*50).astype(int),99)
        codes=(ci[i,None]*62+d)*100+t
        for l in range(2):
            np.add.at(a[l],codes[y[i]==l].ravel(),1)
    return a.reshape(2,-1,100)

def split(j):
    h=tot if j==0 else tot-mats[j-1]
    n=h.sum(0)
    N=n.sum(1,keepdims=True)
    ok=N[:,0]>=30*256
    n=n[ok];N=N[ok]
    end=n.cumsum(1)
    frac=h[1,ok]/np.maximum(n,1)
    ans=[]
    for l in range(3):
        mass=np.maximum(0,np.minimum(end,N*(l+1)/3)-np.maximum(end-n,N*l/3))
        ans.append((mass*frac).sum()/mass.sum())
    return [j,ok.sum(),N.sum()/256,*ans,ans[-1]-ans[0]]

def main(arm):
    global sky,ncell,pairs,rows,ci,y,tot,mats
    b=sample(arm)
    sky=b.sky.values;y=b.Y.values;rows=b.index.values
    ci=code(np.floor(b.m.values*10).astype(int),np.floor((b.Z.values-.01)*50).astype(int))
    ncell=ci.max()+1
    pairs=np.load(W/'pairs.npy',mmap_mode='r')
    with get_context('fork').Pool(12) as p:
        mats=p.map(counts,range(48))
    tot=np.sum(mats,axis=0)
    assert tot.sum()==256*len(b)
    with get_context('fork').Pool(10) as p:
        v=np.array(p.map(split,range(49)))
    print(arm,v[0],se(v)[-1],flush=True)
    pd.DataFrame(v,columns=['j','cells','mass','low','middle','high','difference']).to_csv(O/(arm+'_draw_refit.csv'),index=False)

if __name__=='__main__':
    compute()
    for arm in sys.argv[1:]:main(arm)
