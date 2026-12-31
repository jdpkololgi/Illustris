"""Posterior membership check; never treat draws as independent observations."""
from halo_demo import *
import tide_reweight as tr
def run():
    b=pd.read_pickle(H/'loa.pkl').query('original')
    old=pd.read_pickle(W/'rows.pkl')
    rows=np.flatnonzero(old.A>=0)
    np.testing.assert_array_equal(old.TARGETID.values[rows],b.TARGETID.values)
    tr.sky=b.sky.values;tr.y=b.Y.values;tr.rows=rows
    tr.ci=tr.code(np.floor(b.M.values*4).astype(int),np.floor((b.Z.values-.01)*50).astype(int))
    tr.ncell=tr.ci.max()+1;tr.pairs=np.load(W/'pairs.npy',mmap_mode='r')
    with get_context('fork').Pool(12) as pool:tr.mats=pool.map(tr.counts,range(48))
    tr.tot=np.sum(tr.mats,axis=0)
    assert tr.tot.sum()==256*len(b)
    with get_context('fork').Pool(10) as p:
        v=np.array(p.map(tr.split,range(49)))
    print(v[0],se(v)[-1])
    pd.DataFrame(v,columns=['j','cells','mass','low','middle','high','difference']).to_csv(P/'loa_posterior.csv',index=False)

def mock_del(j):
    a=tot if j==0 else tot-hist[j-1]
    n=a[0];N=n.sum(1,keepdims=True)
    ok=a[3].sum(1)>=20*256
    s=n.cumsum(1)
    out=[]
    for l in range(3):
        wt=np.maximum(0,np.minimum(s,N*(l+1)/3)-np.maximum(s-n,N*l/3))*ok[:,None]
        v=(wt*a[1:3]/np.maximum(n,1e-12)).sum((1,2))/wt.sum()
        out.append(dict(j=j,level=l,sat=v[0],mass=v[1]))
    return out
def mocks():
    global tot,hist
    b=pd.concat([get(ph) for ph in phases[:3]],ignore_index=True)
    v=np.vstack([np.load(H/(ph+'.npy')) for ph in phases[:3]])
    c=tr.code(np.floor(b.M.values*2).astype(int),np.floor((b.Z.values-.01)*25).astype(int))
    assert v.shape==(len(b),2,256)
    n=(c.max()+1)*32*100
    hist=[]
    for j in range(48):
        ix=np.flatnonzero(b.sky.values==j)
        d=np.searchsorted(np.linspace(-1,5,31),v[ix,0])
        q=np.minimum((v[ix,1]*50).astype(int),99)
        code=((c[ix,None]*32+d)*100+q).ravel()
        w=b.w.values[ix]
        hist.append(np.array([np.bincount(code,np.repeat(x,256),minlength=n) for x in [w,w*b.sat.values[ix],w*b.mass.values[ix],np.ones(len(w))]]).reshape(4,-1,100))
    tot=np.sum(hist,axis=0)
    with get_context('fork').Pool(8) as p:a=pd.DataFrame(sum(p.map(mock_del,range(49)),[]))
    print(a.head(3));a.to_csv(P/'mock_posterior.csv',index=False)
if __name__=='__main__':
    compute();run();mocks()
