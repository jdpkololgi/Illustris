"""Joint posterior memberships, one statistical unit per galaxy."""
from tide_score import *
from scipy.sparse import csr_matrix, vstack

def memberships():
    a=np.load(W/'pairs.npy',mmap_mode='r')
    blocks=[]
    for j in range(0,len(a),12000):
        x=a[j:j+12000]
        ix=np.searchsorted(D,x[:,0],side='right')*(len(Q)+1)+np.searchsorted(Q,x[:,1],side='right')
        v=csr_matrix((np.full(ix.size,1/256,'f4'),ix.ravel(),np.arange(len(ix)+1)*256),
                     shape=(len(ix),(len(D)+1)*(len(Q)+1)))
        v.sum_duplicates()
        blocks.append(v)
    a=vstack(blocks)
    np.testing.assert_allclose(a.sum(1),1)
    return a

def matrices(b,mat):
    col=np.arange(mat.shape[1])
    yield 'joint',mat
    ix=np.searchsorted(D,b.d,side='right')*(len(Q)+1)+np.searchsorted(Q,b.q,side='right')
    yield 'means',csr_matrix((np.ones(len(ix)),(np.arange(len(ix)),ix)),shape=mat.shape)
    for z in [.04,.10,.20]:
        ok=abs(b.Z.values-z)<.01
        ix=np.searchsorted(D,b.d.values[ok])*6+np.clip(np.floor(2*(b.m.values[ok]-9)).astype(int),0,5)
        yield 'slice'+str(z),csr_matrix((np.ones(len(ix)),(np.flatnonzero(ok),ix)),shape=(len(b),6*(len(D)+1)))
    for name,ix in [('d',col//(len(Q)+1)),('q',col%(len(Q)+1))]:
        yield name,mat@csr_matrix((np.ones(len(ix),'f4'),(col,ix)))
    # Draw quantile cuts within m,z,d bins via a pooled fine shear histogram
    # implemented separately from the plotted coarse joint histogram.
    ci=code(np.floor(b.m.values*10).astype(int),np.floor((b.Z.values-.01)*50).astype(int))
    pairs=np.load(W/'pairs.npy',mmap_mode='r')
    cuts=np.zeros((ci.max()+1,62,100))
    def chunks():
        for j in range(0,len(b),10000):
            s=slice(j,j+10000)
            a=pairs[b.index.values[s]]
            k=np.searchsorted(np.linspace(-1,5,61),a[:,0])
            t=np.minimum((a[:,1]*50).astype(int),99)
            yield s,ci[s,None],k,t
    for s,i,k,t in chunks():
        np.add.at(cuts,(i,k,t),1)
    n=cuts.sum(2,keepdims=True)
    end=cuts.cumsum(2)
    weights=[]
    for l in range(3):
        wt=np.maximum(0,np.minimum(end,n*(l+1)/3)-np.maximum(end-cuts,n*l/3))/np.maximum(cuts,1)
        weights.append(np.where(n>=30*256,wt,0))
    arr=np.empty((len(b),3))
    for s,i,k,t in chunks():
        for l in range(3):arr[s,l]=weights[l][i,k,t].mean(1)
    yield 'conditional',csr_matrix(arr)

def bins(arm,a):
    b=sample(arm)
    y=b.Y.values
    sky=b.sky.values
    f,g=[np.load(W/f'{arm}{j}.npy',mmap_mode='r') for j in range(2)]
    rows=[]
    for name,mat in matrices(b,a[b.index]):
        for j in range(49):
            u=(sky!=j-1).astype('f4')
            values=np.column_stack([u,u*y,u*(y-f[j]),u*(y-g[j])])
            res=mat.T@values
            if not j:
                neff=res[:,0]**2/np.maximum(np.array(mat.power(2).sum(0)).ravel(),1e-12)
                nn=np.bincount(mat.indices,minlength=mat.shape[1])
            for k,(w,v,r,h) in enumerate(res):
                if w>0:rows.append(dict(tag=name,lo=k,hi=k+1,n=nn[k],neff=neff[k],j=j,weight=w,y=v/w,m0=r/w,m1=h/w))
    finish(pd.DataFrame(rows),arm+'Draw')
    print(arm,'draw summary complete')

if __name__=='__main__':
    compute()
    a=memberships()
    for arm in sys.argv[1:]:bins(arm,a)
