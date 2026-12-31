"""Spatially cross-fitted luminosity baseline, identical bases and folds to tide_fit."""
import tide_fit as tf
from halo_inputs import *
def residuals(sample):
    b=pd.read_pickle(H/'loa.pkl')
    b=b.loc[b[sample],['M','Z','d','q','sky','Y']].rename(columns={'M':'m'})
    m,z,d=[tf.spline(b[k].values) for k in ('m','Z','d')]
    def ix(x,y):return (x[:,:2,None]*y[:,None,:2]).reshape(len(b),4)
    tf.base=np.ascontiguousarray(np.column_stack([np.ones(len(b)),m,z,ix(m,z),d,ix(m,d),ix(z,d)]))
    tf.ends=[13,25];tf.skyid=b.sky.values;tf.fold=tf.skyid%6;tf.Y=b.Y.values
    with get_context('fork').Pool(10) as pool:
        co=pool.map(tf.fit,product_tasks())
    for level in [0,1]:
        totals=np.zeros((49,20,4))
        for l,f,c in co:
            if level!=l:continue
            use=np.flatnonzero(tf.fold==f)
            for u in np.array_split(use,12):
                r=tf.Y[u,None]-tf.expit(tf.base[u,:tf.ends[l]]@c.T)
                q=b.q.values[u]
                k=np.minimum((q*10).astype(int),19)
                for j in range(49):
                    sel=tf.skyid[u]!=j-1
                    for col,v in enumerate([None,q,r[:,j],tf.Y[u]]):
                        totals[j,:,col]+=np.bincount(k[sel],None if v is None else v[sel],minlength=20)
        n=totals[:,:,0]
        mean=np.divide(totals[:,:,1:],n[:,:,None],where=n[:,:,None]>0,out=np.full((49,20,3),np.nan))
        a=pd.DataFrame(np.column_stack([np.repeat(np.arange(49),20),np.tile(np.arange(20),49),n.ravel(),mean.reshape(-1,3)]),columns=['j','bin','n','q','residual','quenched'])
        a.to_csv(P/f'{sample}_M{level}.csv',index=False)
        print(sample,level,mean[0,2:14:3,1])
def product_tasks():return [(i,j) for i in range(2) for j in range(6)]
if __name__=='__main__':
    compute()
    for s in ['original','selected']:residuals(s)
