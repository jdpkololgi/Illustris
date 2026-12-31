"""No group-finder inputs: cylinder neighbour count on full eligible Loa."""
from assembly_groups import D,P,H,compute,np,pd,dl,grid,balance
from scipy.spatial import cKDTree
from multiprocessing import get_context

def geometry(frame):
    t=pd.read_pickle(H/'loa.pkl').query('selected')
    loc=pd.Index(t.TARGETID).get_indexer(frame.TARGETID)
    assert loc.min()>=0
    ra,dec=np.deg2rad(t.RA.values),np.deg2rad(t.DEC.values)
    u=np.array([np.cos(ra)*np.cos(dec),np.sin(ra)*np.cos(dec),np.sin(dec)]).T
    z=t.Z.values
    chi=np.interp(z,grid,dl)/(1+z)
    xyz=np.ascontiguousarray(u*chi[:,None])
    tree=cKDTree(xyz)
    counts=[]
    for idx in np.array_split(loc,160):
        # Entire 1 Mpc/h transverse and +/-1000 km/s cylinder lies within 17 Mpc/h.
        rows=tree.query_ball_point(xyz[idx],17,workers=6,return_sorted=False)
        i=np.repeat(np.arange(len(idx)),[len(r) for r in rows])
        k=np.concatenate(rows).astype(int)
        dr=np.linalg.norm(u[idx[i]]-u[k],axis=1)*chi[idx[i]]
        dv=299792.458*abs(z[idx[i]]-z[k])/(1+z[idx[i]])
        keep=(dr<1)&(dv<1000)&(idx[i]!=k)
        counts.append(np.bincount(i[keep],minlength=len(idx)))
    return np.concatenate(counts)

def one(j):
    a=cat[cat.region!=j-1]
    c=a.k.values
    n=np.bincount(c)
    l=3*(np.arange(len(a))-(n.cumsum()-n)[c])//n[c]
    wt=balance(c,l,np.ones(len(a)),20,tab.target.values)
    sign=(l-1)*wt/wt[l==0].sum()
    y=a.Y.values
    fold=a.region.values%6
    pred=0
    for level in ['mz','near']:
        v=a[level].values
        def calc(x):
            mat=np.bincount(6*v+fold,x,minlength=(v.max()+1)*6).reshape(-1,6)
            return mat.sum(1)[v]-mat[v,fold]
        pred=(calc(y)+.5)/(calc(None)+1) if level=='mz' else (calc(y)+20*pred)/(calc(None)+20)
    return dict(j=j,n=int((wt>0).sum()),obs=sign@y,near=sign@pred,res=sign@(y-pred),
                companion=sign@(a.neighbours.values>0))

def main():
    global cat,tab
    a=pd.read_pickle(D/'groups.pkl')
    cat=a[a.cen_spec].sort_values(['k','q']).copy()
    cat['neighbours']=geometry(cat)
    cat[['TARGETID','neighbours']].to_pickle(D/'neighbours.pkl')
    cat['density_bin']=np.digitize(cat.neighbours,[1,2,3,5,10])
    cat['mz']=cat.groupby([np.floor((cat.M+40)*2),np.floor((cat.Z-.01)/.04)]).ngroup()
    cat['near']=cat.groupby(['mz','density_bin']).ngroup()
    tab=pd.read_csv(P/'common_cells.csv').query('strict').reset_index(drop=True)
    with get_context('fork').Pool(8) as pool:
        out=pd.DataFrame(pool.map(one,range(49)))
    np.testing.assert_allclose(out.obs,pd.read_csv(D/'groups_jk.csv').query("arm=='spec'").observed)
    out.to_csv(D/'near.csv',index=False)
    print(out.iloc[0],out.iloc[1:].std(ddof=0)*np.sqrt(47))
if __name__=='__main__':
    compute()
    main()
