"""Post-hoc stability and possibility checks; never use bound as a prediction."""
from halo_null import (pd,np,D,H,P,get,phases,compute,mz,fit,counts,cell,width,
                       balance,thirds,loa_rates,summary)
from scipy.optimize import linprog

def extremum(m,s,sign,wt,mean):
    # All monotone functions of mass alone for each type, mixtures of step functions.
    cols=[]
    for t in [0,1]:
        _,ix=np.unique(-m[s==t],return_inverse=True)
        y=np.r_[0,counts(ix,ix.max()+1,sign[s==t]).cumsum()]
        z=np.r_[0,counts(ix,ix.max()+1,wt[s==t]).cumsum()]
        cols.append(np.array([y,z,np.full(len(y),1-t),np.full(len(y),t)]))
    mat=np.hstack(cols)
    opt=linprog(mat[0],A_eq=mat[1:],b_eq=[mean,1,1],method='highs')
    assert opt.success
    return opt.fun

def main():
    a=pd.read_pickle(H/'loa.pkl').query('selected')
    b=pd.concat([get(p) for p in phases[:3]],ignore_index=True)
    keys,c,cnt=np.unique(cell(b,width),return_inverse=True,return_counts=True)
    groups,g=np.unique(mz(b),return_inverse=True)
    r,ng=loa_rates(groups,mz(a),a.sky.values,a.Y.values)
    y,n=loa_rates(keys,cell(a,width),a.sky.values,a.Y.values)
    r[ng==0]=.5
    valid=(cnt>=20)&(n[0]>=20)
    tab=pd.read_csv(P/'common_cells.csv').query('strict')
    aa=pd.Index(tab.key).get_indexer(cell(a,width))
    use=aa>=0
    natural=np.average(counts(aa[use],len(tab),a.Y.values[use])/tab.loa.values,
                       weights=tab.target.values)
    del a
    k=pd.Index(tab.key).get_indexer(keys[c])
    rows=[]
    for skip in ['none']+phases[:3]:
        mask=b.phase.values!=skip
        v=b[mask]
        m,s,w=(v[name].values.astype(float) for name in ['mass','sat','w'])
        pred,diag,_=fit(m,s,g[mask],w,c[mask],r[0],y[0],valid)
        j=k[mask]>=0
        u=k[mask][j]
        l=thirds(u,v.q.values[j])
        wt=balance(u,l,w[j],1,tab.target.values)
        sign=wt*(l-1)/wt[l==0].sum()
        row=dict(omit=skip,share=wt.sum()/(3*tab.target.sum()),n=int((wt>0).sum()),
                 sat=sign@s[j],**{name:sign@p[j] for name,p in pred.items()},**diag)
        if skip=='none':
            row['mean_loa']=natural
            row['best_monotone_given_mean']=extremum(m[j],s[j],sign,wt/wt.sum(),natural)
            np.testing.assert_allclose(row['host'],pd.read_csv(D/'contrast_jk.csv').host[0],atol=1.e-10)
        rows.append(row)
    out=pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(D/'checks.csv',index=False)
    t=pd.read_csv(D/'contrast_jk.csv').query("sample=='strict' & mode=='local' & lum==0").copy()
    t['ratio']=t.host/t.observed
    t['added']=t.host-t.type
    print(summary(t,['ratio','added']))

if __name__=='__main__':
    compute()
    main()
