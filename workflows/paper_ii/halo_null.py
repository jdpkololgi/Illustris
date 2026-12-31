"""Forward a shear-blind quenching law on the frozen WebNet development rows.

Primary: inferred strict common cells and within-cell local thirds.
Fit on M,z marginals and density-cell averages only. Secondary: physical cuts,
wider support, type-only and external SDSS shapes. No shear-labelled fit.
"""
from halo_demo import H, P, SCR, phases, get, width, cell, balance, thirds, compute
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import least_squares
from multiprocessing import get_context
from hashlib import sha256
import json

D = SCR/'paper2_halo_null_20261231'
# Zu & Mandelbaum arXiv:1509.06758 Table 2, red fractions, not CG15 labels
ZM = [(12.20,.38,12.17,.15), (12.25,.42,12.30,.16)]

def mz(a):
    return (np.floor((a.M.values+40)/width[0])*1000+
            np.floor((a.Z.values-.01)/width[1])).astype(int)

def counts(k,n,w=None):
    return np.bincount(k,w,minlength=n)

def loa_rates(keys,idx,sky,y):
    n=len(keys)
    keep=np.isin(idx,keys)
    ix=sky[keep]*n+np.searchsorted(keys,idx[keep])
    def tab(w):
        m=counts(ix,48*n,w).reshape(48,n)
        return m.sum(0)-np.vstack([np.zeros(n),m])
    total=tab(None)
    return tab(y[keep])/np.maximum(total,1),total

def profile(score,g,w,base,external=False):
    # Solve a separate intercept per magnitude-redshift bin, no d or q.
    n=len(base)
    tot=counts(g,n,w)
    rate=np.clip(base,1.e-9,1-1.e-9)
    avg=counts(g,n,score*w)/np.maximum(tot,1.e-20)
    a=(-np.log1p(-rate) if external else rate)
    a=(np.log(a) if external else logit(a))-avg
    lo,hi=a-40,a+40
    for _ in range(55):
        eta=score+a[g]
        if external:
            h=np.exp(np.minimum(eta,40))
            p=-np.expm1(-h)
            grad=h*np.exp(-h)
        else:
            p=expit(eta)
            grad=p*(1-p)
        error=counts(g,n,w*p)-rate*tot
        if abs(error).max()<1.e-8:
            return p,grad,a
        lo=np.where(error<0,a,lo)
        hi=np.where(error>=0,a,hi)
        new=a-error/np.maximum(counts(g,n,w*grad),1.e-15)
        a=np.where((new>=lo)&(new<=hi),new,(lo+hi)*.5)
    raise ArithmeticError('unmatched M,z rates')

def fit(m,s,g,w,c,base,rates,valid):
    # Least squares on rates in M,z,d cells. No shear or individual Loa host labels.
    n=len(rates)
    wt=counts(c,n,w)
    use=valid&(wt>0)
    norm=np.sqrt(wt[use]/wt[use].sum())
    def means(p):
        return counts(c,n,p*w)[use]/wt[use]
    x=np.array([s,(1-s)*(m-13),s*(m-13)]).T
    def solve(dim):
        mat=x[:,:dim]
        def fun(b,jac=False):
            p,h,_=profile(mat@b,g,w,base)
            if not jac:
                return norm*(means(p)-rates[use])
            hw=h*w
            den=counts(g,len(base),hw).clip(1.e-18)
            return np.array([norm*means(h*(v-(counts(g,len(base),hw*v)/den)[g]))
                             for v in mat.T]).T
        ans=least_squares(fun,[.5]*dim,jac=lambda b:fun(b,True),
                          bounds=([-8]+[0]*(dim-1),[8]*dim),gtol=1e-10)
        assert ans.success and np.isfinite(ans.x).all()
        return ans.x
    beta=solve(3)
    mix=solve(1)
    pred={'constant':base[g]}
    pred['type']=profile(s*mix[0],g,w,base)[0]
    pred['host'],_,offset=profile(x@beta,g,w,base)
    for label,(mc,uc,ms,us) in zip(['sdss','fixed'],ZM):
        score=np.log(10)*np.where(s==1,us*(m-ms),uc*(m-mc))
        pred[label]=profile(score,g,w,base,True)[0]
    out=dict(type_offset=mix[0],sat_at13=beta[0],central_slope=beta[1],sat_slope=beta[2])
    for name,p in pred.items():
        out['rms_'+name]=np.linalg.norm(norm*(means(p)-rates[use]))
    return pred,out,offset

def envelope(m,s,a):
    # Optimistic sample bound, NOT a predicted effect. Each monotone response
    # is a mixture of mass thresholds, separately for centrals and satellites.
    ends=np.zeros(2)
    for t in [0,1]:
        _,ix=np.unique(-m[s==t],return_inverse=True)
        partial=np.r_[0,np.bincount(ix,a[s==t]).cumsum()]
        ends+=[partial.min(),partial.max()]
    return ends

def decompose(k,l,v,s,p):
    # Symmetric two-type identity within strict matched cells.
    code=6*k+2*l+s.astype(int)
    n=6*len(tab)
    z=counts(code,n,v).reshape(-1,3,2)[:,[0,2],:]
    mu=counts(code,n,v*p).reshape(-1,3,2)[:,[0,2],:]/np.maximum(z,1.e-25)
    ok=z.min((1,2))>0
    f=z[ok,:,1]/z[ok].sum(2)
    mean=mu[ok]
    terms=np.array([(f[:,1]-f[:,0])*(mean[:,:,1]-mean[:,:,0]).mean(1),
                   (1-f.mean(1))*(mean[:,1,0]-mean[:,0,0]),
                   f.mean(1)*(mean[:,1,1]-mean[:,0,1])])
    wt=z[ok,0].sum(1)
    return [*np.average(terms,axis=1,weights=wt),wt.sum()/z[:,0].sum()]
def run(pair):
    i,j=pair  # independently delete Loa or mock, never pair unrelated regions
    pick=np.flatnonzero(b.sky.values!=j-1)
    m,s,w=(b[key].values[pick].astype(float) for key in ['mass','sat','w'])
    g,c=group[pick],cid[pick]
    pred,diag,offset=fit(m,s,g,w,c,base[i],rates[i],valid)
    diag.update(loa=i,mock=j)
    if i==j==0:
        pd.DataFrame(dict(mz=groups,rate=base[0],offset=offset)).to_csv(D/'intercepts.csv',index=False)
        wt=counts(c,len(keys),w)
        pd.DataFrame(dict(cell=keys,fit=valid,weight=wt,observed=rates[0],
                         **{k:counts(c,len(keys),w*p)/wt for k,p in pred.items()})).to_csv(D/'density.csv',index=False)
    rows=[]
    r=common[pick]>=0
    k=common[pick][r]
    q=b.q.values[pick][r]
    fixed=(q>tab.low.values[k]).astype(int)+(q>tab.high.values[k])
    for mode,l in [('local',thirds(k,q)),('physical',fixed)]:
        for sample in ['strict','wide']:
            if sample=='wide' and mode!='local':continue
            take=tab.strict.values if sample=='strict' else np.ones(len(tab),bool)
            v=balance(k,l,w[r],1,tab.target.values*take)
            for lum in ([0,-22,-21,-20,-19] if (sample,mode)==('strict','local') else [0]):
                mask=(v>0) if not lum else ((v>0)&(tab.lum.values[k]==lum))
                z=v*mask
                sign=z*(l-1)/z[l==0].sum()
                assert abs(sign.sum())<1.e-10
                ref=(sample,mode,lum)
                val=obs[ref][i]
                sat=sign@s[r]
                np.testing.assert_allclose(sat,check[ref][j],atol=1.e-7)
                row=dict(loa=i,mock=j,sample=sample,mode=mode,lum=lum,observed=val,sat=sat,
                         n=mask.sum(),**{name:sign@p[r] for name,p in pred.items()})
                assert abs(row['constant'])<1.e-10
                for name in pred:
                    row['res_'+name]=val-row[name]
                if (sample,mode,lum)==('strict','local',0):
                    parts=decompose(k,l,z,s[r],pred['host'][r])
                    row.update(zip(['mix','central','satellite','retained'],parts))
                    if i==j==0:
                        np.testing.assert_allclose(sum(parts[:3]),row['host'],atol=1.e-9)
                        row['floor'],row['ceiling']=envelope(m[r],s[r],sign)
                        row['bern_sd']=np.sqrt((sign**2)@(pred['host'][r]*(1-pred['host'][r])))
                rows.append(row)
    return rows,diag

def summary(a,fields):
    assert len(a)==97
    row={}
    for col in fields:
        x=a[col].values
        row[col]=x[0]
        row[col+'_se']=np.sqrt(47*(x[1:49].var()+x[49:].var()))
    return row

def main():
    global b,group,cid,base,rates,valid,common,tab,obs,check,keys,groups
    D.mkdir(exist_ok=True)
    a=pd.read_pickle(H/'loa.pkl').query('selected')
    b=pd.concat([get(p) for p in phases[:3]],ignore_index=True)
    assert len(a)==7180615 and not b.duplicated(['phase','TARGETID']).any()
    groups,group=np.unique(mz(b),return_inverse=True)
    keys,cid,cnt=np.unique(cell(b,width),return_inverse=True,return_counts=True)
    base,ng=loa_rates(groups,mz(a),a.sky.values,a.Y.values)
    rates,nc=loa_rates(keys,cell(a,width),a.sky.values,a.Y.values)
    valid=(cnt>=20)&(nc[0]>=20)
    # A cut can coincide with a galaxy's exact q. Preserve equality at that boundary.
    tab=pd.read_csv(P/'common_cells.csv',float_precision='round_trip')
    cuts=np.array([np.quantile(b.q.values[keys[cid]==key],[1/3,2/3]) for key in tab.key])
    np.testing.assert_allclose(tab[['low','high']].values,cuts,rtol=0,atol=1.e-12)
    tab[['low','high']]=cuts
    assert tab.key.is_monotonic_increasing
    common=pd.Index(tab.key).get_indexer(keys[cid])
    selected=np.isin(keys[cid],tab.key[tab.strict])
    assert selected.sum()==42045 and tab.loa[tab.strict].sum()==4232088
    assert ng[:,np.unique(group[common>=0])].min()>0 and nc[:,valid].min()>0
    print('fit cells',valid.sum(),'strict',tab.strict.sum(),flush=True)
    idx=np.isin(cell(a,width),tab.key[tab.strict])
    assert idx.sum()==4232088
    hashes=dict(loa=sha256(a.TARGETID.values[idx].astype('<i8').tobytes()).hexdigest(),
                mock=sha256(b.loc[selected,['phase','TARGETID']].to_csv(index=False).encode()).hexdigest())
    del a
    # Bins outside the fit and evaluation set can lack Loa data.
    base[ng==0]=.5
    ref=pd.read_csv(P/'common_jk.csv.gz')
    def diff(pop,name):
        return {k:t[2]-t[0] for k,t in
                ((k,g.pivot(index='j',columns='level',values=name)) for k,g in
                 ref[ref['pop']==pop].groupby(['sample','mode','bin']))}
    obs=diff('loa','Y')
    check=diff('all','sat')
    tasks=[(0,0)]+[(i,0) for i in range(1,49)]+[(0,j) for j in range(1,49)]
    with get_context('fork').Pool(14) as pool:
        results=pool.map(run,tasks,chunksize=1)
    jk=pd.DataFrame([r for rows,_ in results for r in rows])
    diag=pd.DataFrame([r for _,r in results])
    jk.to_csv(D/'contrast_jk.csv',index=False)
    diag.to_csv(D/'fit_jk.csv',index=False)
    fits=summary(diag,diag.columns.difference(['loa','mock']))
    print(fits)
    fields='observed sat constant type host sdss fixed res_type res_host res_sdss res_fixed'.split()
    out=[]
    for (sample,mode,lum),t in jk.groupby(['sample','mode','lum']):
        out.append(dict(sample=sample,mode=mode,lum=lum,n=t.n.iloc[0],**summary(t,fields)))
    score=pd.DataFrame(out)
    score.to_csv(D/'scores.csv',index=False)
    print(score.to_string(index=False))
    print(jk.iloc[0])
    result=dict(hashes=hashes,fit=fits,full=jk.iloc[0].to_dict(),fit_cells=int(valid.sum()),
                min_retained=float(jk.retained.min()))
    (D/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    compute()
    main()
