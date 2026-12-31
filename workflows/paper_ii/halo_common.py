"""Common inferred cells, shared mock target distribution and fixed physical q cuts."""
from halo_demo import *
def estimate(task):
    kind,j=task
    b=frames[kind]
    c,q,t=b['cell'],b['q'],b['sky']
    idx=np.flatnonzero(t!=j-1)
    c=c[idx];n=np.bincount(c,minlength=len(target))
    ranks=np.arange(len(c))-(n.cumsum()-n)[c]
    out=[]
    for mode,lev in [('local',3*ranks//n[c]),('physical',b['fixed'][idx])]:
        for sample in ['wide','strict']:
            if kind=='loa':pops=['loa']
            else:pops=['all','central','satellite'] if sample=='strict' else ['all']
            for pop in pops:
                use=np.ones(len(c),bool)
                if pop in ('central','satellite'):use=b['sat'][idx]==int(pop=='satellite')
                rare=target*(strict if sample=='strict' else 1)
                i=idx[use];k=c[use];l=lev[use]
                wt=balance(k,l,b['w'][i],1,rare)
                sel=wt>0
                i=i[sel];l=l[sel];wt=wt[sel]
                fields={v:b[v] for v in ['M','Z','d','q']+(['Y','m15'] if kind=='loa' else ['mass','sat','dt','qt'])}
                for num in [0,*np.unique(lbin)]:
                    pick=np.ones(len(i),bool) if num==0 else lbin[b['cell'][i]]==num
                    if not pick.any():continue
                    emit(out,dict(pop=pop,mode=mode,sample=sample,j=j,bin=num),i[pick],wt[pick],l[pick],fields)
    return out
def main():
    global frames,strict,target,lbin
    b=pd.concat([get(p) for p in phases[:3]],ignore_index=True)
    a=pd.read_pickle(H/'loa.pkl').query('selected')
    ca,cb=cell(a,width),cell(b,width)
    raw,count=np.unique(cb,return_counts=True)
    keys=raw[count>=width[-1]]
    frames={}
    cuts=[];summary=[]
    for k in keys:
        i=cb==k
        q=b.q.values[i]
        cuts.append(np.quantile(q,[1/3,2/3]))
    cuts=np.array(cuts)
    for kind,g,c in [('mock',b,cb),('loa',a,ca)]:
        i=np.flatnonzero(np.isin(c,keys))
        k=np.searchsorted(keys,c[i])
        order=np.lexsort((g.q.values[i],k))
        k=k[order];i=i[order]
        v={f:g[f].values[i] for f in ['M','Z','d','q','sky','w']+(['Y','m15'] if kind=='loa' else ['mass','sat','dt','qt'])}
        v['cell']=k
        v['fixed']=(v['q']>cuts[k,0]).astype(int)+(v['q']>cuts[k,1])
        frames[kind]=v
    f=frames['mock'];l=frames['loa'];k=f['cell']
    n=np.bincount(k);na=np.bincount(l['cell'],minlength=len(n))
    target=np.bincount(k,f['w'])
    lbin=np.floor(f['M'][np.cumsum(n)-1])
    good=(na>=width[-1])&(np.bincount(l['cell']*3+l['fixed'],minlength=len(n)*3).reshape(-1,3).min(1)>=3)
    strict=good.copy()
    for lev in [f['fixed'],thirds(k,f['q'])]:
        for sat in [0,1]:
            strict&=np.bincount(k*3+lev,(f['sat']==sat),minlength=len(n)*3).reshape(-1,3).min(1)>=2
    target*=good
    print('cells',good.sum(),strict.sum(),na[good].sum(),n[good].sum(),na[strict].sum(),n[strict].sum())
    pd.DataFrame(dict(key=keys,low=cuts[:,0],high=cuts[:,1],loa=na,mock=n,target=target,strict=strict,lum=lbin)).to_csv(P/'common_cells.csv',index=False)
    del a,b,ca,cb
    with get_context('fork').Pool(10) as pool:
        x=pd.DataFrame(sum(pool.map(estimate,[(kind,j) for kind in frames for j in range(49)],chunksize=1),[]))
    x.to_csv(P/'common_jk.csv.gz',index=False)
if __name__=='__main__':
    compute();main()
