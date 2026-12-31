"""Matched demographics; all resampling and feature choices precede outcome checks."""
from halo_measure import *
width=spec[read(P/'widths.json')['selected']]
def get(ph):
    b=pd.read_pickle(H/(ph+'.pkl'))
    b['phase']=ph
    b['ed']=b.d-b.dt;b['eq']=b.q-b.qt
    for i in [12,13,14]:b['gt'+str(i)]=(b.mass>i).astype(float)
    # One common sky grid per phase, all members of each candidate host together.
    r=np.load(H/(ph+'.npy'),mmap_mode='r')
    b['drawd'],b['drawq']=r[:,:,0].T
    return b
def balance(c,lev,w,minimum,target=None):
    n=np.bincount(c)
    tot=np.bincount(c,w)
    cnt=np.bincount(3*c+lev,w,minlength=3*len(n)).reshape(-1,3)
    if target is not None:tot=target[:len(n)]
    keep=(n>=minimum)&(cnt.min(1)>0)&(tot>0)
    return np.where(keep[c],w*tot[c]/cnt[c,lev],0)
def paired(b,s):
    # Common galaxy set for all four combinations, strict support in both densities
    keep=np.ones(len(b),bool)
    while True:
        i=np.flatnonzero(keep)
        ok=np.ones(len(i),bool)
        for var in ['dt','d']:
            _,c,n=np.unique(cell(b.iloc[i],s,var),return_inverse=True,return_counts=True)
            ok&=n[c]>=s[-1]
        if ok.all():return b.iloc[i]
        keep[i[~ok]]=False

def measure(b,arm,variant,j,ph,s=width):
    d,q={'A':('dt','qt'),'B':('d','q'),'C':('dt','q'),'D':('d','qt'),'draw':('drawd','drawq')}[arm]
    key=dict(phase=ph,arm=arm,variant=variant,j=j)
    rows=[]
    if len(b)<s[-1]:return rows
    _,c=np.unique(cell(b,s,d),return_inverse=True)
    lev=thirds(c,b[q].values)
    if variant=='perm':lev=thirds(c,np.random.default_rng(819+j).random(len(b)))
    m=b.mass.values
    fields={k:b[k].values for k in ['sat','mass','gt12','gt13','gt14','M','Z','dt','d','q','qt','ed','eq','RES']}
    for pop,mask in [('all',np.ones(len(c),bool)),('central',fields['sat']==0),('satellite',fields['sat']==1)]:
        if pop!='all' and variant not in ('paired','native','dev'):continue
        ix=np.flatnonzero(mask)
        if not len(ix):continue
        # Use the same thirds; restrict to cells containing this type in each third.
        total=np.bincount(c,b.w)
        wt=balance(c[ix],lev[ix],b.w.values[ix],1,total)
        wt[np.bincount(c)[c[ix]]<s[-1]]=0
        ix=ix[wt>0];wt=wt[wt>0]
        if not len(ix):continue
        axes={'all':np.zeros(len(ix))}
        if variant in ('native','dev') and arm in ('A','B'):
            axes.update(lum=np.floor(fields['M'][ix]),density=np.floor(fields[d][ix]/.4))
        for axis,t in axes.items():
            for code in np.unique(t):
                sub=t==code
                if sub.sum()<15:continue
                a=ix[sub];w=wt[sub]
                emit(rows,dict(**key,pop=pop,axis=axis,bin=code),a,w,lev[a],fields)
                if axis=='all':
                    for l in range(3):
                        val=m[a[lev[a]==l]];v=w[lev[a]==l]
                        order=np.argsort(val);cdf=np.cumsum(v[order])/v.sum()
                        r=rows[-3+l]
                        for p in [10,16,50,84,90]:r['p'+str(p)]=val[order[np.searchsorted(cdf,p/100)]]
                        if j==0:
                            for k in np.arange(10,16.01,.1):r[f'cdf{k:.1f}']=v[val<=k].sum()/v.sum()
    return rows

def one(task):
    ph,j=task
    b=catalog[ph]
    b=b[b.sky!=j-1]
    rows=[]
    for arm in ('A','B'):
        rows+=measure(b,arm,'dev' if ph=='dev' else 'native',j,ph)
    joint=paired(b,width)
    for arm in 'ABCD':rows+=measure(joint,arm,'paired',j,ph)
    if ph=='dev':
        for arm in 'AB':
            for name,t in [('cap0',b.cap==0),('cap1',b.cap==1),('resolved',b.RES==1),('unresolved',b.RES==0),
                           ('low',b.BOX_INDEX<0),('high',b.BOX_INDEX>=0),('perm',b.Z>0)]:
                rows+=measure(b[t],arm,name,j,ph)
            for i in [1,3]:
                rows+=measure(b,arm,'width'+str(i),j,ph,spec[i])
        rows+=measure(b,'draw','draw',j,ph)
    return rows
def main():
    global catalog
    catalog={ph:get(ph) for ph in phases}
    catalog['dev']=pd.concat([catalog[p] for p in phases[:3]],ignore_index=True)
    with get_context('fork').Pool(14) as pool:
        a=pd.DataFrame(sum(pool.map(one,[(ph,j) for ph in catalog for j in range(49)],chunksize=1),[]))
    a.loc[a.j==0].to_csv(P/'demographics.csv',index=False)
    a.loc[:,~a.columns.str.startswith('cdf')].to_csv(P/'demographics_jk.csv.gz',index=False)
    errors=[]
    for ph,b in catalog.items():
        for (sat,bin),g in b.groupby(['sat',np.floor(b.mass)]):
            r=dict(ph=ph,sat=sat,mass_lo=bin,n=len(g))
            for key in ['ed','eq']:
                r[key]=np.average(g[key],weights=g.w)
                r[key+'_rms']=np.sqrt(np.average(g[key]**2,weights=g.w))
            errors.append(r)
    pd.DataFrame(errors).to_csv(P/'errors.csv',index=False)
if __name__=='__main__':
    compute();main()
