"""Reranked spatial jackknives, one observation per retained galaxy."""
from halo_support import *
from concurrent.futures import ProcessPoolExecutor
def thirds(c,q):
    order=np.lexsort((q,c))
    n=np.bincount(c)
    rank=np.empty(len(c),int)
    rank[order]=np.arange(len(c))-np.repeat(n.cumsum()-n,n)
    return (3*rank)//n[c]

def emit(out,key,x,w,lev,fields):
    if not len(w):return
    for i in range(3):
        m=lev==i
        if not m.any():continue
        a=w[m];r=dict(**key,level=i,n=len(a),neff=a.sum()**2/(a@a),weight=a.sum())
        for f,v in fields.items():r[f]=np.average(v[x[m]],weights=a)
        out.append(r)

def loa_del(j):
    # Sorted once by cell and shear; deleting rows preserves the order.
    take=np.flatnonzero(sky!=j-1)
    c=cid[take]
    n=np.bincount(c,minlength=nc)
    ok=n>=minimum
    rank=np.arange(len(c))-(n.cumsum()-n)[c]
    level=3*rank//n[c]
    use=ok[c]
    ix=take[use];l=level[use];k=c[use]*3+l
    wt=n[c[use]]/np.bincount(k)[k]
    tags={'all':np.zeros(len(n),int)}
    if label=='lum':
        tags.update(lum=np.floor(cm*2).astype(int),z=np.floor((cz-.01)/.1+1e-7).astype(int),density=np.floor(cd*2+1e-7).astype(int))
    # aggregate by matched cell then sum, preserving paired denominators
    rows=[]
    mat=np.column_stack([np.bincount(k,a,minlength=nc*3) for a in
            [None,wt,wt*wt]+[wt*v[ix] for v in field.values()]]).reshape(nc,3,-1)
    for tag,codes in tags.items():
        for t in np.unique(codes[ok]):
            group=ok&(codes==t)
            v=mat[group].sum(0)
            if v[:,0].min()<30:continue
            for a,r in enumerate(v):
                rows.append(dict(j=j,axis=tag,bin=t,level=a,n=r[0],neff=r[1]**2/r[2],cells=group.sum(),
                    **dict(zip(field,r[3:]/r[1]))))
    return rows

def loa_native(name,label0,mask,minimum0=30):
    global sky,cid,nc,minimum,label,field,cm,cz,cd
    label=label0;minimum=minimum0
    u=np.flatnonzero(mask)
    def pick(k):return data[k].values[u]
    m=pick('M');z=pick('Z');d=pick('d');q=pick('q')
    if name=='draw':d=pick('draw_d');q=pick('draw_q')
    codes=[np.floor((z-.01)/.02),np.floor(d/.05)]
    if label!='mass':codes.append(np.floor(m/.25))
    if label!='lum':codes.append(np.floor(pick('m15')/.1+1e-9))
    raw=np.zeros(len(u),dtype='i8')
    for v in codes:raw=raw*1000+v.astype(int)
    _,first,c=np.unique(raw,return_index=True,return_inverse=True)
    nc=len(first);cm=m[first];cz=z[first];cd=d[first]
    order=np.lexsort((q,c))
    cid=c[order];sky=pick('sky')[order]
    field={f:pick(f)[order] for f in ['Y','m15','M','ml','Z']}
    field.update(d=d[order],q=q[order])
    del c,order,u
    with get_context('fork').Pool(12) as pool:
        res=pd.DataFrame(sum(pool.map(loa_del,range(49),chunksize=1),[]))
    res.to_csv(P/(name+'_jk.csv'),index=False)
    v=res.query("axis=='all'").pivot(index='j',columns='level',values='Y')
    print(name,mask.sum(),v.iloc[0].values,se((v[2]-v[0]).values),flush=True)

def loa_main():
    global data
    data=pd.read_pickle(H/'loa.pkl')
    ori=data.original.values;sel=data.selected.values
    # exact intersection: every row eligible for both matches after pruning
    valid=ori.copy()
    while True:
        ix=np.flatnonzero(valid)
        b=data.iloc[ix]
        keep=np.ones(len(ix),bool)
        for k,h in [('M',.25),('m15',.1)]:
            _,ind,n=np.unique(cell(b,(h,.02,.05,30),label=k),return_inverse=True,return_counts=True)
            keep&=n[ind]>=30
        if keep.all():break
        valid[ix[~keep]]=False
    for name,label,mask in [('mass','mass',ori),('lum','lum',ori),('paired_mass','mass',valid),('paired_lum','lum',valid),
            ('joint','joint',ori),('bright','lum',sel),('draw','lum',ori)]:
        if name in sys.argv[1:]:
            (P/(name+'_ids.txt')).write_text(hashlib.sha256(data.TARGETID.values[mask].astype('<i8').tobytes()).hexdigest())
            loa_native(name,label,mask)
if __name__=='__main__':
    compute();loa_main()
