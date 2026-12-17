"""Matched radial / angular / scrambled angular regressors; previously opened mocks."""
from workflows.paper_ii.shear_test import B,R,T,D,O,phases,read,dq,Reg,cKDTree,np,json,sys,plt
from concurrent.futures import ProcessPoolExecutor
previous=B/'shear_63360604'

def features(task):
    import healpy as hp
    ph,idx=task
    rng=np.random.default_rng(21000+int(ph[2:]))
    old=np.load(previous/f'{ph}.npz')
    if ph in phases:
        rows=np.load(T/f'{ph}.npz')['parent_node_id'][idx]
        xyz=np.load(R/ph/'p1_canonical/points.npy',mmap_mode='r')
        z=np.load(R/'training_contract_v1/phases'/ph/'parent_redshift.npy',mmap_mode='r')
        angular=read(B/'e2e_field_v3/coupled_lowz_20261029_v1/observations'/ph/'angular/ANGULAR_COMPLETE.json')['outputs'][0]['path']
    else:
        import fitsio
        from workflows.abacus_tweb.p10_build_phase_index import cartesian_points
        m=read(D/'inputs/FIELDS_READY.json')['phases'][ph]
        a=fitsio.read(m['source'],columns=['RA','DEC','Z','TARGETID'])
        z=a['Z'];xyz=cartesian_points(a['RA'],a['DEC'],z);angular=m['angular']
        rows=np.load(D/'inputs'/f'{ph}.npz')['parent'][np.load(D/'truth'/f'{ph}.npz')['eligible']]
        np.testing.assert_array_equal(a['TARGETID'][rows],old['ids'])
    x=old['x'][idx]
    np.testing.assert_allclose(z[rows],x[:,0],atol=1e-6)
    g=np.load(angular);mask=g['support'].astype(bool);domain=g['domain']//2
    pix=hp.vec2pix(256,*xyz[:,:3].T)
    use=mask[pix]&(domain[pix]==xyz[:,3])&(z>0)&(z<.6)&~((z>=.585)&(z<.595))
    result=np.zeros((len(rows),10+2*12))
    for cap in (0,1):
        src=np.flatnonzero(use&(xyz[:,3]==cap));tree=cKDTree(xyz[src,:3])
        take=np.flatnonzero(x[:,2]==cap)
        for start in range(0,len(take),256):
            ii=take[start:start+256];cent=xyz[rows[ii],:3].astype(float)
            near=tree.query_ball_point(cent,20/.6766)
            j=np.repeat(np.arange(len(ii)),list(map(len,near)))
            n=src[np.concatenate(near).astype(int)]
            valid=n!=rows[ii[j]];j=j[valid];n=n[valid]
            delta=xyz[n,:3]-cent[j];r=np.linalg.norm(delta,axis=1)
            radius=r*.6766
            result[ii,:10]=np.bincount(10*j+np.minimum((radius/2).astype(int),9),minlength=len(ii)*10).reshape(-1,10)
            los=cent/np.linalg.norm(cent,axis=1)[:,None];axis=los[j]
            parallel=(delta*axis).sum(1)[:,None]*axis
            perp=delta-parallel;cross=np.cross(axis,perp)
            # Rotate each neighbour separately around the observer-query axis.
            # Exact 3D separations AND observer distances survive; reject mask violations.
            rotated=np.empty_like(delta);pending=np.arange(len(j))
            for _ in range(500):
                if not len(pending):break
                angle=rng.uniform(0,2*np.pi,(len(pending),1))
                v=parallel[pending]+perp[pending]*np.cos(angle)+cross[pending]*np.sin(angle)
                p=hp.vec2pix(256,*(cent[j[pending]]+v).T)
                accept=mask[p]&(domain[p]==cap)
                rotated[pending[accept]]=v[accept];pending=pending[~accept]
            if len(pending):
                # Narrow mask intersections: retain the original supported direction.
                rotated[pending]=delta[pending]
                print(ph,'mask fallback',len(pending),flush=True)
            np.testing.assert_allclose(np.linalg.norm(rotated,axis=1),r,atol=1e-8)
            for offset,v in [(10,delta),(22,rotated)]:
                u=v/np.maximum(r[:,None],1e-10)
                for k,cut in enumerate([5,10,15,20]):
                    keep=radius<=cut
                    def total(a):return np.bincount(j[keep],weights=a[keep],minlength=len(ii))
                    count=np.maximum(1,total(np.ones(len(j))))
                    tensor=np.stack([total(u[:,a]*u[:,b])/count for a in range(3) for b in range(3)],1).reshape(-1,3,3)
                    ev=np.linalg.eigvalsh(tensor)
                    dip=np.sqrt(sum(total(t)**2 for t in u.T))/count
                    result[ii,offset+3*k:offset+3*k+3]=np.column_stack((ev[:,0],ev[:,2],dip))
    np.testing.assert_allclose(np.log1p(result[:,:10].sum(1))-x[:,1]-np.log(4*np.pi*(20/.6766)**3/3),x[:,6],atol=1e-5)
    np.savez(O/f'{ph}.npz',idx=idx,rad=np.column_stack((x,result[:,:10])),real=result[:,10:22],scr=result[:,22:])
    print(ph,len(rows),flush=True)

if __name__=='__main__' and sys.argv[1]=='prepare':
    rng=np.random.default_rng(721)
    tasks=[(ph,rng.choice(100000,20000,replace=False)) for ph in phases]
    with ProcessPoolExecutor(6) as pool:list(pool.map(features,[('ph018',slice(None)),('ph019',slice(None))]+tasks))

def load(ph):
    a=np.load(O/f'{ph}.npz');b=np.load(previous/f'{ph}.npz')
    i=a['idx'] if ph in phases else slice(None)
    return np.column_stack([a[k] for k in ('rad','real','scr')]+[b['y'][i],b['w'][i]])

def fit(job):
    col,k=job
    model=Reg(max_iter=150,max_leaf_nodes=31,early_stopping=False,random_state=721)
    model.fit(train[:,col],target[:,k],sample_weight=train[:,-1]/train[:,-1].mean())
    return [model.predict(a[:,col]) for a in tests]

if __name__=='__main__' and sys.argv[1]=='score':
    train=np.vstack(list(map(load,phases)))
    testnames=['ph018','ph019'];tests=list(map(load,testnames))
    def groups(a):return 4*a[:,2]+np.digitize(a[:,0],[.25,.35,.45])
    d,q=dq(train[:,-4:-1]);curves={}
    for g in range(8):
        i=np.flatnonzero(groups(train)==g);i=i[np.argsort(d[i])]
        curves[g]=np.array([np.average(np.column_stack((d[t],q[t])),axis=0,weights=train[t,-1]) for t in np.array_split(i,100)])
    def targets(a):
        d,q=dq(a[:,-4:-1]);r=q.copy()
        for g,c in curves.items():
            i=groups(a)==g;r[i]-=np.interp(d[i],c[:,0],c[:,1])
        return np.column_stack((d,q,r))
    target=targets(train)
    cols=[np.arange(17),np.r_[0:17,29:41],np.arange(29)]
    names=['Radial only','Scrambled','Original']
    metrics=['Density','Shear','Residual shear']
    with ProcessPoolExecutor(9) as pool:
        results=list(pool.map(fit,[(c,k) for c in cols for k in range(3)]))
    report={};fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained',sharey=True)
    for idx,(ph,a,ax) in enumerate(zip(testnames,tests,axes)):
        y=targets(a);pred=np.array([v[idx] for v in results]).reshape(3,3,-1).transpose(0,2,1)
        core=np.load(previous/f'{ph}.npz')['core'];report[ph]={}
        for label,sel in [('all',a[:,0]>0),('interior',np.expm1(a[:,3])>20/.6766)]:
            w=a[sel,-1];t=y[sel];err=(pred[:,sel]-t)**2
            var=np.average((t-np.average(t,axis=0,weights=w))**2,axis=0,weights=w)
            r2=1-np.average(err,axis=1,weights=w)/var
            _,ix=np.unique(core[sel],return_inverse=True)
            gain=(err[1]-err[2])/var
            u=np.bincount(ix,weights=w);v=np.stack([np.bincount(ix,weights=w*z) for z in gain.T],1)
            rng=np.random.default_rng(421);boot=[]
            for _ in range(40):
                j=rng.integers(len(u),size=(25,len(u)))
                boot.extend(v[j].sum(1)/u[j].sum(1)[:,None])
            entry=dict(n=len(t),r2=r2.tolist(),real_minus_scrambled_95=np.quantile(boot,[.025,.975],axis=0).tolist())
            report[ph][label]=entry;print(ph,label,entry,flush=True)
            if label=='all':
                for j,color in enumerate(['#879bad','#d48340','#087d77']):
                    rect=ax.bar(np.arange(3)+(j-1)*.26,r2[j],.25,color=color,label=names[j])
                    ax.bar_label(rect,fmt='%.2f',fontsize=9,padding=3)
                ax.set_xticks(range(3),metrics);ax.set_title(ph);ax.set_ylim(0,1)
    axes[0].set_ylabel('Selection-weighted R²');axes[1].legend(ncol=3,fontsize=8)
    fig.suptitle('What do neighbour directions add?  |  Matched tree regressors',fontsize=15)
    fig.savefig(O/'geometry.png',dpi=180)
    (O/'geometry.json').write_text(json.dumps(dict(models=names,metrics=metrics,phases=report),indent=2))
