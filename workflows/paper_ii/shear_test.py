"""Post-hoc scalar-density controls on previously opened mocks."""
import os,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor as Reg, HistGradientBoostingClassifier as Cls
import matplotlib.pyplot as plt

B=Path(os.environ['SCRATCH'])/'abacus'
R=B/'p12a_lowz_20261029_v1'
D=B/'p12a_blind_v2_62190393'
T=B/'p12a_oof_fmpe_20261128_f036ce3'
O=B/('shear_'+os.environ['SLURM_JOB_ID'])
O.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
phases=sorted(p.stem for p in T.glob('ph???.npz'))
assert len(phases)==20 and not set(phases)&{'ph018','ph019','ph006','ph012','ph013'}
def dq(y):
    return y.sum(-1),np.sqrt(4.5*y.var(-1))

def prepare(ph):
    import healpy as hp
    if ph in phases:
        f=np.load(T/(ph+'.npz'));rows=f['parent_node_id']
        xyz=np.load(R/ph/'p1_canonical/points.npy',mmap_mode='r')
        z=np.load(R/'training_contract_v1/phases'/ph/'parent_redshift.npy',mmap_mode='r')
        angular=read(B/'e2e_field_v3/coupled_lowz_20261029_v1/observations'/ph/'angular/ANGULAR_COMPLETE.json')['outputs'][0]['path']
        feat=f['context'][:,3:];y=f['truth_eigenvalues'];w=f['natural_weight']
        np.testing.assert_allclose(z[rows],feat[:,0],atol=1e-6)
        extra={}
    else:
        import fitsio,torch
        from workflows.abacus_tweb.p10_build_phase_index import cartesian_points
        m=read(D/'inputs/FIELDS_READY.json')['phases'][ph]
        a=fitsio.read(m['source'],columns=['RA','DEC','Z','TARGETID'])
        z=a['Z'];xyz=cartesian_points(a['RA'],a['DEC'],z);angular=m['angular']
        f=np.load(D/'inputs'/f'{ph}.npz');t=np.load(D/'truth'/f'{ph}.npz')
        ok=t['eligible'];rows=f['parent'][ok];w=f['w'][ok];y=t['eigenvalues'][ok]
        np.testing.assert_array_equal(a['TARGETID'][rows],t['targetid'][ok])
        feat=np.column_stack([z[rows],np.log(f['density'][ok]),f['cap'][ok],np.log1p(f['distance'][ok])])
        ck=torch.load(B/'p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt',map_location='cpu',weights_only=False)
        raw=np.empty((len(ok),256,3),'f4')
        for i in range(16):
            p=np.load(D/'predictions'/f'{ph}_v2_{i}.npz')
            np.testing.assert_array_equal(p['targetid'],f['targetid'][i::16]);raw[i::16]=p['raw']
        raw=raw[ok];mu=raw.mean(1,keepdims=True)
        e=((mu+1.0013011472195785*(raw-mu))*np.asarray(ck['theta_std'])+np.asarray(ck['theta_mean'])).astype(float)
        e[:,:,1:]=np.logaddexp(0,e[:,:,1:])
        extra=dict(e=e.cumsum(2),core=f['core'][ok],ids=t['targetid'][ok])
    with np.load(angular) as g:
        pix=hp.vec2pix(256,*xyz[:,:3].T)
        use=g['support'][pix].astype(bool)&(g['domain'][pix]//2==xyz[:,3])
    use&=(z>0)&(z<.6)&~((z>=.585)&(z<.595))
    np.testing.assert_array_equal(xyz[rows,3],feat[:,2])
    radii=np.array([5.,10.,20.])/.6766
    counts=np.empty((len(rows),3))
    for cap in (0,1):
        tree=cKDTree(xyz[use&(xyz[:,3]==cap),:3])
        i=feat[:,2]==cap
        for j,r in enumerate(radii):
            counts[i,j]=tree.query_ball_point(xyz[rows[i],:3],r,return_length=True,workers=4)-use[rows[i]]
    assert (counts>=0).all()
    x=np.column_stack([feat,np.log1p(counts)-feat[:,1,None]-np.log(4*np.pi*radii**3/3)])
    np.savez(O/f'{ph}.npz',x=x,y=y,w=w,**extra)
    print(ph,len(y),flush=True)

if __name__=='__main__' and sys.argv[1]=='prepare':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(6) as pool:list(pool.map(prepare,['ph018','ph019']+phases))

def score():
    rng=np.random.default_rng(721)
    parts=[]
    for ph in phases:
        f=np.load(O/f'{ph}.npz')
        i=rng.choice(len(f['w']),min(20000,len(f['w'])),replace=False)
        parts.append(np.column_stack([f[k][i] for k in ('x','y','w')]))
    a=np.vstack(parts);x=a[:,:7];y=a[:,7:10];w=a[:,10];w=w/w.mean()
    d,q=dq(y);cls=(y>.2).sum(1)
    def groups(x):return 4*x[:,2]+np.digitize(x[:,0],[.25,.35,.45])
    curves={}
    for g in range(8):
        ix=np.flatnonzero(groups(x)==g);ix=ix[np.argsort(d[ix])]
        curves[g]=np.array([np.average(np.column_stack((d[i],q[i],np.eye(4)[cls[i]])),axis=0,weights=w[i]) for i in np.array_split(ix,100)])
    def ref(z,X,k=1):
        r=np.zeros_like(z,dtype=float)
        for g,c in curves.items():
            j=groups(X)==g;r[j]=np.interp(z[j],c[:,0],c[:,k])
        return r
    kw=dict(max_iter=100,max_leaf_nodes=31,early_stopping=False,random_state=721)
    models=[Reg(**kw).fit(x,t,sample_weight=w) for t in [d,q,q-ref(d,x)]]
    classifier=Cls(**kw).fit(x,cls,sample_weight=w)
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained')
    results={}
    for row,ph in zip(axes,['ph018','ph019']):
        f=np.load(O/f'{ph}.npz');X=f['x'];Y=f['y'];W=f['w'];e=f['e'];D0,Q=dq(Y);de,qe=dq(e)
        true=np.eye(4)[(Y>.2).sum(1)]
        p=np.stack([((e>.2).sum(2)==k).mean(1) for k in range(4)],1)
        obs=classifier.predict_proba(X)
        ctrl=np.column_stack([ref(D0,X,k) for k in range(2,6)])
        pp=np.column_stack([ref(de,X,k).mean(1) for k in range(2,6)])
        targets=[D0,Q,Q-ref(D0,X)]
        preds=[de.mean(1),qe.mean(1),(qe-ref(de,X)).mean(1)]
        counts=[m.predict(X) for m in models]
        _,core=np.unique(f['core'],return_inverse=True)
        def ci(diff):
            v=np.bincount(core,weights=W*diff);u=np.bincount(core,weights=W)
            boot=[]
            for _ in range(20):
                ix=rng.integers(len(v),size=(50,len(v)))
                boot.extend(v[ix].sum(1)/u[ix].sum(1))
            return [float(v.sum()/u.sum()),*np.quantile(boot,[.025,.975])]
        def avg(v):return float(np.average(v,weights=W))
        result=results[ph]=dict(n=len(W))
        for ax,t,pred,other,title in zip(row,targets,preds,counts,['Density δ','Shear q','Shear beyond density']):
            var=avg((t-avg(t))**2)
            r=lambda u:1-avg((t-u)**2)/var
            result[title]=dict(P12=r(pred),counts=r(other),gain_ci=ci(((other-t)**2-(pred-t)**2)/var),
                               vs_zero_ci=ci((t*t-(t-pred)**2)/var))
            for u,c,name in [(other,'#ce6723','Counts'),(pred,'#106694','P12-A')]:
                bins=np.array_split(np.argsort(t),20)
                mean=lambda a:[np.average(a[i],weights=W[i]) for i in bins]
                ax.plot(mean(t),mean(u),'o-',ms=4,color=c,label=f'{name}  R² {r(u):.3f}')
            lim=ax.get_xlim();ax.plot(lim,lim,'k--',lw=.8);ax.set_title(title);ax.legend(fontsize=9)
            ax.set_xlabel('True value');ax.set_ylabel(ph+'  ·  mean prediction')
        brier=lambda a,b:((a-b)**2).sum(1)
        result['class']=dict(P12=avg(brier(p,true)),counts=avg(brier(obs,true)),
            gain_ci=ci(brier(obs,true)-brier(p,true)),residual_gain_ci=ci(brier(true,ctrl)-brier(true-ctrl,p-pp)),
            acc_P12=avg(p.argmax(1)==true.argmax(1)),acc_counts=avg(obs.argmax(1)==true.argmax(1)))
        print(ph,result,flush=True)
    fig.suptitle('Can the galaxy distribution predict shear beyond density?\nTraining-only references · 20 bins of truth · dashed line is equality')
    fig.savefig(O/'shear.png',dpi=170)
    (O/'scores.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__' and sys.argv[1]=='score':score()
