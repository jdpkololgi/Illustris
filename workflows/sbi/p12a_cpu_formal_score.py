"""Score fixed P12-A views without resampling the posterior or changing rows."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

BASE=Path('/pscratch/sd/d/dkololgi/abacus')
ROOT=BASE/'p12a_formal_62754069'
CENSUS=BASE/'p12a_cpu_census_62753301/CENSUS_COMPLETE.json'
DIGEST='124f24acd82e15427912491ed8b5e58b57146f1660b2a2ee1172ffd156df7ae4'
ARMS=[(0,0)]+[(b,s) for b in range(1,10) for s in (0,1)]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def reduce_core(item):
    path,ids,sh=item
    with np.load(path) as f:
        np.testing.assert_array_equal(f['ids'],ids)
        np.testing.assert_array_equal(f['shell'],sh)
        y=f['truth'].astype('d');w=f['weight'].astype('d')
        assert y.shape==(len(ids),3) and w.shape==(len(ids),) and np.isfinite(y).all()
        assert np.isfinite(w).all() and (w>=0).all() and (np.diff(y,axis=1)>=0).all()
        group=4*sh.astype(int)+(y>.2).sum(1)
        def sums(x):
            return np.stack([np.bincount(group,weights=w*v,minlength=16) for v in x.T],-1).reshape(4,4,-1)
        fixed=sums(np.column_stack((np.ones(len(w)),y,y*y)))
        metrics=[];hist=[]
        for b,s in ARMS:
            e=f[f'eig_{b}_{s}']
            assert e.shape==(len(w),256,3) and np.isfinite(e).all() and (np.diff(e,axis=2)>=0).all()
            q=np.quantile(e,[.05,.16,.25,.75,.84,.95],axis=1)
            bias=e.mean(1,dtype='d')-y
            # Fair energy estimator using disjoint pairs of exchangeable draws.
            energy=np.linalg.norm(e-y[:,None,:],axis=2).mean(1)-.5*np.linalg.norm(e[:,:128]-e[:,128:],axis=2).mean(1)
            cov=lambda a,b:(q[a]<=y)&(y<=q[b])
            metrics.append(sums(np.column_stack((bias,cov(0,5),cov(2,3),q[5]-q[0],q[3]-q[2],energy,(e[:,:,0]>.2).mean(1),cov(1,4)))))
            ranks=(e<y[:,None,:]).sum(1)
            # Exact weighted physical marginal rank histograms by shell and true class.
            hist.append(np.stack([np.bincount(group*257+col,weights=w,minlength=16*257).reshape(4,4,257) for col in ranks.T],2))
        return fixed,np.array(metrics),np.array(hist)

def div(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(a.shape,b.shape),np.nan),where=b>0)

def gate(f,m):
    # (...,shell,class,column) -> (...,shell,7); m is an arm minus parent.
    t=f.sum(-2); w=t[...,:1]
    sd=np.sqrt(np.maximum(0,div(t[...,4:7],w)-div(t[...,1:4],w)**2))
    avg=div(m.sum(-2),w)
    disc=div(m[...,3,16],f[...,3,0])-div(m[...,0,16],f[...,0,0])
    return np.concatenate((div(avg[...,:3],sd),avg[...,3:6],disc[...,None]),-1)

def main():
    assert sha(CENSUS)==DIGEST
    rec=json.loads(CENSUS.read_text());ph=('ph006','ph012','ph013')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    out=BASE/('p12a_scores_'+os.environ['SLURM_ARRAY_JOB_ID'])/ph
    out.mkdir(parents=True,exist_ok=False)
    fixed=[];mets=[];sizes=[];n=0
    hsum=np.zeros((19,4,4,3,257))
    with ProcessPoolExecutor(max_workers=32) as pool:
        for cap in ('SGC','NGC'):
            r=next(v for v in rec['caps'] if v['phase']==ph and v['cap']==cap)
            assert sha(r['path'])==r['sha256']
            with np.load(r['path']) as f:core,ids,sh=(f[k] for k in ('core','targetid','shell'))
            cs,ix,count=np.unique(core,return_index=True,return_counts=True)
            assert np.array_equal(core,np.repeat(cs,count)) and len(np.unique(ids))==len(ids)==r['rows']
            d=ROOT/ph/cap
            assert {p.stem for p in d.glob('*.npz')}==set(map(str,cs))
            receipts=[json.loads(p.read_text()) for p in d.glob('shard_*.json')]
            assert len(receipts)==32 and all(p['census']==DIGEST for p in receipts)
            np.testing.assert_array_equal(sorted(k for p in receipts for k in p['cores']),cs)
            for start in range(0,len(cs),64):
                batch=((d/f'{k}.npz',ids[i:i+l],sh[i:i+l]) for k,i,l in zip(cs[start:start+64],ix[start:start+64],count[start:start+64]))
                for f,m,h in pool.map(reduce_core,batch):
                    fixed.append(f);mets.append(m);hsum+=h
            sizes.append(len(cs));n+=len(ids);print(ph,cap,'verified',len(ids),flush=True)
    F=np.array(fixed);M=np.array(mets); del fixed,mets
    f=F.sum(0);m=M.sum(0)
    np.savez(out/'weighted_sums.npz',fixed=f,metrics=m,physical_rank_hist=hsum,arms=ARMS)
    # Aggregate only the columns needed for the registered bootstrap.
    # Each row of the bootstrap matrix resamples whole cores within each cap.
    sel=[0,1,2,3,4,5,16]
    G=M[:,1::2]-M[:,:1];G=G[...,sel]; del M
    def compact_gate(ff,gg):
        t=ff.sum(-2); w=t[...,:1]
        sd=np.sqrt(np.maximum(0,div(t[...,4:7],w)-div(t[...,1:4],w)**2))
        avg=div(gg.sum(-2),w)
        disc=div(gg[...,3,6],ff[...,3,0])-div(gg[...,0,6],ff[...,0,0])
        return np.concatenate((div(avg[...,:3],sd),avg[...,3:6],disc[...,None]),-1)
    g=compact_gate(f,G.sum(0))
    rng=np.random.default_rng(12851);rep=[]
    for _ in range(80):
        weights=np.concatenate([rng.multinomial(k,np.full(k,1/k),size=25) for k in sizes],axis=1).astype('d')
        ff=(weights@F.reshape(len(F),-1)).reshape(25,1,4,4,7)
        gg=(weights@G.reshape(len(F),-1)).reshape(25,9,4,4,7)
        rep.append(compact_gate(ff,gg))
    boot=np.concatenate(rep);se=boot.std(0,ddof=1)
    deviation=np.divide(boot-g,se,out=np.zeros_like(boot),where=se>0)
    # Protect all three seeds simultaneously within each profile and phase.
    limits=np.array([.05]*3+[.03]*3+[.05])
    verdict=[]
    lower=np.empty_like(g);upper=lower.copy()
    for profile in range(3):
        ix=np.arange(profile,9,3);z=np.quantile(np.max(abs(deviation[:,ix]),axis=(1,2,3)),.95)
        lo=g[ix]-z*se[ix];hi=g[ix]+z*se[ix];lower[ix]=lo;upper[ix]=hi
        ok=(lo>=-limits)&np.isfinite(hi);ok[...,:3]&=hi[...,:3]<=limits[:3]
        fail=(hi < -limits);fail[...,:3]|=lo[...,:3]>limits[:3]
        verdict.append('fails' if fail.any() else ('within margins' if ok.all() else 'inconclusive'))
    np.savez(out/'bands.npz',estimate=g,lower=lower,upper=upper)
    byshell=div(m.sum(2),f.sum(1)[:,:1])
    bias=byshell[...,:3];gap=np.diff(bias,axis=-1)
    r3=np.ptp(np.concatenate((bias,gap),axis=-1),axis=1)
    np.savez(out/'shell_scores.npz',absolute=byshell,change=byshell-byshell[:1],
             by_true_class=div(m,f[None,...,:1]),r3_shell_span=r3,
             r3_shell_within=r3<=np.array([.0092,.0216,.0546,.0124,.0084]))
    (out/'COMPLETE.json').write_text(json.dumps(dict(phase=ph,rows=n,cores=sum(sizes),census=DIGEST,
        profiles=['uniform','radial_low','radial_high'],decision=verdict,
        columns='bias[3], cov90[3], cov50[3], width90[3], width50[3], energy, Pknot, cov68[3]',
        bands='seed-major matched arms; shells; standardized delta bias[3], delta cov90[3], delta knot-minus-void Pknot',
        note='Physical SBC rank counts. R3 shell component only. Development, not independent confirmation.'),indent=2))

if __name__=='__main__':main()
