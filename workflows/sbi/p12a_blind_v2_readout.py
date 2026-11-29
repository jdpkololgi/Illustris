"""Post-freeze only. Score the registered matched rows and save per-phase PNGs."""
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kstest
from tarp import get_tarp_coverage
from workflows.sbi.p12a_blind_v2_predict import CFG,B,read,sha256,require_compute,check
from workflows.sbi.lowz_fmpe_requirements import requirements,REQ_DOC
from workflows.sbi.p12_train_base_response_fmpe import report_samples,theta_to_eigenvalues,atomic_json
from workflows.sbi.p12_prepare_base_response_dataset import softplus_coordinates

def score(root,truthdir):
    require_compute();p=root/'predictions';dr=root/'inputs';cfg=read(CFG)
    seal=p/'BOTH_PHASES_FROZEN.json';m=read(seal)
    check(CFG,m['freeze_sha256']);check(dr/'FIELDS_READY.json',m['fields_sha256'])
    check(REQ_DOC,cfg['requirements'])
    expect={f'{ph}_{v}_{i}.npz' for ph in cfg['phases'] for v in ('v1','v2') for i in range(16)}
    assert set(m['artifacts'])==expect
    for key,h in m['artifacts'].items():check(p/key,h)
    # Truth linkage must independently verify native R7 at each galaxy position,
    # periodic-copy exclusions and one-to-one TARGETID membership, on both phases.
    t=read(truthdir/'TRUTH_JOIN_COMPLETE.json');assert t['prediction_freeze_sha256']==sha256(seal)
    out=root/'readout';out.mkdir(exist_ok=False)
    result={}
    for ph in cfg['phases']:
        with np.load(dr/(ph+'.npz')) as f:d=dict(f)
        rec=t['phases'][ph]
        assert rec['r7_own_galaxy_verified'] and rec['identity_verified']
        with np.load(check(truthdir/(ph+'.npz'),rec['sha256'])) as f:
            assert np.array_equal(f['targetid'],d['targetid'])
            ok=f['eligible'];assert ok.dtype==bool
            truth=f['eigenvalues'][ok]
        assert len(truth)>=10000 and np.isfinite(truth).all() and (np.diff(truth,axis=1)>=0).all()
        assert np.array_equal(np.unique(d['shell'][ok]),np.arange(4))
        ft,at=plt.subplots(figsize=(5,4));fs,axes=plt.subplots(1,3,figsize=(10,3.5),sharey=True)
        w=d['w'][ok];summary=result[ph]=dict(eligible=int(ok.sum()),excluded=int((~ok).sum()),truth_receipt=rec)
        for v,ck,h,tau in [
            ('v1',B/'p12a_oof_fmpe_20261128_f036ce3/seed_42/fmpe_estimator.pt',cfg['paired_reference']['fmpe_sha256'],cfg['paired_reference']['tau']),
            ('v2',B/'p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt',cfg['estimator'],cfg['tau'])]:
            c=torch.load(check(ck,h),map_location='cpu',weights_only=False)
            a=np.empty((len(ok),256,3),'f4');cx=np.empty((len(ok),7),'f4')
            for i in range(16):
                with np.load(p/f'{ph}_{v}_{i}.npz') as f:
                    assert np.array_equal(d['targetid'][i::16],f['targetid'])
                    a[i::16]=f['raw'];cx[i::16]=f['context']
            a=a[ok];cx=cx[ok];y=(softplus_coordinates(truth)-c['theta_mean'])/c['theta_std']
            report=report_samples(a,truth,cx[:,:3],y,c['theta_mean'],c['theta_std'],d['shell'][ok],d['cap'][ok],cx[:,-1],w,tau)
            mean=a.mean(1,keepdims=True);s=mean+tau*(a-mean)
            e=theta_to_eigenvalues(s*c['theta_std']+c['theta_mean'])
            ecp,alpha=get_tarp_coverage(s[:10000].transpose(1,0,2),y[:10000],norm=True,bootstrap=False,seed=42)
            delta=float(abs(ecp-alpha).max());at.plot(alpha,ecp,label=f'{v}: max deviation {delta:.3f}')
            ranks=(s<y[:,None,:]).mean(1)
            for ax,r,title in zip(axes,ranks.T,['λ₁','λ₂ − λ₁','λ₃ − λ₂']):
                ax.hist(r,bins=np.linspace(0,1,11),density=True,histtype='step',label=v);ax.set(title=title,xlabel='Truth rank')
            gates=dict(marginal=bool(np.all(abs(np.array(report['coverage68'])-.68)<=.03) and np.all(abs(np.array(report['coverage90'])-.90)<=.03)),
                shell=all(abs(x-.68)<=.06 for row in report['by_shell'].values() for x in row['coverage68']),
                mean=report['posterior_mean_r2'][0]>=report['base_r2'][0]-.02,sbc=all(x>.01 for x in report['sbc_ks_p']),tarp=delta<=.05)
            req=requirements(e,truth,w,cx,d['shell'][ok],d['cap'][ok],gates)
            # Independent paired draws for the second term of the energy score.
            energy=np.linalg.norm(e-truth[:,None,:],axis=-1).mean(1)-.5*np.linalg.norm(e[:,:128]-e[:,128:],axis=-1).mean(1)
            summary[v]=dict(report=report,requirements=req,gates=gates,tarp_max=delta,
                ks=[float(kstest(r,'uniform').statistic) for r in ranks.T],energy=float(np.average(energy,weights=w)))
        summary['v2_minus_v1']=dict(ks=(np.array(summary['v2']['ks'])-summary['v1']['ks']).tolist(),energy=summary['v2']['energy']-summary['v1']['energy'])
        at.plot([0,1],[0,1],'k:');at.set(title=f'{ph}: TARP',xlabel='Nominal coverage',ylabel='Empirical coverage');at.legend()
        for ax in axes:ax.axhline(1,color='k',ls=':');ax.legend()
        axes[0].set_ylabel('Rank density');fs.suptitle(f'{ph}: SBC (uniform = 1)')
        for fig,key in [(ft,'tarp'),(fs,'sbc')]:fig.tight_layout();fig.savefig(out/f'{ph}_{key}.png',dpi=160);plt.close(fig)
    atomic_json(out/'BLIND_RESULT.json',result)
if __name__=='__main__':score(Path(sys.argv[1]),Path(sys.argv[2]))
