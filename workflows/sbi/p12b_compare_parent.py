"""Matched physical-eigenvalue evaluation of the parent P12-B checkpoint."""
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from workflows.sbi.p12b_parent_ddp import Parent, Joint, CONFIG, READ, load_contract, arrays
from workflows.sbi.p12_sampling_model_v1 import eigenvalues
from workflows.sbi.lowz_fmpe_development import DEV

BASE = Path('/pscratch/sd/d/dkololgi/abacus')
ARCH = BASE/'p12a_dev_deploy_9205ab6'
PH = ('ph006','ph012','ph013')
MODELS = ('P12A','P12B')


def summarize(draws, truth):
    mean = draws.mean(1)
    # Disjoint independent member pairs estimate the ensemble self-distance.
    energy = np.linalg.norm(draws-truth[:,None],axis=-1).mean(1)
    energy -= .5*np.linalg.norm(draws[:,::2]-draws[:,1::2],axis=-1).mean(1)
    q = np.quantile(draws,[.05,.16,.84,.95],axis=1)
    return np.column_stack(((mean-truth)**2,energy,(q[1]<=truth)&(truth<=q[2]),
                            (q[0]<=truth)&(truth<=q[3])))


@torch.inference_mode()
def predict(rank,out):
    final=os.environ.get('P12_FINAL_CPU')=='1'
    if final:
        from workflows.sbi.prepare_cfm_lowz_inputs import require_compute
        require_compute()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS',2)) if final else 2)
    device='cpu' if final else 'cuda'
    if not final:torch.cuda.set_device(rank)
    run='p12b_joint16_tOhJbN5a' if final else 'p12b_parent_TGUqO8FZ'
    ck=torch.load(BASE/run/'fit/checkpoint.pt',map_location='cpu',weights_only=False)
    assert ck['cursor']==(1385456 if final else 90200)
    model=Joint(READ(CONFIG)).to(device).eval()
    model.load_state_dict(ck['model'])
    m,s,d=ck['transform']
    mean,std=[torch.tensor(v,device=device) for v in (m,s)]
    with load_contract('full') as loader:
        parent=Parent(loader)
        for ph in PH:
            rows=np.load(ARCH/(ph+'_rows.npz'))
            core,ids=rows['core'],rows['p']
            order=np.argsort(core,kind='stable')
            groups=np.split(order,np.flatnonzero(np.diff(core[order]))+1)
            result=[];indices=[]
            adapter=loader.field_adapter(ph)
            for group in groups[rank::4]:
                k=int(core[group[0]])
                if final:
                    parts=out/'parts'/ph
                    parts.mkdir(exist_ok=True,parents=True)
                    part=parts/f'{k}.npz'
                    if part.exists():
                        with np.load(part) as saved:
                            np.testing.assert_array_equal(saved['i'],group)
                            result.append(saved['metrics'])
                        indices.extend(group)
                        continue
                    if time.time()>=float(os.environ.get('P12_CPU_STOP','inf')):
                        return
                b=parent.patch(ph,k)
                a,_=adapter.authoritative(k)
                perm=np.argsort(a)
                take=perm[np.searchsorted(a[perm],ids[group])]
                np.testing.assert_array_equal(a[take],ids[group])
                b['points']=b['points'][...,take,:]
                x,pts,depth=arrays(b,device)
                h,loc=model.encoder(x,pts)
                torch.manual_seed(37000+int(ph[2:])*100000+k)
                z=torch.randn(256,len(group),3,device=device)
                t=model.flow.draw(h,loc,depth,d,z)
                draws=eigenvalues(t*std+mean).transpose(0,1).cpu().numpy()
                result.append(summarize(draws,b['truth'][take]))
                if final:
                    temp=part.with_suffix('.tmp.npz')
                    np.savez(temp,i=group,metrics=result[-1])
                    temp.replace(part)
                indices.extend(group)
            np.savez(out/f'{ph}_{rank}.npz',i=indices,metrics=np.concatenate(result))
            print(ph,rank,'done',flush=True)


def score(out):
    with np.load(DEV) as f:
        truth,weight,shell,parent=[f[k] for k in ('truth_eigenvalues','natural_weight','shell','parent_node_id')]
    from workflows.sbi.p12_train_base_response_fmpe import theta_to_eigenvalues
    ck=torch.load(BASE/'p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt',map_location='cpu',weights_only=False)
    tau=READ(ARCH/'DEPLOYMENT_RESULT.json')['configs']['adopted/fold']['tau']
    report={}
    for ph in PH:
        rows=np.load(ARCH/(ph+'_rows.npz'));ids=rows['idx']
        np.testing.assert_array_equal(parent[ids],rows['p'])
        w,y=weight[ids],truth[ids]
        report[ph]={}
        for label in MODELS:
            metrics=np.full((len(ids),10),np.nan)
            for rank in range(16 if label=='P12A' else 4):
                if label=='P12B':
                    with np.load(out/f'{ph}_{rank}.npz') as f:metrics[f['i']]=f['metrics']
                else:
                    with np.load(ARCH/'draws'/f'adopted_fold_rank{rank}.npz') as f:
                        _,i,j=np.intersect1d(ids,f['idx'],return_indices=True)
                        a=f['samples'][j]
                    mu=a.mean(1,keepdims=True)
                    draws=theta_to_eigenvalues((mu+tau*(a-mu))*np.asarray(ck['theta_std'])+np.asarray(ck['theta_mean']))
                    metrics[i]=summarize(draws,y[i])
            assert np.isfinite(metrics).all()
            avg=np.average(metrics,axis=0,weights=w)
            var=np.average((y-np.average(y,axis=0,weights=w))**2,axis=0,weights=w)
            report[ph][label]=dict(r2=(1-avg[:3]/var).tolist(),energy=avg[3],cov68=avg[4:7].tolist(),
                cov90=avg[7:].tolist(),shell68=[np.average(metrics[shell[ids]==j,4:7],axis=0,
                weights=w[shell[ids]==j]).tolist() for j in range(4)])
    (out/'scores.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    output=Path(os.environ['P12_COMPARE_OUT'])
    if 'LOCAL_RANK' in os.environ:predict(int(os.environ['LOCAL_RANK']),output)
    else:score(output)
