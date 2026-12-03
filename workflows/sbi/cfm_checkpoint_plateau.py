"""Matched EMA objective on the 48 parent-view development windows."""
import json
import os
from pathlib import Path
import numpy as np
import h5py
import torch
from workflows.sbi.cfm_sampling_smoke_v2 import ROOT, coord, lowz, read_view, Stage, training_targets, pool, sha256


@torch.inference_mode()
def main():
    lowz.require_compute()
    base = Path(os.environ['SCRATCH'])/'abacus'
    out = base/'cfm_plateau'/os.environ['SLURM_JOB_ID']
    out.mkdir(parents=True,exist_ok=False)
    models = {}
    hashes = {}
    for stage,steps in [('coarse',[7680,15360,18240,20480]),('fine',[7680,11520,13440,15360])]:
        for step in steps:
            job = '62462296' if stage=='fine' else ('62462294' if step==7680 else '62464311')
            path = base/'cfm_parent_fit_v2'/job/stage/f'checkpoint_{step:06d}.pt'
            record = torch.load(path,map_location='cpu',weights_only=True)
            assert record['step']==step and record['stage']==stage
            model = Stage(stage,1.)
            model.load_state_dict(record['ema'])
            model.eval()
            models[stage,step] = model.cuda()
            hashes[f'{stage}_{step}']=sha256(path)
    results=score(models)
    (out/'COMPLETE.json').write_text(json.dumps(dict(hashes=hashes,results=results)))


@torch.inference_mode()
def score(models):
    results=[]
    for phase in ('ph006','ph012','ph013'):
        panel=lowz.read_json(ROOT/'data'/phase/'COMPLETE.json')
        assert panel['passed'] and len(panel['pairs'])==16
        for cap in ('NGC','SGC'):
            obs=lowz.read_json(coord.ROOT/'observations'/phase/(cap+'_COMPLETE.json'))['outputs'][0]
            assert sha256(obs['path'])==obs['sha256']
            with h5py.File(obs['path']) as raw:
                wide={}
                for name in ('counts','expected_counts_random','support_random'):
                    ds=raw[name]
                    shape=(np.asarray(ds.shape)+3)//4
                    value=np.empty(shape,dtype='f4')
                    for i in range(0,shape[0],4):
                        slab=ds[4*i:4*i+16]
                        slab=np.pad(slab,[(0,(-n)%4) for n in slab.shape])
                        pooled=pool(slab,4)
                        value[i:i+len(pooled)]=pooled/(64 if name=='support_random' else 1)
                    wide[name]=value
                for row in (r for r in panel['pairs'] if r['cap']==cap):
                    pair=row['pair_id'];mid=np.array(row['center'])+[16,0,0]
                    local=read_view(raw,mid,'fine','cuda'); w=read_view(wide,mid,'coarse','cuda')
                    tr=lowz.read_json(ROOT/'data'/phase/pair/'TARGETS.json')
                    assert tr['passed'] and sha256(tr['output']['path'])==tr['output']['sha256']
                    with np.load(tr['output']['path']) as f:
                        c,u=training_targets(*(torch.as_tensor(f[k],device='cuda')[None,None] for k in ('rho','coarse_wide')))
                    for stage in ('fine','coarse'):
                        y=u if stage=='fine' else c
                        for j,t in enumerate((.125,.375,.625,.875)):
                            generator=torch.Generator(device='cuda').manual_seed(171717+panel['pairs'].index(row)*4+j+int(phase[2:])*1000)
                            noise=torch.randn(y.shape,device='cuda',generator=generator)
                            for (s,step),m in models.items():
                                if s!=stage:continue
                                loss=m.objective(local,w,y,c if stage=='fine' else None,
                                                 noise=noise,t=y.new_tensor([t]),validation=True)
                                results.append(dict(phase=phase,cap=cap,pair=pair,time=t,stage=stage,step=step,loss=float(loss)))
                    print(pair,flush=True)
    assert len(results)==48*4*len(models)
    return results


if __name__=='__main__':main()
