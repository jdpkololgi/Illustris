"""Bounded full-size GPU gradient and checkpoint restart gate on saved real patches.

Tiny fits are implementation checks, never scientific checkpoints for deployment.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import numpy as np
import torch
from workflows.sbi.p12_sampling_train_v1 import READ, CONFIG, sha, save, arrays
from workflows.sbi.p12_sampling_model_v1 import Encoder, Posterior, ordered_theta


def main():
    p=argparse.ArgumentParser();p.add_argument('--loader',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from workflows.sbi.prepare_cfm_lowz_inputs import require_compute
    require_compute()
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    r=READ(a.loader/'COMPLETE.json')
    if not r['pass_loader']:raise ValueError('loader gate not passed')
    rec=next(s for s in r['records'] if s['phase']=='ph000' and s['cap']==1 and s['view']==0)
    if sha(rec['path'])!=rec['sha256']:raise ValueError('patch changed')
    with np.load(rec['path']) as f:b={k:f[k] for k in f.files}
    b['points']=torch.tensor(b['points'])
    x,points,depth=arrays(b,'cuda')
    truth=ordered_theta(torch.tensor(b['truth'],device='cuda',dtype=torch.float32))
    mean=truth.mean(0);sd=truth.std(0).clamp_min(1e-5);truth=(truth-mean)/sd
    reference=float(depth.median());weight=torch.tensor(b['weight'],device='cuda')
    c=READ(CONFIG);a.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(c['seed'])
    enc=Encoder(c['unet_base'],c['latent_dimensions']).cuda()
    opt=torch.optim.AdamW(enc.parameters(),lr=c['encoder_learning_rate'])
    for i in range(2):
        opt.zero_grad();_,loc=enc(x,points)
        loss=((loc-truth).square().mean(-1)*weight).sum()/weight.sum()
        loss.backward();opt.step()
    initial={k:v.detach().cpu().clone() for k,v in enc.state_dict().items()}
    del enc,opt
    reports=[]
    for mode in ('joint','frozen'):
        def make():
            torch.manual_seed(c['seed'])
            enc=Encoder(c['unet_base'],c['latent_dimensions']).cuda();enc.load_state_dict(initial)
            enc.requires_grad_(mode=='joint')
            flow=Posterior(c['latent_dimensions'],c['head_hidden']).cuda()
            groups=[dict(params=flow.parameters(),lr=c['posterior_learning_rate'])]
            if mode=='joint':groups.append(dict(params=enc.parameters(),lr=c['encoder_learning_rate']))
            return enc,flow,torch.optim.AdamW(groups)
        def step(enc,flow,opt,i):
            torch.manual_seed(112+i);opt.zero_grad()
            with torch.set_grad_enabled(mode=='joint'):h,loc=enc(x,points)
            loss=(flow.loss(truth,h,loc,depth,reference)*weight).sum()/weight.sum()
            if not torch.isfinite(loss):raise ValueError('nonfinite loss')
            loss.backward();opt.step()
            return float(loss.detach())
        enc,flow,opt=make();step(enc,flow,opt,0)
        path=a.output/(mode+'_interrupted.pt')
        save(dict(encoder=enc.state_dict(),posterior=flow.state_dict(),optimizer=opt.state_dict(),cursor=1),path)
        loss=step(enc,flow,opt,1)
        expected=({k:v.detach().cpu().clone() for k,v in enc.state_dict().items()},
                  {k:v.detach().cpu().clone() for k,v in flow.state_dict().items()})
        changed=any(not torch.equal(initial[k],v) for k,v in expected[0].items())
        if changed!=(mode=='joint'):raise ValueError('incorrect encoder update behavior')
        del enc,flow,opt
        enc,flow,opt=make();state=torch.load(path,map_location='cuda',weights_only=False)
        enc.load_state_dict(state['encoder']);flow.load_state_dict(state['posterior']);opt.load_state_dict(state['optimizer'])
        step(enc,flow,opt,1)
        for model,values in zip((enc,flow),expected):
            for k,v in model.state_dict().items():torch.testing.assert_close(v.cpu(),values[k],rtol=0,atol=0)
        reports.append(dict(mode=mode,encoder_changed=changed,exact_restart=True,loss=loss))
        print(json.dumps(reports[-1]),flush=True)
        del enc,flow,opt,state,expected
    result=dict(pass_gpu=True,pilot_only=True,scope='two updates, not convergence or calibration',
                loader_sha=sha(a.loader/'COMPLETE.json'),patch_sha=rec['sha256'],reports=reports,
                max_cuda_bytes=torch.cuda.max_memory_allocated(),job=os.environ['SLURM_JOB_ID'])
    (a.output/'COMPLETE.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
