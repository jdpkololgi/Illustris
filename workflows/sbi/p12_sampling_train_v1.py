"""Compute-node preparation, encoder/joint/frozen training and resume.

No scheduler calls. Every invocation requires an explicit update budget.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from workflows.sbi.p12_sampling_loader_v1 import ROOT, READ, checked, load_contract, ViewCap
from workflows.sbi.p12_sampling_model_v1 import Encoder, Posterior, ordered_theta
from shared.deterministic_interpolation import sample_points_trilinear

CONFIG=ROOT/'configs/p12_sampling_challengers_v1.json'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(value,path):
    temp=path.with_suffix('.tmp')
    torch.save(value,temp);os.replace(temp,path)
def arrays(batch,device):
    x=torch.as_tensor(batch['x'][None],device=device)
    pt=batch['points'].to(device)
    d=torch.as_tensor(batch['depth'][None,None],device=device)
    dep=sample_points_trilinear(d,pt)[0,0]
    return x,pt,dep

class Patches:
    def __init__(self,loader,views):
        self.loader,self.views=loader,views
        self.cache=OrderedDict()
    def get(self,phase,core,bit):
        cap=int(self.loader.field_adapter(phase).core_cap[core]);key=(phase,cap)
        if key not in self.cache:
            if self.cache:self.cache.popitem(last=False)
            self.cache[key]=ViewCap(self.loader,self.views,*key)
        return self.cache[key].patch(core,bit)

def preparation(args,loader,patches):
    """Fixed training-only panel for ordered-target transform and depth reference."""
    rng=np.random.default_rng(421201)
    yy=[];dd=[]
    for ph in loader.training_phases:
        cores=loader._array(ph,'training_core_id.npy')
        for core in rng.choice(cores,min(2,len(cores)),replace=False):
            b=patches.get(ph,int(core),0)
            if not len(b['ids']):continue
            take=rng.choice(len(b['ids']),min(1024,len(b['ids'])),replace=False)
            yy.append(ordered_theta(torch.tensor(b['truth'][take])).numpy())
            dd.extend(arrays(b,'cpu')[2][take].numpy())
    y=np.concatenate(yy)
    sd=y.std(0);ref=float(np.median(dd))
    if (sd<=0).any() or ref<=0:raise ValueError('degenerate training transform')
    dst=args.output;dst.mkdir(parents=True,exist_ok=False)
    record=dict(fit=args.fit,fit_phases=list(loader.training_phases),theta_mean=y.mean(0).tolist(),
                theta_std=sd.tolist(),depth_reference=ref,rows=len(y),
                config_sha=sha(CONFIG),contract_sha=sha(loader.root/'TRAINING_LOADER_READY.json'),
                view_recipe_sha=sha(ROOT/READ(CONFIG)['shared_views']),
                selection_sha=sha(loader.root/'transforms/field/selection_manifest.json'))
    (dst/'transforms.json').write_text(json.dumps(record,indent=2))

def train(args,loader,patches):
    c=READ(CONFIG);transform=READ(args.transforms)
    if transform['fit']!=args.fit or transform['fit_phases']!=list(loader.training_phases):
        raise ValueError('transform phase leakage')
    for key,path in [('config_sha',CONFIG),('contract_sha',loader.root/'TRAINING_LOADER_READY.json'),
                     ('view_recipe_sha',ROOT/c['shared_views']),
                     ('selection_sha',loader.root/'transforms/field/selection_manifest.json')]:
        if transform[key]!=sha(path):raise ValueError('transform binding changed')
    torch.manual_seed(c['seed'])
    encoder=Encoder(c['unet_base'],c['latent_dimensions']).to(args.device)
    posterior=Posterior(c['latent_dimensions'],c['head_hidden']).to(args.device)
    init_sha=None
    if args.init:
        init=torch.load(args.init,map_location=args.device,weights_only=False)
        if init['binding']['fit']!=args.fit or init['binding']['mode']!='encoder':
            raise ValueError('posterior initialization must be matching supervised encoder')
        if init['binding']['transforms_sha']!=sha(args.transforms):
            raise ValueError('initialization transform mismatch')
        encoder.load_state_dict(init['encoder']);init_sha=sha(args.init)
    elif args.mode!='encoder':
        raise ValueError('joint/frozen fits require identical supervised initialization')
    encoder.requires_grad_(args.mode!='frozen')
    groups=[dict(params=encoder.parameters(),lr=c['encoder_learning_rate'])] if args.mode!='frozen' else []
    if args.mode!='encoder':groups.append(dict(params=posterior.parameters(),lr=c['posterior_learning_rate']))
    opt=torch.optim.AdamW(groups,weight_decay=.0001)
    source_sha={str(p.relative_to(ROOT)):sha(p) for p in (
        Path(__file__),ROOT/'workflows/sbi/p12_sampling_loader_v1.py',ROOT/'workflows/sbi/p12_sampling_model_v1.py',
        ROOT/'workflows/sbi/cfm_sampling_views_v1.py',ROOT/'workflows/sbi/p12a_cic_response_basis.py')}
    views_sha={str(p.relative_to(args.views)):sha(p) for p in sorted(args.views.glob('*/*.json'))}
    binding=dict(mode=args.mode,fit=args.fit,config_sha=sha(CONFIG),transforms_sha=sha(args.transforms),
                 init_sha=init_sha,sources=source_sha,views=views_sha,seed=c['seed'])
    args.output.mkdir(parents=True,exist_ok=True);ck=args.output/'checkpoint.pt'
    # One owner, also across two Slurm allocations accidentally using the same output.
    import fcntl
    lock=(args.output/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cursor=0
    if ck.exists():
        if not args.resume:raise FileExistsError('explicit --resume required')
        state=torch.load(ck,map_location=args.device,weights_only=False)
        if state['binding']!=binding:raise ValueError('resume binding changed')
        encoder.load_state_dict(state['encoder']);posterior.load_state_dict(state['posterior'])
        opt.load_state_dict(state['optimizer']);cursor=state['cursor']
    elif any(p.name!='.lock' for p in args.output.iterdir()):
        raise FileExistsError('output not empty')
    mean=torch.tensor(transform['theta_mean'],device=args.device,dtype=torch.float32)
    sd=torch.tensor(transform['theta_std'],device=args.device,dtype=torch.float32)
    refs=loader.training_epoch(seed=c['seed'],epoch=1)
    def checkpoint():
        save(dict(binding=binding,encoder=encoder.state_dict(),posterior=posterior.state_dict(),
                  optimizer=opt.state_dict(),cursor=cursor),ck)
    while cursor<args.updates:
        epoch=cursor//len(refs)+1
        refs=loader.training_epoch(seed=c['seed'],epoch=epoch)
        ref=refs[cursor%len(refs)];bit=c['training_views'][cursor%10]
        b=patches.get(ref.phase,ref.core_id,bit)
        if not len(b['ids']):
            cursor+=1;continue
        torch.manual_seed(c['seed']+cursor+100000)
        x,pt,depth=arrays(b,args.device)
        w=torch.as_tensor(b['weight'],device=args.device)
        if not torch.isfinite(w).all() or (w<=0).any():raise ValueError('invalid row weights')
        truth=torch.as_tensor(b['truth'],device=args.device,dtype=torch.float32)
        theta=(ordered_theta(truth)-mean)/sd
        opt.zero_grad()
        with torch.set_grad_enabled(args.mode!='frozen'):h,loc=encoder(x,pt)
        lossrow=(loc-theta).square().mean(-1) if args.mode=='encoder' else posterior.loss(
            theta,h,loc,depth,transform['depth_reference'])
        loss=(w*lossrow).sum()/w.sum()*ref.phase_objective_scale
        if not torch.isfinite(loss):raise ValueError('nonfinite loss')
        loss.backward()
        grads=[p.grad for p in encoder.parameters() if p.grad is not None]
        if args.mode=='joint' and not any(torch.count_nonzero(g) for g in grads):
            raise ValueError('posterior gradient did not reach encoder')
        if args.mode=='frozen' and grads:raise ValueError('frozen encoder received gradients')
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],c['gradient_clip'],error_if_nonfinite=True)
        probe=next(encoder.unet.parameters())
        before=probe.detach().clone() if args.mode=='joint' else None
        opt.step();cursor+=1
        delta=float((probe.detach()-before).abs().max()) if before is not None else None
        if args.mode=='joint' and not delta:
            raise ValueError('joint optimizer did not change encoder weights')
        with (args.output/'updates.jsonl').open('a') as f:
            f.write(json.dumps(dict(cursor=cursor,phase=ref.phase,core=ref.core_id,view=bit,
                                    rows=len(w),loss=float(loss.detach()),encoder_max_delta=delta))+'\n')
        if cursor%25==0:checkpoint()
    checkpoint()
    (args.output/'SEGMENT_COMPLETE.json').write_text(json.dumps(dict(cursor=cursor,binding=binding),indent=2))
    lock.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['prepare','encoder','joint','frozen'],required=True)
    p.add_argument('--fit',default='full');p.add_argument('--views',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--transforms',type=Path)
    p.add_argument('--init',type=Path);p.add_argument('--device',default='cuda')
    p.add_argument('--updates',type=int);p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    from workflows.sbi.prepare_cfm_lowz_inputs import require_compute
    require_compute()
    if a.mode!='prepare' and (not a.updates or a.updates<=0 or a.transforms is None):
        p.error('explicit positive --updates and --transforms required')
    torch.set_num_threads(2)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    with load_contract(a.fit) as loader:
        patches=Patches(loader,a.views)
        if a.mode=='prepare':preparation(a,loader,patches)
        else:train(a,loader,patches)
if __name__=='__main__':main()
