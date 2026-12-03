"""Fixed-budget seed-17 parent-view challenger fits."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from workflows.sbi.cfm_sampling_train_v2 import (
    View, Stage, load_training_batch, save_checkpoint, sha256, train_step)
import copy


REFERENCE_SHA = '89af9d15cd817deea5a0efa3c635e33a143805d1a3b460c1af4f1848aa4f679d'


class DomainLoss(torch.nn.Module):
    """Scatter tensors along the two-domain batch axis before constructing views."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, local, local_depth, wide, wide_depth, coarse, fine, noise, time):
        is_fine = self.model.stage == 'fine'
        return self.model.objective(View(local, local_depth), View(wide, wide_depth),
                                    fine if is_fine else coarse, coarse if is_fine else None,
                                    noise=noise, t=time).reshape(1)


def fit(stage, extend_coarse=False):
    if extend_coarse and stage != 'coarse':
        raise ValueError('Continuation requires the coarse stage')
    scratch = Path(os.environ['SCRATCH'])/'abacus'
    reference = scratch/'cfm_parent_panel_v2/62443861/DEPTH_REFERENCE.json'
    if sha256(reference) != REFERENCE_SHA:
        raise ValueError('Training reference changed')
    chart = json.loads(reference.read_text())
    entries = chart['sources']
    if len({r['path'] for r in entries}) != 960 or len(entries)!=960:
        raise ValueError('Incomplete panel')
    torch.set_num_threads(2)
    torch.manual_seed(17)
    samples = []
    for row in entries:
        if sha256(row['path']) != row['sha256']:
            raise ValueError('Input receipt changed')
        local,wide,coarse,fine = load_training_batch([row['path']],device='cpu')
        samples.append((local.structural,local.depth,wide.structural,wide.depth,coarse,fine))
    model = Stage(stage,chart['reference'][stage]).cuda()
    devices = torch.cuda.device_count()
    if devices not in (1,2):
        raise ValueError('One or two visible GPUs required for a two-domain batch')
    parallel = torch.nn.DataParallel(DomainLoss(model)) if devices==2 else None
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-5)
    epochs = {'coarse':16,'fine':32}[stage]
    dest = scratch/'cfm_parent_fit_v2'/os.environ['SLURM_JOB_ID']/stage
    dest.mkdir(parents=True,exist_ok=False)
    binding = dict(model_schema='cfm-sampling-model-v2',reference_sha256=REFERENCE_SHA,
                   source=os.environ['CFM_SOURCE_REV'],stage=stage,epochs=epochs,seed=17,
                   batch_size=2,gpus=devices,domains=960,view_bit=0,lr=[1e-4,1e-5],ema_decay=.999)
    step = 0
    limit = epochs * (len(samples)//2)
    if extend_coarse:
        parent = scratch/'cfm_parent_fit_v2/62462294/coarse/checkpoint_007680.pt'
        digest = sha256(parent)
        if digest != '1251ca0face9350e2ca2ac4b3a9f4293984efaa8823c7af4beadf0e12c5303dc':
            raise ValueError('Parent checkpoint changed')
        saved = torch.load(parent,map_location='cpu',weights_only=True)
        if saved['step']!=7680 or saved['stage']!=stage or saved['binding']['reference_sha256']!=REFERENCE_SHA:
            raise ValueError('Parent training state mismatch')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        if len(saved['cuda_rng']) != devices:
            raise ValueError('Continuation requires identical device count')
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        step = saved['step']
        limit = 20480
        binding.update(parent=str(parent),parent_sha256=digest,start_step=step,
                       terminal_step=limit,epochs=limit/(len(samples)//2),lr=[1e-5,1e-5])
    (dest/'BINDING.json').write_text(json.dumps(binding,indent=2))
    for epoch in range(step//(len(samples)//2),math.ceil(limit/(len(samples)//2))):
        order = np.random.default_rng(17+epoch).permutation(len(samples)).reshape(-1,2)
        for i,j in order:
            fields = [torch.cat((a,b)).cuda() for a,b in zip(samples[i],samples[j])]
            batch = (View(*fields[:2]),View(*fields[2:4]),*fields[4:])
            optimizer.param_groups[0]['lr'] = 1e-5 if extend_coarse else 1e-5 + 4.5e-5*(1+math.cos(math.pi*step/(epochs*len(order)-1)))
            objective = None
            if parallel is not None:
                target = fields[5] if stage=='fine' else fields[4]
                noise = torch.randn_like(target)
                time = torch.rand(len(target),device=target.device)
                objective = lambda: parallel(*fields,noise,time).mean()
            loss = train_step(model,ema,optimizer,batch,objective=objective)
            step += 1
            if step==1 or step%100==0:
                print(json.dumps(dict(step=step,loss=loss)),flush=True)
            if step == limit:
                break
        path = dest/f'checkpoint_{step:06d}.pt'
        temporary = path.with_suffix('.partial')
        save_checkpoint(temporary,model,ema,optimizer,step,binding)
        temporary.rename(path)
    (dest/'COMPLETE.json').write_text(json.dumps(dict(step=step,checkpoint=str(path),
                                        sha256=sha256(path),binding=binding),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('coarse','fine'))
    parser.add_argument('--extend-coarse', action='store_true')
    args=parser.parse_args()
    fit(args.stage,args.extend_coarse)
