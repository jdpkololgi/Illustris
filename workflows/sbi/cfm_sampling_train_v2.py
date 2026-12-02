"""Training interface for the isolated challenger; no scheduler operations.

Input construction and the training-only depth reference must pass the paired
input gate before this interface is used for a scientific fit. Old normalized
OBSERVATIONS.npz arrays are deliberately not accepted.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from workflows.sbi.cfm_sampling_model_v2 import View, Stage, training_targets


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def load_training_batch(paths, device='cuda'):
    """Read prepared, hash-bound training products, never legacy channels.

    Each receipt binds the view, parent-window geometry, OOF response and truth.
    Receipts are generated on compute; this loader does not fit selection.
    """
    policy=json.loads(Path('configs/shared_phase_policy_20261027.json').read_text())
    values=[]
    for path in paths:
        r=json.loads(Path(path).read_text())
        if r['schema']!='cfm-sampling-training-v2' or r['phase'] not in policy['training']:
            raise PermissionError('Training-only v2 products required')
        if (r['selection_omitted_phase']!=r['phase'] or
                set(r['selection_fit_phases'])!=set(policy['training'])-{r['phase']}):
            raise PermissionError('OOF response mismatch')
        for key in ('view_manifest_sha256','window_sha256','selection_sha256','target_sha256'):
            if len(r[key])!=64:raise ValueError('Missing binding: '+key)
        payload=Path(r['payload']['path'])
        if sha256(payload)!=r['payload']['sha256']:raise ValueError('Payload changed')
        with np.load(payload,allow_pickle=False) as f:
            values.append(tuple(np.array(f[k]) for k in (
                'local_structure','local_depth','wide_structure','wide_depth','rho','coarse_wide')))
    if not values:raise ValueError('Empty batch')
    a=[torch.as_tensor(np.stack(v),dtype=torch.float32,device=device) for v in zip(*values)]
    local,wide=View(a[0],a[1]),View(a[2],a[3])
    coarse,fine=training_targets(a[4],a[5])
    return local,wide,coarse,fine


def make_training(stage, reference_receipt, lr=1e-4):
    r=json.loads(Path(reference_receipt).read_text())
    policy=json.loads(Path('configs/shared_phase_policy_20261027.json').read_text())
    if (r['schema']!='cfm-sampling-depth-reference-v2' or
            set(r['fit_phases'])!=set(policy['training']) or not r['input_gate_passed']):
        raise PermissionError('Bound, gated training-only depth reference required')
    model=Stage(stage,r['reference'][stage])
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    return model,ema,torch.optim.AdamW(model.parameters(),lr=lr)


def train_step(model,ema,optimizer,batch,*,decay=.999,noise=None,t=None):
    """One update; true coarse is permitted only for fine training supervision."""
    if not 0<=decay<1:raise ValueError('Invalid EMA decay')
    local,wide,coarse,fine=batch
    model.train();optimizer.zero_grad(set_to_none=True)
    loss=model.objective(local,wide,coarse if model.stage=='coarse' else fine,
                         coarse_log=None if model.stage=='coarse' else coarse,
                         noise=noise,t=t)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        for p,q in zip(ema.parameters(),model.parameters()):p.lerp_(q,1-decay)
        for p,q in zip(ema.buffers(),model.buffers()):p.copy_(q)
    return float(loss.detach())


def save_checkpoint(path,model,ema,optimizer,step,binding):
    """New destination only. Caller owns resource approval and run receipt."""
    if not isinstance(step,int) or step<1:raise ValueError('Positive completed step required')
    if binding.get('model_schema')!='cfm-sampling-model-v2':raise ValueError('Missing v2 binding')
    # Exclusive creation cannot overwrite baseline, challenger, or active run files.
    with open(path,'xb') as f:
        torch.save(dict(schema='cfm-sampling-model-v2',stage=model.stage,step=step,
                        model=model.state_dict(),ema=ema.state_dict(),
                        optimizer=optimizer.state_dict(),binding=binding,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []),f)
