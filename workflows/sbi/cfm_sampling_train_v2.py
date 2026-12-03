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


def validated_receipt(path):
    policy=json.loads(Path('configs/shared_phase_policy_20261027.json').read_text())
    r=json.loads(Path(path).read_text())
    if r['schema']!='cfm-sampling-training-v2' or r['phase'] not in policy['training']:
        raise PermissionError('Training-only v2 products required')
    if (r['selection_omitted_phase']!=r['phase'] or
            set(r['selection_fit_phases'])!=set(policy['training'])-{r['phase']}):
        raise PermissionError('OOF response mismatch')
    for key in ('view_manifest_sha256','window_sha256','selection_sha256','target_sha256'):
        if len(r[key])!=64:raise ValueError('Missing binding: '+key)
    if sha256(r['payload']['path'])!=r['payload']['sha256']:raise ValueError('Payload changed')
    return r


def load_training_batch(paths, device='cuda'):
    """Read prepared, hash-bound training products, never legacy channels.

    Each receipt binds the view, parent-window geometry, OOF response and truth.
    Receipts are generated on compute; this loader does not fit selection.
    """
    values=[]
    for path in paths:
        r=validated_receipt(path)
        payload=Path(r['payload']['path'])
        with np.load(payload,allow_pickle=False) as f:
            values.append(tuple(np.array(f[k]) for k in (
                'local_structure','local_depth','wide_structure','wide_depth','rho','coarse_wide')))
    if not values:raise ValueError('Empty batch')
    a=[torch.as_tensor(np.stack(v),dtype=torch.float32,device=device) for v in zip(*values)]
    local,wide=View(a[0],a[1]),View(a[2],a[3])
    coarse,fine=training_targets(a[4],a[5])
    return local,wide,coarse,fine


def fit_depth_reference(paths,destination,input_gate_receipt,panel_manifest):
    """Streaming observation-only fit; no development samples or target arrays.

    Average expected depth over supported training cells, then equally over
    phase/cap groups. Caller must supply the registered complete parent panel.
    The receipt records the exact panel; it cannot silently overwrite a fit.
    """
    gate=json.loads(Path(input_gate_receipt).read_text())
    if not gate.get('passed'):raise ValueError('Input gate has not passed')
    panel=json.loads(Path(panel_manifest).read_text())
    registered=[(r['phase'],r['cap'],r['pair_id']) for r in panel['samples']]
    if not registered or len(set(registered))!=len(registered):raise ValueError('Invalid registered panel')
    policy=json.loads(Path('configs/shared_phase_policy_20261027.json').read_text())
    groups={};seen=set();sources=[]
    for path in paths:
        r=validated_receipt(path);key=(r['phase'],r['cap']);sample=(*key,r['pair_id'])
        if r.get('view_bit')!=0 or sample in seen:raise ValueError('Unique parent views required')
        seen.add(sample);stats=groups.setdefault(key,np.zeros((2,2),dtype='f8'))
        with np.load(r['payload']['path'],allow_pickle=False) as f:
            for i,prefix in enumerate(('wide','local')):
                depth=f[prefix+'_depth'];valid=f[prefix+'_structure'][1:2]>0
                if depth.shape!=valid.shape or not np.isfinite(depth).all() or (depth<0).any():
                    raise ValueError('Invalid fitted depth')
                stats[i]+=(depth[valid].sum(dtype='f8'),int(valid.sum()))
        sources.append(dict(path=str(path),sha256=sha256(path)))
    required={(p,c) for p in policy['training'] for c in ('NGC','SGC')}
    if seen!=set(registered) or set(groups)!=required or any((s[:,1]<=0).any() for s in groups.values()):
        raise ValueError('All training phases and both caps with support required')
    refs=np.mean([s[:,0]/s[:,1] for s in groups.values()],axis=0)
    if not np.isfinite(refs).all() or (refs<=0).any():raise ValueError('Invalid reference')
    result=dict(schema='cfm-sampling-depth-reference-v2',fit_phases=policy['training'],
                reference=dict(zip(('coarse','fine'),refs.tolist())),input_gate_passed=True,
                input_gate_sha256=sha256(input_gate_receipt),sources=sources,
                panel_manifest_sha256=sha256(panel_manifest),
                estimator='supported-cell expected-depth mean; equal phase/cap weight')
    with open(destination,'x') as f:json.dump(result,f,indent=2)
    return result


def make_training(stage, reference_receipt, lr=1e-4):
    r=json.loads(Path(reference_receipt).read_text())
    policy=json.loads(Path('configs/shared_phase_policy_20261027.json').read_text())
    if (r['schema']!='cfm-sampling-depth-reference-v2' or
            set(r['fit_phases'])!=set(policy['training']) or not r['input_gate_passed']):
        raise PermissionError('Bound, gated training-only depth reference required')
    model=Stage(stage,r['reference'][stage])
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    return model,ema,torch.optim.AdamW(model.parameters(),lr=lr)


def train_step(model,ema,optimizer,batch,*,decay=.999,noise=None,t=None,objective=None):
    """One update; true coarse is permitted only for fine training supervision."""
    if not 0<=decay<1:raise ValueError('Invalid EMA decay')
    local,wide,coarse,fine=batch
    model.train();optimizer.zero_grad(set_to_none=True)
    loss=objective() if objective is not None else model.objective(local,wide,coarse if model.stage=='coarse' else fine,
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
