"""Leakage-checked staged P12-A exports, assembly and posterior fitting.

Run as a module on an allocated compute node. Partial tables require --pilot;
their checkpoints remain explicitly pilot-only. Never exports blind phases.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from workflows.sbi.p12_sampling_train_v1 import CONFIG, ROOT, READ, sha, save, arrays, Patches
from workflows.sbi.p12_sampling_loader_v1 import load_contract
from workflows.sbi.p12_sampling_model_v1 import Encoder, Posterior, ordered_theta


def export(args):
    c=READ(CONFIG);tr=READ(args.transforms)
    ck=torch.load(args.checkpoint,map_location=args.device,weights_only=False)
    b=ck['binding'];fit=b['fit']
    if b['mode']!='encoder' or b['transforms_sha']!=sha(args.transforms) or b['config_sha']!=sha(CONFIG):
        raise ValueError('checkpoint/transform/config mismatch')
    if fit!='omit_'+args.phase or args.phase in tr['fit_phases'] or tr['fit']!=fit:
        raise ValueError('OOF export requires the encoder omitting exactly this phase')
    if ck['cursor']<1:raise ValueError('untrained encoder')
    for rel,digest in b['sources'].items():
        if sha(ROOT/rel)!=digest:raise ValueError('encoder source changed')
    with load_contract(fit) as loader:
        if list(loader.training_phases)!=tr['fit_phases']:
            raise ValueError('training phase mismatch')
        if sha(loader.root/'TRAINING_LOADER_READY.json')!=tr['contract_sha']:
            raise ValueError('contract changed')
        if sha(loader.root/'transforms/field/selection_manifest.json')!=tr['selection_sha']:
            raise ValueError('selection changed')
        refs=loader.validation_refs(args.phase)
        if args.max_cores is not None:
            if not args.pilot or args.max_cores<1:raise ValueError('bounded exports require --pilot')
            refs=refs[:args.max_cores]
        enc=Encoder(c['unet_base'],c['latent_dimensions']).to(args.device)
        enc.load_state_dict(ck['encoder']);enc.eval()
        patches=Patches(loader,args.views)
        dst=args.output;dst.mkdir(parents=True,exist_ok=False)
        shards=[]
        mean=np.asarray(tr['theta_mean']);sd=np.asarray(tr['theta_std'])
        for ref in refs:
            for bit in c['training_views']:
                batch=patches.get(ref.phase,ref.core_id,bit)
                if not len(batch['ids']):continue
                x,points,depth=arrays(batch,args.device)
                with torch.no_grad():_,loc=enc(x,points)
                path=dst/f'core{ref.core_id:06d}_view{bit}.npz'
                np.savez(path,ids=batch['ids'],prediction=loc.cpu().numpy()*sd+mean,
                         theta=ordered_theta(torch.as_tensor(batch['truth'])).numpy(),
                         depth=depth.cpu().numpy(),weight=batch['weight'],shell=batch['shell'])
                shards.append(dict(path=path.name,sha256=sha(path),rows=len(batch['ids']),
                                   core=ref.core_id,view=bit))
        if not shards:raise ValueError('empty OOF export')
        receipt=dict(schema='p12-sampling-oof-v1',phase=args.phase,fit=fit,pilot=args.pilot,
                     checkpoint=str(args.checkpoint.resolve()),checkpoint_sha=sha(args.checkpoint),
                     encoder_training_phases=tr['fit_phases'],config_sha=sha(CONFIG),
                     recipe_sha=sha(ROOT/c['shared_views']),transforms_sha=sha(args.transforms),
                     cursor=ck['cursor'],shards=shards)
        (dst/'COMPLETE.json').write_text(json.dumps(receipt,indent=2))


def receipts(paths,pilot):
    c=READ(CONFIG)
    # Policy schema is deliberately taken from the same verified full loader.
    with load_contract('full') as loader:training=set(loader.training_phases)
    result=[];phases=set()
    for path in paths:
        r=READ(path);ph=r['phase']
        if (r['schema']!='p12-sampling-oof-v1' or ph not in training or ph in phases
                or r['fit']!='omit_'+ph or set(r['encoder_training_phases'])!=training-{ph}
                or r['config_sha']!=sha(CONFIG) or r['recipe_sha']!=sha(ROOT/c['shared_views'])
                or (r['pilot'] and not pilot)):
            raise ValueError('invalid/leaking/duplicate OOF phase')
        if sha(r['checkpoint'])!=r['checkpoint_sha']:raise ValueError('checkpoint changed')
        phases.add(ph);result.append((path,r))
    if not phases or (not pilot and phases!=training):raise ValueError('all 20 OOF phases required')
    return result


def assemble(args):
    rr=receipts(args.receipts,args.pilot)
    total=sum(s['rows'] for _,r in rr for s in r['shards'])
    args.output.mkdir(parents=True,exist_ok=False)
    specs=dict(prediction=('f4',(3,)),theta=('f4',(3,)),depth=('f4',()),weight=('f4',()),
               ids=('i8',()),shell=('i1',()),phase=('i2',()),view=('i1',()))
    out={k:np.lib.format.open_memmap(args.output/(k+'.npy'),mode='w+',dtype=d,shape=(total,)+shape)
         for k,(d,shape) in specs.items()}
    offset=0
    for path,r in rr:
        seen={i:set() for i in range(10)};core_ids={}
        for s in r['shards']:
            p=path.parent/s['path']
            if sha(p)!=s['sha256']:raise ValueError('export shard changed')
            with np.load(p) as a:
                ids=a['ids'];bit=s['view'];n=len(ids)
                if n!=s['rows'] or len(set(ids.tolist()))!=n or seen[bit].intersection(ids.tolist()):
                    raise ValueError('duplicate/wrong OOF query rows')
                seen[bit].update(ids.tolist())
                key=s['core']
                if key in core_ids and not np.array_equal(ids,core_ids[key]):raise ValueError('unpaired view rows')
                core_ids[key]=ids.copy()
                for k in ('prediction','theta','depth','weight','ids','shell'):
                    if not np.isfinite(a[k]).all():raise ValueError('nonfinite table')
                    out[k][offset:offset+n]=a[k]
                out['phase'][offset:offset+n]=int(r['phase'][2:]);out['view'][offset:offset+n]=bit
                offset+=n
        if not all(seen[i]==seen[0] for i in seen):raise ValueError('missing paired view')
    for a in out.values():a.flush()
    # Parent only: repeated views must not change the transform-fitting weight.
    parent=out['view']==0;y=out['theta'][parent].astype('f8')
    sd=y.std(0);depth=float(np.median(out['depth'][parent]))
    if np.any(sd<=0) or depth<=0 or np.any(out['weight']<=0):raise ValueError('degenerate table')
    record=dict(schema='p12-sampling-table-v1',pilot=args.pilot,rows=total,
                phases=[r['phase'] for _,r in rr],theta_mean=y.mean(0).tolist(),
                theta_std=sd.tolist(),depth_reference=depth,config_sha=sha(CONFIG),
                inputs={str(p.resolve()):sha(p) for p,_ in rr},
                arrays={k:sha(args.output/(k+'.npy')) for k in specs})
    (args.output/'COMPLETE.json').write_text(json.dumps(record,indent=2))


def fit(args):
    r=READ(args.table/'COMPLETE.json');c=READ(CONFIG)
    if r['schema']!='p12-sampling-table-v1' or r['config_sha']!=sha(CONFIG) or (r['pilot'] and not args.pilot):
        raise ValueError('unqualified posterior table')
    data={}
    for k,digest in r['arrays'].items():
        path=args.table/(k+'.npy')
        if sha(path)!=digest:raise ValueError('table changed')
        data[k]=np.load(path,mmap_mode='r')
    torch.manual_seed(c['seed']);model=Posterior(features=3,hidden=c['head_hidden']).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=c['posterior_learning_rate'],weight_decay=.0001)
    binding=dict(table_sha=sha(args.table/'COMPLETE.json'),source_sha=sha(Path(__file__)),
                 model_sha=sha(ROOT/'workflows/sbi/p12_sampling_model_v1.py'),pilot=args.pilot,
                 batch=args.batch,config_sha=sha(CONFIG))
    args.output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(args.output/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ck=args.output/'posterior.pt';cursor=0
    if ck.exists():
        if not args.resume:raise FileExistsError('explicit resume required')
        state=torch.load(ck,map_location=args.device,weights_only=False)
        if state['binding']!=binding:raise ValueError('resume binding mismatch')
        model.load_state_dict(state['posterior']);opt.load_state_dict(state['optimizer']);cursor=state['cursor']
    elif any(p.name!='.lock' for p in args.output.iterdir()):raise FileExistsError('output not empty')
    mean=torch.tensor(r['theta_mean'],device=args.device,dtype=torch.float32)
    sd=torch.tensor(r['theta_std'],device=args.device,dtype=torch.float32)
    def checkpoint():
        save(dict(binding=binding,posterior=model.state_dict(),optimizer=opt.state_dict(),
                  cursor=cursor,transforms=r),ck)
    phase_rows=[np.flatnonzero(data['phase']==int(ph[2:])) for ph in r['phases']]
    while cursor<args.updates:
        rng=np.random.default_rng(c['seed']+cursor)
        ii=rng.choice(phase_rows[cursor%len(phase_rows)],size=args.batch,replace=True)
        get=lambda k:torch.tensor(np.asarray(data[k][ii]),device=args.device,dtype=torch.float32)
        loc=(get('prediction')-mean)/sd;truth=(get('theta')-mean)/sd;weight=get('weight')
        torch.manual_seed(c['seed']+cursor)
        opt.zero_grad();lossrow=model.loss(truth,loc,loc,get('depth'),r['depth_reference'])
        loss=(weight*lossrow).sum()/weight.sum()
        if not torch.isfinite(loss):raise ValueError('nonfinite posterior loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c['gradient_clip'],error_if_nonfinite=True)
        opt.step();cursor+=1
        if cursor%25==0:checkpoint()
    checkpoint();lock.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['export','assemble','fit'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--pilot',action='store_true')
    p.add_argument('--checkpoint',type=Path);p.add_argument('--transforms',type=Path)
    p.add_argument('--phase');p.add_argument('--views',type=Path);p.add_argument('--max-cores',type=int)
    p.add_argument('--receipts',type=Path,nargs='+');p.add_argument('--table',type=Path)
    p.add_argument('--updates',type=int);p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--device',default='cuda');p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    from workflows.sbi.prepare_cfm_lowz_inputs import require_compute
    require_compute()
    if a.mode=='fit' and (not a.updates or a.updates<1 or a.batch<1):p.error('positive updates/batch required')
    torch.set_num_threads(2)
    {'export':export,'assemble':assemble,'fit':fit}[a.mode](a)

if __name__=='__main__':main()
