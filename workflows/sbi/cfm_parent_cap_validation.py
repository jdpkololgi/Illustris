"""One independent coherent development draw per GPU process."""
import argparse
import os
from pathlib import Path
import h5py
import numpy as np
import torch
import lowz_ph006_cap_draw as legacy
from workflows.sbi.cfm_sampling_model_v2 import Stage, read_view, draw_pair
from workflows.sbi.cfm_sampling_response_v1 import pool


CHECKPOINTS = (
    ('coarse','62499943/coarse/checkpoint_024320.pt','b75a2e195a3770402aebce746a1671d6012a9bdc8a297e9808e164e790cb2abd'),
    ('fine','62502380/fine/checkpoint_024960.pt','e2745e5c7ea4365e5e3862a33323af9e538d8a3c190f85b24e574e314a7adfea'),
)


@torch.inference_mode()
def density(phase,cap,draw,dest):
    c=legacy.c
    legacy.m.fine.t.setup(17)
    models=[]
    for stage,relative,digest in CHECKPOINTS:
        path=Path(os.environ['SCRATCH'])/'abacus/cfm_parent_fit_v2'/relative
        if c.sha256(path)!=digest:raise ValueError('Checkpoint changed')
        state=torch.load(path,map_location='cpu',weights_only=True)
        model=Stage(stage,1.)
        model.load_state_dict(state['ema'])
        models.append(model.cuda().eval())
    rows=legacy.rows(cap)
    grid=rows[0]['grid']
    cat=legacy.fitsio.read(legacy.checked(legacy.read(c.ROOT/'observations'/phase/'OBSERVED_COMPLETE.json')),
                           columns=['RA','DEC','Z'])
    keep=(cat['Z']>=.01)&(cat['Z']<.55)&(legacy.galactic_cap(cat['RA'],cat['DEC'])==(cap=='NGC'))
    xyz=legacy.coord.sky_mpc_h(cat['RA'][keep],cat['DEC'][keep],cat['Z'][keep])
    stride=np.array([64,32,32])
    keys=np.floor((xyz-grid['origin_mpc_h'])/grid['cell_mpc_h']/stride).astype('i4')
    extra=[(np.array(r['center'])+[side,0,0])//stride for r in rows for side in (0,32)]
    mids=np.unique(np.vstack((keys,extra)),axis=0)*stride+stride//2
    if phase=='ph006' and len(mids)!={'NGC':1584,'SGC':814}[cap]:raise ValueError('Window mismatch')
    cg=legacy.Geometry.make(mids,'coarse');fg=legacy.canvas.geometry(mids)
    support=np.zeros(fg.shape,'f4')
    pairs=[]
    rawpath=legacy.checked(legacy.read(legacy.coord.ROOT/'observations'/phase/(cap+'_COMPLETE.json')))
    widepath=legacy.checked(legacy.read(legacy.coord.ROOT/'conditions'/phase/(cap+'_FACTOR4.json')))
    with h5py.File(rawpath) as raw,h5py.File(widepath) as wide:
        for i,mid in enumerate(mids):
            pairs.append((read_view(raw,mid,'fine','cuda'),read_view(wide,mid,'coarse','cuda')))
            shape=np.array([96,64,64])
            mask=legacy.products.padded_extract(raw['support_random'],mid-shape,2*shape)
            sl=fg.crop(i)[2:]
            support[sl]=np.maximum(support[sl],pool(mask,2)/8)
            if i%100==0:print('window',phase,cap,draw,i,len(mids),flush=True)
    def noise(geom,stage):
        seed=int(c.digest([phase+'_cap_draw_v1',cap,stage,draw])[:15],16)
        return torch.randn((1,1,*geom.shape),device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed))
    _,rho=draw_pair(*models,pairs,cg,fg,noise(cg,'coarse'),noise(fg,'fine'),nfe=64)
    coverage=fg.weights('cpu')[0,0].numpy().astype('u2')
    dest.mkdir(parents=True,exist_ok=False)
    path=dest/'FIELD.h5'
    with h5py.File(path,'x') as f:
        f.create_dataset('rho',data=rho[0].float().cpu().numpy(),compression='lzf')
        f.create_dataset('coverage',data=coverage,compression='lzf')
        f.create_dataset('support',data=support,compression='lzf')
        f.attrs.update(origin_mpc_h=np.asarray(grid['origin_mpc_h'])+np.asarray(fg.origin)*6.766,
                       phase=phase,cap=cap,first_draw=draw,cell_mpc_h=6.766)
    c.atomic_json(dest/'COMPLETE.json',dict(passed=True,phase=phase,cap=cap,first=draw,draws=1,
        windows=len(mids),window_sha256=c.digest(mids.tolist()),field=c.file_record(path,content_hash=True),
        nfe=64,checkpoints=[v[2] for v in CHECKPOINTS]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('index',type=int,choices=range(192))
    args=parser.parse_args()
    phase=('ph006','ph012','ph013')[args.index%3]
    cap=('NGC','SGC')[(args.index//3)%2]
    draw=args.index//6
    legacy.c.require_compute()
    legacy.phase=phase;legacy.draw=draw
    legacy.freeze()
    dest=Path(os.environ['CFM_VALIDATION_ROOT'])/phase/cap/f'draw_{draw:02d}'
    density(phase,cap,draw,dest/'density')
    torch.cuda.empty_cache()
    legacy.run_tides(dest/'density/COMPLETE.json',legacy.prior/'PRIOR.json',dest/'tides',method='learned',padding=32)
    legacy.score(cap,dest)


if __name__=='__main__':main()
