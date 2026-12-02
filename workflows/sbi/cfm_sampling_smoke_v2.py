"""Allocated real-input/full-network engineering gate. No scientific fit.

Uses ph000 only for targets and a provisional depth reference. All outputs are
labelled smoke-only: the eventual reference must be fit on the full train panel.
"""
import os
os.environ.setdefault('GRAPHWEB_CFM_DATA_CONFIG','configs/e2e_coupled_data_lowz_20261029.json')
import copy
import gc
import json
import time
from pathlib import Path
import h5py
import numpy as np
import torch
from workflows.sbi.cfm_sampling_response_v1 import project as expected_project, pool
from workflows.sbi.cfm_sampling_model_v2 import read_view,Stage,training_targets,draw_pair
from workflows.sbi.cfm_sampling_train_v2 import train_step,sha256,save_checkpoint
from workflows.sbi.e2e_coupled_condition_products import padded_extract
from workflows.sbi.e2e_global_canvas import Geometry
from workflows.sbi.lowz_endpoint_canvas import geometry as fine_geometry
from workflows.sbi.e2e_wholefield_pilot_data import ROOT
from workflows.sbi.build_cfm_matched_response import lowz,coord


class Expected:
    """CIC expectation in bounded slabs, including the true cap-edge mask."""
    def __init__(self,grid,angular,cap,plan,selection,rates=None):
        self.shape=tuple(grid['shape']);self.grid=grid
        self.args=angular,cap,plan,selection
        self.rates=np.ones(5) if rates is None else np.asarray(rates)
    def __getitem__(self,sl):
        start=np.array([s.start for s in sl]);shape=np.array([s.stop-s.start for s in sl])
        result=np.empty(shape,dtype='f4');cell=self.grid['cell_mpc_h']
        for i in range(0,shape[0],4):
            size=shape.copy();size[0]=min(4,shape[0]-i)
            origin=np.asarray(self.grid['origin_mpc_h'])+(start+[i,0,0])*cell
            result[i:i+size[0]]=expected_project(origin,size,cell,*self.args,self.rates)
        return result


class Aggregated:
    """Wide counts/expectations are sums of native masses, never wide CIC."""
    def __init__(self,native,average=False):
        self.native=native;self.average=average
        self.shape=tuple((np.asarray(native.shape)+3)//4)
    def __getitem__(self,sl):
        start=np.array([s.start for s in sl]);shape=np.array([s.stop-s.start for s in sl])
        out=np.empty(shape,dtype='f4')
        for i in range(shape[0]):
            raw=padded_extract(self.native,(start+[i,0,0])*4,[4,shape[1]*4,shape[2]*4])
            out[i:i+1]=pool(raw,4)/(64 if self.average else 1)
        return out


def inputs(row,raw,angular,plan,selection,*,counts=None,rates=None):
    mid=np.asarray(row['center'])+[16,0,0]
    native={k:raw[k] for k in ('counts','support_random')}
    if (counts is None)!=(rates is None):
        raise ValueError('Thinned counts and shell retention probabilities must be supplied together')
    if counts is not None:
        if tuple(counts.shape)!=tuple(raw['counts'].shape):
            raise ValueError('Thinned counts must use the parent lattice')
        native['counts']=counts
    native['expected_counts_random']=Expected(row['grid'],angular,row['cap'],plan,selection,rates)
    wide={k:Aggregated(v,k=='support_random') for k,v in native.items()}
    return read_view(native,mid,'fine'),read_view(wide,mid,'coarse'),mid


def run():
    lowz.require_compute()
    if not torch.cuda.is_available():raise RuntimeError('GPU smoke requires CUDA')
    torch.set_num_threads(16);torch.manual_seed(17);torch.cuda.manual_seed_all(17)
    out=Path(os.environ['SCRATCH'])/'abacus/cfm_sampling_step1_v2'/os.environ['SLURM_JOB_ID']
    out.mkdir(parents=True,exist_ok=False)
    plan,policy,source=lowz.load_plan();root=Path(plan['output_root']);phase='ph000'
    sp=root/'point_selection_candidates_v1/oof_ph000.json';selection=lowz.read_json(sp)
    if (selection['omitted_phase']!=phase or
            set(selection['fit_phases'])!=set(policy['training'])-{phase}):
        raise ValueError('Wrong OOF selection')
    gp=coord.ROOT/'geometry'/phase/'GEOMETRY_COMPLETE.json';geo=lowz.read_json(gp)
    ap,ar=lowz.source_payload(Path(source['root']),phase,'angular/ANGULAR_COMPLETE.json',
                             plan['source_campaign']['sha256'])
    with np.load(ap) as f:angular={k:f[k] for k in ('domain','support','angular_response')}
    results=[]
    for cap in ('NGC','SGC'):
        began=time.monotonic()
        rows=[r for r in geo['pairs'] if r['cap']==cap and r['support_stratum']=='boundary'
              and (ROOT/'data'/phase/r['pair_id']/'TARGETS.json').exists()]
        row=sorted(rows,key=lambda r:r['pair_id'])[0]
        print(json.dumps(dict(event='prepare',cap=cap,pair=row['pair_id'])),flush=True)
        rp=root/'responses_matched_cic_v1'/phase/(cap+'_response.h5')
        with h5py.File(rp) as f:local,wide,mid=inputs(row,f,angular,plan,selection)
        target_dir=ROOT/'data'/phase/row['pair_id']
        tr=lowz.read_json(target_dir/'TARGETS.json');tp=Path(tr['output']['path'])
        if not tr['passed'] or sha256(tp)!=tr['output']['sha256']:raise ValueError('Truth binding failed')
        with np.load(tp) as f:
            rho=torch.tensor(f['rho'][None,None]);mass=torch.tensor(f['coarse_wide'][None,None])
        cp,fp=training_targets(rho,mass)
        payload=out/(cap+'_inputs.npz')
        with payload.open('xb') as f:
            np.savez(f,local_structure=local.structural[0],local_depth=local.depth[0],
                     wide_structure=wide.structural[0],wide_depth=wide.depth[0],
                     rho=rho[0],coarse_wide=mass[0])
        record=dict(schema='cfm-sampling-training-v2',scope='parent-view smoke only',phase=phase,
                    cap=cap,pair_id=row['pair_id'],selection_fit_phases=selection['fit_phases'],
                    selection_omitted_phase=phase,selection_sha256=sha256(sp),
                    target_sha256=sha256(tp),window_sha256=sha256(gp),
                    payload=dict(path=str(payload),sha256=sha256(payload)),
                    angular_receipt=ar,midpoint=mid.tolist())
        view_receipt=Path(os.environ['SCRATCH'])/'abacus/sampling_views_v1'/os.environ['SLURM_JOB_ID']/phase/(cap+'.json')
        vr=lowz.read_json(view_receipt)
        if vr['phase']!=phase or vr['cap']!=cap:raise ValueError('Wrong shared view manifest')
        record.update(view_manifest_sha256=sha256(view_receipt),view_bit=0,
                      shared_parent_id_sha256=vr['id_sha'],shared_query_sha256=vr['query_sha'])
        (out/(cap+'_inputs.json')).write_text(json.dumps(record,indent=2))
        local=type(local)(local.structural.cuda(),local.depth.cuda())
        wide=type(wide)(wide.structural.cuda(),wide.depth.cuda());cp=cp.cuda();fp=fp.cuda()
        models=[];losses={};refs={}
        for stage,view in [('coarse',wide),('fine',local)]:
            valid=view.structural[:,1:2]>0
            ref=float(view.depth[valid].median());refs[stage]=ref
            model=Stage(stage,ref).cuda();ema=copy.deepcopy(model).eval().requires_grad_(False)
            opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
            loss=train_step(model,ema,opt,(local,wide,cp,fp))
            if not np.isfinite(loss):raise ValueError('Nonfinite update')
            losses[stage]=loss
            save_checkpoint(out/(cap+'_'+stage+'_SMOKE.pt'),model,ema,opt,1,
                            dict(model_schema='cfm-sampling-model-v2',scope='smoke-only-not-science',
                                 inputs_sha256=record['payload']['sha256'],reference_scope='ph000-patch-only'))
            models.append(ema);del model,opt;gc.collect();torch.cuda.empty_cache()
            print(json.dumps(dict(event='update_passed',cap=cap,stage=stage,loss=loss)),flush=True)
        cg=Geometry.make([mid],'coarse');fg=fine_geometry([mid])
        # NFE=2 is an explicit wiring check, not a converged posterior draw.
        logmass,density=draw_pair(*models,[(local,wide)],cg,fg,
                                 torch.randn(1,1,*cg.shape,device='cuda'),
                                 torch.randn(1,1,*fg.shape,device='cuda'),nfe=2)
        np.savez(out/(cap+'_SMOKE_DRAW.npz'),logmass=logmass.cpu(),density=density.cpu())
        results.append(dict(cap=cap,pair=row['pair_id'],losses=losses,provisional_reference=refs,
                            seconds=time.monotonic()-began,max_gpu_bytes=torch.cuda.max_memory_allocated(),
                            finite=bool(torch.isfinite(density).all()),nfe=2))
        del models,local,wide,cp,fp,logmass,density;gc.collect();torch.cuda.empty_cache()
    (out/'SMOKE_COMPLETE.json').write_text(json.dumps(dict(passed=True,results=results,
        scope='engineering only; not trained, calibrated or full-training normalization'),indent=2))


if __name__=='__main__':run()
