"""Paired blind predictions. Only observation inputs and frozen training assets."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from workflows.sbi.p12a_blind_v2_prepare import B,R,read,sha256,require_compute
from workflows.sbi.p12_export_unet_summaries import (P10PhaseBalancedLoader,terminal_export_checkpoint,
    torch_load,unet_impl,increments_to_eigenvalues,unscale_increments)
from workflows.abacus_tweb.p12a_matched_field_adapter import derive_channels
from workflows.sbi.p12a_blind_inference import reconstruct_fmpe
from workflows.sbi.p12_train_base_response_fmpe import sample_posterior,atomic_json

CFG=Path(__file__).resolve().parents[2]/'configs/p12a_lowz_blind_v2_freeze.json'
def check(path,digest):
    if sha256(path)!=digest:raise ValueError('Digest mismatch: '+str(path))
    return path

def run(root,mode):
    require_compute();cfg=read(CFG);dr=root/'inputs';out=root/'predictions'
    rec=read(dr/'FIELDS_READY.json');assert rec['freeze_sha256']==sha256(CFG)
    folds=sorted(cfg['fold_bindings']);assert len(folds)==20
    if mode=='verify':
        out.mkdir(exist_ok=False)
        for ph,m in rec['phases'].items():
            check(dr/(ph+'.npz'),m['sample_sha256'])
            for name in ('SGC','NGC'):check(dr/f'{ph}_{name}_basis.npy',m[name+'_basis_sha256'])
        return
    if mode=='freeze':
        files={}
        for ph in cfg['phases']:
            d=np.load(dr/(ph+'.npz'))
            for version in ('v1','v2'):
                for rank in range(16):
                    path=out/f'{ph}_{version}_{rank}.npz'
                    with np.load(path) as a:
                        ix=np.arange(rank,25000,16)
                        assert np.array_equal(a['targetid'],d['targetid'][ix])
                        assert a['raw'].shape==(len(ix),256,3) and np.isfinite(a['raw']).all()
                        assert a['context'].shape==(len(ix),7) and np.isfinite(a['context']).all()
                    files[path.name]=sha256(path)
        atomic_json(out/'BOTH_PHASES_FROZEN.json',dict(freeze_sha256=sha256(CFG),
            fields_sha256=sha256(dr/'FIELDS_READY.json'),artifacts=files,truth_accessed=False))
        return
    rank=int(os.environ['SLURM_PROCID']);assert int(os.environ['SLURM_NTASKS'])==16
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    full=R/'training_contract_v1'
    if mode=='enc':
        for version,names in [('v1',['full']),('v2',folds)]:
            for fi,name in enumerate(names):
                isfull=name=='full'
                binding=full if isfull else R/'p12_crossfit_contracts'/('omit_'+name)
                receipt=(B/'p12a_lowz_development_summaries_61930825/ph012' if isfull else B/'oof_campaign_20261125/summaries'/name)/'OOF_SUMMARY_COMPLETE.json'
                if not isfull:check(receipt,cfg['fold_bindings'][name][2])
                m=read(receipt);assert m['pass'] and Path(m['contract_root'])==binding
                ck=check(Path(m['checkpoint']),cfg['paired_reference']['encoder_sha256'] if isfull else cfg['fold_bindings'][name][0])
                with P10PhaseBalancedLoader(binding) as loader:
                    state=terminal_export_checkpoint(torch_load(ck,'cpu'),read(check(ck.parent/'ARM_A_TRAINING_COMPLETE.json',m['completion_sha256'])),loader,4)
                selpath=binding/'transforms/field/selection_manifest.json'
                selection=read(check(selpath,'8fe4b4851a2616cc6678a19206ac11d64368fca98c70680929c0dc2b54ff5109' if isfull else cfg['fold_bindings'][name][1]))
                model=unet_impl.UPatch(base=24,latent_channels=32).cuda().eval();model.load_state_dict(state['state_dict'])
                for ph,m in rec['phases'].items():
                    assert ph not in state['training_phases']
                    with np.load(dr/(ph+'.npz')) as f:d=dict(f)
                    mine=np.arange(len(d['targetid'])) if isfull else np.flatnonzero(d['fold']==fi)
                    pieces=[];positions=[]
                    for cap,capname in enumerate(('SGC','NGC')):
                        g=m['grids'][capname];field=np.load(dr/f'{ph}_{capname}_basis.npy',mmap_mode='r')
                        relevant=mine[d['cap'][mine]==cap]
                        for k in np.unique(d['core'][relevant])[rank::16]:
                            ii=relevant[d['core'][relevant]==k];a=unet_impl.ALIGNMENT_VOXELS
                            lo=np.maximum(0,(d['start'][ii[0]]-48)//a*a)
                            hi=np.minimum(g['shape'],(d['stop'][ii[0]]+48+a-1)//a*a)
                            v=field[(slice(None),)+tuple(slice(x,y) for x,y in zip(lo,hi))]
                            raw=dict(counts=v[0],exposure_binary=v[2],basis_0=v[3],basis_1=v[4],basis_2=v[5],radial_bin=v[6])
                            ratio=derive_channels(raw,selection['selection'],cap,selection['contrast_epsilon'])['log_count_ratio']
                            frac=(d['xyz'][ii]-g['origin_mpc'])/g['cell_mpc']-.5-lo
                            patch=SimpleNamespace(channel_names=unet_impl.CHANNELS,values=np.stack((v[0],v[1],ratio)),authoritative_frac_index_local=frac)
                            with torch.inference_mode():
                                x,pt=unet_impl.model_inputs(patch,state['normalization'],'cuda')
                                val=model.head(model.sample_latent(x,pt)).cpu().numpy()
                            pieces.append(increments_to_eigenvalues(unscale_increments(val,state['scaler'])).astype('f4'));positions.append(ii)
                    np.savez(out/f'enc_{name}_{ph}_{rank}.npz',idx=np.concatenate(positions) if positions else np.empty(0,'i8'),
                             pred=np.vstack(pieces) if pieces else np.empty((0,3),'f4'))
                del model,state
        return
    assert mode=='draw'
    for version,names,ck,h in [
        ('v1',['full'],B/'p12a_oof_fmpe_20261128_f036ce3/seed_42/fmpe_estimator.pt',cfg['paired_reference']['fmpe_sha256']),
        ('v2',folds,B/'p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt',cfg['estimator'])]:
        posterior,c=reconstruct_fmpe(check(ck,h),'cuda')
        for ph in cfg['phases']:
            with np.load(dr/(ph+'.npz')) as f:d=dict(f)
            n=len(d['z']);seen=np.zeros(n,int);pred=np.full((n,3),np.nan,'f4')
            for name in names:
                for other in range(16):
                    with np.load(out/f'enc_{name}_{ph}_{other}.npz') as f:
                        ix=f['idx'];np.add.at(seen,ix,1);pred[ix]=f['pred']
            assert (seen==1).all() and np.isfinite(pred).all()
            ctx=np.column_stack((pred,d['z'],np.log(np.maximum(d['density'].astype('f4'),1e-12)),d['cap'],np.log1p(d['distance']))).astype('f4')[rank::16]
            torch.manual_seed(4788+rank)
            raw=sample_posterior(posterior,((ctx-c['context_mean'])/c['context_std']).astype('f4'),256,128,'cuda')
            np.savez(out/f'{ph}_{version}_{rank}.npz',targetid=d['targetid'][rank::16],raw=raw,context=ctx)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
