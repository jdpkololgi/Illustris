"""Frozen P12-A development intervention. One atomic result per census core."""
import json
import os
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from workflows.sbi import p12a_cpu_view_pilot as p

CENSUS = p.B/'p12a_cpu_census_62753301/CENSUS_COMPLETE.json'
DIGEST = '124f24acd82e15427912491ed8b5e58b57146f1660b2a2ee1172ffd156df7ae4'


def run():
    torch.set_num_threads(16)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_available()
    task = int(os.environ['SLURM_ARRAY_TASK_ID'])
    rank = int(os.environ['SLURM_PROCID'])
    assert 0 <= task < 24 and int(os.environ['SLURM_NTASKS']) == 8
    census = p.read(p.check(CENSUS,DIGEST))
    p.check(p.CFG.with_name('p12a_v2_sampling_replay_dec05.json'),census['protocol_sha256'])
    rec = census['caps'][task % 6]
    phase, cap = rec['phase'], ('SGC','NGC').index(rec['cap'])
    with np.load(p.check(Path(rec['path']),rec['sha256'])) as f:
        tab = dict(f)
    cores, offsets, counts = np.unique(tab['core'],return_index=True,return_counts=True)
    assert np.array_equal(np.repeat(cores,counts),tab['core'])
    routing = np.random.default_rng([20261129,int(phase[2:])]).integers(20,size=2**22)
    owned = np.arange(len(cores))[task//6*8+rank::32]
    owned = owned[np.argsort(routing[cores[owned]],kind='stable')]
    cfg = p.read(p.CFG)
    viewpath = p.check(Path(rec['views']),rec['view_sha256'])
    root = p.B/('p12a_formal_'+os.environ['SLURM_ARRAY_JOB_ID'])/phase/rec['cap']
    root.mkdir(parents=True,exist_ok=True)
    dist = np.load(p.R/phase/'p12a_lowz_geometry_response/distance_by_parent.npy',mmap_mode='r')
    fullsel=p.read(p.check(p.R/'training_contract_v1/transforms/field/selection_manifest.json','8fe4b4851a2616cc6678a19206ac11d64368fca98c70680929c0dc2b54ff5109'))
    fm,c=p.reconstruct_fmpe(p.check(p.B/'p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt',cfg['estimator']),'cpu')
    last=None
    with p.load_contract('full') as full:
        v=p.ViewCap(full,viewpath.parents[1],phase,cap)
        for j in owned:
            core=int(cores[j]); name=sorted(cfg['fold_bindings'])[routing[core]]
            target=root/f'{core}.npz'
            if target.exists():raise FileExistsError(target)
            if last!=name:
                h,sh,rh=cfg['fold_bindings'][name]
                receipt=p.read(p.check(p.B/'oof_campaign_20261125/summaries'/name/'OOF_SUMMARY_COMPLETE.json',rh))
                ck=p.check(Path(receipt['checkpoint']),h)
                sel=p.read(p.check(p.R/'p12_crossfit_contracts'/('omit_'+name)/'transforms/field/selection_manifest.json',sh))
                with p.load_contract('omit_'+name) as loader:
                    state=p.terminal_export_checkpoint(p.torch_load(ck,'cpu'),p.read(p.check(ck.parent/'ARM_A_TRAINING_COMPLETE.json',receipt['completion_sha256'])),loader,4)
                assert phase not in state['training_phases']
                model=p.unet_impl.UPatch(base=24,latent_channels=32).eval()
                model.load_state_dict(state['state_dict']); last=name
            patch=v.adapter.extract(core,48,(*p.DEPENDENCIES,'exposure_apodized'),alignment_voxels=8)
            raw=dict(zip(patch.channel_names,patch.values))
            sl=slice(offsets[j],offsets[j]+counts[j])
            rows=tab['parent'][sl]; ids=tab['targetid'][sl]
            order=np.argsort(patch.authoritative_parent_id)
            ix=order[np.searchsorted(patch.authoritative_parent_id[order],rows)]
            np.testing.assert_array_equal(patch.authoritative_parent_id[ix],rows)
            np.testing.assert_array_equal(v.ids[rows],ids)
            z=v.z[rows]; den=p.ntilde_at_rows(fullsel,np.full(len(rows),cap),z)
            cell=v.grid['cell_mpc']; shape=np.array(raw['counts'].shape)
            origin=np.array(v.grid['origin_mpc'])+patch.context_start*cell
            spec=p.GridSpec(tuple(origin),tuple(shape),cell,0.)
            near=np.asarray(v.tree.query_ball_point(origin+shape*cell/2,(shape.max()/2+1)*cell,p=np.inf),int)
            dep=lambda a:p.cic_deposit(v.xyz[a],spec)[0]
            np.testing.assert_allclose(dep(near),raw['counts'],rtol=1e-4,atol=1e-5)
            path=target.with_suffix('.tmp.npz')
            # Stream arm arrays to a single ZIP; avoid holding 19 full draw sets in RAM.
            from zipfile import ZipFile,ZIP_STORED
            with ZipFile(path,'x',compression=ZIP_STORED,allowZip64=True) as archive:
                def put(key,val):
                    with archive.open(key+'.npy','w',force_zip64=True) as stream:
                        np.lib.format.write_array(stream,np.ascontiguousarray(val),allow_pickle=False)
                for key,val in dict(ids=ids,truth=v.truth[rows],shell=tab['shell'][sl],weight=v.weight[rows]).items():put(key,val)
                for bit in range(10):
                    obs=raw['counts'] if bit==0 else dep(near[(v.bits[near]&(1<<bit))!=0])
                    for stale in ([False,True] if bit else [False]):
                        rates=np.ones(5) if not bit or stale else v.probs[1+(bit-1)%3]
                        vals=p.frozen_view(raw,obs,raw['exposure_apodized'],sel,cap,rates,stale)
                        q=replace(patch,channel_names=p.unet_impl.CHANNELS,values=vals,
                                  authoritative_frac_index_local=patch.authoritative_frac_index_local[ix])
                        x,pt=p.unet_impl.model_inputs(q,state['normalization'],'cpu')
                        val=model.head(model.sample_latent(x,pt)).numpy()
                        pred=p.increments_to_eigenvalues(p.unscale_increments(val,state['scaler']))
                        d=(den*rates[np.searchsorted(p.EDGES,z,'right')-1]).astype('f4')
                        ctx=np.column_stack((pred,z,np.log(np.maximum(d,1e-12)),np.full(len(rows),cap),np.log1p(dist[rows]))).astype('f4')
                        torch.manual_seed(4788+core)
                        a=p.sample_posterior(fm,((ctx-c['context_mean'])/c['context_std']).astype('f4'),256,128,'cpu')
                        m=a.mean(1,keepdims=True)
                        eig=p.theta_to_eigenvalues((m+cfg['tau']*(a-m))*c['theta_std']+c['theta_mean'])
                        assert eig.shape==(len(rows),256,3) and np.isfinite(eig).all() and (np.diff(eig,axis=2)>=0).all()
                        put(f'eig_{bit}_{int(stale)}',eig.astype('f4'))
            path.rename(target)
    (root/f'shard_{task}_{rank}.json').write_text(json.dumps(dict(census=DIGEST,cores=cores[owned].tolist())))


if __name__=='__main__':
    with torch.inference_mode():run()
