"""CPU-only ph006 frozen-v2 engineering replay; no scientific scores."""
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from workflows.sbi.p12a_blind_v2_predict import (B, R, CFG, read, check, sha256,
    unet_impl, torch_load, terminal_export_checkpoint, increments_to_eigenvalues,
    unscale_increments, reconstruct_fmpe, sample_posterior)
from workflows.sbi.p12_sampling_loader_v1 import (load_contract, ViewCap, EDGES,
    GridSpec, cic_deposit)
from workflows.sbi.p12_export_unet_summaries import ntilde_at_rows
from workflows.sbi.p12_train_base_response_fmpe import theta_to_eigenvalues
from workflows.sbi.p12a_v2_sampling_channels import frozen_view
from workflows.abacus_tweb.p12a_matched_field_adapter import DEPENDENCIES


def run():
    assert os.environ.get('SLURM_STEP_ID') and not torch.cuda.is_available()
    torch.set_num_threads(16)
    torch.use_deterministic_algorithms(True)
    ph='ph006'
    out=B/('p12a_cpu_view_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(exist_ok=False)
    cfg=read(CFG)
    hist=B/'p12a_dev_deploy_9205ab6'
    check(hist/'DEPLOYMENT_RESULT.json',cfg['development_result'])
    with np.load(hist/'ph006_rows.npz') as f: ref=dict(f)
    with np.load(check(hist/'fold_contexts.npz',read(hist/'CONTEXTS.json')['fold_contexts_sha256'])) as f: saved=f[ph]
    routing=np.random.default_rng([20261129,6]).integers(20,size=2**22)
    np.testing.assert_array_equal(routing[ref['core']],ref['fold'])
    fm,c=reconstruct_fmpe(check(B/'p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt',cfg['estimator']),'cpu')
    geo=R/ph/'p12a_lowz_geometry_response'
    distance=np.load(geo/'distance_by_parent.npy',mmap_mode='r')
    support=np.load(geo/'support_by_parent.npy',mmap_mode='r')
    fullsel=read(check(R/'training_contract_v1/transforms/field/selection_manifest.json','8fe4b4851a2616cc6678a19206ac11d64368fca98c70680929c0dc2b54ff5109'))
    log=[]
    with load_contract('full') as full:
        ad=full.field_adapter(ph)
        for cap in (0,1):
            view=ViewCap(full,B/'sampling_views_v1/62433125',ph,cap)
            cores=np.asarray(sorted(x.core_id for x in full.validation_refs(ph) if ad.core_cap[x.core_id]==cap))
            def eligible(p):
                rows=p.authoritative_parent_id
                ix=np.flatnonzero(support[rows].astype(bool)&np.isin(view.ids[rows],view.common))
                return ix[np.argsort(view.ids[rows[ix]])]
            for core in cores:
                p=ad.extract(int(core),48,unet_impl.CHANNELS,alignment_voxels=8)
                ix=eligible(p)
                if len(ix):break
            else:raise ValueError('no eligible core')
            # If the pilot core lacks historical rows, replay one additional
            # reference core in this cap first, solely to establish parity.
            refcores=np.intersect1d(ref['core'],cores)
            paritycore=core if core in refcores else refcores[0]
            for k in dict.fromkeys([paritycore,core]):
                name=sorted(cfg['fold_bindings'])[routing[k]]
                ckhash,selhash,rhash=cfg['fold_bindings'][name]
                receipt=read(check(B/'oof_campaign_20261125/summaries'/name/'OOF_SUMMARY_COMPLETE.json',rhash))
                ck=check(Path(receipt['checkpoint']),ckhash)
                binding=R/'p12_crossfit_contracts'/('omit_'+name)
                sel=read(check(binding/'transforms/field/selection_manifest.json',selhash))
                with load_contract('omit_'+name) as loader:
                    state=terminal_export_checkpoint(torch_load(ck,'cpu'),read(check(ck.parent/'ARM_A_TRAINING_COMPLETE.json',receipt['completion_sha256'])),loader,4)
                assert ph not in state['training_phases']
                model=unet_impl.UPatch(base=24,latent_channels=32).eval()
                model.load_state_dict(state['state_dict'])
                rawp=ad.extract(int(k),48,(*DEPENDENCIES,'exposure_apodized'),alignment_voxels=8)
                raw=dict(zip(rawp.channel_names,rawp.values))
                def predict(obs,rates,stale,idx):
                    vals=frozen_view(raw,obs,raw['exposure_apodized'],sel,cap,rates,stale)
                    patch=replace(rawp,channel_names=unet_impl.CHANNELS,values=vals,
                        authoritative_frac_index_local=rawp.authoritative_frac_index_local[idx])
                    x,pt=unet_impl.model_inputs(patch,state['normalization'],'cpu')
                    val=model.head(model.sample_latent(x,pt)).numpy()
                    return increments_to_eigenvalues(unscale_increments(val,state['scaler'])).astype('f4')
                if k==paritycore:
                    ri=np.flatnonzero(ref['core']==k)
                    rr=rawp.authoritative_parent_id
                    order=np.argsort(rr);idx=order[np.searchsorted(rr[order],ref['p'][ri])]
                    np.testing.assert_array_equal(rr[idx],ref['p'][ri])
                    err=float(np.max(np.abs(predict(raw['counts'],np.ones(5),False,idx)-saved[ri])))
                    print('parity',cap,k,len(ri),err,flush=True)
                    assert err<2e-6,err
                    log.append(dict(cap=cap,reference_core=int(k),parity_rows=len(ri),max_abs=err))
                if k!=core:continue
                ix=eligible(rawp);rows=rawp.authoritative_parent_id[ix];z=view.z[rows]
                cell=view.grid['cell_mpc'];shape=np.array(raw['counts'].shape)
                origin=np.array(view.grid['origin_mpc'])+rawp.context_start*cell
                spec=GridSpec(tuple(origin),tuple(shape),cell,0.)
                near=np.asarray(view.tree.query_ball_point(origin+shape*cell/2,(shape.max()/2+1)*cell,p=np.inf),int)
                dep=lambda ids:cic_deposit(view.xyz[ids],spec)[0]
                np.testing.assert_allclose(dep(near),raw['counts'],rtol=1e-4,atol=1e-5)
                density=ntilde_at_rows(fullsel,np.full(len(ix),cap),z)
                for bit in range(10):
                    obs=raw['counts'] if not bit else dep(near[(view.bits[near]&(1<<bit))!=0])
                    for stale in ([False,True] if bit else [False]):
                        rates=np.ones(5) if not bit or stale else view.probs[1+(bit-1)%3]
                        pred=predict(obs,rates,stale,ix)
                        den=(density*rates[np.searchsorted(EDGES,z,'right')-1]).astype('f4')
                        ctx=np.column_stack((pred,z,np.log(np.maximum(den,1e-12)),np.full(len(ix),cap),np.log1p(distance[rows]))).astype('f4')
                        torch.manual_seed(4788+int(core))
                        draws=sample_posterior(fm,((ctx-c['context_mean'])/c['context_std']).astype('f4'),256,128,'cpu')
                        centre=draws.mean(axis=1,keepdims=True)
                        eig=theta_to_eigenvalues((centre+cfg['tau']*(draws-centre))*c['theta_std']+c['theta_mean'])
                        assert eig.shape==(len(ix),256,3) and np.isfinite(eig).all() and (np.diff(eig,axis=-1)>=0).all()
                        np.savez(out/f'cap{cap}_{bit}_{int(stale)}.npz',ids=view.ids[rows],context=ctx,eigenvalues=eig)
                log.append(dict(cap=cap,core=int(core),fold=name,rows=len(ix),arms=19))
            del view
    (out/'PILOT_COMPLETE.json').write_text(json.dumps(log,indent=2))
    print(log,flush=True)


if __name__=='__main__':
    with torch.inference_mode():run()
