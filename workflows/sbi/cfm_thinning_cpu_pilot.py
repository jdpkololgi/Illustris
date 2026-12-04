"""One registered ph006 patch, fixed truth, one shared seed; timing, not calibration."""
import itertools
import json
import os
import time
from pathlib import Path

import fitsio
import h5py
import numpy as np
import torch
import lowz_ph006_cap_draw as L
from workflows.sbi.cfm_parent_cap_validation import CHECKPOINTS
from workflows.sbi.cfm_sampling_model_v2 import Stage, read_view, draw_pair
from workflows.sbi.cfm_sampling_response_v1 import project, probability, pool
from workflows.sbi.cfm_sampling_views_v1 import EDGES, CONFIG, digest
from workflows.sbi.build_cfm_matched_response import lowz
from workflows.sbi.cfm_sampling_paired_update import RetainedCounts
from workflows.sbi import e2e_spatial_exterior as exterior


class Tile:
    def __init__(self, array, start, shape):
        self.a, self.start, self.shape = array, start, shape

    def __getitem__(self, sl):
        a = np.array([s.start for s in sl])-self.start
        b = np.array([s.stop for s in sl])-self.start
        assert (a>=0).all() and (b<=self.a.shape).all()
        return self.a[tuple(map(slice,a,b))]


def thin_views(row, raw, wide, mid, base):
    rec=L.read(base.with_suffix('.json'))
    path=base.with_suffix('.npz')
    assert rec['recipe_sha256']==L.c.sha256(CONFIG) and L.c.sha256(path)==rec['payload_sha256']
    cat=rec['parent']['payload']; ang=rec['angular']['payload']
    assert all(L.c.sha256(r['path'])==r['sha256'] for r in (cat,ang))
    data=fitsio.read(cat['path'],columns=['TARGETID','RA','DEC','Z'])
    with np.load(path) as m:
        data=data[m['parent_row']]
        np.testing.assert_array_equal(data['TARGETID'],m['TARGETID'])
        chosen=(m['membership_bits']&2)!=0
    grid=row['grid']; dx=grid['cell_mpc_h']; shape=np.asarray(raw['counts'].shape)
    start=np.maximum(0,mid-224); end=np.minimum((shape+3)//4*4,mid+224)
    dims=end-start
    def extract(k):return L.products.padded_extract(raw[k],start,dims)
    xyz=L.coord.sky_mpc_h(data['RA'],data['DEC'],data['Z'])
    def deposit(x):
        # Bound memory and preserve zero padding beyond physical cap.
        return L.products.padded_extract(RetainedCounts(grid,x),start,dims)
    parent=extract('counts')
    np.testing.assert_allclose(deposit(xyz),parent,atol=3e-5,rtol=3e-6)
    cnt=deposit(xyz[chosen])
    rates=np.array(rec['probabilities'][1])
    expected=extract('expected_counts_random'); nb=extract('ntilde_h3_mpc3')
    plan,policy,_=lowz.load_plan()
    sp=Path(plan['output_root'])/'point_selection_candidates_v1/full.json'
    sel=L.read(sp); assert set(sel['fit_phases'])==set(policy['training'])
    assert raw.attrs['selection_sha256']==L.c.sha256(sp)
    origin=np.asarray(grid['origin_mpc_h'])+start*dx
    edges=L.coord.radius_mpc_h(EDGES)
    with np.load(ang['path']) as angular:
        for off in itertools.product(*(range(0,int(n),24) for n in dims)):
            a=np.array(off); b=np.minimum(a+24,dims); sl=tuple(map(slice,a,b))
            # ntilde is defined at cell centres; expected mass at CIC quadrature points.
            axes=[origin[j]+(np.arange(a[j],b[j])+.5)*dx for j in range(3)]
            radius=np.sqrt(sum(v*v for v in np.meshgrid(*axes,indexing='ij',sparse=True)))
            def factor(r):
                k=np.searchsorted(edges,r,side='right')-1
                return np.where((k>=0)&(k<5),rates[k.clip(0,4)],1.)
            nb[sl]*=factor(radius)
            if not expected[sl].any():continue
            lo=max(0.,radius.min()-2*dx);hi=radius.max()+2*dx
            if not np.any((edges>=lo)&(edges<=hi)):
                expected[sl]*=factor(lo)
            else:
                physical=np.minimum(b,shape-start)-a
                if np.all(physical>0):
                    expected[tuple(map(slice,a,a+physical))]=project(origin+a*dx,physical,dx,angular,'NGC',plan,sel,rates)
    valid=extract('selection_valid')>0
    native=dict(raw); coarse=dict(wide)
    for k,x in [('counts',cnt),('expected_counts_random',expected),('ntilde_h3_mpc3',nb),
                ('log_count_ratio_random',np.where(valid,np.log((cnt+.001)/(expected+.001)),0))]:
        native[k]=Tile(x,start,shape)
        if k!='log_count_ratio_random':
            v=(pool(x,4)/(64 if k=='ntilde_h3_mpc3' else 1)).astype('f4')
            coarse[k]=Tile(v,start//4,(shape+3)//4)
    coarse['log_count_ratio_random']=Tile(np.log((coarse['counts'].a+.5)/(coarse['expected_counts_random'].a+.5)),
                                          start//4,(shape+3)//4)
    return native,coarse


@torch.inference_mode()
def main(draw=0,nfe=4,refinement=False):
    L.c.require_compute(); L.phase='ph006'; L.freeze()
    out=Path(os.environ['SCRATCH'])/'abacus'/('cfm_thinning_cpu_'+os.environ['SLURM_JOB_ID'])
    if refinement:out=out.with_name(out.name+f'_nfe{nfe}_draw{draw:02d}')
    out.mkdir(exist_ok=False); t=time.monotonic()
    row=next(r for r in L.rows('NGC') if r['pair_id']=='ph006_NGC_s0_boundary_00')
    mid=np.asarray(row['center'])+[16,0,0]; cg=L.Geometry.make([mid],'coarse');fg=L.canvas.geometry([mid])
    chart=L.p.views.load_chart(L.NORM)
    old=[L.p.CoupledBackbone('coarse','wide',base=24,levels=3),L.m.fine.t.FineModel('unet','x')]
    new=[Stage(s,1.) for s,_,_ in CHECKPOINTS]
    paths=[(L.c.ROOT.parent/name/'LATEST.pt',sha) for name,sha in [
        ('lowz_coarse_velocity_seed17_v1','b79083d1df2a4129dc9511d1aa7a9d29ededa61d6b139656f66086520f75e6dd'),
        ('lowz_unet_endpoint_20261118_seed17','90a6f257c013160c330f75a7e2effbfa441ac39b025b241dd2f50907c96259c7')]]
    paths += [(out.parent/'cfm_parent_fit_v2'/p,h) for _,p,h in CHECKPOINTS]
    for model,(p,h) in zip(old+new,paths):
        assert L.c.sha256(p)==h
        model.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['ema']);model.eval()
    def noise(g,stage):
        seed=int(L.c.digest(['ph006_cap_draw_v1','NGC',stage,draw])[:15],16)
        return torch.randn((1,1,*g.shape),generator=torch.Generator().manual_seed(seed))
    cn,fn=noise(cg,'coarse'),noise(fg,'fine')
    base=out.parent/'sampling_views_v1/62433125/ph006/NGC'
    def payload(kind,suffix):return L.checked(L.read(L.coord.ROOT/kind/'ph006'/suffix))
    fields={}
    with h5py.File(payload('observations','NGC_COMPLETE.json')) as raw,h5py.File(payload('conditions','NGC_FACTOR4.json')) as wide:
        for name in ('parent','uniform'):
            n,w=(raw,wide) if name=='parent' else thin_views(row,raw,wide,mid,base)
            small=L.products.extract_pair(row,n,w)
            obs=L.p.views.observation_view(small,'ph006',(0,0,0),chart)
            x=L.wd.build_lowz_fine_observations(row['grid'],mid,n)
            sup=x[L.products.LOCAL_CHANNELS.index('support_random')]
            if name=='parent':support=sup.copy()
            else:np.testing.assert_array_equal(sup,support)
            ten=lambda a:torch.as_tensor(a,dtype=torch.float32)[None]
            joint=ten(L.p.views.scale_channels(x,chart['joint']))
            cond=L.p.FieldCondition(ten(obs['joint']),ten(obs['wide']),ten(obs['joint_center_from_wide_mpc_h']),'wide')
            torch.testing.assert_close(joint[(slice(None),slice(None),*L.wd.OLD_CROP)],cond.joint,rtol=0,atol=1e-5)
            z,_=L.coarse_run(old[0],'coarse',[cond],cn.clone(),cg,nfe)
            fc=L.m.fine_models.Condition(joint,cond.wide,z[cg.crop(0)],'sampled')
            u,_=L.canvas.integrate(old[1],[fc],fn.clone(),fg,nfe)
            a=np.asarray(fg.origin)//4-cg.origin;b=a+np.asarray(fg.shape)//4
            cs=chart['coarse_logrho']; mass=(z[(...,*map(slice,a,b))].double()*cs['std'][0]+cs['mean'][0]).exp()
            rho=L.m.decode_density(mass,u.double()*chart['fine_residual']['std'][0])
            assert ((L.block_mean(rho)/mass-1).abs().max()<1e-10) and rho.min()>0
            fields['baseline_'+name]=rho[0,0].numpy()
            pair=(read_view(n,mid,'fine'),read_view(w,mid,'coarse'))
            _,rho=draw_pair(*new,[pair],cg,fg,cn.clone(),fn.clone(),nfe=nfe)
            fields['challenger_'+name]=rho[0,0].numpy()
            print('completed density',name,time.monotonic()-t,flush=True)
    # Freeze predictions before opening matter truth.
    np.savez(out/'density.npz',**fields)
    origin=np.array(row['grid']['origin_mpc_h'])+np.array(fg.origin)*6.766
    sl=L.cuts(row,origin); mask=support[sl]>0
    axes=[o+(np.arange(s.start,s.stop)+.5)*6.766 for s,o in zip(sl,origin)]
    z=L.coord.redshift(np.sqrt(sum(v*v for v in np.meshgrid(*axes,indexing='ij',sparse=True))))
    tr=L.read_target(payload('targets',row['pair_id']+'.json'),'ph006',row['pair_id'])
    truth=np.concatenate([L.owned_core_arrays(tr['rho_joint']).reshape(*mask.shape,1),
                          L.tidal.eigensystem(tr['fullbox_tensor_cores']).reshape(*mask.shape,3)],axis=-1)
    fit=L.read(L.prior/'PRIOR.json')
    prior=exterior.SpatialPrior(tuple(n+64 for n in fg.shape),fit,workers=8)
    offset=tuple(32+s.start for s in sl)
    kernels=L.tidal.kernel(prior.shape,mask.shape,offset=offset)
    seed=int(L.c.digest(['spatial-exterior-cap-v1','ph006','NGC',draw])[:15],16)
    scores={}
    for key,rho in fields.items():
        field,diag=exterior.complete_density(rho,support,prior,np.random.default_rng(seed),'learned',32)
        tensor=L.tidal.convolve(field-1,kernels,mask.shape,workers=8)
        np.testing.assert_allclose(tensor[...,[0,3,5]].sum(-1),rho[sl]-1,atol=2e-8)
        pred=np.concatenate((rho[sl][...,None],L.tidal.eigensystem(tensor)),axis=-1)
        if refinement:
            scored=mask&(z>=EDGES[0])&(z<EDGES[-1])
            np.savez(out/(key+'.npz'),pred=pred[scored],truth=truth[scored],cells=np.flatnonzero(scored))
        rows=[]
        for lo,hi in zip(EDGES[:-1],EDGES[1:]):
            m=mask&(z>=lo)&(z<hi)
            if m.any():rows.append(dict(z=[lo,hi],cells=int(m.sum()),mask_hash=digest(m),
                                        bias=(pred[m]-truth[m]).mean(0).tolist()))
        assert rows
        scores[key]=rows;print(key,rows,flush=True)
    L.c.atomic_json(out/'COMPLETE.json',dict(scores=scores,seconds=time.monotonic()-t,phase='ph006',cap='NGC',
        region=row['pair_id'],draw=draw,nfe=nfe,checkpoint_hashes=[h for _,h in paths],view_manifest=L.c.sha256(base.with_suffix('.json')),
        scope='CPU one-window, matched-noise, one-draw timing and sign diagnostic; not production calibration'))
    return out


if __name__=='__main__':main()
