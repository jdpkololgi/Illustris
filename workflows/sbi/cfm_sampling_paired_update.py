"""One allocated parent/uniform-thinning regression run on the saved ph000 NGC window."""
import copy
import json
import os
from pathlib import Path

import fitsio
import h5py
import numpy as np
import torch

from workflows.abacus_tweb.p3a_build_canonical_fields import GridSpec, cic_deposit
from workflows.sbi.cfm_sampling_smoke_v2 import inputs, lowz, coord
from workflows.sbi.cfm_sampling_model_v2 import Stage, View, draw_pair
from workflows.sbi.cfm_sampling_train_v2 import load_training_batch, sha256, train_step
from workflows.sbi.e2e_global_canvas import Geometry
from workflows.sbi.lowz_endpoint_canvas import geometry


class RetainedCounts:
    def __init__(self, grid, xyz):
        self.grid = grid
        self.shape = tuple(grid['shape'])
        self.xyz = xyz

    def __getitem__(self, slices):
        start = np.array([s.start for s in slices])
        size = np.array([s.stop-s.start for s in slices])
        dx = self.grid['cell_mpc_h']
        origin = np.array(self.grid['origin_mpc_h']) + start*dx
        near = np.all((self.xyz >= origin-dx) & (self.xyz <= origin+(size+1)*dx), axis=1)
        return cic_deposit(self.xyz[near], GridSpec(tuple(origin),tuple(size),dx,0.))[0]


def main():
    lowz.require_compute()
    scratch = Path(os.environ['SCRATCH'])/'abacus'
    parent = scratch/'cfm_sampling_step1_v2/62433125/NGC_inputs.json'
    meta = lowz.read_json(parent)
    view = scratch/'sampling_views_v1/62433125/ph000/NGC.json'
    if sha256(view) != meta['view_manifest_sha256']:
        raise ValueError('View manifest changed')
    rec = lowz.read_json(view)
    catalog = rec['parent']['payload']
    if sha256(catalog['path']) != catalog['sha256'] or sha256(view.with_suffix('.npz')) != rec['payload_sha256']:
        raise ValueError('Catalogue or membership changed')
    rows = fitsio.read(catalog['path'],columns=['TARGETID','RA','DEC','Z'])
    with np.load(view.with_suffix('.npz')) as members:
        rows = rows[members['parent_row']]
        np.testing.assert_array_equal(rows['TARGETID'],members['TARGETID'])
        rows = rows[(members['membership_bits'] & 2)!=0]
    xyz = coord.sky_mpc_h(rows['RA'],rows['DEC'],rows['Z'])
    plan,_,_ = lowz.load_plan()
    root = Path(plan['output_root'])
    sel = root/'point_selection_candidates_v1/oof_ph000.json'
    geo = coord.ROOT/'geometry/ph000/GEOMETRY_COMPLETE.json'
    angular = rec['angular']['payload']
    if (sha256(sel)!=meta['selection_sha256'] or sha256(geo)!=meta['window_sha256']
            or sha256(angular['path'])!=angular['sha256']):
        raise ValueError('Input bindings changed')
    row = next(r for r in lowz.read_json(geo)['pairs'] if r['pair_id']==meta['pair_id'])
    with h5py.File(root/'responses_matched_cic_v1/ph000/NGC_response.h5') as raw, np.load(angular['path']) as angular_map:
        local,wide,mid = inputs(row,raw,angular_map,plan,lowz.read_json(sel),
                                counts=RetainedCounts(row['grid'],xyz),rates=rec['probabilities'][1])
    original = load_training_batch([parent])
    def gpu(v):
        return View(v.structural.cuda(),v.depth.cuda())
    thin = (gpu(local),gpu(wide),*original[2:])
    for p,v in zip(original[:2],thin[:2]):
        if not (v.depth<=p.depth+1e-5).all() or not (v.depth<p.depth-1e-5).any():
            raise ValueError('Thinning failed expected-depth ordering')
    output = {}
    for name,batch in [('parent',original),('uniform',thin)]:
        torch.manual_seed(17)
        models = []
        losses = []
        for stage,refview in [('coarse',original[1]),('fine',original[0])]:
            ref = float(refview.depth[refview.structural[:,1:2]>0].median())
            model = Stage(stage,ref).cuda()
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            before = [p.detach().clone() for p in model.flow.parameters()]
            losses.append(train_step(model,ema,torch.optim.AdamW(model.parameters()),batch))
            if not any(not torch.equal(p,q) for p,q in zip(before,model.flow.parameters())):
                raise ValueError('Flow weights unchanged')
            models.append(ema)
        cg,fg = Geometry.make([mid],'coarse'),geometry([mid])
        _,rho = draw_pair(*models,[batch[:2]],cg,fg,torch.randn(1,1,*cg.shape,device='cuda'),
                          torch.randn(1,1,*fg.shape,device='cuda'),nfe=2)
        output[name] = dict(losses=losses,min_density=float(rho.min()))
    dest = scratch/'cfm_sampling_step1_v2'/os.environ['SLURM_JOB_ID']
    dest.mkdir(exist_ok=False)
    (dest/'PAIRED_COMPLETE.json').write_text(json.dumps(dict(passed=True,results=output,
        parent_receipt=sha256(parent),view_manifest=sha256(view),view_bit=1),indent=2))


if __name__=='__main__':
    main()
