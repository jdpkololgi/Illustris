"""Decompose patch thinning shifts on identical cells without rerunning the CFM."""
import os
from pathlib import Path
import numpy as np
from workflows.sbi.cfm_thinning_cpu_pilot import L, exterior


def run():
    L.c.require_compute(); L.phase='ph006'; L.freeze()
    root=Path(os.environ['SCRATCH'])/'abacus'
    ref=L.read(root/'cfm_thinning_refinement_62605993/COMPLETE.json')
    out=root/('cfm_tensor_replay_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(exist_ok=False)
    row=next(r for r in L.rows('NGC') if r['pair_id']==ref['region'])
    fg=L.canvas.geometry([np.asarray(row['center'])+[16,0,0]])
    origin=np.array(row['grid']['origin_mpc_h'])+np.array(fg.origin)*6.766
    sl=L.cuts(row,origin); shape=tuple(s.stop-s.start for s in sl)
    prior=exterior.SpatialPrior(tuple(n+64 for n in fg.shape),L.read(L.prior/'PRIOR.json'),workers=8)
    kernels=L.tidal.kernel(prior.shape,shape,offset=tuple(s.start+32 for s in sl))
    import h5py
    mid=np.asarray(row['center'])+[16,0,0]
    with h5py.File(L.checked(L.read(L.coord.ROOT/'observations/ph006/NGC_COMPLETE.json'))) as raw:
        support=L.wd.build_lowz_fine_observations(row['grid'],mid,raw)[L.products.LOCAL_CHANNELS.index('support_random')]
    sums={}; eig={}; common=None
    for draw in range(ref['draws']):
        d=root/f'cfm_thinning_cpu_62605993_nfe64_draw{draw:02d}'
        seed=int(L.c.digest(['spatial-exterior-cap-v1','ph006','NGC',draw])[:15],16)
        with np.load(d/'density.npz') as fields:
            for key in fields.files:
                with np.load(d/(key+'.npz')) as saved:
                    cells=saved['cells']
                    if common is None:common=cells.copy()
                    np.testing.assert_array_equal(common,cells)
                    f,_=exterior.complete_density(fields[key],support,prior,np.random.default_rng(seed),'learned',32)
                    t=L.tidal.convolve(f-1,kernels,shape,workers=8).reshape(-1,6)[cells]
                    v=L.tidal.eigensystem(t)
                    np.testing.assert_allclose(v,saved['pred'][:,1:],rtol=1e-7,atol=1e-8)
                    sums[key]=sums.get(key,0)+t
                    eig[key]=eig.get(key,0)+v
        print('verified tensor replay',draw,flush=True)
    result={}
    for model in ref['scores']:
        a,b=[model+'_'+s for s in ('parent','uniform')]
        n=ref['draws']
        total=((eig[b]-eig[a])/n).mean(0)
        mean_tensor=(L.tidal.eigensystem(sums[b]/n)-L.tidal.eigensystem(sums[a]/n)).mean(0)
        np.testing.assert_allclose(total,ref['scores'][model]['thinning_shift'][1:],atol=1e-9)
        result[model]=dict(total=total.tolist(),mean_tensor=mean_tensor.tolist(),
                           change_in_ordering_gap=(total-mean_tensor).tolist())
    L.c.atomic_json(out/'COMPLETE.json',dict(result=result,region=ref['region'],cells=len(common),draws=n,
        source_job=62605993,scope='empirical tensor decomposition, one fixed catalogue thinning'))


if __name__=='__main__':run()
