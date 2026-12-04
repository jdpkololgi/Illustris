"""CPU refinement, frozen ph006 window; independent units for MC error are noise draws."""
import os
from pathlib import Path
import numpy as np
from workflows.sbi.cfm_thinning_cpu_pilot import main as sample, L


def run():
    L.c.require_compute()
    root=Path(os.environ['SCRATCH'])/'abacus'
    pilot=L.read(root/'cfm_thinning_cpu_62604349/COMPLETE.json')
    out=root/('cfm_thinning_refinement_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(exist_ok=False)
    ensembles={key:[] for key in pilot['scores']}
    truth=cells=None
    for draw in range(8):
        d=sample(draw,64,True)
        r=L.read(d/'COMPLETE.json')
        for k in ('checkpoint_hashes','view_manifest','phase','region','cap'):assert r[k]==pilot[k]
        assert r['draw']==draw and r['nfe']==64
        contrast={}
        for key in ensembles:
            s,=r['scores'][key]; p,=pilot['scores'][key]
            for k in ('mask_hash','cells','z'):assert s[k]==p[k]
            with np.load(d/(key+'.npz')) as f:
                if truth is None:truth,cells=f['truth'],f['cells']
                np.testing.assert_array_equal(f['truth'],truth);np.testing.assert_array_equal(f['cells'],cells)
                x=f['pred'];assert np.isfinite(x).all()
                np.testing.assert_allclose((x-truth).mean(0),s['bias'],atol=1e-10)
                ensembles[key].append(x)
            contrast[key]=(np.array(s['bias'])-p['bias']).tolist()
        if draw==0:L.c.atomic_json(out/'SOLVER.json',dict(bias_change_64_minus_4=contrast,draw=0))
    scores={}
    for model in ('baseline','challenger'):
        a,b=[np.stack(ensembles[model+'_'+v]) for v in ('parent','uniform')]
        shift=(b-a).mean(1)
        def summarize(x):
            return dict(bias=(x.mean(0)-truth).mean(0).tolist(),
                        mean_cell_sd=x.std(0,ddof=1).mean(0).tolist(),
                        mean_field_rmse=np.sqrt(((x.mean(0)-truth)**2).mean(0)).tolist())
        scores[model]=dict(parent=summarize(a),uniform=summarize(b),
                           thinning_shift=shift.mean(0).tolist(),draw_level_shifts=shift.tolist(),
                           shift_mcse=(shift.std(0,ddof=1)/np.sqrt(len(shift))).tolist())
    L.c.atomic_json(out/'COMPLETE.json',dict(scores=scores,region=pilot['region'],draws=8,nfe=64,
        fields=['rho','lambda1','lambda2','lambda3'],cells=len(cells),z=s['z'],
        scope='one fixed thinning and region; draw MC uncertainty only'))


if __name__=='__main__':run()
