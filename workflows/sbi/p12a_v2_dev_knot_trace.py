"""Frozen ph012/013 paired attribution. No fitting or blind labels."""
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

def run(out):
    assert os.environ.get('SLURM_STEP_ID') is not None
    b=Path(os.environ['SCRATCH'])/'abacus'
    dr=b/'p12a_dev_deploy_9205ab6'
    cfg=json.loads((Path(__file__).resolve().parents[2]/'configs/p12a_lowz_blind_v2_freeze.json').read_text())
    c=torch.load(b/'p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt',map_location='cpu',weights_only=False)
    phases=['ph006','ph012','ph013']
    rows=[np.load(dr/f'{ph}_rows.npz')['idx'] for ph in phases]
    ix=np.concatenate(rows); enc=np.vstack([np.load(dr/'fold_contexts.npz')[ph] for ph in phases])
    with np.load(b/'p12a_development_table_62094904/selection_sample.npz') as f:
        truth=f['truth_eigenvalues'][ix]; w=f['natural_weight'][ix]; phase=f['phase_index'][ix]
    assert np.array_equal(phase,np.repeat([20,21,22],list(map(len,rows))))
    prob=np.zeros((len(ix),4)); post=np.zeros(len(ix))
    for i in range(16):
        d=np.load(dr/f'draws/adopted_fold_rank{i}.npz')
        assert np.array_equal(d['idx'],ix[i::16])
        a=d['samples']; m=a.mean(1,keepdims=True)
        h=np.asarray((m+cfg['tau']*(a-m))*np.asarray(c['theta_std'])+np.asarray(c['theta_mean']),dtype='f8')
        h[:,:,1:]=np.logaddexp(0,h[:,:,1:]);e=h.cumsum(2)
        cl=(e>.2).sum(2);prob[i::16]=np.stack([(cl==k).mean(1) for k in range(4)],axis=1)
        post[i::16]=e[:,:,0].mean(1)
    assert np.allclose(prob.sum(1),1)
    with (out/'knot_trace.csv').open('w') as f:
        wr=csv.writer(f);wr.writerow(['phase','true_lambda1','n','encoder_below','posterior_misses','both_miss','encoder_only_miss','posterior_only_miss','p_knot','mean_encoder_minus_truth','mean_posterior_minus_truth','posterior_p_knot_le_half'])
        for j in [1,2]:
            for lo,hi in [(.2,np.inf),(.2,.25),(.25,np.inf),(.25,.35),(.35,np.inf)]:
                s=(phase==20+j)&(truth[:,0]>lo)&(truth[:,0]<=hi)
                a=enc[s,0]<=.2; bmiss=prob[s].argmax(1)!=3
                wr.writerow([phases[j],f'({lo},{hi}]',s.sum(),*[np.average(v,weights=w[s]) for v in [a,bmiss,a&bmiss,a&~bmiss,~a&bmiss,prob[s,3],enc[s,0]-truth[s,0],post[s]-truth[s,0],prob[s,3]<=.5]]])

if __name__=='__main__':run(Path(sys.argv[1]))
