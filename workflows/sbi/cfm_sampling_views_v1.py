"""Shared view materializer. Invoke as a module from Illustris on a compute node."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

CONFIG=Path(__file__).resolve().parents[2]/'configs/shared_sampling_views_20261202_v1.json'
CFG=json.loads(CONFIG.read_text())
EDGES=np.asarray(CFG['shell_edges'])

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def quotas(n):
    n=np.asarray(n,np.int64)
    base=n//2
    shift=np.minimum(n,n[::-1])//4*np.sign(np.arange(2,-3,-1)).astype(int)
    return np.stack([n,base,base+shift,base-shift])

def membership(ids,z,phase,cap):
    if len(np.unique(ids))!=len(ids) or not np.all(ids[:-1]<ids[1:]):
        raise ValueError('Require unique sorted parent IDs')
    shell=EDGES.searchsorted(z,'right')-1
    n=np.array([(shell==j).sum() for j in range(5)])
    q=quotas(n)
    if np.array_equal(q[2],q[3]): raise ValueError('radial contrast not identifiable')
    keep=np.ones(len(ids),dtype='<u2')
    for i,seed in enumerate(CFG['seeds']):
        for j in range(5):
            tag=f'{phase}:{cap}:{seed}:{j}'.encode()
            rng=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(tag).digest()[:8],'little')))
            perm=rng.permutation(np.flatnonzero(shell==j))
            for v in (1,2,3):
                keep[perm[:q[v,j]]]|=1<<(1+3*i+v-1)
        keep[(shell<0)|(shell>=5)]|=7<<(1+3*i)
    return keep,q,shell

def run(ph):
    import fitsio
    from workflows.sbi.build_cfm_matched_response import lowz,source_point_mask
    lowz.require_compute()
    plan,policy,source=lowz.load_plan()
    if ph not in policy['training']+policy['development_and_calibration']:raise ValueError(ph)
    root=Path(source['root'])
    def payload(rec):
        return lowz.source_payload(root,ph,rec,plan['source_campaign']['sha256'],True)
    obs,ob=payload('OBSERVED_COMPLETE.json')
    ang,ab=lowz.source_payload(root,ph,'angular/ANGULAR_COMPLETE.json',plan['source_campaign']['sha256'])
    a=fitsio.read(obs,columns=['TARGETID','Z','RA','DEC'])
    out=Path(os.environ['SCRATCH'])/'abacus/sampling_views_v1'/os.environ['SLURM_JOB_ID']/ph
    out.mkdir(parents=True,exist_ok=False)
    with np.load(ang,allow_pickle=False) as angular:
        for cap in lowz.CAPS:
            m,_=source_point_mask(a,angular,cap,plan)
            parent=np.flatnonzero(m); parent=parent[np.argsort(a['TARGETID'][parent])]
            ids=a['TARGETID'][parent].astype('<i8');keep,q,s=membership(ids,a['Z'][parent],ph,cap)
            common=ids[(keep==1023)&(s>=0)&(s<5)]
            assert len(common)>0
            dst=out/(cap+'.npz')
            np.savez(dst,TARGETID=ids,parent_row=parent,shell=s.astype('i1'),membership_bits=keep,common_query=common)
            probs=np.divide(q,q[0],out=np.zeros(q.shape,float),where=q[0]>0)
            receipt=dict(schema=CFG['schema'],recipe_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                         phase=ph,cap=cap,parent=ob,angular=ab,quotas=q.tolist(),probabilities=probs.tolist(),
                         id_sha=digest(ids),membership_sha=digest(keep),query_sha=digest(common),rows=len(ids),
                         payload_sha256=lowz.sha256(dst),context_probability=1)
            (out/(cap+'.json')).write_text(json.dumps(receipt,indent=2))

if __name__=='__main__':run(sys.argv[1])
