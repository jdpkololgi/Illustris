"""Source-only paired view replay; no density truth or learned weights read."""
import json, os, sys
from pathlib import Path
import fitsio,h5py,numpy as np
from workflows.sbi.cfm_sampling_views_v1 import run,digest,CFG
from workflows.sbi.cfm_sampling_response_v1 import structure,project
from workflows.sbi.build_cfm_matched_response import lowz,coord
from workflows.abacus_tweb.p3a_build_canonical_fields import GridSpec,cic_deposit

def main(ph):
    lowz.require_compute()
    if ph not in ('ph000','ph006'):raise ValueError('Pilot phases only')
    run(ph)
    base=Path(os.environ['SCRATCH'])/'abacus/sampling_views_v1'/os.environ['SLURM_JOB_ID']/ph
    plan,policy,_=lowz.load_plan();root=Path(plan['output_root'])
    train=ph in policy['training'];omit=ph if train else None
    sf=root/'point_selection_candidates_v1'/('oof_'+ph+'.json' if train else 'full.json')
    sel=lowz.read_json(sf)
    assert sel['fit_phases']==[p for p in policy['training'] if p!=omit] and sel['omitted_phase']==omit
    geo=coord.ROOT/'geometry'/ph/'GEOMETRY_COMPLETE.json'
    for cap in lowz.CAPS:
        rec=lowz.read_json(base/(cap+'.json'))
        rows=fitsio.read(rec['parent']['payload']['path'],columns=['TARGETID','RA','DEC','Z'])
        with np.load(base/(cap+'.npz')) as v:
            a=rows[v['parent_row']];bits=v['membership_bits']
            np.testing.assert_array_equal(a['TARGETID'],v['TARGETID'])
        xyz=coord.sky_mpc_h(a['RA'],a['DEC'],a['Z'])
        with np.load(rec['angular']['payload']['path']) as g: angular={k:g[k] for k in ('domain','support','angular_response')}
        row=next(r for r in lowz.read_json(geo)['pairs'] if r['pair_id']==f'{ph}_{cap}_s0_boundary_00')
        grid=row['grid'];cell=grid['cell_mpc_h'];start=4*(np.asarray(row['center'])//4)-24
        shape=(48,)*3;assert np.all(start>=0) and np.all(start+48<=grid['shape'])
        origin=np.array(grid['origin_mpc_h'])+start*cell
        near=np.all((xyz>=origin-cell)&(xyz<=origin+49*cell),axis=1)
        xyz,bits=xyz[near],bits[near]
        sl=tuple(slice(i,i+48) for i in start)
        raw=root/'responses_matched_cic_v1'/ph/(cap+'_response.h5')
        with h5py.File(raw) as f:
            sup=f['support_random'][sl];old=f['expected_counts_random'][sl];counts=f['counts'][sl]
        probs=np.asarray(rec['probabilities'])
        es=[project(origin,shape,cell,angular,cap,plan,sel,p) for p in probs]
        if not train:np.testing.assert_allclose(es[0],old,atol=1e-6,rtol=2e-6)
        records=[]
        for i in range(10):
            n,_=cic_deposit(xyz[(bits&(1<<i))!=0],GridSpec(tuple(origin),shape,cell,0.))
            if i==0:np.testing.assert_allclose(n,counts,atol=2e-5,rtol=2e-6)
            for arm,ex in [('known',es[0 if not i else 1+(i-1)%3]),('stale',es[0])]:
                for f in (1,4):
                    x,v,depth=structure(n,ex,sup,cell,f)
                    # Keep only inner eight raw cells: full 4-sigma halo on both scales.
                    core=(slice(20//f,28//f),)*3
                    records.append(dict(view_bit=i,arm=arm,factor=f,
                        valid=int(v[core].sum()),structural_sha=digest(x[core]),depth_sha=digest(depth[core])))
        marker=dict(phase=ph,cap=cap,pair=row['pair_id'],selection_sha=lowz.sha256(sf),
                    geom_sha=lowz.sha256(geo),source_start=start.tolist(),core_support_sha=digest(sup[20:28,20:28,20:28]),
                    records=records,scope='input wiring only; not sampler evaluation')
        (base/(cap+'_crop.json')).write_text(json.dumps(marker,indent=2))

if __name__=='__main__':main(sys.argv[1])
