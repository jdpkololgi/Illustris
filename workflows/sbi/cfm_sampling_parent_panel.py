"""Build parent-only CFM training payloads on CPU nodes and bind their depth reference."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from workflows.sbi.cfm_sampling_smoke_v2 import ROOT, coord, inputs, lowz
from workflows.sbi.cfm_sampling_train_v2 import fit_depth_reference, sha256


def panel():
    _, policy, _ = lowz.load_plan()
    rows = []
    for phase in policy['training']:
        rec = lowz.read_json(ROOT/'data'/phase/'COMPLETE.json')
        pairs = rec['pairs']
        if not rec['passed'] or any(r['phase'] != phase for r in pairs):
            raise ValueError(f'Invalid training panel in {phase}')
        if any(sum(r['cap'] == cap for r in pairs) != 24 for cap in ('NGC','SGC')):
            raise ValueError(f'Incomplete cap in {phase}')
        rows.extend(pairs)
    if len({r['pair_id'] for r in rows}) != 960:
        raise ValueError('Expected 960 distinct registered domains')
    return rows


@lru_cache(maxsize=2)
def bindings(phase, cap):
    plan, policy, source = lowz.load_plan()
    if phase not in policy['training']:
        raise PermissionError(phase)
    selection_path = Path(plan['output_root'])/'point_selection_candidates_v1'/f'oof_{phase}.json'
    selection = lowz.read_json(selection_path)
    if selection['omitted_phase'] != phase or set(selection['fit_phases']) != set(policy['training'])-{phase}:
        raise ValueError('OOF mismatch')
    angular_path, _ = lowz.source_payload(Path(source['root']),phase,'angular/ANGULAR_COMPLETE.json',
                                         plan['source_campaign']['sha256'])
    with np.load(angular_path) as data:
        angular = {k:data[k] for k in ('support','domain','angular_response')}
    obs = coord.ROOT/'observations'/phase/f'{cap}_COMPLETE.json'
    raw = lowz.read_json(obs)['outputs'][0]
    return plan,selection,angular,raw,sha256(selection_path),sha256(obs)


def build(row):
    phase, cap, pair = (row[k] for k in ('phase','cap','pair_id'))
    plan, selection, angular, raw, selection_sha, view_sha = bindings(phase,cap)
    dest = output_dir()/pair
    dest.mkdir()
    with h5py.File(raw['path']) as f:
        local,wide,mid = inputs(row,f,angular,plan,selection)
    tr = lowz.read_json(ROOT/'data'/phase/pair/'TARGETS.json')
    truth = tr['output']
    if not tr['passed'] or tr['pair_id']!=pair or sha256(truth['path'])!=truth['sha256']:
        raise ValueError('Training truth binding mismatch')
    payload = dest/'parent.npz'
    with np.load(truth['path']) as data, payload.open('xb') as f:
        np.savez(f,local_structure=local.structural[0],local_depth=local.depth[0],
                 wide_structure=wide.structural[0],wide_depth=wide.depth[0],
                 rho=data['rho'][None],coarse_wide=data['coarse_wide'][None])
    receipt = dict(schema='cfm-sampling-training-v2',phase=phase,cap=cap,pair_id=pair,
                   view_bit=0,view_manifest_sha256=view_sha,parent_response=raw,
                   selection_fit_phases=selection['fit_phases'],selection_omitted_phase=phase,
                   selection_sha256=selection_sha,target_sha256=truth['sha256'],
                   window_sha256=sha256(ROOT/'data'/phase/'COMPLETE.json'),midpoint=mid.tolist(),
                   payload=dict(path=str(payload),sha256=sha256(payload)))
    (dest/'INPUT.json').write_text(json.dumps(receipt))
    return pair


def output_dir():
    return Path(os.environ['SCRATCH'])/'abacus/cfm_parent_panel_v2'/os.environ['SLURM_JOB_ID']


def main(mode):
    lowz.require_compute()
    rows = panel()
    dest = output_dir()
    dest.mkdir(parents=True,exist_ok=True)
    if mode=='worker':
        rank = int(os.environ['SLURM_PROCID'])
        size = int(os.environ['SLURM_NTASKS'])
        local_rows = rows[len(rows)*rank//size:len(rows)*(rank+1)//size]
        for phase,cap in sorted({(r['phase'],r['cap']) for r in local_rows}):
            raw = bindings(phase,cap)[3]
            if sha256(raw['path'])!=raw['sha256']:
                raise ValueError(f'Parent response changed for {phase} {cap}')
        with ProcessPoolExecutor(max_workers=32) as pool:
            for pair in pool.map(build,local_rows):
                print(pair,flush=True)
    elif mode=='finish':
        manifest = dest/'PANEL.json'
        manifest.write_text(json.dumps(dict(samples=rows)))
        gate = Path(os.environ['SCRATCH'])/'abacus/cfm_sampling_step1_v2/62433125/SMOKE_COMPLETE.json'
        fit_depth_reference([dest/r['pair_id']/'INPUT.json' for r in rows],dest/'DEPTH_REFERENCE.json',gate,manifest)
    else:
        raise ValueError(mode)


if __name__=='__main__':
    main(sys.argv[1])
