"""Build missing development views and enumerate supported, matched science rows before inference."""
import json
import os
from pathlib import Path

import numpy as np
from workflows.sbi.cfm_sampling_views_v1 import CONFIG, digest, run
from workflows.sbi.p12_sampling_loader_v1 import ROOT, SHELLS, checked, load_contract
from workflows.sbi.prepare_cfm_lowz_inputs import require_compute, sha256


def main():
    require_compute()
    job = os.environ['SLURM_JOB_ID']
    base = Path(os.environ['SCRATCH']) / 'abacus'
    views = base / 'sampling_views_v1'
    out = base / ('p12a_cpu_census_' + job)
    out.mkdir(exist_ok=False)
    protocol = ROOT / 'configs/p12a_v2_sampling_replay_dec05.json'
    config = json.loads(protocol.read_text())
    assert tuple(config['science_edges']) == tuple(SHELLS)
    reports = []
    with load_contract('full') as loader:
        for phase in config['phases']:
            vroot = views / ('62433125' if phase == 'ph006' else job)
            if phase != 'ph006':
                run(phase)
            phroot = loader.root / 'phases' / phase
            ids = np.load(phroot / 'parent_targetid.npy', mmap_mode='r')
            z = np.load(phroot / 'parent_redshift.npy', mmap_mode='r')
            geom = base / 'p12a_lowz_20261029_v1' / phase / 'p12a_lowz_geometry_response' / 'GEOMETRY_RESPONSE_COMPLETE.json'
            marker = json.loads(geom.read_text())
            assert marker['geometry_features_ready'] and marker['phase'] == phase and marker['rows'] == len(ids)
            support = np.load(checked(marker['arrays']['support'], marker['array_sha256']['support']), mmap_mode='r')
            src = loader.phase_records[phase]['inputs']
            with np.load(checked(src['assignment'], src['assignment_sha256'])) as f:
                parent, cap, core, eligible = (f[k] for k in ('parent_node_id','cap','core_id','supervised_eligible'))
            eligible = eligible.astype(bool) & support[parent].astype(bool)
            for ci, name in enumerate(('SGC','NGC')):
                record = vroot / phase / (name + '.json')
                view = json.loads(record.read_text())
                checked(CONFIG, view['recipe_sha256'])
                assert view['phase'] == phase and view['cap'] == name
                with np.load(checked(record.with_suffix('.npz'), view['payload_sha256'])) as f:
                    common = f['common_query']
                assert digest(common) == view['query_sha'] and np.all(common[1:] > common[:-1])
                a = np.flatnonzero(eligible & (cap == ci))
                a = a[np.isin(ids[parent[a]], common)]
                a = a[np.lexsort((ids[parent[a]], core[a]))]
                rows, cores = parent[a], core[a]
                shell = np.searchsorted(SHELLS, z[rows], side='right') - 1
                assert len(np.unique(ids[rows])) == len(rows) and set(shell.tolist()) == set(range(4))
                path = out / (phase + '_' + name + '.npz')
                np.savez(path, parent=rows, core=cores, targetid=ids[rows], shell=shell)
                reports.append(dict(phase=phase,cap=name,views=str(record),view_sha256=sha256(record),
                                    rows=len(rows),cores=len(np.unique(cores)),shell_counts=np.bincount(shell).tolist(),
                                    path=str(path),sha256=sha256(path)))
    (out/'CENSUS_COMPLETE.json').write_text(json.dumps(dict(protocol_sha256=sha256(protocol),caps=reports),indent=2))


if __name__ == '__main__':
    main()
