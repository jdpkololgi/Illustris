"""Bounded real-data loader gate: two caps of ph000 and ph006, all ten views."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from workflows.sbi.p12_sampling_loader_v1 import load_contract, ViewCap
from workflows.sbi.cfm_sampling_views_v1 import run, digest
from workflows.sbi.p12_sampling_train_v1 import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--views',type=Path)
    args=p.parse_args()
    from workflows.sbi.prepare_cfm_lowz_inputs import require_compute
    require_compute()
    args.output.mkdir(parents=True,exist_ok=False)
    views=args.views or Path(os.environ['SCRATCH'])/'abacus/sampling_views_v1'/os.environ['SLURM_JOB_ID']
    records=[]
    for phase in ('ph000','ph006'):
        if not args.views:run(phase)
        # Omitted-phase training contract exercises the actual staged OOF loader.
        fit='omit_ph000' if phase=='ph000' else 'full'
        with load_contract(fit) as loader:
            adapter=loader.field_adapter(phase)
            cores=np.array([r.core_id for r in loader.validation_refs(phase)])
            for cap in (0,1):
                candidates=cores[adapter.core_cap[cores]==cap]
                counts=adapter.core_offsets[candidates+1]-adapter.core_offsets[candidates]
                core=int(candidates[np.argmax(counts)])
                view=ViewCap(loader,views,phase,cap);first=None
                for bit in range(10):
                    b=view.patch(core,bit)
                    if len(b['ids'])==0:raise ValueError('empty pilot rows')
                    if first is None:first=b
                    for key in ('ids','truth','shell','weight'):
                        np.testing.assert_array_equal(b[key],first[key])
                    np.testing.assert_array_equal(b['x'][1],first['x'][1])
                    np.testing.assert_array_equal(b['points'],first['points'])
                    for arm in ('known','stale') if bit else ('known',):
                        a=b if arm=='known' else view.patch(core,bit,stale=True)
                        dst=args.output/f'{phase}_cap{cap}_core{core}_view{bit}_{arm}.npz'
                        np.savez(dst,**{k:(v.numpy() if hasattr(v,'numpy') else v) for k,v in a.items()})
                        records.append(dict(phase=phase,fit=fit,cap=cap,core=core,view=bit,arm=arm,
                                            rows=len(a['ids']),ids_sha=digest(a['ids']),
                                            path=str(dst.resolve()),sha256=sha(dst)))
                    print(json.dumps(records[-1]),flush=True)
                del view
    record=dict(schema='p12-sampling-loader-check-v1',pass_loader=True,records=records,
                scope='one populated core per cap/phase; not all-shell scientific validation',
                views=str(views.resolve()),job=os.environ['SLURM_JOB_ID'])
    (args.output/'COMPLETE.json').write_text(json.dumps(record,indent=2))

if __name__=='__main__':main()
