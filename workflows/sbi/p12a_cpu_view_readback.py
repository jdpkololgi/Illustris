"""Pilot integrity only: verify paired identity, response paths and finite ordered draws."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def readback(out):
    manifest=json.loads((out/'PILOT_COMPLETE.json').read_text())
    receipt=[]
    for row in (r for r in manifest if 'arms' in r):
        cap=row['cap']
        def read(bit,stale):
            with np.load(out/f'cap{cap}_{bit}_{stale}.npz') as f:
                ids,ctx,eig=f['ids'],f['context'],f['eigenvalues']
                assert eig.shape==(row['rows'],256,3) and np.isfinite(eig).all()
                assert (np.diff(eig,axis=2)>=0).all() and np.isfinite(ctx).all()
                return ids,ctx
        ids,base=read(0,0)
        assert len(ids)==row['rows'] and np.all(np.diff(ids)>0)
        for bit in range(1,10):
            im,matched=read(bit,0); ist,stale=read(bit,1)
            np.testing.assert_array_equal(ids,im);np.testing.assert_array_equal(ids,ist)
            np.testing.assert_array_equal(stale[:,3:],base[:,3:])
            np.testing.assert_array_equal(matched[:,[3,5,6]],base[:,[3,5,6]])
            assert np.all(matched[:,4]<base[:,4])
        receipt.append(dict(cap=cap,rows=len(ids),ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),arms=19))
    assert len(receipt)==2 and len(list(out.glob('cap*.npz')))==38
    (out/'READBACK.json').write_text(json.dumps(receipt,indent=2))
    print(receipt)


if __name__=='__main__':readback(Path(sys.argv[1]))
