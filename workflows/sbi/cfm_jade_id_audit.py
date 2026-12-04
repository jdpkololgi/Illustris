"""Read producer, assigned and raw native IDs exactly; spatial neighbours are diagnostics only."""
import json
import os
from pathlib import Path
import asdf
import fitsio
import h5py
import numpy as np
from workflows.sbi.cfm_jade_highz_prepare import c,root,phase
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog


def run():
    c.require_compute()
    prep=root/'cfm_jade_highz_62609128'
    out=root/('cfm_jade_test_'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=False)
    with np.load(prep/'CENTRAL_TRACE.npz') as f:d=dict(f)
    target=d['TARGETID']; orig=d['HALO_ID']; assert orig.dtype.kind in 'iu'
    files='/global/cfs/cdirs/desi/users/jpiat/DA2/mocks/abacus/forFA6.fits'
    found={}
    with fitsio.FITS(files) as ft:
        t=ft[1]
        for off in range(0,t.get_nrows(),500000):
            ids=t['TARGETID'][off:off+500000]; rr=off+np.flatnonzero(np.isin(ids,target))
            if not len(rr):continue
            for row in t.read(rows=rr,columns=['TARGETID','HALO_ID','FILE_NUM']):
                key=int(row['TARGETID']);assert key not in found and row['HALO_ID'].dtype.kind in 'iu'
                found[key]=(int(row['HALO_ID']),int(row['FILE_NUM']))
    assert len(found)==len(target) and all(found[int(k)]==(int(h),int(s)) for k,h,s in zip(target,orig,d['FILE_NUM']))
    results=[]
    for slab in np.unique(d['FILE_NUM']):
        path=c.paths(phase)['snapshot_root']/'halo_info'/f'halo_info_{slab:03d}.asdf'
        with asdf.open(path) as f:
            raw=np.asarray(f['data']['id']).copy()
            assert raw.dtype.kind in 'iu' and np.all(raw>=0)
        ids=np.asarray(raw,dtype=np.uint64)
        order=np.argsort(ids); ids=ids[order]
        cat=CompaSOHaloCatalog(path,fields=['id','x_L2com'],cleaned=False,subsamples=False,convert_units=True,verbose=False)
        pos=np.asarray(cat.halos['x_L2com']); assert len(raw)==len(pos) and cat.header['SimName']=='AbacusSummit_base_c000_ph006'
        for i in np.flatnonzero(d['FILE_NUM']==slab):
            h=np.uint64(orig[i]); j=int(np.searchsorted(ids,h))
            exact=j<len(ids) and int(ids[j])==int(h)
            def distance(p):return np.linalg.norm((d['sky'][i]-1000-p+1000)%2000-1000,axis=-1)
            near=int(order[j]) if exact else int(np.argmin(distance(pos.astype(float))))
            results.append(dict(target=int(target[i]),slab=int(slab),producer=int(h),raw_native=int(raw[near]),
                reader_native=int(cat.halos['id'][near]),exact=exact,distance=float(distance(pos[near]))))
    dist=[r['distance'] for r in results if r['exact']]
    passed=bool(len(dist)==256 and np.quantile(dist,.95)<.001 and max(dist)<.01 and np.median(d['displaced'])>1)
    c.atomic_json(out/'LINKAGE.json',dict(passed=passed,rows=results,n_exact=len(dist),
        trace_sha256=c.sha256(prep/'CENTRAL_TRACE.npz'),source=files))
    print('exact producer/assigned/native links:',len(dist),'of',len(results),'alignment:',passed,flush=True)
    return passed


if __name__=='__main__':raise SystemExit(0 if run() else 3)
