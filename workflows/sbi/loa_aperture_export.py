"""Website aperture measurements on native grids. Post-hoc, no fitted parameters."""
import json, os, socket
from pathlib import Path
import numpy as np
import h5py
from scipy.ndimage import minimum_filter

assert socket.gethostname().startswith("nid") and os.environ["SLURM_JOB_ID"]
root=Path(os.environ["SCRATCH"])/"abacus/e2e_field_v3"
out=root/("aperture_web_"+os.environ["SLURM_JOB_ID"])
out.mkdir()
blind=root/"lowz_cfm_blind_confirmation_v1"
geom=json.loads((blind/"GEOMETRY_FROZEN.json").read_text())
rng=np.random.default_rng(71201)
def centers(mask,n):
    # Work in slabs so full-cap selection does not require a second large cube.
    valid=minimum_filter(mask,size=5,mode="constant",cval=0)
    ids=np.flatnonzero(valid)
    if not len(ids):return np.empty((0,3),int)
    return np.array(np.unravel_index(rng.choice(ids,min(n,len(ids)),replace=False),mask.shape)).T
def measure(a,p):
    x,y,z=p
    return [float(a[x-r:x+r+1,y-r:y+r+1,z-r:z+r+1].mean(dtype=np.float64)-1) for r in (0,1,2)]
def save(name,obj):
    tmp=out/(name+".tmp");tmp.write_text(json.dumps(obj,allow_nan=False,separators=(",",":")));tmp.rename(out/(name+".json"))
for ph in ("ph018","ph019"):
    truth=np.load(blind/"blind_score_61911489"/(ph+"_truth.npy"),mmap_mode="r")
    rows=[]
    for i,row in enumerate(geom["phases"][ph]["pairs"]):
        cap=row["cap"];mask=np.zeros((32,16,16),bool)
        with h5py.File(blind/"matched_reference_v1"/f"{ph}_{cap}.h5") as f:
            for g in f[row["pair_id"]].values():mask.flat[g["flat_cell"][:]]=True
        pts=centers(mask,24)
        if not len(pts):continue
        values=[]
        for j in range(32):
            with h5py.File(blind/ph/cap/"predictions"/f"draw_{j:03d}/density/FIELD.h5") as f:
                loc=(np.array(row["grid"]["origin_mpc_h"])+(np.array(row["center"])-16)*3.383-f.attrs["origin_mpc_h"])/6.766
                assert np.allclose(loc,loc.round())
                a=f["rho"][(0,*[slice(v,v+n) for v,n in zip(loc.round().astype(int),mask.shape)])]
                values.append([measure(a,p) for p in pts])
        t=truth[i].reshape(*mask.shape,4)[...,0]
        for p,v in zip(pts,np.moveaxis(values,1,0)):
            rows.append(dict(region=row["pair_id"],cell=p.tolist(),truth=measure(t,p),draws=v.tolist()))
    assert rows;save(ph,rows);print(ph,len(rows),flush=True)
for cap in ("NGC","SGC"):
    base=root/"lowz_loa_response_61911856"/cap
    with h5py.File(base/"map_62099144/CAP_MAP.h5") as f:
        pts=centers(f["shell"][:]>=0,384);o=f.attrs["origin_mpc_h"];dx=f.attrs["cell_mpc_h"]
    assert len(pts) and np.isclose(dx,6.766)
    values=[]
    for j in range(32):
        with h5py.File(base/"predictions"/f"draw_{j:03d}/density/FIELD.h5") as f:
            assert np.allclose(f.attrs["origin_mpc_h"],o)
            a=f["rho"][0]
            values.append([measure(a,p) for p in pts])
        print(cap,j,flush=True)
    save(cap,[dict(cell=p.tolist(),xyz=(o+(p+.5)*dx).tolist(),draws=v.tolist()) for p,v in zip(pts,np.moveaxis(values,1,0))])
save("COMPLETE",dict(sides=[1,3,5],dx=6.766,seed=71201,members=32,quantity="mean native rho minus one",support="complete 5-cell cube, identical centers across scales"))
