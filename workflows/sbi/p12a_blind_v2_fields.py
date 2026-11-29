"""Build common, observation-only CIC basis for the two frozen deployments."""
import multiprocessing as mp
import sys
from pathlib import Path
import fitsio
import numpy as np
from astropy.cosmology import Planck18
from workflows.sbi.p12a_blind_v2_prepare import B,R,read,prepare,require_compute,sha256,cartesian_points
from workflows.abacus_tweb import p3a_build_canonical_fields as grid
from workflows.abacus_tweb.p3br_build_random_response import grid_from_component
from workflows.sbi.build_cfm_matched_response import source_point_mask
from workflows.sbi.p12a_cic_response_basis import project_basis
from workflows.sbi.prepare_cfm_lowz_inputs import save_json
G={}
def tile(sl):
    g=G;spec=g['spec'];cell=spec.cell_mpc
    start=np.array([s.start for s in sl]);shape=np.array([s.stop-s.start for s in sl])
    raw=grid.field_block(spec,sl,g['counts'],g['mask'],256,*g['zr'],None,g['schema'])
    w,b=project_basis(np.asarray(spec.origin)+cell*start,shape,cell,g['angular'],g['cap'],g['edges'],g['valid'])
    g['arr'][(slice(None),)+sl]=np.stack((raw['counts'],raw['exposure_apodized'],raw['exposure_binary'],*w,b))
    return 1
def run(out):
    require_compute();prepare(out)
    rec=read(out/'ROWS_READY.json')
    sel=read(R/'training_contract_v1/transforms/field/selection_manifest.json')['selection']
    for ph,m in rec['phases'].items():
        rows=fitsio.read(m['source'],columns=['RA','DEC','Z'])
        pts=cartesian_points(rows['RA'],rows['DEC'],rows['Z'])
        with np.load(m['angular']) as f:angular=dict(f)
        for cap,name in enumerate(('SGC','NGC')):
            spec=grid_from_component(dict(grid=m['grids'][name]))
            selmask,_=source_point_mask(rows,angular,name,dict(context_redshift=[0.,.6],excluded_sentinel_redshift=[.585,.595]))
            counts,qa=grid.cic_deposit(pts[selmask,:3],spec);assert qa['lost_weight']==0
            path=out/f'{ph}_{name}_basis.npy'
            arr=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(7,*spec.shape))
            G.update(spec=spec,counts=counts,mask=angular['support'].astype(bool)&(angular['domain']//2==cap),
                     zr=grid.cosmology_lookup(),schema=read(R/'p3_base.json'),angular=angular,cap=cap,
                     edges=Planck18.comoving_distance(sel['bin_edges']).value,valid=sel['valid'][cap],arr=arr)
            chunks=list(grid.iter_chunks(spec.shape,(24,24,24)))
            with mp.get_context('fork').Pool(120) as pool:
                assert sum(pool.imap_unordered(tile,chunks,chunksize=4))==len(chunks)
            arr.flush();G.clear();del arr,counts
            m[name+'_basis_sha256']=sha256(path)
            print(ph,name,'complete',flush=True)
    save_json(out/'FIELDS_READY.json',rec)
if __name__=='__main__':run(Path(sys.argv[1]))
