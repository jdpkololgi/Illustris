"""Observation-only preparation. Never opens a parent linkage or truth file."""
import json
import sys
from pathlib import Path
import fitsio
import numpy as np
from workflows.sbi.prepare_cfm_lowz_inputs import require_compute, sha256
from workflows.sbi.p12_prepare_base_response_dataset import stratified_indices
from workflows.sbi.p12a_phase_training_cores import core_arrays
from workflows.sbi.p12a_parent_response import sample_centres
from workflows.sbi.p12_export_unet_summaries import ntilde_at_rows
from workflows.abacus_tweb.p10_build_phase_index import cartesian_points
from workflows.abacus_tweb.p3a_build_canonical_fields import grid_from_xyz
from workflows.abacus_tweb.p3br_build_random_response import angular_boundary_distance

B=Path('/pscratch/sd/d/dkololgi/abacus')
R=B/'p12a_lowz_20261029_v1'
read=lambda p:json.loads(p.read_text())
def prepare(out):
    require_compute()
    contract=Path(__file__).resolve().parents[2]/'configs/p12a_lowz_blind_v2_freeze.json'
    freeze=read(contract)
    edges=freeze['science_shell_edges']
    pairs=read(R/'registry.json')['redshift_contract']['shells']
    if len(edges)!=5 or list(map(list,zip(edges,edges[1:])))!=pairs:
        raise ValueError('Frozen blind shells differ from the four P12-A training shells')
    out.mkdir(exist_ok=False,parents=True)
    result={}
    for ph in freeze['phases']:
        source=B/'p10_galaxy_v2_20261020'/ph/'catalogues/blind_observed'/f'{ph}_bgs_bright_full_observed_geometry.fits'
        receipt=read(Path(str(source)+'.complete.json'))
        assert receipt['pass'] and receipt['blind_contract']['target_columns_written']==[]
        digest=sha256(source);assert digest==receipt['output']['sha256']
        rows=fitsio.read(source,columns=['RA','DEC','Z','TARGETID'])
        z=rows['Z'];ids=rows['TARGETID'];assert len(np.unique(ids))==len(ids)
        context=(z>0)&(z<.6)&~((z>=.585)&(z<.595))
        shell=np.searchsorted(edges,z,side='right')-1
        active=context&(shell>=0)&(shell<len(edges)-1)
        xyz=cartesian_points(rows['RA'],rows['DEC'],z); cap=xyz[:,3].astype('i1')
        ar=read(B/'e2e_field_v3/coupled_20260918_v1/observations'/ph/'angular/ANGULAR_COMPLETE.json')
        ap=Path(ar['outputs'][0]['path']);assert ar['phase']==ph and ar['pass'] and sha256(ap)==ar['outputs'][0]['sha256']
        geom=read(R/'ph012/p12a_lowz_geometry_response/GEOMETRY.json')
        grids={};support=np.zeros(len(ids),bool);dist=np.full(len(ids),np.nan,'f4')
        with np.load(ap) as a:
            for c,name in enumerate(('SGC','NGC')):
                grids[name]=grid_from_xyz(xyz[context&(cap==c),:3],5.,40.).as_dict()
                mask=a['support'].astype(bool)&(a['domain']//2==c)
                angle=angular_boundary_distance(mask);i=np.flatnonzero(active&(cap==c))
                for part in np.array_split(i,32):
                    dist[part],support[part]=sample_centres(xyz[part],dict(grid=grids[name]),mask,angle,geom)
        cores,ass=core_arrays(xyz,cap,shell,context,active,active,ids,grids)
        pool=np.flatnonzero(support[ass['parent_node_id']]);num=int(ph[2:])
        chosen,w,_=stratified_indices(shell[ass['parent_node_id'][pool]],200000,12142+num)
        sub=np.random.default_rng(20261128+num).choice(len(chosen),25000,replace=False)
        ai=pool[chosen[sub]];parent=ass['parent_node_id'][ai];core=ass['core_id'][ai]
        np.testing.assert_array_equal(np.unique(shell[parent]),np.arange(4))
        assert np.min(core)>=0 and np.max(core)<2**22
        fold=np.random.default_rng([20261129,num]).integers(20,size=2**22)[core]
        sel=read(R/'training_contract_v1/transforms/field/selection_manifest.json')
        density=ntilde_at_rows(sel,cap[parent],z[parent])
        path=out/(ph+'.npz')
        np.savez(path,targetid=ids[parent],parent=parent,core=core,fold=fold,cap=cap[parent],z=z[parent],
            xyz=xyz[parent,:3],distance=dist[parent],density=density,shell=shell[parent],w=w[sub],
            start=cores['voxel_start'][core],stop=cores['voxel_stop'][core])
        result[ph]=dict(rows=len(parent),source=str(source),source_sha256=digest,angular=str(ap),
            angular_sha256=sha256(ap),grids=grids,sample_sha256=sha256(path))
    (out/'ROWS_READY.json').write_text(json.dumps(dict(phases=result,freeze_sha256=sha256(contract)),indent=2))

if __name__=='__main__':prepare(Path(sys.argv[1]))
