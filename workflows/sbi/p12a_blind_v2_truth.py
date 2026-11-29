"""Post-freeze galaxy identity, qualified own-position R7 truth and matched readout."""
import sys
from pathlib import Path
import fitsio
import numpy as np
from workflows.sbi.p12a_blind_v2_prepare import read,sha256
from workflows.sbi.p12a_galaxy_identity import identity_arrays
from workflows.abacus_tweb.p12a_confirmation_access import ROOT,PH,require
from workflows.abacus_tweb.annotate_cutsky_with_tweb_eigs import load_qualification,verify_source_rows
from workflows.abacus_tweb.galaxy_position_mapping import comoving_distance,reconstruct_native,field_indices
from workflows.abacus_tweb.tweb_grid_sampling import TWebGrid,LABEL_COLUMNS
from workflows.sbi.p12_train_base_response_fmpe import atomic_json

def join(ph):
    field=require(ph);dr=ROOT/'inputs';work=field.parent
    seal=ROOT/'predictions/BOTH_PHASES_FROZEN.json'
    m=read(dr/'FIELDS_READY.json')['phases'][ph];sample=dr/(ph+'.npz')
    assert sha256(sample)==m['sample_sha256'] and sha256(m['source'])==m['source_sha256']
    assert (field/'TWEB_COMPLETE.json').is_file()
    cert,cut=load_qualification(work/'qualification.json',ph,field)
    parent=work/'bright_parent.fits'; pr=read(Path(str(parent)+'.complete.json'))
    assert pr['phase']==ph and pr['galaxy_identity']=='phase + zero-based original CutSky SOURCE_ROW'
    table=fitsio.read(parent,columns=['TARGETID','SOURCE_ROW','FILE_NUM','HALO_INDEX','BOX_INDEX','RA','DEC','Z_COSMO','RES','CEN','HALO_MASS'])
    obs=fitsio.read(m['source'],columns=['TARGETID','RA','DEC','Z','FILE_NUM','HALO_INDEX','BOX_INDEX'])
    indices=obs['TARGETID'].astype('i8')-1
    assert np.all((indices>=0)&(indices<len(table)))
    t=table[indices];del table
    for col in ('TARGETID','FILE_NUM','BOX_INDEX','HALO_INDEX'):np.testing.assert_array_equal(t[col],obs[col])
    for col in ('RA','DEC'):np.testing.assert_allclose(t[col],obs[col],atol=1e-10,rtol=0)
    # Determine periodic-copy eligibility over the full active population, not the sample.
    active=(obs['Z']>=.01)&(obs['Z']<.55)
    a,b=np.deg2rad(t['RA']),np.deg2rad(t['DEC'])
    xyz=comoving_distance(t['Z_COSMO'])[:,None]*np.column_stack((np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)))
    masks,audit=identity_arrays(t,active,xyz)
    with np.load(sample) as f:i=f['parent'];ids=f['targetid']
    np.testing.assert_array_equal(t['TARGETID'][i],ids)
    own=t[i]
    with fitsio.FITS(cut) as source:verify_source_rows(own,source[1],own['SOURCE_ROW'])
    grid=TWebGrid(field)
    assert (grid.ngrid,grid.boxsize,grid.rsmooth)==(2048,2000.,7.)
    native=reconstruct_native(own['RA'],own['DEC'],own['Z_COSMO'])
    labels=grid.sample_indices(field_indices(native,ngrid=grid.ngrid,boxsize=grid.boxsize))
    truth=np.stack([labels[k] for k in LABEL_COLUMNS[:3]],axis=1)
    ok=masks['supervised_eligible'][i]
    assert active[i].all() and np.isfinite(truth).all() and (np.diff(truth,axis=1)>=0).all()
    dst=ROOT/'truth'/(ph+'.npz')
    with dst.open('xb') as fh:np.savez(fh,targetid=ids,eligible=ok,eigenvalues=truth)
    atomic_json(work/'JOIN.json',dict(r7_own_galaxy_verified=True,identity_verified=True,sha256=sha256(dst),
        unique_matched=len(ids),missing_links=0,periodic_copy_exclusions=int((~ok).sum()),identity_audit=audit,
        qualification_sha256=sha256(work/'qualification.json'),tweb_receipt_sha256=sha256(field/'TWEB_COMPLETE.json'),
        prediction_freeze_sha256=sha256(seal)))
def finish():
    dest=ROOT/'truth';seal=sha256(ROOT/'predictions/BOTH_PHASES_FROZEN.json')
    phases={ph:read(require(ph).parent/'JOIN.json') for ph in PH}
    assert all(m['prediction_freeze_sha256']==seal for m in phases.values())
    atomic_json(dest/'TRUTH_JOIN_COMPLETE.json',dict(prediction_freeze_sha256=seal,phases=phases))
if __name__=='__main__':
    if sys.argv[1]=='finish':finish()
    else:join(sys.argv[1])
