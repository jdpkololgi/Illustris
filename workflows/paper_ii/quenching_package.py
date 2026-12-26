"""Reproducibility bundle. Raw survey records remain at NERSC."""
from quenching_robustness import *
import shutil,zipfile,json
from pathlib import Path

compute()
src=Path(__file__).resolve().parent
bundle=DEST/'workflows/paper_ii'
bundle.mkdir(exist_ok=True,parents=True)
for name in ['quenching_robustness','quenching_robustness_plot','quenching_contrasts','quenching_diagnostics','quenching_controls','quenching_proof','quenching_web','quenching_sdss','quenching_package','quenching_extra','efficiency','efficiency_data','efficiency_check','prepare','quenching','paper_style']:
    shutil.copy2(src/(name+'.py'),bundle)
shutil.copy2(src/'efficiency_proof.tex',bundle)
shutil.copy2(src/'quenching_results.md',DEST/'README.md')
shutil.copy2(src/'quenching_results.md',bundle)
manifest=read(DEST/'baseline/sources.json')['sources']
for path in [SCR/'loa_nandi_20261225/joined.npz',SCR/'abacus/e2e_field_v3/lowz_loa_preparation_61911547/ANGULAR.npz',VAC/'FULL_VAC_COMPLETE.json',OUT/'checks.json',OUT/'measurements.csv',OUT/'reproduction.csv',Path(read(JOIN.with_name("JOIN.json"))['source']).parent/'README.md']:
    manifest[str(path)]=digest(path)
for file in ['sample_primary.npz','sample_cg5.npz','selected.npz','numbers.csv','sample.py','webgrid.py','measure.py','paired.csv','fig5_approx.csv']:
    path=SCR/'loa_cigale_20261226'/file
    manifest[str(path)]=digest(path)
receipt=read(JOIN.with_name('JOIN.json'))
spec=sorted(Path('/global/cfs/cdirs/desi/vac/dr2/fastspecfit/loa/v1.0/catalogs').glob('fastspec-loa-main-bright-nside1-hp*.fits'))
(DEST/'provenance.json').write_text(json.dumps(dict(sha256=manifest,source_sha_from_join={receipt['source']:receipt['source_sha256']},fastspec_parent_bytes={str(x):x.stat().st_size for x in spec}),indent=2))
files=sorted(p for p in DEST.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and p.suffix not in ('.aux','.log','.out'))
(DEST/'SHA256SUMS').write_text(''.join(digest(p)+'  '+str(p.relative_to(DEST))+'\n' for p in files))
archive=DEST.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files+[DEST/'SHA256SUMS']: z.write(p,p.relative_to(SCR))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    print(len(z.namelist()),digest(archive))
