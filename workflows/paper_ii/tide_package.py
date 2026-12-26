"""Create a review-only archive. No galaxy tables in the archive."""
from tide_data import *
import os, subprocess, shutil, zipfile
compute()
src=Path(__file__).resolve().parent
code=O/'scripts'
code.mkdir(exist_ok=True)
for p in [*src.glob('tide_*.py'),src/'efficiency_proof.tex',*[src/(k+'.py') for k in
          'quenching_robustness quenching efficiency efficiency_check efficiency_data prepare paper_style'.split()]]:
    shutil.copyfile(p,code/p.name)
shutil.copyfile(src/'tide_results.md',O/'README.md')
for arm in ['A','B','shared','C']:
    x=pd.read_csv(O/(arm+'_draw_refit.csv'))
    y=pd.read_csv(O/(arm+'Draw.csv')).query("tag=='conditional'")
    np.testing.assert_allclose(x.iloc[0,3:6],y.y,atol=1e-10)
    assert len(x)==49
for name in ['primary','diagnostics']:
    assert (O/(name+'.pdf')).stat().st_size>1000
files=sorted(p for p in O.rglob('*') if p.is_file() and p.suffix not in ['.log','.aux','.out'] and p.name!='manifest.json')
manifest=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    job=os.environ['SLURM_JOB_ID'],sha256={str(p.relative_to(O)):digest(p) for p in files})
(O/'manifest.json').write_text(json.dumps(manifest,indent=2))
path=W/'Loa_tidal_quenching.zip'
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files+[O/'manifest.json']:z.write(p,p.relative_to(O))
with zipfile.ZipFile(path) as z:assert z.testzip() is None
print(len(files),path.stat().st_size,digest(path))
