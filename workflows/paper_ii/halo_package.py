"""Review archive, relative file hashes, source snapshot and ZIP integrity check."""
from halo_summary import *
import zipfile,subprocess,shutil
compute()
code=P/'scripts';code.mkdir(exist_ok=True)
root=Path(__file__).resolve().parent
for p in [*root.glob('halo_*.py'),*root.glob('tide_*.py'),root/'efficiency_proof.tex',
         *[root/(k+'.py') for k in 'efficiency efficiency_check efficiency_data prepare quenching quenching_robustness paper_style'.split()]]:
    shutil.copyfile(p,code/p.name)
shutil.copyfile(root/'halo_results.md',P/'README.md')
files=sorted(p for p in P.rglob('*') if p.is_file() and p.suffix not in ['.aux','.log','.out'] and p.name!='manifest.json')
manifest=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),job=os.environ['SLURM_JOB_ID'],
              sha256={str(p.relative_to(P)):digest(p) for p in files})
(P/'manifest.json').write_text(json.dumps(manifest,indent=2))
path=H/'PaperII_halo_review.zip'
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files+[P/'manifest.json']:z.write(p,p.relative_to(P))
with zipfile.ZipFile(path) as z:assert z.testzip() is None
print(len(files),path.stat().st_size,digest(path))
