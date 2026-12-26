"""Input verification and provenance for review."""
from tide_data import *
from concurrent.futures import ThreadPoolExecutor

def hashes():
    paths=[L/x.split()[1] for x in (L/'SHA256SUMS').read_text().splitlines()]
    paths+=[JOIN,JOIN.with_name("JOIN.json"),VAC/'FULL_VAC_COMPLETE.json',CFG,CK,TABLE,G,DEV/'PREPARED.json',
            OUT/'coverage.csv',DEST/'estimates.csv',DEST/'support.csv']
    paths+=sorted(S.glob('ph???.npz'))+sorted(DEV.glob('ph???_rows.npz'))+sorted((DEV/'draws').glob('adopted_fold_rank*.npz'))
    with ThreadPoolExecutor(6) as pool:
        h=dict(zip(map(str,paths),pool.map(digest,paths)))
    for x in (L/'SHA256SUMS').read_text().splitlines():
        v,k=x.split()
        assert h[str(L/k)]==v
    (O/'inputs.json').write_text(json.dumps(dict(sha256=h,vac=read(L/'manifest.json')),indent=2))

if __name__=='__main__':
    compute()
    hashes()
