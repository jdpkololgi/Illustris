"""CPU-only development replay, using the frozen draw campaign's reader."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import lowz_ensemble_scores as e


def main(source):
    e.c.require_compute()
    baseline = e.read(e.root / 'lowz_calibration_61647276/CALIBRATION.json')
    keys = [(ph, cap, i) for ph in e.phases for cap in ('NGC', 'SGC') for i in range(32)]
    def check(key):
        ph, cap, i = key
        d = source / ph / cap / f'draw_{i:02d}'
        for stage, field in [('density', 'field'), ('tides', 'output')]:
            rec = e.read(d / stage / 'COMPLETE.json')
            assert (rec['phase'], rec['cap'], rec['first'], rec['draws'], rec['passed']) == (ph, cap, i, 1, True)
            f = Path(rec[field]['path'])
            assert f.parent == d / stage and e.c.sha256(f) == rec[field]['sha256']
            if stage == 'density':
                assert rec['checkpoints'] == ['b75a2e195a3770402aebce746a1671d6012a9bdc8a297e9808e164e790cb2abd',
                                              'e2745e5c7ea4365e5e3862a33323af9e538d8a3c190f85b24e574e314a7adfea']
        return d
    with ThreadPoolExecutor(6) as pool:
        paths = dict(zip(keys, pool.map(check, keys), strict=True))
    print('Verified 192 draw pairs; starting registered score reader', flush=True)
    e.panel = lambda: paths
    registered = e.metrics
    def metrics(x, y, w, rng):
        result = registered(x, y, w, rng)
        lo, hi = np.quantile(x, [.05, .95], axis=0)
        result['percentile90'] = dict(coverage=np.average((lo<=y)&(y<=hi), axis=0, weights=w).tolist(),
                                      width=np.average(hi-lo, axis=0, weights=w).tolist())
        return result
    e.metrics = metrics
    out = e.run(prefix='cfm_challenger_calibration_')
    key = lambda r: (r['pair'], tuple(r['z']), r['weighting'])
    old = {key(r): r for r in baseline['rows']}
    rows = e.read(out/'CALIBRATION.json')['rows']
    assert len(rows) == len(old) and {key(r) for r in rows} == old.keys()
    paired = []
    for r in rows:
        b = old[key(r)]
        assert (r['cells'], r['weight']) == (b['cells'], b['weight'])
        paired.append(dict(phase=r['phase'], cap=r['cap'], pair=r['pair'], z=r['z'], weighting=r['weighting'],
                           stratum=r['stratum'], weight=r['weight'],
                           delta_fair_crps=(np.array(r['fair_crps'])-b['fair_crps']).tolist(),
                           delta_bias=(np.array(r['bias'])-b['bias']).tolist()))
    e.c.atomic_json(out/'PAIRED.json', dict(rows=paired, independent_units=list(e.phases)))
    print(out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('results', type=Path)
    main(p.parse_args().results)
