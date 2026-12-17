"""Replay the three archived aperture controls. Read the angular experiment as scored."""
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from atlas_publication_data import GEOM, OUT, PH, SHEAR, TRAIN, read


def dq(y):
    return y.sum(-1), np.sqrt(4.5*y.var(-1))


def group(x):
    return 4*x[:, 2]+np.digitize(x[:, 0], [.25, .35, .45])


def training():
    phases = sorted(p.stem for p in TRAIN.glob("ph???.npz"))
    assert len(phases) == 20 and set(phases).isdisjoint(PH+["ph006","ph012","ph013"])
    rng = np.random.default_rng(721)
    parts = []
    for ph in phases:
        with np.load(SHEAR/f"{ph}.npz") as f, np.load(GEOM/f"{ph}.npz") as g:
            idx = rng.choice(len(f["w"]), 20000, replace=False)
            np.testing.assert_array_equal(idx, g["idx"])
            np.testing.assert_array_equal(f["x"][idx], g["rad"][:, :7])
            parts.append(np.column_stack([f[key][idx] for key in ("x","y","w")]))
    a = np.vstack(parts)
    x, y, w = a[:, :7], a[:, 7:10], a[:, 10]
    w = w/w.mean()
    delta, q = dq(y)
    cls = (y>.2).sum(1)
    curves = []
    for g in range(8):
        ix = np.flatnonzero(group(x)==g)
        ix = ix[np.argsort(delta[ix])]
        # Preserve summation order and precision of the original multicolumn reduction.
        curves.append(np.array([np.average(np.column_stack((delta[i], q[i], np.eye(4)[cls[i]])),
                                           axis=0, weights=w[i])[:2] for i in np.array_split(ix,100)]))
    targets = [delta,q,q-reference(delta,x,curves)]
    models = [HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=31,early_stopping=False,
                                           random_state=721).fit(x,t,sample_weight=w) for t in targets]
    return phases, curves, models


def reference(delta, x, curves):
    result = np.zeros_like(delta,dtype=float)
    for g,c in enumerate(curves):
        use = group(x)==g
        result[use] = np.interp(delta[use],c[:,0],c[:,1])
    return result


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use an allocated CPU node")
    OUT.mkdir(exist_ok=True)
    phases, curves, models = training()
    angular = read(GEOM/"geometry.json")
    scores = read(SHEAR/"scores.json")
    data = dict(training_phases=phases, angular=angular, bin_fields=["truth","WebNet","neighbour_counts","n","sum_w"])
    for ph in PH:
        with np.load(SHEAR/f"{ph}.npz") as f:
            x,y,w,e = [f[k] for k in ("x","y","w","e")]
        assert len(y)==scores[ph]["n"]==angular["phases"][ph]["all"]["n"]
        d,q = dq(y)
        de,qe = dq(e)
        true = [d,q,q-reference(d,x,curves)]
        est = [de.mean(1),qe.mean(1),(qe-reference(de,x,curves)).mean(1)]
        data[ph] = []
        for name,t,p,model in zip(["Density δ","Shear q","Shear beyond density"],true,est,models):
            other = model.predict(x)
            variance = np.average((t-np.average(t,weights=w))**2,weights=w)
            r2 = [float(1-np.average((t-u)**2,weights=w)/variance) for u in (p,other)]
            expected = [scores[ph][name][k] for k in ("P12","counts")]
            print(ph,name,r2,expected,flush=True)
            np.testing.assert_allclose(r2,expected,atol=1e-10,rtol=0)
            bins = []
            for i in np.array_split(np.argsort(t),20):
                bins.append([float(np.average(u[i],weights=w[i])) for u in (t,p,other)]
                            +[len(i),float(w[i].sum())])
            data[ph].append(dict(quantity=name,r2=r2,bins=bins))
    (OUT/"shear.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
