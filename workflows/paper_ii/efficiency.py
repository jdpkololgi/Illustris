"""Dimensionless estimates from the verified Fig. 11 sufficient statistics."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from efficiency_data import OUT, write, read, digest

FIELDS = ("void","knot","excess","sf_void","efficiency")
# Choose by availability alone. First two have six slices, third has four.
SHOW = (.04,.06,.16)


def ratio(a,b):
    return a/b if b>0 else np.nan


def measure(matrix):
    n = matrix[0]
    w,q,w2,sf2 = matrix[1:].reshape(2,4,-1).transpose(1,0,2)
    good = (n>=50) & (w>0).all(axis=0)
    N = n[good].sum()
    d = dict(n_used=int(N),cells=int(good.sum()),mask="".join(map(str,good.astype(int))))
    for i,c in enumerate(("void","knot")):
        # Galaxy weights after standardisation are p_ij * N_j / W_cj.
        factor = n[good]/w[i,good]
        d[c] = ratio(np.dot(factor,q[i,good]),N)
        d[c+"_weight"] = w[i,good].sum()
        d[c+"_neff"] = ratio(N*N,np.dot(factor**2,w2[i,good]))
        d[c+"_sf_neff"] = ratio(np.dot(factor,(w[i]-q[i])[good])**2,
                                np.dot(factor**2,sf2[i,good]))
    d["sf_void"] = 1-d["void"]
    d["excess"] = d["knot"]-d["void"]
    d["efficiency"] = ratio(d["excess"],d["sf_void"])
    d["identity_residual"] = d["excess"]-d["efficiency"]*d["sf_void"]
    if np.isfinite(d["efficiency"]):
        assert abs(d["identity_residual"])<1e-14
    return d


def calculate(out):
    src = read(out/"sources.json")
    for name,sha in src["hashes"].items():
        assert digest(out/name)==sha
    assert max(src["max_abs_pp"])<1e-8
    with (out/"reproduction.csv").open() as f:
        ref = list(csv.DictReader(f))
    points, deletions, fine = [], [], []
    with np.load(out/"regions.npz") as stats:
        for row in ref:
            key = row["id"]
            raw = stats[key]
            total = raw.sum(1)
            assert total[0].sum()==int(row["n"])
            d = measure(total)
            for j,(n,wv,qv,_,_,wk,qk,_,_) in enumerate(total.T):
                m = round(float(row["mass_lo"])+.05*j,3)
                fine.append(dict(id=key,mass_lo=m,mass_hi=round(m+.05,3),n=int(n),
                                 eligible=d["mask"][j]=="1",void_weight=wv,knot_weight=wk,
                                 void=ratio(qv,wv),knot=ratio(qk,wk)))
            jk = [measure(total-raw[:,r,:]) for r in range(48)]
            deletions.extend(dict(id=key,region=r,**v) for r,v in enumerate(jk))
            arr = np.array([[v[k] for k in FIELDS] for v in jk])
            centred = arr-arr.mean(0)
            cov = (47/48)*(centred.T@centred)
            for j,k in enumerate(FIELDS):
                d[k+"_se"] = np.sqrt(cov[j,j])
            d["cov_void_knot"] = cov[0,1]
            d["cov_excess_sf_void"] = cov[2,3]
            np.testing.assert_allclose(100*np.array([d["excess"],d["excess_se"]]),
                                       [float(row[k]) for k in ("archived_pp","archived_se_pp")],
                                       atol=1e-8,rtol=0)
            d["changed_masks"] = sum(x["mask"]!=d["mask"] for x in jk)
            d["invalid_jk"] = int((~np.isfinite(arr[:,-1])).sum())
            d["min_sf_jk"] = arr[:,3].min()
            d["min_eff_jk"], d["max_eff_jk"] = arr[:,4].min(),arr[:,4].max()
            d["max_variance_share"] = ratio(np.max(centred[:,-1]**2),np.sum(centred[:,-1]**2))
            flags = dict(undefined=not np.isfinite(d["efficiency"]),invalid_jk=d["invalid_jk"],
                         small_reference=min(d["sf_void"],d["min_sf_jk"])<.05,
                         uncertain_reference=d["sf_void"]<=3*d["sf_void_se"],
                         sparse_sf=d["void_sf_neff"]<50,large_se=d["efficiency_se"]>.10,
                         influential=d["max_variance_share"]>.25,cell_change=d["changed_masks"])
            d["flags"] = "|".join(k for k,v in flags.items() if v) or "none"
            points.append(dict(**{k:v for k,v in row.items() if not k.endswith("_pp")},
                               mass_plot=row["panel"]!="h" and float(row["z"]) in SHOW,**d))
    # Descriptive endpoint accounting. Each term is symmetric in the endpoints.
    contrasts = []
    fixed = [r for r in points if r["panel"]!="h"]
    for z in sorted({r["z"] for r in fixed},key=float):
        subset = [r for r in fixed if r["z"]==z]
        if len(subset)<2:
            continue
        x,y = subset[0],subset[-1]
        base = (y["sf_void"]-x["sf_void"])*(x["efficiency"]+y["efficiency"])/2
        eff = (y["efficiency"]-x["efficiency"])*(x["sf_void"]+y["sf_void"])/2
        change = y["excess"]-x["excess"]
        np.testing.assert_allclose(base+eff,change,atol=1e-14)
        contrasts.append(dict(z=z,low_id=x["id"],high_id=y["id"],slices=len(subset),
                         excess_change=change,efficiency_change=y["efficiency"]-x["efficiency"],
                         sf_void_term=base,efficiency_term=eff))
    write(out/"mass_endpoints.csv",contrasts)
    write(out/"measurements.csv",points)
    write(out/"jackknife.csv",deletions)
    write(out/"cells.csv",fine)
    for r in points:
        if r["mass_plot"] or r["panel"]=="g":
            print(r["panel"],r["z"],*(round(100*r[k],2) for k in
                  ("void","knot","excess","efficiency","efficiency_se","sf_void")),
                  round(r["void_sf_neff"]),r["flags"])
    print("flags",[(r["id"],r["flags"]) for r in points if r["flags"]!="none"])
    print("maximum identity residual",max(abs(r["identity_residual"]) for r in points+deletions))


if __name__=="__main__":
    calculate(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
