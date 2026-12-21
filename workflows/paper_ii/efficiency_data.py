"""Reproduce Fig. 11 first and cache per-region sufficient statistics."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from astropy.io import fits
from prepare import SCR, VAC, compute, read, digest
from quenching import JOIN, estimate

BASE = SCR/"paper2_standardised_20261218"
OUT = SCR/"paper2_quenching_efficiency_202612"


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cells(ra, dec, mass, prob, q, edges):
    # Original inclusive boundaries. The later band owns any tied Dec.
    lab = np.zeros(len(mass), int)
    db = np.quantile(dec, np.linspace(0, 1, 7))
    for j in range(6):
        sel = (dec >= db[j]) & (dec <= db[j+1])
        rb = np.quantile(ra[sel], np.linspace(0, 1, 9))
        lab[sel] = j*8 + np.clip(np.searchsorted(rb, ra[sel], side="right")-1, 0, 7)
    nm = len(edges)-1
    ix = lab*nm + np.digitize(mass, edges)-1

    def hist(w):
        return np.bincount(ix, weights=w, minlength=48*nm).reshape(48, nm)
    return np.stack([hist(None)] + [hist(w) for p in prob.T
                                     for w in (p, p*q, p*p, p*p*(~q))])


def reproduce(out):
    compute()
    out.mkdir(exist_ok=True, parents=True)
    data = BASE/"data"
    saved = read(data/"SSFR_ENV_V2.json")
    orig = read(data/"original.json")["figures"]["7"]
    receipt = read(JOIN.with_name("JOIN.json"))
    assert receipt["vac_sha256"] == read(VAC/"FULL_VAC_COMPLETE.json")["sha256"]
    paths = [JOIN, JOIN.with_name("JOIN.json"), data/"SSFR_ENV_V2.json",
             Path.home()/"GraphWeb_DESI/workflows/presentation/loa_v2_ssfr_env_v2.py",
             BASE/"fixed-mass-quenching.pdf", data/"original.json"]
    paths += [BASE/"workflows/paper_ii"/(x+".py") for x in
              ("standardise","figures","quenching","paper_style")]
    hashes = {str(p):digest(p) for p in paths}
    assert hashes[str(JOIN)] == receipt["joined_sha256"]
    for p in paths[1:4]:
        assert hashes[str(p)] in orig["source_hashes"].values()
    assert hashes[str(paths[4])] == read(BASE/"manifest.json")["sha256"][paths[4].name]
    for p in paths[-2:]:
        assert hashes[str(p)] == digest(Path(__file__).with_name(p.name))
    assert saved["qcut"] == -11
    with fits.open(JOIN, memmap=True) as h:
        t = h[1].data
        def col(k):
            return t[k].astype("f8")
        z = col("Z")
        m = np.log10(np.clip(col("MASS_CG_15"), 1, None))
        ssfr = np.log10(np.clip(col("SFR_CG_15"), 1e-5, None))-m
        r = 22.5-2.5*np.log10(np.clip(col("FLUX_R"),1e-9,None))-2.165*col("EBV")
        p = col("P_WEB")
        ok = (t["SUPPORTED"].astype(bool) & np.isfinite(p).all(1) &
              (ssfr > -14) & (ssfr < -7) & np.isfinite(r) & (m > 6))
        ra = col("TARGET_RA" if "TARGET_RA" in t.names else "RA")
        dec = col("TARGET_DEC" if "TARGET_DEC" in t.names else "DEC")
        # Ten concrete rows from the first high-mass interval, including
        # star-forming tracers with positive void probability.
        test = ok & (z>=.05) & (z<.07) & (m>=11.25) & (m<11.5) & (p[:,0]>0)
        idx = np.r_[np.flatnonzero(test & (ssfr>=-11))[:5],np.flatnonzero(test & (ssfr<-11))[:5]]
        assert len(idx)==10
        write(out/"trace.csv",[dict(row=i,targetid=t["TARGETID"][i],ra=ra[i],dec=dec[i],z=z[i],
              cigale_row=t["CIGALE_SOURCE_ROW"][i],mass=t["MASS_CG_15"][i],sfr=t["SFR_CG_15"][i],
              log_mass=m[i],log_ssfr=ssfr[i],quenched=int(ssfr[i]<-11),void=p[i,0],knot=p[i,3])
              for i in idx])
    fine = np.arange(1,56)/100
    limits = {}
    for a,b in zip(fine,fine[1:]):
        sel = ok & (z>=a) & (z<b)
        faint = sel & (r>=np.quantile(r[sel],.8))
        limits[a,b] = np.quantile(m[faint]+.4*(r[faint]-19.5),.95)
        np.testing.assert_allclose(limits[a,b],saved["fine_limits"][f"{a}-{b}"],rtol=0,atol=1e-12)
    checks, coverage, arrays = [], [], {}
    series = list(saved["slices"].items()) + [("Pooled", None)]
    for panel,(key,group) in enumerate(series):
        if group:
            low, high = map(float,key.split("-"))
            bins = [(i/100,(i+2)/100) for i in range(1,55,2)]
            expected = dict(zip(np.round(group["Knot"]["z"],3),
                                zip(group["Knot"]["pp"],group["Knot"]["err"])))
        else:
            bins = [tuple(map(float,k.split("-"))) for k in saved["raw_vs_matched"]]
            expected = {round((a+b)/2,3):(v["matched_pp"],e) for (a,b),v,e in
                        zip(bins,saved["raw_vs_matched"].values(),orig["details"]["pooled_errors_pp"])}
        for a,b in bins:
            lim = max(v for (l,h),v in limits.items() if l>=a and h<=b)
            if not group:
                low, high = np.ceil(lim*20)/20, 12.
            ix = np.flatnonzero(ok & (z>=a) & (z<b) & (m>=low) & (m<high))
            eligible = lim<=low and (not group or len(ix)>=1500)
            mid = round((a+b)/2,3)
            row = dict(panel="abcdefgh"[panel],slice=key,z_lo=a,z_hi=b,z=mid,
                       mass_lo=low,mass_hi=high,limit=lim,n=len(ix))
            coverage.append(dict(**row,eligible=eligible))
            assert eligible == (mid in expected), row
            if not eligible:
                continue
            edges = np.round(np.arange(low,high+1e-9,.05),3)
            args = ra[ix],dec[ix],m[ix],p[ix][:,[0,3]],ssfr[ix]<-11,edges
            val,err = estimate(*args)
            ref,se = expected.pop(mid)
            name = f"b{len(checks):03}"
            checks.append(dict(id=name,**row,archived_pp=ref,replay_pp=val,
                               archived_se_pp=se,replay_se_pp=err,
                               delta_pp=val-ref,delta_se_pp=err-se))
            arrays[name] = cells(*args)
        assert not expected
    write(out/"reproduction.csv",checks)
    write(out/"coverage.csv",coverage)
    maximum = np.max(np.abs([[v["delta_pp"],v["delta_se_pp"]] for v in checks]),axis=0)
    print(len(checks),"measurements, maximum absolute differences (pp)",maximum,flush=True)
    assert np.all(maximum<1e-8)
    np.savez_compressed(out/"regions.npz",**arrays)
    meta = dict(sources=hashes,quality_rows=int(ok.sum()),joined=len(m),limits=54,
                max_abs_pp=maximum.tolist(),selection="Loa v2 supported Zou CIGALE",
                region_columns="N, then for void and knot: sum p, sum pQ, sum p^2, sum p^2(1-Q)",
                hashes={x:digest(out/x) for x in ("regions.npz","reproduction.csv","coverage.csv")})
    (out/"sources.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    reproduce(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
