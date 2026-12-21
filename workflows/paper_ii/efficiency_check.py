"""Independent checks using retained regions, plus optional print preflight."""
import sys
from pathlib import Path
import csv
import json
import numpy as np


def check(out):
    def rows(name):
        with (out/(name+".csv")).open() as stream:
            return list(csv.DictReader(stream))
    points = rows("measurements")
    jk = rows("jackknife")
    assert len(jk)==48*len(points)==3456
    assert all(float(x["excess_change"])<0 and float(x["efficiency_change"])>0
               for x in rows("mass_endpoints"))
    keys = ["void","knot","sf_void","excess","efficiency"]
    largest = 0.
    with np.load(out/"regions.npz") as data:
        for row in points:
            raw = data[row["id"]]
            reps = []
            for ref in [row]+[r for r in jk if r["id"]==row["id"]]:
                sub = np.delete(raw,int(ref["region"]),axis=1) if "region" in ref else raw
                n,wv,qv,_,_,wk,qk,_,_ = sub.sum(1)
                i = (n>=50)&(wv>0)&(wk>0)
                v = np.average(qv[i]/wv[i],weights=n[i])
                k = np.average(qk[i]/wk[i],weights=n[i])
                expected = np.array([v,k,1-v,k-v,1-(1-k)/(1-v)])
                assert np.isfinite(expected).all()
                actual = np.array([float(ref[key]) for key in keys])
                largest = max(largest,float(np.max(abs(expected-actual))))
                assert largest<1e-12
                if "region" in ref:
                    reps.append(expected)
            np.testing.assert_allclose(np.std(reps,axis=0)*np.sqrt(47),
                                       [float(row[k+"_se"]) for k in keys],atol=1e-12,rtol=0)
    result = dict(points=len(points),deletions=len(jk),max_difference=largest,
                  undefined=0,maximum_identity_error=max(abs(float(x["identity_residual"]))
                                                         for x in points+jk),
                  flag_counts={flag:sum(flag in x["flags"].split("|") for x in points)
                               for flag in sorted({v for x in points for v in x["flags"].split("|")})})
    if (out/"proof.pdf").exists():
        import pymupdf as pdf
        proof = pdf.open(out/"proof.pdf")
        result["pages"] = len(proof)
        result["artwork"] = {}
        for stem in ["fixed-mass-quenching-A","fixed-mass-quenching-B",
                     "fixed-mass-quenched-fractions","quenching-versus-mass"]:
            doc = pdf.open(out/(stem+".pdf"))
            p = doc[0]
            assert not p.get_images()
            assert all("DejaVuSans" in f[3] and doc.extract_font(f[0])[3] for f in p.get_fonts())
            assert abs(p.rect.width-508*72/72.27)<.01
            result["artwork"][stem] = [round(x*25.4/72,2) for x in [p.rect.width,p.rect.height]]
        sizes = sorted({round(s["size"],1) for page in proof
                        for b in page.get_text("dict")["blocks"] for l in b.get("lines",[])
                        for s in l["spans"] if "DejaVu" in s["font"]})
        result["art_pt_including_scripts"] = sizes
    print(result)
    (out/"checks.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    check(Path(sys.argv[1]))
