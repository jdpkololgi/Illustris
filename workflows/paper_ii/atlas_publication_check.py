"""Check the original atlas vector coordinates, publication artwork and source bindings."""
import hashlib
import json
import re
import sys
import numpy as np

try:
    import pymupdf as pdf
except ImportError:
    sys.path.insert(0, "/global/homes/d/dkololgi/book_chapter_dis_cdt_20260915/tools/python")
    import pymupdf as pdf

from pathlib import Path
from atlas_publication_data import B, BLIND, GEOM, LOA, OUT, PH, SCR, SHEAR, TRAIN, read

ATLAS = SCR/"Loa_atlas_63358110/Posterior_atlas.pdf"
STEMS = ["posterior-uncertainty-reliability","posterior-contraction","tidal-shear-and-geometry"]


def markers(page, n):
    # Matplotlib writes each glyph placement relative to its predecessor.
    content = " ".join(page.read_contents().decode("latin1").split())
    for match in re.finditer(r"q ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n (.*?)(?=Q q |Q Q|\Z)", content, re.S):
        box = np.array(match.groups()[:4],float)
        offsets = re.findall(r"1 0 0 1 ([-\d.]+) ([-\d.]+) cm /M\d+ Do", match[5])
        if len(offsets)==n:
            yield (np.cumsum(np.asarray(offsets,float),axis=0)-box[:2])/box[2:]


def atlas_check(data):
    doc = pdf.open(ATLAS)
    a = np.array([data[p]["reliability"] for p in PH])[..., :2].transpose(0,2,1,3,4)
    # Atlas limits start at zero and include the 5% Matplotlib autoscale margin.
    hi = (a.max(axis=(2,3))+.05*np.ptp(a,axis=(2,3))).max(axis=-1)
    recovered = np.array(list(markers(doc[3],6))).reshape(a.shape)*hi[:,:,None,None,None]
    np.testing.assert_allclose(a,recovered,atol=1e-8,rtol=0)
    b = np.array([data[p]["contraction"] for p in [*PH,"Loa"]]).transpose(2,0,1,3)
    lo,high = b.min(), b.max()
    span = high-lo
    def unscale(y):
        return lo-.05*span+y*1.1*span
    median = unscale(np.array(list(markers(doc[4],4)))[:,:,1].reshape(5,3,4))
    np.testing.assert_allclose(median,b[...,1],atol=1e-8,rtol=0)
    stream = " ".join(doc[4].read_contents().decode("latin1").split())
    bars = []
    for m in re.finditer(r"q [\d.]+ ([\d.]+) [\d.]+ ([\d.]+) re W n 1.5 w\s+[^/]+/DeviceRGB cs\s+((?:[\d.]+ [\d.]+ m\s+[\d.]+ [\d.]+ l\s+S\s*){4})",stream):
        points = re.findall(r"[\d.]+ ([\d.]+) m\s+[\d.]+ ([\d.]+) l",m[3])
        bars.append(unscale((np.array(points,float)-float(m[1]))/float(m[2])))
    bounds = np.array(bars).reshape(5,3,4,2)
    np.testing.assert_allclose(bounds,b[...,[0,2]],atol=1e-7,rtol=0)
    return dict(rms_max_abs=float(abs(a-recovered).max()), median_max_abs=float(abs(median-b[...,1]).max()),
                interval_max_abs=float(abs(bounds-b[...,[0,2]]).max()))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    post = read(OUT/"posterior.json")
    shear = read(OUT/"shear.json")
    assert shear["angular"]==read(GEOM/"geometry.json")
    checks = atlas_check(post)
    print(checks)
    proof = pdf.open(OUT/"proof.pdf")
    assert len(proof)==3
    artwork = {}
    for i,stem in enumerate(STEMS):
        doc = pdf.open(OUT/(stem+".pdf"))
        page = doc[0]
        assert abs(page.rect.width*72.27/72-508)<.01 and not page.get_images()
        assert all(doc.extract_font(f[0])[3] for f in page.get_fonts())
        spans = [s for block in page.get_text("dict")["blocks"] for line in block["lines"] for s in line["spans"]]
        size = min(s["size"] for s in spans)
        lines = [v["width"] for v in page.get_drawings() if v["type"] in ("s","fs")]
        assert size>=7.99 and min(lines)>=.299, (size,min(lines))
        assert all(proof[i].search_for(f"({letter})") for letter in "abcdefgh"[:[6,5,8][i]])
        assert proof[i].search_for(f"Figure {i+1}.")
        artwork[stem]=dict(width_mm=page.rect.width*25.4/72,min_label_pt=size,min_line_pt=min(lines))
    caption = (OUT/"captions.tex").read_text()
    for ph in PH:
        angular = shear["angular"]["phases"][ph]["all"]
        assert angular["n"]==post[ph]["n"]
        assert f'{post[ph]["n"]:,}' in caption
        assert all(sum(g[2] for g in groups)==n for n,s in zip(post[ph]["shell_n"],post[ph]["reliability"]) for groups in s)
        gain = angular["r2"][2][2]-angular["r2"][1][2]
        low, high = np.array(angular["real_minus_scrambled_95"])[:,2]
        assert f"{gain:.3f}" in caption and f"[{low:.3f},{high:.3f}]" in caption
        for panel in shear[ph]:
            assert sum(row[3] for row in panel["bins"])==post[ph]["n"]
            assert all(proof[2].search_for(f"{v:.3f}") for v in panel["r2"])
    paths = [ATLAS, BLIND/"inputs/ROWS_READY.json",BLIND/"truth/TRUTH_JOIN_COMPLETE.json",
             BLIND/"predictions/BOTH_PHASES_FROZEN.json",TRAIN/"P12A_DATASET_READY.json",
             LOA/"manifest.json", LOA/"SHA256SUMS", SHEAR/"scores.json",GEOM/"geometry.json",
             B/"p12a_blind_shell_diag/SHELL_DIAG.json"]
    paths.extend(root/f"{ph}.npz" for root in (SHEAR,GEOM) for ph in shear["training_phases"]+PH)
    manifest = dict(regenerate=["python atlas_publication_plots.py .", "pdflatex proof.tex", "pdflatex proof.tex"],
                    replay="On an allocated Perlmutter CPU in cosmic_env run atlas_publication_data.py then atlas_publication_shear.py. Render in the named Scratch output folder and compile proof.tex there before atlas_publication_check.py.",
                    table_order="posterior.json: reliability[shell][eigenvalue][group][field], contraction[shell][quantity][percentile], training_sd[cap][shell][quantity]. Cap 0 south, 1 north. shear.json: phase[quantity].bins[bin][field], angular.phases[phase].all.r2[model][metric].",
                    scripts={p.name:sha(p) for p in Path(__file__).parent.glob('atlas_publication_*.py')},
                    source_commit="b65457c",sources={str(p):sha(p) for p in paths},
                    atlas_vector_checks=checks,artwork=artwork,estimator=read(LOA/"manifest.json")["fmpe_sha256"],
                    tau=read(LOA/"manifest.json")["tau"],draws=256,smoothing="7 h^-1 Mpc, matter snapshot z=0.2",
                    sample="previously inspected, eligible, both caps, natural weights; Loa unit weights, 400 complete blocks of 256 supported galaxies, seed 817",
                    bias="posterior mean minus truth",uncertainty="six equal-count groups by marginal SD (ddof=0); weighted RMS width and weighted RMSE on identical rows; no bootstrap bars",
                    contraction="1 - draw SD / weighted training truth SD by cap and shell, 2 million rows. Weighted midpoint-CDF population quantiles; negative values included. delta=sum(lambda), q=sqrt(4.5 var(lambda)), draw by draw.",
                    shear="20 equal-count truth bins; weighted galaxy R2 in WebNet, counts order. q minus interpolated weighted mean in 100 equal-count density bins per cap and shell, applied to each draw and truth. 20,000 per training phase, seed 721. Three apertures 5/10/20 h^-1 Mpc excluding self, no volume correction.",
                    angular="Identical training indices. Survey descriptors (z, log fitted density, cap, log1p boundary distance), aperture features and ten 2 h^-1 Mpc shells. Dipole magnitude and min/max direction-tensor eigenvalues at 5/10/15/20 h^-1 Mpc. One independent azimuth scramble per neighbour, mask and cap rejection, retain original after 500 failures. Paired core bootstrap, fixed variance, 1000 replicates seed 421.",
                    claims=[dict(metric=m,split_type=split,phase_set=ph,z_range="[0.01,0.55)",artifact_id=path,
                                 ordered_id_sha256=post[ph]["id_sha256"]) for m,split,path in [
                        ("RMS widths, RMSE, contraction","eligible held-out","posterior.json"),
                        ("galaxy R2 and paired differences","exploratory matched eligible","shear.json"),
                        ("contraction","supported catalogue blocks","posterior.json")] for ph in (["Loa"] if split.startswith("supported") else PH)])
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
