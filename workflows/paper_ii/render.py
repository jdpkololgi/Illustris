"""Render selected figures and assemble the captions and MNRAS proof."""
import argparse
import json
from pathlib import Path

import figures as f

LABELS = ["posterior-example","estimator","tracer-abundance","blind-calibration","knot-reliability","loa-slice","quenching"]
KEYS = [
    ("class probability","locked development example","ph012"),
    ("estimator construction","training and application","training folds and Loa"),
    ("surface density and count ratio","common random-supported cap pixels","ph000 and Loa"),
    ("rank CDF minus uniform and shell mean bias","sealed blind eligible galaxies","ph018 and ph019 separately"),
    ("knot reliability and recall","sealed blind eligible galaxies","ph018 and ph019 separately"),
    ("filament probability and marginal interval width","full catalogue geometry slice","Loa NGC"),
    ("matched quenched fraction contrast","observational mass-complete join","Loa")]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fig",nargs="+",type=int,choices=range(1,8),default=list(range(1,8)))
    args=parser.parse_args()
    out=f.OUT
    out.mkdir(exist_ok=True,parents=True)
    path=out/"manifest.json"
    manifest=f.read(path) if path.exists() else {}
    manifest.update(regenerate="bash workflows/paper_ii/build.sh",single="bash workflows/paper_ii/build.sh --fig 4",
                    textwidth="508 TeX pt, installed mnras.cls twocolumn", catalogue_receipt=str(f.RECEIPT),
                    estimator_sha256=f.read(f.RECEIPT)["fmpe_sha256"],catalogue_sha256=f.read(f.RECEIPT)["sha256"],
                    artwork=dict(width_mm=508/72.27*25.4, font="DejaVu Sans, embedded TrueType",font_pt=8,dense_marks_dpi=480),
                    source_sha256={p.name:f.digest(p) for p in (Path(__file__).parent).glob("*.py")},
                    historical_product="v1 excluded",experimental_sampling="December sampling replay excluded")
    rows=manifest.setdefault("figures",{})
    assert f.digest(f.BLIND/"readout/BLIND_RESULT.json")==f.read(f.RECEIPT)["blind_result_sha256"]
    for n in args.fig:
        fig,caption,files,details=getattr(f,f"fig{n}")()
        fig.savefig(out/f"fig{n}.pdf")
        f.plt.close(fig)
        metric,split,phase=KEYS[n-1]
        rows[str(n)]=dict(caption=caption,metric=metric,split_type=split,phase_set=phase,
                          z_range="[0.10,0.25)" if n==6 else "[0.01,0.55)",
                          artifact_id=[str(x) for x in files],details=details,
                          source_hashes={str(x):f.digest(Path(x)) for x in files if Path(x).stat().st_size<70_000_000})
        path.write_text(json.dumps(manifest,indent=2)+"\n")
        print("Rendered",n,flush=True)
    if "4" in rows and "5" in rows:
        rows["5"]["details"]["sorted_targetid_int64_le_sha256"]=rows["4"]["details"].get("sorted_targetid_int64_le_sha256")
    path.write_text(json.dumps(manifest,indent=2)+"\n")
    snippets=[]
    for k in sorted(rows,key=int):
        snippets.append("\\begin{figure*}\n\\centering\n\\includegraphics[width=\\textwidth]{fig"+k+".pdf}\n\\caption{"+rows[k]["caption"]+"}\n\\label{fig:"+LABELS[int(k)-1]+"}\n\\end{figure*}")
    (out/"captions.tex").write_text("\n\n".join(snippets)+"\n")
    (out/"proof.tex").write_text("\\documentclass[fleqn,usenatbib]{mnras}\n\\usepackage{graphicx}\n\\begin{document}\n\\input{captions.tex}\n\\clearpage\n\\end{document}\n")


if __name__=="__main__":
    main()
