"""Build the versioned Paper II bundle without writing the original figure directory."""
import argparse
import shutil
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path

import numpy as np

from revision_data import CACHE, OUT, ROOT, VAC, audit, compute, development, digest, jsonout, read
import revision_blind as blind
import revision_geometry as geo
import revision_maps as maps
import revision_validation as val
from revision_notes import audit_notes, bindings

HERE=Path(__file__).resolve().parent
OLD=ROOT/"docs/figures/paper_ii"
ORIGINAL="4ce1b4d6ab0f5b3b3dbb62d5575c5db5f66b77a7a6f643cca75364bee883bd7e"
BIB=r"""@article{Cook2006,author={Cook, Samantha R. and Gelman, Andrew and Rubin, Donald B.},title={Validation of Software for Bayesian Models Using Posterior Quantiles},journal={Journal of Computational and Graphical Statistics},year={2006},volume={15},pages={675--692},doi={10.1198/106186006X136976}}
@article{Talts2018,author={Talts, Sean and Betancourt, Michael and Simpson, Daniel and Vehtari, Aki and Gelman, Andrew},title={Validating Bayesian Inference Algorithms with Simulation-Based Calibration},journal={arXiv e-prints},year={2018},eprint={1804.06788}}
@inproceedings{Lemos2023,author={Lemos, Pablo and Coogan, Adam and Hezaveh, Yashar and Perreault-Levasseur, Laurence},title={Sampling-Based Accuracy Testing of Posterior Estimators for General Inference},booktitle={Proceedings of the 40th International Conference on Machine Learning},year={2023},volume={202},pages={19256--19273},publisher={PMLR}}
"""
PLOTS=[
    ("loa-comoving-slab",maps.opening),("one-galaxy-posterior",1),("estimator-pipeline",2),
    ("core-ownership",maps.geometry),("encoder-channels",maps.tensor),("blind-sbc-tarp",val.calibration),
    ("class-reliability",val.reliability),("fixed-mass-quenching",7),
    ("tracer-abundance",3),("blind-shell-bias",val.shell),("knot-threshold-recall",val.recall),("old-slice-audit",val.old_slice)]


def render():
    old=read(OLD/"manifest.json")
    assert digest(OLD/"manifest.json")=="7868be6f89e79da2d7fbb33bd81687a45d2fc544df36a7bbdaa9a0d9780e1b59"
    if OLD.with_suffix(".zip").exists(): assert digest(OLD.with_suffix(".zip"))==ORIGINAL
    audit_notes()
    with np.load(CACHE/"tensor.npz") as f:
        np.savez_compressed(OUT/"encoder_plane.npz",network_order_xyz_slice=f["vals"],valid_contrast=f["valid"])
    m=dict(original_commit="7fbba52",original_bundle_sha256=ORIGINAL,original_manifest_sha256=digest(OLD/"manifest.json"),
           regenerate="bash workflows/paper_ii/build.sh --revision 20261209",inputs={"catalogue":str(VAC/read(VAC/"FULL_VAC_COMPLETE.json")["catalogue"]),
           "receipt":str(VAC/"FULL_VAC_COMPLETE.json"),"catalogue_sha256":old["catalogue_sha256"],"row_count":7813715,"supported":7749237,"draws":256},
           full_width_TeX_pt=508,source_hashes={p.name:digest(p) for p in [*HERE.glob("revision*.py"),HERE/"build.sh",HERE/"encoder_inputs_template.tex"]},
           bindings=bindings(),figures={},appendix_starts="tracer-abundance")
    caps=[]; section=[]
    for name,fn in PLOTS:
        path=OUT/(name+".pdf")
        if isinstance(fn,int):
            oldrow=old["figures"][str(fn)];src=OLD/f"fig{fn}.pdf"
            assert digest(src)==oldrow["artwork_check"]["sha256"]
            shutil.copyfile(src,path);caption=oldrow["caption"];details=dict(original=oldrow)
            if fn==1:caption=caption.replace("The star marks the simulated tide.","The star marks the true mock eigenvalues.")
            if fn==3:caption+=" This measures tracer-selection mismatch. Its consequences for tidal bias require separate mock validation."
        else:
            fig,caption,details=fn()
            fig.savefig(path);plt.close(fig)
        single=name=="knot-threshold-recall";env="figure" if single else "figure*"
        width="84mm" if single else r"\textwidth"
        block="\\begin{"+env+"}\n\\centering\n\\includegraphics[width="+width+"]{"+name+".pdf}\n\\caption{"+caption+"}\n\\label{fig:"+name+"}\n\\end{"+env+"}\n"
        caps.append(block)
        # Fixed placements in the review proof only. The manuscript snippet uses normal floats.
        proof_block=block.replace(r"\begin{"+env+"}",r"\begin{center}\begin{minipage}{"+width+"}")
        proof_block=proof_block.replace(r"\caption{",r"\makeatletter\let\@makecaption\SFB@makefigurecaption\makeatother\captionof{figure}{").replace(r"\end{"+env+"}",r"\end{minipage}\end{center}")
        section.append(proof_block)
        if name=="encoder-channels": section.append(r"\input{proof_table.tex}")
        if name in ("one-galaxy-posterior","core-ownership","encoder-channels","blind-sbc-tarp","class-reliability","blind-shell-bias","old-slice-audit"):section.append(r"\clearpage")
        if name=="fixed-mass-quenching":section.append(r"\clearpage\appendix\section{Supporting diagnostics}")
        m["figures"][name]=dict(caption=caption,**details,sha256=digest(path))
    (OUT/"captions.tex").write_text("\n".join(caps))
    enc=read(OUT/"encoder_manifest.json")
    (OUT/"encoder_inputs.tex").write_text((HERE/"encoder_inputs_template.tex").read_text().replace("@EPS@",str(enc["epsilon"])))
    (OUT/"calibration_refs.bib").write_text(BIB)
    proof_table=(OUT/"encoder_inputs.tex").read_text().replace(r"\begin{table*}",r"\begin{center}\begin{minipage}{\textwidth}").replace(r"\end{table*}",r"\end{minipage}\end{center}").replace(r"\caption{",r"\makeatletter\let\@makecaption\SFB@maketablecaption\makeatother\captionof{table}{")
    (OUT/"proof.tex").write_text("\\documentclass[fleqn,usenatbib]{mnras}\n\\usepackage{graphicx,amsmath,capt-of}\n\\begin{document}\\onecolumn\n"+
        "\n".join(section).replace(r"\input{proof_table.tex}",proof_table)+"\n\\input{boundary_review.tex}\n\\bibliographystyle{mnras}\\bibliography{calibration_refs}\n\\end{document}\n")
    m["evidence"]={p.name:digest(p) for p in sorted(OUT.glob("*.json")) if p.name!="manifest.json"}
    m["preview"]=dict(compared=[[10,3],[20,2]],selected=[10,3],units=["Mpc total thickness","square typographic points"],reason="10 Mpc resolves individual structures at print size")
    jsonout(OUT/"manifest.json",m)


def finish():
    sys.path.insert(0,"/global/homes/d/dkololgi/book_chapter_dis_cdt_20260915/tools/python")
    import pymupdf as pdf
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for p in OUT.iterdir():
            if p.suffix in (".pdf",".tex",".bib") and p.name!="proof.pdf":(tmp/p.name).symlink_to(p)
        for command in [["pdflatex","-halt-on-error","-interaction=nonstopmode","proof.tex"],["bibtex","proof"],["pdflatex","-halt-on-error","-interaction=nonstopmode","proof.tex"],["pdflatex","-halt-on-error","-interaction=nonstopmode","proof.tex"]]:
            r=subprocess.run(command,cwd=tmp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            if r.returncode:raise RuntimeError(r.stdout[-3500:])
        log=(tmp/"proof.log").read_text()
        if "undefined citations" in log or "Overfull \\hbox" in log:raise ValueError([l for l in log.splitlines() if "undefined" in l or "Overfull" in l])
        shutil.copyfile(tmp/"proof.pdf",OUT/"proof.pdf")
    m=read(OUT/"manifest.json")
    for name,r in m["figures"].items():
        with pdf.open(OUT/(name+".pdf")) as d:
            p=d[0];assert len(d)==1 and all(d.extract_font(f[0])[3] for f in p.get_fonts())
            panel_counts={"loa-comoving-slab":4,"one-galaxy-posterior":2,"estimator-pipeline":2,"core-ownership":3,"encoder-channels":3,"blind-sbc-tarp":4,"class-reliability":4,"fixed-mass-quenching":8,"tracer-abundance":4,"blind-shell-bias":3,"knot-threshold-recall":0,"old-slice-audit":4}
            for letter in "abcdefgh"[:panel_counts[name]]:
                assert p.search_for(f"({letter})"), (name,letter,"missing panel label")
            width=p.rect.width*25.4/72
            assert abs(width-(84 if name=="knot-threshold-recall" else 508*25.4/72.27))<.015
            strokes=[s["width"] for s in p.get_drawings() if s["type"] in ("s","fs")]
            dpi=[min(72*i["width"]/pdf.Rect(i["bbox"]).width,72*i["height"]/pdf.Rect(i["bbox"]).height) for i in p.get_image_info()]
            assert min(strokes)>=.299 and min(dpi,default=480)>399
            r["artwork"]=dict(width_mm=width,minimum_stroke_pt=min(strokes),raster_dpi=min(dpi) if dpi else None)
    with pdf.open(OUT/"proof.pdf") as d:
        m["proof_pages"]=len(d)
        for j,page in enumerate(d):
            page.get_pixmap(matrix=pdf.Matrix(1.05,1.05)).save(CACHE/f"proof{j+1}.png")
    jsonout(OUT/"manifest.json",m)
    archive=OUT.parent/"paper2_overleaf_20261209.zip"
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        staged=Path(tmp)/archive.name
        with ZipFile(staged,"w",ZIP_DEFLATED) as z:
            for p in sorted(OUT.iterdir()):z.write(p,p.name)
        with ZipFile(staged) as z:assert z.testzip() is None
        staged.replace(archive)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--render-only",action="store_true");args=ap.parse_args()
    compute();OUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    if not args.render_only:
        audit();development();blind.mock_population();blind.calibration();geo.opening();geo.input_patch()
    render();finish()
