"""Replay only archived plotting arrays. Pass the directory containing data/."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import figures
import revision_maps as maps
import revision_validation as validation
import physical_rank_coverage as ranks
import encoder_overlap as overlap
import atlas_publication_plots as atlas
import loa_double_fan_print as fan
from prepare import PH, read
from paper_style import apply, MOCKS
import matplotlib.pyplot as plt

ORDER = """loa-double-fan loa-comoving-slab estimator-pipeline core-ownership
encoder-channels physical-ranks-joint-tarp posterior-uncertainty-reliability
posterior-contraction class-reliability tidal-shear-and-geometry fixed-mass-quenching
joint-encoder-overlap tracer-abundance blind-shell-bias""".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tables(data):
    with (data/"rank_values.csv").open() as f:
        hist = list(csv.DictReader(f))
    with (data/"tarp_values.csv").open() as f:
        tarp = list(csv.reader(f))[1:]
    blind = read(data/"blind_readout.json")["phases"]
    result = []
    for ph in PH:
        counts = []
        for quantity in ranks.QUANTITIES:
            rows = [r for r in hist if r["phase"] == ph and r["quantity"] == quantity]
            values = np.array([[float(r[k]) for k in ("left","right","count","fraction","uniform_fraction")]
                               for r in rows])
            n = values[:,2].astype(int)
            assert n.sum() == blind[ph]["n"]
            np.testing.assert_array_equal(values.T, [ranks.BINS[:-1].round(1),ranks.BINS[1:].round(1),n,n/n.sum(),ranks.EXPECTED])
            counts.append(n)
        np.testing.assert_array_equal(np.array(counts)[[0,3,4]], blind[ph]["hist"])
        t = np.array([r[1:] for r in tarp if r[0]==ph],float)
        np.testing.assert_allclose(100*(t[:,1:4]-t[:,0:1]),t[:,4:],atol=5.1e-7,rtol=0)
        result.append((np.array(counts),t[:,:4],dict(residual_table=t[:,4:])))
    return result


def captions(folder, data):
    blocks = {}
    for path in ("captions.tex","atlas.tex"):
        for block in re.findall(r"\\begin\{figure\*\}.*?\\end\{figure\*\}",(data/path).read_text(),re.S):
            blocks[re.search(r"\{([^{}]+)\.pdf\}",block)[1]]=block
    for i,name in [(0,"loa_double_fan_print"),(5,"physical_ranks"),(11,"encoder_overlap")]:
        blocks[ORDER[i]] = ("\\begin{figure*}\n\\centering\n\\includegraphics[width=\\textwidth]{"+
                            ORDER[i]+".pdf}\n"+(data/(name+".tex")).read_text()+"\\end{figure*}")
    notes = {5:r"The lower ordinate is $100(C_{\rm TARP}-p)$, where $C_{\rm TARP}$ is the empirical coverage fraction and $p$ the nominal probability.",
             10:r"The ordinate is $100(f_{\rm Q,knot}-f_{\rm Q,void})$, where the two terms are the quenched fractions in knots and voids."}
    # The archived opening also has a separate development example.
    alt = folder/"alternative"
    alt.mkdir(exist_ok=True)
    (alt/"caption.tex").write_text(blocks["one-galaxy-posterior"]+"\n")
    output = []
    mapping = ["Mock 1 (ph018) and Mock 2 (ph019). A1 uses a separate ph000 example."]
    for i,stem in enumerate(ORDER):
        block = blocks[stem]
        for ph,mock in zip(PH,MOCKS):
            block = block.replace(f"{mock} ({ph})",mock).replace(ph,mock)
        if i in notes:
            end = block.rindex("}",0,block.index(r"\label"))
            block = block[:end]+" "+notes[i]+block[end:]
        label = re.search(r"\\label\{([^}]+)\}",block)[1]
        mapping.append(f"{i+1 if i<12 else 'A'+str(i-11)}  {stem}.pdf  {label}")
        output.append(block)
    (folder/"figure-map.txt").write_text("\n".join(mapping)+"\n")
    (folder/"captions.tex").write_text("\n\n".join(output)+"\n")
    output[12] = r"\setcounter{figure}{0}\renewcommand{\thefigure}{A\arabic{figure}}"+"\n"+output[12]
    (folder/"proof.tex").write_text(r"""\PassOptionsToPackage{draft}{hyperref}
\documentclass[fleqn,usenatbib]{mnras}
\usepackage{graphicx,amsmath}
\begin{document}\raggedbottom
\typeout{ARTWIDTH=\the\textwidth}
"""+"\n\\clearpage\n".join(output)+"\n\\end{document}\n")


def main(folder):
    data = folder/"data"
    apply()
    maps.CACHE = maps.OUT = data
    original = read(data/"original.json")["figures"]
    revision = read(data/"manifest.json")["figures"]
    for k,path in [("3",figures.NZ),("7",figures.SSFR)]:
        assert digest(data/path.name) in original[k]["source_hashes"].values()
    errors = original["7"]["details"]["pooled_errors_pp"]
    np.testing.assert_array_equal(errors,revision["fixed-mass-quenching"]["original"]["details"]["pooled_errors_pp"])
    with np.load(data/"encoder_plane.npz") as plane, np.load(data/"tensor.npz") as tensor:
        np.testing.assert_array_equal(plane["network_order_xyz_slice"],tensor["vals"])
        np.testing.assert_array_equal(plane["valid_contrast"],tensor["valid"])
    calibration = tables(data)
    post = read(data/"posterior.json")
    shell = read(data/"SHELL_DIAG.json")
    for ph in PH:
        bias = [shell[ph]["v2"][f"l{i}"]["shell_mean_bias"] for i in range(1,4)]
        np.testing.assert_array_equal(np.array(bias).T,np.round(post[ph]["bias"],4))
    match = read(data/"readout.json")
    with (data/"overlap.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==6*len(match["shells"])
    for row in rows:
        rec = next(s for s in match["shells"] if s["interval"]==[float(row["z_low"]),float(row["z_high"])])[row["match"]]
        pair = [row["sky_a"],row["sky_b"]]
        assert rec["W1"][match["pair_order"].index(pair)]==float(row["joint_W1"])
        for name,key in zip(pair,["mass_fraction_a","mass_fraction_b"]):
            assert rec["common_fraction"][match["sky_order"].index(name)]==float(row[key])
    slab = maps.opening()
    for key,val in slab[-1].items():
        np.testing.assert_array_equal(val,revision[ORDER[1]][key])
    print("Source checks passed",flush=True)
    captions(folder,data)

    def save(i,product):
        fig = product[0]
        fig.savefig(folder/(ORDER[i]+".pdf"))
        plt.close(fig)
    example = original["1"]["details"]
    draws = np.load(data/"example.npy")
    probabilities = np.bincount((draws>.2).sum(1),minlength=4)/len(draws)
    np.testing.assert_array_equal(probabilities,example["probabilities"])
    fig = figures.fig1((draws,probabilities,np.array(example["truth"]),
                        {k:example[k] for k in ("parent_node_id","table_index","cap","shard")}))[0]
    fig.savefig(folder/"alternative/one-galaxy-posterior.pdf")
    plt.close(fig)
    save(1,slab)
    save(2,figures.fig2())
    save(3,maps.geometry())
    tensor_plot = maps.tensor()
    for key,value in tensor_plot[-1].items():
        np.testing.assert_array_equal(value,revision[ORDER[4]][key])
    save(4,tensor_plot)
    ranks.render(calibration,folder)
    atlas.reliability(folder,post)
    atlas.contraction(folder,post)
    save(8,validation.reliability(data/"blind_readout.json"))
    atlas.shear(folder,read(data/"shear.json"))
    save(10,figures.fig7(data/figures.SSFR.name,errors))
    overlap.render(match,folder)
    save(12,figures.fig3(data/figures.NZ.name))
    save(13,validation.shell(data/"SHELL_DIAG.json"))
    sectors = []
    for cap in ("NGC","SGC"):
        with np.load(data/(cap+".npz")) as d:
            assert len(d["x"])==len(d["y"])==len(d["score"])==read(data/"fan.json")[cap]["plotted"]
            sectors.append((d["x"],d["y"],d["score"],read(data/"fan.json")[cap]))
    fan.render(*sectors,folder)
    files = list(data.iterdir())+[folder/(s+".pdf") for s in ORDER]
    (folder/"manifest.json").write_text(json.dumps(dict(order=ORDER,
        sha256={str(p.relative_to(folder)):digest(p) for p in files},
        checks="Source hashes, pooled errors, encoder arrays, rank counts and fractions, TARP residuals at CSV precision, shell biases at archive precision, overlap pairs and retained populations, slab selection and limits passed."),indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
