"""Generate the full-width Paper II calibration figure from sealed blind draws.

Run inside cosmic_env on a CPU allocation with texlive/2024 loaded.
"""
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from paper_style import WIDTH, COLOURS, MOCKS, MARKERS, apply, panel

from prepare import BLIND, CFG, PH, ROOT, VAC, compute, digest, estimator, read


OUT = ROOT / "docs/figures/paper_ii_physical_ranks"
ARCH = ROOT / "docs/figures/paper_ii_20261209"
BINS = np.linspace(0, 1, 11)
EXPECTED = np.histogram(np.arange(257)/256, BINS)[0]/257
QUANTITIES = ["lambda1", "lambda2", "lambda3", "gap21", "gap32"]
COLORS = COLOURS[:2]
STYLES = ["-", "--"]


def distance_ranks(draws, truths):
    low = truths.min(0)
    span = truths.max(0) - low + 1e-10
    refs = np.random.RandomState(42).uniform(size=truths.shape)
    d = np.linalg.norm(((draws-low)/span) - refs[:, None], axis=-1)
    t = np.linalg.norm(((truths-low)/span) - refs, axis=-1)
    return (d < t[:, None]).mean(1)


def spatial_band(ranks, alpha, xyz, cap, seed):
    rng = np.random.default_rng(seed)
    replicates = np.zeros((2000, len(alpha)))
    occupied = {}
    # Aggregate per cube before resampling. Each cap retains its full-sample mass.
    for c in np.unique(cap):
        mask = cap == c
        cubes, index = np.unique(np.floor(xyz[mask]/300), axis=0, return_inverse=True)
        size = np.bincount(index)
        occupied[int(c)] = len(size)
        bin_id = np.searchsorted(alpha, ranks[mask], side="right")-1
        bin_id = np.minimum(bin_id, len(alpha)-2)
        hist = np.zeros((len(cubes), len(alpha)-1), dtype=int)
        np.add.at(hist, (index, bin_id), 1)
        occupancy = rng.multinomial(len(size), np.full(len(size), 1/len(size)), size=2000)
        counts = occupancy.astype(float) @ hist.astype(float)
        check = np.histogram(ranks[mask], alpha, weights=occupancy[0, index])[0]
        np.testing.assert_array_equal(check, counts[0])
        replicates[:, 1:] += (mask.mean()*counts.cumsum(1)
                              / (occupancy @ size)[:, None])
    lo, hi = np.percentile(replicates, [2.5, 97.5], axis=0)
    return lo, hi, occupied


def analyse(ph, tau, mu, sd, frozen):
    assert digest(BLIND/f"truth/{ph}.npz") == read(BLIND/"truth/TRUTH_JOIN_COMPLETE.json")["phases"][ph]["sha256"]
    assert digest(BLIND/f"inputs/{ph}.npz") == read(BLIND/"inputs/ROWS_READY.json")["phases"][ph]["sample_sha256"]
    from tarp import get_tarp_coverage
    from workflows.sbi.p12_prepare_base_response_dataset import softplus_coordinates
    from workflows.sbi.p12_train_base_response_fmpe import theta_to_eigenvalues
    with np.load(BLIND/f"inputs/{ph}.npz") as f:
        ids, xyz, cap = (f[k] for k in ("targetid", "xyz", "cap"))
    with np.load(BLIND/f"truth/{ph}.npz") as f:
        np.testing.assert_array_equal(f["targetid"], ids)
        ok = f["eligible"]
        truth = f["eigenvalues"][ok]
    raw = np.empty((len(ids), 256, 3), "f4")
    seal = read(BLIND/"predictions/BOTH_PHASES_FROZEN.json")["artifacts"]
    for i in range(16):
        p = BLIND/f"predictions/{ph}_v2_{i}.npz"
        assert digest(p) == seal[p.name]
        with np.load(p) as f:
            np.testing.assert_array_equal(f["targetid"], ids[i::16])
            raw[i::16] = f["raw"]
    raw = raw[ok]
    center = raw.mean(1, keepdims=True)
    s = center + tau*(raw-center)
    y = (softplus_coordinates(truth)-mu)/sd
    original = (s < y[:, None]).sum(1)
    e = theta_to_eigenvalues(s*sd+mu)
    assert (np.diff(e, axis=2) >= 0).all()
    ranks = np.column_stack(((e < truth[:, None]).sum(1),
                             (np.diff(e, axis=2) < np.diff(truth.astype(float), axis=1)[:, None]).sum(1)))
    diff = ranks[:, [0,3,4]] - original
    assert np.max(abs(diff)) <= 1
    hist = np.array([np.histogram(r/256, BINS)[0] for r in ranks.T])
    old = read(ARCH/"blind_readout.json")["phases"][ph]
    def id_hash(values):
        return hashlib.sha256(values.astype("<i8").tobytes()).hexdigest()
    assert id_hash(np.sort(ids[ok])) == old["row_sha256"]
    assert id_hash(ids[ok][:10000]) == old["tarp_order_sha256"]
    np.testing.assert_array_equal(hist[0], old["hist"][0])
    np.testing.assert_array_equal([np.histogram(r/256, BINS)[0] for r in original.T], old["hist"])
    ecp, alpha = get_tarp_coverage(s[:10000].transpose(1,0,2), y[:10000],
                                    norm=True, bootstrap=False, seed=42)
    f = distance_ranks(s[:10000], y[:10000])
    independent = np.r_[0, np.histogram(f, alpha)[0].cumsum()/len(f)]
    np.testing.assert_allclose(independent, ecp, atol=2e-13, rtol=0)
    np.testing.assert_allclose(max(abs(ecp-alpha)), frozen["tarp_max"])
    from prepare import SCR
    with np.load(SCR/f"paper_ii_revision_20261209/{ph}_cal.npz") as archived:
        np.testing.assert_array_equal(alpha, archived["alpha"])
        np.testing.assert_allclose(ecp, archived["ecp"], atol=2e-13, rtol=0)
    seed = 300000+int(ph[2:])
    lo, hi, cubes = spatial_band(f, alpha, xyz[ok][:10000], cap[ok][:10000], seed)
    i = np.flatnonzero(np.isclose(alpha, .68))[0]
    freq = hist/len(ranks)
    discrepancy = 100*(freq-EXPECTED)
    summary = dict(eligible=len(ranks), row_sha256=old["row_sha256"],
                   tarp_order_sha256=old["tarp_order_sha256"], quantities=QUANTITIES,
                   rank_mean=(ranks.mean(0)/256).tolist(),
                   total_variation_pp=(abs(discrepancy).sum(1)/2).tolist(),
                   max_signed_bin_excess_pp=discrepancy[np.arange(5), abs(discrepancy).argmax(1)].tolist(),
                   max_bin_indices=abs(discrepancy).argmax(1).tolist(),
                   numerical_rank_differences=np.count_nonzero(diff,axis=0).tolist(),
                   registered_gates=frozen["gates"],registered_ks=frozen["ks"],
                   tarp_max=frozen["tarp_max"], bootstrap_seed=seed, occupied_by_cap=cubes,
                   coverage68=[ecp[i],lo[i],hi[i]])
    return hist, np.column_stack((alpha,ecp,lo,hi)), summary



def render(results, folder=OUT):
    apply()
    fig = plt.figure(figsize=(WIDTH, 7.35))
    left, right = .106, .982
    edges = np.linspace(left, right, 4)
    width = (right-left)/3-.052
    axes = []
    for i in range(5):
        x = edges[i] if i < 3 else edges[i-3]+(right-left)/6
        axes.append(fig.add_axes([x, .753 if i<3 else .493, width, .137]))
    fig.text(left, .945, "Individual tidal eigenvalues", weight="bold")
    fig.text(left, .687, "Spacings between adjacent eigenvalues", weight="bold")
    labels = [r"$\lambda_1$",r"$\lambda_2$",r"$\lambda_3$",
              r"$\lambda_2-\lambda_1$",r"$\lambda_3-\lambda_2$"]
    all_freq = np.concatenate([100*h/h.sum(1)[:, None] for h, _, _ in results])
    ymin, ymax = np.floor(all_freq.min()-.1), np.ceil(all_freq.max()+.1)
    for i, ax in enumerate(axes):
        ax.set(title=panel(i,labels[i]), xlim=(0,1), ylim=(ymin,ymax), xticks=[0,.5,1])
        if i in (0,3):
            ax.set_ylabel("Galaxies per bin (%)")
        ax.stairs(100*EXPECTED, BINS, baseline=None, ls=":", color=".25", label="Discrete uniform ranks")
        for ph, col, ls, (h, _, _) in zip(MOCKS, COLORS, STYLES, results):
            freq = 100*h[i]/h[i].sum()
            ax.stairs(freq, BINS, baseline=None, color=col, ls=ls)
            ax.plot((BINS[1:]+BINS[:-1])/2,freq,ls="none",marker=MARKERS[MOCKS.index(ph)],
                    ms=2.7,color=col,label=ph)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.54,1.01), fontsize=8)
    fig.text(.55,.429,"Fraction of posterior draws below truth",ha="center")
    coverage = fig.add_axes([left,.217,right-left,.16])
    residual = fig.add_axes([left,.065,right-left,.110],sharex=coverage)
    coverage.set_title(panel(5,"Joint TARP coverage"), loc="left", weight="bold")
    coverage.plot([0,1],[0,1],":",color=".3")
    residual.axhline(0,ls=":",c=".3")
    for ph, col, ls, (_, values, meta) in zip(MOCKS, COLORS, STYLES, results):
        alpha, ecp, lo, hi = values.T
        for ax, shift, scale in [(coverage,0,1),(residual,alpha,100)]:
            centre, lower, upper = (values[:,1:].T-shift)*scale
            if scale==100 and "residual_table" in meta:
                centre, lower, upper = meta["residual_table"].T
            ax.fill_between(alpha,lower,upper, color=col,
                            alpha=.35, linewidth=0)
            ax.plot(alpha,centre,color=col,ls=ls,label=ph, lw=1.05,marker=MARKERS[MOCKS.index(ph)],ms=3,markevery=(25+50*MOCKS.index(ph),100))
    coverage.set(xlim=(0,1), ylim=(0,1), ylabel="Empirical\ncoverage")
    coverage.tick_params(labelbottom=False)
    coverage.legend(handles=[Patch(facecolor=".65",alpha=.55,label="Shading: pointwise 95% spatial bootstrap")],
                    loc="upper left",fontsize=8)
    residual.set_xlabel("Nominal coverage")
    residual.set_title(panel(6,"Joint TARP coverage − nominal (%)"),loc="left",fontsize=8.5)
    fig.savefig(folder/"physical-ranks-joint-tarp.pdf")
    plt.close(fig)


def main():
    compute()
    OUT.mkdir(parents=True, exist_ok=True)
    tau,mu,sd = estimator()
    record_path = BLIND/"readout/BLIND_RESULT.json"
    assert digest(record_path) == read(VAC/"FULL_VAC_COMPLETE.json")["blind_result_sha256"]
    record = read(record_path)
    results = [analyse(ph,tau,mu,sd,record[ph]["v2"]) for ph in PH]
    summary = dict(metric="rank histogram and TARP coverage", split_type="frozen truth-eligible blind galaxies",
                   phase_set=list(PH), z_range="[0.01,0.55)", artifact_id=str(record_path),
                   estimator_sha256=read(CFG)["estimator"], tau=tau,
                   rank_weights="equal per eligible galaxy", tarp_n_per_phase=10000,
                   rank_distance="total variation in percentage points across ten discrete-reference bins",
                   bootstrap="2000 cap-stratified multinomial resamples of occupied 300 Mpc cubes, origin (0,0,0), equal cube probability, cap galaxy fractions fixed",
                   phases={ph:r[2] for ph,r in zip(PH,results)})
    (OUT/"readout.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (OUT/"rank_values.csv").open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["phase","quantity","left","right","count","fraction","uniform_fraction"])
        for ph,(hist,_,_) in zip(PH,results):
            for q,h in zip(QUANTITIES,hist):
                for lo,hi,n,ref in zip(BINS[:-1],BINS[1:],h,EXPECTED):
                    writer.writerow([ph,q,round(lo,1),round(hi,1),n,n/h.sum(),ref])
    with (OUT/"tarp_values.csv").open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["phase","nominal","coverage","lo95","hi95","residual_pp","lo95_pp","hi95_pp"])
        for ph,(_,table,_) in zip(PH,results):
            for a,e,l,h in table:
                writer.writerow([ph,*[f"{v:.8f}" for v in [a,e,l,h,100*(e-a),100*(l-a),100*(h-a)]]])
    render(results)
    caption = (Path(__file__).with_name("physical_rank_caption.tex")).read_text()
    for ph,(_,_,r) in zip(PH,results):
        caption = caption.replace("@"+ph+"@", "%.2f (%.2f--%.2f)" % tuple(100*np.array(r["coverage68"])))
    # Report the largest bin excess or deficit per sky, preserving its sign.
    features = []
    for ph, (_, _, r) in zip(PH, results):
        j = int(np.argmax(np.abs(r["max_signed_bin_excess_pp"])))
        k = r["max_bin_indices"][j]
        labels = [r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$",
                  r"$\lambda_2-\lambda_1$", r"$\lambda_3-\lambda_2$"]
        d = r["max_signed_bin_excess_pp"][j]
        features.append(f"{MOCKS[PH.index(ph)]} has {abs(d):.2f} percentage points "
                        f"{'more' if d > 0 else 'fewer'} galaxies than expected "
                        f"in the {k/10:.1f}--{(k+1)/10:.1f} bin of {labels[j]}")
    caption = caption.replace("@departures@", features[0] + ", and " + features[1] + ".")
    (OUT/"caption.tex").write_text(caption)
    proof = r"""\documentclass[fleqn,usenatbib]{mnras}
\usepackage{graphicx}
\begin{document}
\setcounter{figure}{5}
\begin{figure*}
\centering\includegraphics[width=\textwidth]{physical-ranks-joint-tarp.pdf}
\input{caption}
\end{figure*}
\end{document}
"""
    (OUT/"proof.tex").write_text(proof)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdflatex","-halt-on-error","-interaction=batchmode",
                        "-output-directory="+tmp,"proof.tex"],cwd=OUT,check=True)
        log = (Path(tmp)/"proof.log").read_text()
        assert "Overfull" not in log and "Float too large" not in log
        shutil.copyfile(Path(tmp)/"proof.pdf",OUT/"proof.pdf")


if __name__ == "__main__":
    main()
