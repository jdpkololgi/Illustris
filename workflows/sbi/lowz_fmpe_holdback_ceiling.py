"""Stage 1: in-distribution ceiling for the corrected P12-A FMPE rank-shape gate.

Scores each frozen FMPE seed on its own internal 10% training holdback (rows whose
contexts came from the matching cross-fit encoder), with the same locked gate
definitions used on development phases. Also recomputes exact KS distances for the
archived development draws. No fitting, no new development sampling, no sealed data.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kstest

from workflows.sbi.lowz_fmpe_development import BASE, DEV, DIGEST, FIT, KEYS
from workflows.sbi.p12a_blind_inference import reconstruct_fmpe
from workflows.sbi.p12_train_base_response_fmpe import (
    report_samples, sample_posterior, sha256, tarp_diagnostic)

HOLDBACK_SHA = "819690c42080c0324ed7708af4b6949705d72daa3df3677a52c531d5ff021b17"
ATTRIBUTION = Path("docs/evidence/p12/development_20261128/attribution.json")
COORDS = ["lambda1", "incr12", "incr23"]


def ks_block(ranks):
    return [dict(ks_distance=float(r.statistic), ks_p=float(r.pvalue))
            for r in (kstest(ranks[:, i], "uniform") for i in range(3))]


def gates(report, tarp, mean_ok):
    return dict(
        marginal=bool(np.all(np.abs(np.array(report["coverage68"]) - .68) <= .03)
                      and np.all(np.abs(np.array(report["coverage90"]) - .90) <= .03)),
        shell=all(abs(v - .68) <= .06 for row in report["by_shell"].values() for v in row["coverage68"]),
        mean=mean_ok, sbc=all(v > .01 for v in report["sbc_ks_p"]), tarp=tarp["pass_0p05"])


def holdback_rows(train):
    n = len(train["context"])
    assert n == 2000000
    g = torch.Generator(device="cuda").manual_seed(12142)
    hold = torch.randperm(n, device="cuda", generator=g)[:n // 10].cpu().numpy()
    i = np.random.default_rng(27311).choice(hold, 25000, replace=False)
    assert hashlib.sha256(i.tobytes()).hexdigest() == HOLDBACK_SHA
    return i


def score_seed(seed, train, i, attribution):
    ck = FIT / f"seed_{seed}/fmpe_estimator.pt"
    assert sha256(ck) == KEYS[seed]
    tau = json.loads((BASE / "p12a_dev_6ade76a" / str(seed) / "DEVELOPMENT_RESULT.json").read_text())["tau"]
    posterior, c = reconstruct_fmpe(ck, "cuda")
    assert c["dataset_marker_sha256"] == sha256(FIT / "P12A_DATASET_READY.json")
    torch.manual_seed(27987)  # identical to the attribution job's draw seed
    x = ((train["context"][i] - c["context_mean"]) / c["context_std"]).astype("f4")
    a = sample_posterior(posterior, x, 256, 128, "cuda")
    assert np.isfinite(a).all()
    # Parity: raw posterior gap mean must replay the recorded attribution.
    s = a[:, :, 2] * c["theta_std"][2] + c["theta_mean"][2]
    post_gap = np.logaddexp(0, s).mean(1)
    tr = train["truth_eigenvalues"][i]
    w = train["natural_weight"][i]
    replay = float(np.average(post_gap - (tr[:, 2] - tr[:, 1]), weights=w))
    recorded = attribution[str(seed)]["raw"]["oof"]["all"]["posterior_minus_truth"]
    y = (train["theta_softplus"][i] - c["theta_mean"]) / c["theta_std"]
    phase = train["phase_index"][i]
    out = dict(checkpoint_sha256=KEYS[seed], tau_dev_ph006=tau,
               parity=dict(replayed_posterior_minus_truth_gap=replay, recorded=recorded,
                           abs_diff=abs(replay - recorded)))
    boot = np.random.default_rng(2026).integers(20, size=(2000, 20))
    for tag, t in (("raw", 1.0), ("tempered", tau)):
        rep = report_samples(a, tr, train["base_prediction_eigenvalues"][i], y, c["theta_mean"],
                             c["theta_std"], train["shell"][i], train["cap"][i],
                             train["context"][i, -1], w, t)
        m = a.mean(1, keepdims=True)
        temp = m + t * (a - m)
        ranks = (temp < y[:, None, :]).mean(1)
        tarp = tarp_diagnostic(temp[:10000], y[:10000], seed)
        per_phase = np.stack([ranks[phase == p].mean(0) for p in range(20)])
        ci = np.quantile(per_phase[boot].mean(1), [.025, .975], axis=0).T.tolist()
        out[tag] = dict(
            coverage68=rep["coverage68"], coverage90=rep["coverage90"], sbc_ks_p=rep["sbc_ks_p"],
            ks=dict(zip(COORDS, ks_block(ranks))),
            mean_rank=dict(zip(COORDS, ranks.mean(0).tolist())),
            mean_rank_phase_bootstrap_ci=dict(zip(COORDS, ci)),
            per_phase_ks_distance_incr23=[float(kstest(ranks[phase == p, 2], "uniform").statistic)
                                          for p in range(20)],
            posterior_mean_r2=rep["posterior_mean_r2"], base_r2=rep["base_r2"], tarp=tarp,
            gates=gates(rep, tarp, rep["posterior_mean_r2"][0] >= rep["base_r2"][0] - .02))
        out[tag]["passed"] = all(out[tag]["gates"].values())
    return out


def dev_ks(seed):
    """Exact KS distances for the archived development draws (no new sampling)."""
    src = BASE / "p12a_dev_6ade76a" / str(seed)
    res = json.loads((src / "DEVELOPMENT_RESULT.json").read_text())
    c = torch.load(FIT / f"seed_{seed}/fmpe_estimator.pt", map_location="cpu", weights_only=False)
    with np.load(DEV) as f:
        d = {k: f[k] for k in ("phase_index", "theta_softplus")}
    g = np.random.default_rng(20261128)
    rows = [g.choice(np.flatnonzero(d["phase_index"] == 20 + j), n, replace=False)
            for j, n in enumerate((20000, 25000, 25000))]
    allrows = np.concatenate(rows)
    ranks = np.empty((len(allrows), 3))
    for k in range(16):
        with np.load(src / f"rank{k}.npz") as f:
            assert np.array_equal(f["idx"], allrows[k::16])
            a = f["samples"]
            m = a.mean(1, keepdims=True)
            temp = m + res["tau"] * (a - m)
            y = (d["theta_softplus"][f["idx"]] - c["theta_mean"]) / c["theta_std"]
            ranks[k::16] = (temp < y[:, None, :]).mean(1)
    out, start = {}, 0
    for ph, r in zip(["ph006", "ph012", "ph013"], rows):
        rr = ranks[start:start + len(r)]
        start += len(r)
        out[ph] = dict(rows=len(r), ks=dict(zip(COORDS, ks_block(rr))),
                       mean_rank=dict(zip(COORDS, rr.mean(0).tolist())))
        if ph != "ph006":
            recorded = res["phases"][ph]["report"]["sbc_ks_p"]
            out[ph]["recorded_sbc_ks_p"] = recorded
    return out


def main():
    out = Path(os.environ["CEILING_OUT"])
    assert sha256(DEV) == DIGEST
    info = json.loads((FIT / "P12A_DATASET_READY.json").read_text())["training"]
    path = Path(info["path"])
    assert sha256(path) == info["sha256"]
    with np.load(path) as f:
        train = dict(f)
    i = holdback_rows(train)
    attribution = json.loads(ATTRIBUTION.read_text())
    assert attribution["holdback_sample_sha256"] == HOLDBACK_SHA
    result = dict(stage="p12a_fmpe_in_distribution_ceiling", holdback_rows=25000,
                  holdback_sample_sha256=HOLDBACK_SHA, training_sample_sha256=info["sha256"],
                  source_sha256=sha256(Path(__file__)), note=(
                      "Holdback rows are the FMPE internal early-stopping split (mildly optimistic). "
                      "Gate definitions copied from lowz_fmpe_development.py; KS is unweighted on "
                      "spatially dependent rows, as in the locked gate."))
    for seed in (42, 43):
        result[f"seed_{seed}"] = dict(holdback=score_seed(seed, train, i, attribution), development=dev_ks(seed))
        print(seed, json.dumps(result[f"seed_{seed}"]["holdback"]["parity"]), flush=True)
    tmp = out / "CEILING.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(out / "CEILING_COMPLETE.json")


if __name__ == "__main__":
    sys.exit(main())
