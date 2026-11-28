"""Registered science requirements R1-R5 (docs/p12a_science_calibration_requirements_20261128.md).

`requirements(...)` is reusable for development/sealed scoring. Run as a module it scores every
budget-sweep checkpoint on holdback sets A/B with the sweep's own draw seeds, asserts that the
increment-coordinate KS distances replay the sweep scores, then applies the registered
supplementary adoption rule.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REQ_DOC = Path("docs/p12a_science_calibration_requirements_20261128.md")
REQ_SHA = "6d355e80eecf8732ddf01cd2cada79aeff08a062e86555b5f38703b1f775d446"
QUANT = ["lambda1", "lambda2", "lambda3", "gap12", "gap23"]
R2_MAX = dict(lambda1=0.1 * 0.209, lambda2=0.1 * 0.264, lambda3=0.1 * 0.325, gap12=0.1 * 0.192, gap23=0.1 * 0.161)
R3_MAX = dict(lambda1=0.2 * 0.046, lambda2=0.2 * 0.108, lambda3=0.2 * 0.273, gap12=0.2 * 0.062, gap23=0.2 * 0.042)
CLASSES = ["void", "wall", "filament", "knot"]


def wmean(x, w):
    return float(np.average(x, weights=w))


def quantities(e):
    return dict(lambda1=e[..., 0], lambda2=e[..., 1], lambda3=e[..., 2],
                gap12=e[..., 1] - e[..., 0], gap23=e[..., 2] - e[..., 1])


def requirements(eig, truth, w, context, shell, cap, locked_gates):
    """eig: (n, m, 3) physical posterior samples after the deployment's width correction."""
    out = dict(R1={}, R2={}, R3={})
    tc = (truth > .2).sum(1)
    cls = (eig > .2).sum(-1)
    ok1 = True
    for j, name in enumerate(CLASSES):
        p, o = (cls == j).mean(1), (tc == j).astype(float)
        bins = np.minimum((p * 10).astype(int), 9)
        ece = sum(abs(wmean(p[bins == b], w[bins == b]) - wmean(o[bins == b], w[bins == b])) * w[bins == b].sum()
                  for b in range(10) if (bins == b).any()) / w.sum()
        diff = wmean(p, w) - wmean(o, w)
        out["R1"][name] = dict(fraction_bias_pp=100 * diff, ece=float(ece))
        ok1 &= abs(diff) <= 0.02 and ece <= 0.02
    pm, tq = {k: v.mean(1) for k, v in quantities(eig).items()}, quantities(truth)
    ok2 = ok3 = True
    groups = {f"q_{n}": np.digitize(context[:, c], np.quantile(context[:, c], [.25, .5, .75]))
              for n, c in (("enc_lambda1", 0), ("enc_lambda2", 1), ("enc_lambda3", 2), ("log_density", 4),
                           ("boundary_distance", 6))}
    groups.update(shell=shell.astype(int), cap=cap.astype(int))
    for k in QUANT:
        bias = pm[k] - tq[k]
        b = wmean(bias, w)
        out["R2"][k] = dict(bias=b, limit=R2_MAX[k], ok=abs(b) <= R2_MAX[k])
        ok2 &= abs(b) <= R2_MAX[k]
        spans = {}
        for g, lab in groups.items():
            means = [wmean(bias[lab == v], w[lab == v]) for v in np.unique(lab)]
            spans[g] = float(max(means) - min(means))
        worst = max(spans.values())
        out["R3"][k] = dict(max_span=worst, worst_group=max(spans, key=spans.get), spans=spans,
                            limit=R3_MAX[k], ok=worst <= R3_MAX[k])
        ok3 &= worst <= R3_MAX[k]
    r4 = bool(locked_gates["marginal"] and locked_gates["shell"])
    r5 = bool(locked_gates["mean"])
    out["pass"] = dict(R1=bool(ok1), R2=bool(ok2), R3=bool(ok3), R4=r4, R5=r5)
    out["all"] = all(out["pass"].values())
    return out


def score_sweep():
    from workflows.sbi.lowz_development_table import sha256
    from workflows.sbi.lowz_fmpe_budget_sweep import FIT, OUT, load_training, scoring_sets, runs
    from workflows.sbi.p12a_blind_inference import reconstruct_fmpe
    from workflows.sbi.p12_train_base_response_fmpe import sample_posterior, theta_to_eigenvalues
    from scipy.stats import kstest

    assert sha256(REQ_DOC) == REQ_SHA
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    data, _ = load_training()
    sets = scoring_sets(len(data["context"]))
    tasks = [(FIT / f"seed_{s}/fmpe_estimator.pt", f"baseline_s{s}") for s in (42, 43)]
    for name in runs():
        for fn in sorted(json.loads((OUT / "runs" / name / "RUN_COMPLETE.json").read_text())["checkpoints"]):
            tasks.append((OUT / "runs" / name / fn, f"{name}/{fn[:-3]}"))
    dest_dir = OUT / "requirements"
    dest_dir.mkdir(exist_ok=True)
    for ck, tag in tasks[rank::world]:
        prior = json.loads((OUT / "scores" / (tag.replace("/", "__") + ".json")).read_text())
        assert prior["checkpoint_sha256"] == sha256(ck)
        posterior, c = reconstruct_fmpe(ck, "cuda")
        res = dict(tag=tag, requirements_sha256=REQ_SHA)
        for k, (sname, i) in enumerate(sets.items()):
            torch.manual_seed(27987 + k)
            x = ((data["context"][i] - c["context_mean"]) / c["context_std"]).astype("f4")
            a = sample_posterior(posterior, x, 256, 128, "cuda")
            y = (data["theta_softplus"][i] - c["theta_mean"]) / c["theta_std"]
            ranks = (a < y[:, None, :]).mean(1)
            ks = [float(kstest(ranks[:, j], "uniform").statistic) for j in range(3)]
            replay = max(abs(u - v) for u, v in zip(ks, prior[sname]["ks_distance"].values()))
            assert replay < 1e-9, (tag, sname, replay)
            eig = theta_to_eigenvalues(a * c["theta_std"] + c["theta_mean"])
            res[sname] = requirements(eig, data["truth_eigenvalues"][i], data["natural_weight"][i],
                                      data["context"][i], data["shell"][i], data["cap"][i], prior[sname]["gates"])
            res[sname]["ks_replay_max_abs"] = replay
        (dest_dir / (tag.replace("/", "__") + ".json")).write_text(json.dumps(res, indent=1))
        print(rank, tag, {s: res[s]["pass"] for s in sets}, flush=True)


def combine():
    from workflows.sbi.lowz_fmpe_budget_sweep import OUT, SEEDS
    sweep = json.loads((OUT / "SWEEP_RESULT.json").read_text())
    req = {json.loads(p.read_text())["tag"]: json.loads(p.read_text()) for p in (OUT / "requirements").glob("*.json")}
    table = {}
    for tag, r in req.items():
        if tag.startswith("baseline"):
            cfg, seed = tag, 0
        else:
            run, ck = tag.split("/")
            cfg, seed = run.rsplit("_s", 1)[0] + "/" + ck, int(run.rsplit("_s", 1)[1])
        table.setdefault(cfg, {})[seed] = dict(A=r["A"]["pass"], B=r["B"]["pass"],
                                               ok=bool(r["A"]["all"] and r["B"]["all"]))
    adopted = []
    for cfg, seeds in table.items():
        if cfg.startswith("baseline"):
            continue
        if len(seeds) == len(SEEDS) and all(v["ok"] for v in seeds.values()):
            epochs = int(cfg.split("_e")[-1])
            adopted.append((round(sweep["configs"][cfg]["mean_max_ks"], 6), epochs, cfg))
    adopted.sort()
    result = dict(requirements_sha256=REQ_SHA, table=table, adopted=[a[2] for a in adopted],
                  selected=adopted[0][2] if adopted else None, frozen_rule_selected=sweep["selected"])
    (OUT / "REQUIREMENTS_RESULT.json").write_text(json.dumps(result, indent=1))
    print("requirements-selected:", result["selected"], "| frozen-rule selected:", result["frozen_rule_selected"])
    for cfg, seeds in sorted(table.items()):
        print(f"{cfg:22s}", " ".join(f"s{s}:{'PASS' if v['ok'] else 'fail'}"
                                     + ("" if v["ok"] else str([f"{k}:{q}" for k in "AB" for q, ok in v[k].items() if not ok]))
                                     for s, v in sorted(seeds.items())))


if __name__ == "__main__":
    {"score": score_sweep, "combine": combine}[sys.argv[1]]()
