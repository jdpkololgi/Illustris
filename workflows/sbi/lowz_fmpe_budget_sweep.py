"""Corrected P12-A FMPE training-budget sweep, scored only on the internal holdback.

Modes
  freeze            write FREEZE.json (run table, scoring sets, decision rule) before any fit
  fit <run>         one fit under torchrun; final-at-budget raw and EMA weights, no early stopping
  score             all checkpoints (sweep + frozen baseline) on holdback sets A and B
  combine           apply the frozen decision rule; write SWEEP_RESULT.json

Training rows, architecture, optimizer, batch and holdback split are those of
lowz_oof_fmpe_fit.py. No development, sealed or observational data are read.
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from workflows.sbi.lowz_development_table import sha256

FIT = Path("/pscratch/sd/d/dkololgi/abacus/p12a_oof_fmpe_20261128_f036ce3")
OUT = Path(os.environ.get("SWEEP_OUT", "."))
SMOKE = os.environ.get("SWEEP_SMOKE") == "1"
SEEDS = (42, 43, 44)
COORDS = ["lambda1", "incr12", "incr23"]
HOLDBACK_A_SHA = "819690c42080c0324ed7708af4b6949705d72daa3df3677a52c531d5ff021b17"
EMA_DECAY = 0.999
LR = 5e-4


def runs():
    table = {}
    for s in SEEDS:
        table[f"const300_s{s}"] = dict(schedule="constant", epochs=300, seed=s, save_at=[64, 150, 300])
        for e in (64, 150, 300):
            table[f"cos{e}_s{s}"] = dict(schedule="cosine", epochs=e, seed=s, save_at=[e])
    if SMOKE:
        table = {"smoke_s42": dict(schedule="cosine", epochs=2, seed=42, save_at=[1, 2])}
    return table


RULE = (
    "Score raw (tau=1) checkpoints on holdback sets A and B (25,000 rows each, disjoint). "
    "A seed passes if: max over the three increment coordinates of the unweighted KS distance "
    "<= 0.010 on BOTH sets; marginal 68/90 coverage within 0.03 on all coordinates; shell 68 "
    "coverage within 0.06; TARP max |ECP-alpha| <= 0.05; posterior-mean R2(lambda1) >= base R2 - 0.02; "
    "and weighted energy score <= the mean of the two baseline seeds' energy scores on that set. "
    "A configuration (schedule, epochs, weights) is adopted only if all three seeds pass. "
    "Among adopted configurations choose the lowest mean max-KS over seeds and sets; ties go to "
    "fewer updates. Interpretation: monotone gains with constant-LR budget support an update-count "
    "effect; cosine or EMA beating constant-LR raw at equal updates points to terminal-weight noise. "
    "No development or sealed data are used for any of these choices."
)


def load_training():
    ready = json.loads((FIT / "P12A_DATASET_READY.json").read_text())
    assert ready["pass"] and not ready["sealed_phase_opened"]
    path = Path(ready["training"]["path"])
    assert sha256(path) == ready["training"]["sha256"]
    with np.load(path) as f:
        return {k: f[k] for k in f.files}, ready


def holdback(n):
    g = torch.Generator(device="cuda").manual_seed(12142)
    order = torch.randperm(n, device="cuda", generator=g)
    return order, order[: n // 10].cpu().numpy()


def scoring_sets(n):
    _, hold = holdback(n)
    a = np.random.default_rng(27311).choice(hold, 25000, replace=False)
    assert hashlib.sha256(a.tobytes()).hexdigest() == HOLDBACK_A_SHA
    rest = np.setdiff1d(hold, a)
    b = np.random.default_rng(27312).choice(rest, 25000, replace=False)
    assert not np.intersect1d(a, b).size
    if SMOKE:
        a, b = a[:2048], b[:2048]
    return dict(A=a, B=b)


# ----------------------------------------------------------------------------- fit
def fit(name):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from sbi.neural_nets import posterior_flow_nn
    from workflows.sbi.lowz_oof_fmpe_fit import Objective

    spec = runs()[name]
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert 4096 % world == 0
    assert (OUT / "FREEZE.json").exists()
    rundir = OUT / "runs" / name
    rundir.mkdir(parents=True, exist_ok=True)
    data, _ = load_training()
    raw = [data["context"], data["theta_softplus"]]
    stats = [(a.mean(0, dtype="f8"), a.std(0, dtype="f8")) for a in raw]
    x, y = [torch.from_numpy(((a - m) / s).astype("f4")).cuda() for a, (m, s) in zip(raw, stats)]
    seed = spec["seed"]
    torch.manual_seed(seed)
    estimator = posterior_flow_nn(model="mlp", hidden_features=128, num_layers=5,
                                  z_score_theta="none", z_score_x="none")(y[:4096].cpu(), x[:4096].cpu()).cuda()
    net = DistributedDataParallel(Objective(estimator), device_ids=[device])
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    order, _ = holdback(len(x))
    validation, train = order[: len(x) // 10], order[len(x) // 10:]
    steps_per_epoch = len(train) // 4096
    total = spec["epochs"] * steps_per_epoch
    lo, hi = y.amin(0), y.amax(0)
    ema = {k: v.detach().clone() for k, v in estimator.state_dict().items()} if rank == 0 else None
    g = torch.Generator(device="cuda")
    torch.manual_seed(seed + rank + 1)
    step, log, t0 = 0, [], time.time()

    def save(tag, state, epoch):
        path = rundir / f"{tag}_e{epoch:03d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(schema_version="p12a-fmpe-estimator-v1", state_dict=state,
                        context_mean=stats[0][0], context_std=stats[0][1], theta_mean=stats[1][0],
                        theta_std=stats[1][1], prior_low=(lo - .2 * (hi - lo)).cpu().numpy(),
                        prior_high=(hi + .2 * (hi - lo)).cpu().numpy(), hidden_features=128, num_layers=5,
                        seed=seed, epoch=epoch, updates=step, run=name, weights=tag, schedule=spec["schedule"],
                        dataset_marker_sha256=sha256(FIT / "P12A_DATASET_READY.json")), tmp)
        tmp.replace(path)
        return path

    saved = {}
    for epoch in range(1, spec["epochs"] + 1):
        net.train()
        g.manual_seed(seed * 1000 + epoch)
        idx = train[torch.randperm(len(train), device="cuda", generator=g)]
        for b in idx[: steps_per_epoch * 4096].view(-1, world, 4096 // world)[:, rank]:
            if spec["schedule"] == "cosine":
                for pg in optimizer.param_groups:
                    pg["lr"] = LR * 0.5 * (1 + math.cos(math.pi * step / total))
            optimizer.zero_grad(set_to_none=True)
            loss = net(y[b], x[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if rank == 0:
                with torch.no_grad():
                    for k, v in estimator.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].mul_(EMA_DECAY).add_(v, alpha=1 - EMA_DECAY)
                        else:
                            ema[k].copy_(v)
        # Logged only (never used for selection); fixed noise so epochs are comparable.
        net.eval()
        state = torch.cuda.get_rng_state()
        torch.cuda.manual_seed(777)
        with torch.no_grad():
            metric = torch.zeros((), device="cuda", dtype=torch.float64)
            for b in validation[rank::world].split(1024):
                metric += estimator.loss(y[b], x[b]).sum()
            dist.all_reduce(metric)
        torch.cuda.set_rng_state(state)
        val = metric.item() / len(validation)
        if not np.isfinite(val):
            raise RuntimeError("nonfinite validation loss")
        if rank == 0:
            log.append(dict(epoch=epoch, updates=step, lr=optimizer.param_groups[0]["lr"],
                            fixed_noise_validation_loss=val, elapsed_s=time.time() - t0))
            print(f"{name} epoch={epoch} val={val:.6g} lr={optimizer.param_groups[0]['lr']:.3g} "
                  f"t={time.time() - t0:.0f}s", flush=True)
            if epoch in spec["save_at"]:
                for tag, st in (("raw", {k: v.detach().clone() for k, v in estimator.state_dict().items()}),
                                ("ema", ema)):
                    p = save(tag, st, epoch)
                    saved[p.name] = sha256(p)
    if rank == 0:
        (rundir / "history.json").write_text(json.dumps(log))
        (rundir / "RUN_COMPLETE.json").write_text(json.dumps(dict(run=name, spec=spec, world=world,
                                                                  steps_per_epoch=steps_per_epoch,
                                                                  checkpoints=saved)))
    dist.destroy_process_group()


# --------------------------------------------------------------------------- score
def energy_score(eig, truth, w):
    s = torch.as_tensor(eig, device="cuda", dtype=torch.float32)
    t = torch.as_tensor(truth, device="cuda", dtype=torch.float32)
    out = []
    for i in range(0, len(s), 512):
        xs, ts = s[i:i + 512], t[i:i + 512]
        m = xs.shape[1]
        t1 = (xs - ts[:, None]).norm(dim=-1).mean(1)
        t2 = torch.cdist(xs, xs).sum((1, 2)) / (m * (m - 1))
        out.append((t1 - 0.5 * t2).cpu().numpy())
    return float(np.average(np.concatenate(out), weights=w))


def score_one(ck, sets, data, tag):
    from scipy.stats import kstest
    from workflows.sbi.p12a_blind_inference import reconstruct_fmpe
    from workflows.sbi.p12_train_base_response_fmpe import (
        report_samples, sample_posterior, tarp_diagnostic, theta_to_eigenvalues)

    posterior, c = reconstruct_fmpe(ck, "cuda")
    assert c["dataset_marker_sha256"] == sha256(FIT / "P12A_DATASET_READY.json")
    result = dict(checkpoint=str(ck), checkpoint_sha256=sha256(ck), tag=tag)
    boot = np.random.default_rng(2026).integers(20, size=(2000, 20))
    for k, (name, i) in enumerate(sets.items()):
        torch.manual_seed(27987 + k)
        x = ((data["context"][i] - c["context_mean"]) / c["context_std"]).astype("f4")
        a = sample_posterior(posterior, x, 256, 128, "cuda")
        assert np.isfinite(a).all()
        y = (data["theta_softplus"][i] - c["theta_mean"]) / c["theta_std"]
        tr, w = data["truth_eigenvalues"][i], data["natural_weight"][i]
        rep = report_samples(a, tr, data["base_prediction_eigenvalues"][i], y, c["theta_mean"], c["theta_std"],
                             data["shell"][i], data["cap"][i], data["context"][i, -1], w, 1.0)
        ranks = (a < y[:, None, :]).mean(1)
        ks = [kstest(ranks[:, j], "uniform") for j in range(3)]
        phase = data["phase_index"][i]
        per_phase = np.stack([ranks[phase == p].mean(0) for p in range(20)])
        tarp = tarp_diagnostic(a[:10000], y[:10000], int(c.get("seed", 0)))
        eig = theta_to_eigenvalues(a * c["theta_std"] + c["theta_mean"])
        gates = dict(
            marginal=bool(np.all(np.abs(np.array(rep["coverage68"]) - .68) <= .03)
                          and np.all(np.abs(np.array(rep["coverage90"]) - .90) <= .03)),
            shell=all(abs(v - .68) <= .06 for row in rep["by_shell"].values() for v in row["coverage68"]),
            mean=rep["posterior_mean_r2"][0] >= rep["base_r2"][0] - .02,
            tarp=bool(tarp["pass_0p05"]))
        result[name] = dict(
            rows=len(i), ks_distance=dict(zip(COORDS, [float(r.statistic) for r in ks])),
            ks_p=dict(zip(COORDS, [float(r.pvalue) for r in ks])),
            max_ks_distance=float(max(r.statistic for r in ks)),
            mean_rank=dict(zip(COORDS, ranks.mean(0).tolist())),
            mean_rank_phase_bootstrap_ci=dict(zip(COORDS, np.quantile(per_phase[boot].mean(1), [.025, .975],
                                                                      axis=0).T.tolist())),
            coverage68=rep["coverage68"], coverage90=rep["coverage90"],
            posterior_mean_r2=rep["posterior_mean_r2"], base_r2=rep["base_r2"],
            tarp_max_abs=tarp.get("max_abs_ecp_minus_alpha"), energy_score=energy_score(eig, tr, w), gates=gates)
    return result


def score():
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    data, _ = load_training()
    sets = scoring_sets(len(data["context"]))
    tasks = [(FIT / f"seed_{s}/fmpe_estimator.pt", f"baseline_s{s}") for s in (42, 43)]
    for name in runs():
        done = json.loads((OUT / "runs" / name / "RUN_COMPLETE.json").read_text())
        for fn, digest in sorted(done["checkpoints"].items()):
            p = OUT / "runs" / name / fn
            assert sha256(p) == digest
            tasks.append((p, f"{name}/{fn[:-3]}"))
    (OUT / "scores").mkdir(exist_ok=True)
    for ck, tag in tasks[rank::world]:
        dest = OUT / "scores" / (tag.replace("/", "__") + ".json")
        if dest.exists():
            continue
        r = score_one(ck, sets, data, tag)
        dest.write_text(json.dumps(r, indent=1))
        print(rank, tag, "A maxKS %.4f B maxKS %.4f" % (r["A"]["max_ks_distance"], r["B"]["max_ks_distance"]), flush=True)


def combine():
    freeze = json.loads((OUT / "FREEZE.json").read_text())
    scores = {json.loads(p.read_text())["tag"]: json.loads(p.read_text()) for p in (OUT / "scores").glob("*.json")}
    base_es = {s: np.mean([scores[f"baseline_s{b}"][s]["energy_score"] for b in (42, 43)]) for s in ("A", "B")}
    configs = {}
    for tag, r in scores.items():
        if tag.startswith("baseline"):
            continue
        run, ck = tag.split("/")
        cfg = run.rsplit("_s", 1)[0] + "/" + ck  # e.g. const300/raw_e150
        seed = int(run.rsplit("_s", 1)[1])
        ok = all(r[s]["max_ks_distance"] <= 0.010 and all(r[s]["gates"].values())
                 and r[s]["energy_score"] <= base_es[s] for s in ("A", "B"))
        configs.setdefault(cfg, {})[seed] = dict(passed=bool(ok), max_ks_A=r["A"]["max_ks_distance"],
                                                 max_ks_B=r["B"]["max_ks_distance"],
                                                 ks_A=r["A"]["ks_distance"], ks_B=r["B"]["ks_distance"],
                                                 es_A=r["A"]["energy_score"], es_B=r["B"]["energy_score"],
                                                 gates_A=r["A"]["gates"], gates_B=r["B"]["gates"])
    summary = {}
    for cfg, seeds in sorted(configs.items()):
        summary[cfg] = dict(seeds=seeds, adopted=len(seeds) == len(SEEDS) and all(v["passed"] for v in seeds.values()),
                            mean_max_ks=float(np.mean([[v["max_ks_A"], v["max_ks_B"]] for v in seeds.values()])))
    adopted = sorted((v["mean_max_ks"], k) for k, v in summary.items() if v["adopted"])
    result = dict(freeze_sha256=sha256(OUT / "FREEZE.json"), rule=freeze["rule"], baseline_energy=base_es,
                  baseline={t: {s: dict(max_ks=scores[t][s]["max_ks_distance"], ks=scores[t][s]["ks_distance"],
                                         es=scores[t][s]["energy_score"], gates=scores[t][s]["gates"])
                                for s in ("A", "B")} for t in ("baseline_s42", "baseline_s43")},
                  configs=summary, selected=adopted[0][1] if adopted else None)
    (OUT / "SWEEP_RESULT.json").write_text(json.dumps(result, indent=1))
    print("selected:", result["selected"])
    for k, v in summary.items():
        print(f"{k:22s} adopted={v['adopted']!s:5s} mean_maxKS={v['mean_max_ks']:.4f} " +
              " ".join(f"s{s}:{d['max_ks_A']:.4f}/{d['max_ks_B']:.4f}{'*' if d['passed'] else ''}"
                       for s, d in sorted(v["seeds"].items())))


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "FREEZE.json").exists()
    (OUT / "FREEZE.json").write_text(json.dumps(dict(
        runs=runs(), seeds=SEEDS, ema_decay=EMA_DECAY, lr=LR, global_batch=4096, smoke=SMOKE,
        holdback_A_sha256=HOLDBACK_A_SHA, set_B_rng=27312, rule=RULE,
        source_sha256=sha256(Path(__file__)), baseline=[str(FIT / f"seed_{s}/fmpe_estimator.pt") for s in (42, 43)],
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    {"freeze": freeze, "score": score, "combine": combine}.get(mode, lambda: fit(sys.argv[2]))()
