"""Development 2x2: estimator {current seed-42, adopted cos150 seed-42} x encoder {full, fold deployment}.

Registered in docs/p12a_science_calibration_requirements_20261128.md ("Where the requirements apply", item 2).
Rows are the locked development rows (ph006 20k / ph012 25k / ph013 25k, rng 20261128). The width correction is
fitted on ph006 per configuration; the locked gate and R1-R5 are evaluated on ph012 and ph013. No sealed phases.

Fold deployment rule (fixed before any fold-deployment draw): every (phase, 48-voxel core) is assigned one of the
20 out-of-fold encoders, FOLDS[default_rng([20261129, phase_number]).integers(20, size=2**22)[core_id]]. Only the
three encoder eigenvalue context columns change; the other four context columns are shared.

Modes: prepare | infer (16 GPU ranks) | contexts | draw (16 GPU ranks) | score.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from workflows.sbi.lowz_fmpe_development import BASE, FIT, DEV, DIGEST, KEYS, PH
from workflows.sbi.lowz_fmpe_requirements import REQ_DOC, REQ_SHA, requirements
from workflows.sbi.p12_train_base_response_fmpe import (
    sample_posterior, report_samples, tarp_diagnostic, theta_to_eigenvalues, sha256, atomic_json)

OUT = Path(os.environ["DEPLOY_OUT"])
ROOT = BASE / "p12a_lowz_20261029_v1"
SWEEP = BASE / "p12a_fmpe_sweep_20261128_095646"
OOF = BASE / "oof_campaign_20261125/summaries"
MATCHED = BASE / "p12_encoder_match_bb9a6d4"
LOCKED_DEV = BASE / "p12a_dev_6ade76a/42/DEVELOPMENT_RESULT.json"
FOLDS = sorted(p.name for p in OOF.iterdir() if p.name.startswith("ph"))
ESTIMATORS = {"current": FIT / "seed_42/fmpe_estimator.pt", "adopted": SWEEP / "runs/cos150_s42/raw_e150.pt"}
DEPLOYMENTS = ["full", "fold"]
NS = (20000, 25000, 25000)


def read(p):
    return json.loads(Path(p).read_text())


def estimator_sha():
    adopted = read(SWEEP / "scores/cos150_s42__raw_e150.json")["checkpoint_sha256"]
    return dict(current=KEYS[42], adopted=adopted)


def rows():
    assert sha256(DEV) == DIGEST
    with np.load(DEV) as f:
        d = dict(f)
    g = np.random.default_rng(20261128)
    r = [g.choice(np.flatnonzero(d["phase_index"] == 20 + j), n, replace=False) for j, n in enumerate(NS)]
    return d, r


def prepare():
    assert len(FOLDS) == 20 and not set(FOLDS) & set(PH) and sha256(REQ_DOC) == REQ_SHA
    d, r = rows()
    full = ROOT / "training_contract_v1"
    census = {}
    for j, ph in enumerate(PH):
        p = d["parent_node_id"][r[j]]
        record = read(full / "phases" / ph / "phase_contract.json")
        with np.load(record["inputs"]["assignment"]) as f:
            lookup = np.full(record["parent_rows"], -1, dtype="i8")
            lookup[f["parent_node_id"]] = np.arange(len(f["parent_node_id"]))
            a = lookup[p]
            assert (a >= 0).all() and f["supervised_eligible"][a].all()
            core = f["core_id"][a].astype("i8")
        assert core.min() >= 0 and core.max() < 2 ** 22
        fold = np.random.default_rng([20261129, int(ph[2:])]).integers(20, size=2 ** 22)[core]
        np.savez(OUT / f"{ph}_rows.npz", idx=r[j], p=p, core=core, fold=fold)
        census[ph] = dict(rows=len(p), cores=int(len(np.unique(core))),
                          rows_per_fold=np.bincount(fold, minlength=20).tolist())
    atomic_json(OUT / "PREPARED.json", dict(folds=FOLDS, census=census, estimators=estimator_sha(),
                                            requirements_sha256=REQ_SHA, table_sha256=DIGEST))


def infer():
    from workflows.sbi.p12_export_unet_summaries import (
        P10PhaseBalancedLoader, terminal_export_checkpoint, torch_load, unet_impl,
        increments_to_eigenvalues, unscale_increments)
    from workflows.abacus_tweb.p12a_matched_field_adapter import MatchedFieldPatchAdapter
    rank = int(os.environ["SLURM_PROCID"])
    assert int(os.environ["SLURM_NTASKS"]) == 16 and torch.cuda.device_count() == 1
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    full = ROOT / "training_contract_v1"
    train = read(full / "TRAINING_LOADER_READY.json")["roles"]["training"]
    plan = [(FOLDS[rank], 0, 1), (FOLDS[16 + rank // 4], rank % 4, 4)]
    data = {ph: dict(np.load(OUT / f"{ph}_rows.npz")) for ph in PH}
    for name, shard, nshard in plan:
        m = read(OOF / name / "OOF_SUMMARY_COMPLETE.json")
        binding = ROOT / "p12_crossfit_contracts" / ("omit_" + name)
        assert m["pass"] and Path(m["contract_root"]) == binding and m["terminal_epochs"] == 4
        ck = Path(m["checkpoint"]); comp = ck.parent / "ARM_A_TRAINING_COMPLETE.json"
        assert sha256(ck) == m["checkpoint_sha256"] and sha256(comp) == m["completion_sha256"]
        with P10PhaseBalancedLoader(binding) as loader:
            state = terminal_export_checkpoint(torch_load(ck, "cpu"), read(comp), loader, 4)
        assert state["training_phases"] == [p for p in train if p != name]
        model = unet_impl.UPatch(base=24, latent_channels=32).cuda().eval()
        model.load_state_dict(state["state_dict"])
        result = dict(sha=m["checkpoint_sha256"])
        for ph in PH:
            assert ph not in state["training_phases"]
            adapter = MatchedFieldPatchAdapter(full / "adapters" / ph / "field",
                                               selection_manifest=binding / "transforms/field/selection_manifest.json")
            dd = data[ph]
            mine = np.flatnonzero(dd["fold"] == FOLDS.index(name))
            pos_all, pred_all = [], []
            with torch.inference_mode():
                for core in np.unique(dd["core"][mine])[shard::nshard]:
                    ii = mine[dd["core"][mine] == core]
                    patch = adapter.extract(int(core), 48, unet_impl.CHANNELS, alignment_voxels=unet_impl.ALIGNMENT_VOXELS)
                    perm = np.argsort(patch.authoritative_parent_id); ids = patch.authoritative_parent_id[perm]
                    pos = perm[np.searchsorted(ids, dd["p"][ii])]
                    assert np.array_equal(patch.authoritative_parent_id[pos], dd["p"][ii])
                    v, pt = unet_impl.model_inputs(patch, state["normalization"], "cuda")
                    scaled = model.head(model.sample_latent(v, pt)).cpu().numpy()[pos]
                    pred_all.append(increments_to_eigenvalues(unscale_increments(scaled, state["scaler"])).astype("f4"))
                    pos_all.append(ii)
            result[f"{ph}_pos"] = np.concatenate(pos_all) if pos_all else np.zeros(0, "i8")
            result[f"{ph}_pred"] = np.vstack(pred_all) if pred_all else np.zeros((0, 3), "f4")
            assert np.isfinite(result[f"{ph}_pred"]).all()
        np.savez(OUT / f"enc_{name}_{shard}.npz", **result)
        print(rank, name, shard, {ph: len(result[f"{ph}_pos"]) for ph in PH}, flush=True)
        del model, state
        torch.cuda.empty_cache()


def contexts():
    d, r = rows()
    ctx, parity = {}, {}
    for j, ph in enumerate(PH):
        dd = dict(np.load(OUT / f"{ph}_rows.npz"))
        assert np.array_equal(dd["idx"], r[j])
        pred = np.full((len(r[j]), 3), np.nan, "f4"); seen = np.zeros(len(r[j]), int)
        for name in FOLDS:
            for shard in range(4 if FOLDS.index(name) >= 16 else 1):
                with np.load(OUT / f"enc_{name}_{shard}.npz") as f:
                    pos = f[f"{ph}_pos"]
                    assert (dd["fold"][pos] == FOLDS.index(name)).all()
                    pred[pos] = f[f"{ph}_pred"]; seen[pos] += 1
        assert (seen == 1).all() and np.isfinite(pred).all()
        ctx[ph] = pred
        if ph in ("ph012", "ph013"):  # replay against the earlier matched run (first 4096 rows, three folds)
            dev = []
            with np.load(MATCHED / f"{ph}.npz") as f:
                assert np.array_equal(f["idx"], r[j][:4096])
            for name in ("ph000", "ph010", "ph024"):
                ch = [np.load(MATCHED / f"{ph}_{name}_{k}.npz") for k in range(4)]
                ix = np.concatenate([c["idx"] for c in ch]); mp = np.vstack([c["pred"] for c in ch])
                sel = dd["fold"][ix] == FOLDS.index(name)
                dev.append(np.abs(pred[ix[sel]] - mp[sel]).max() if sel.any() else 0.0)
                parity[f"{ph}_{name}_rows"] = int(sel.sum())
            parity[f"{ph}_max_abs"] = float(max(dev))
            assert parity[f"{ph}_max_abs"] < 2e-6, parity
    np.savez(OUT / "fold_contexts.npz", **ctx)
    gap = {}
    for j, ph in enumerate(PH):
        i = r[j]; w = d["natural_weight"][i]; tg = d["truth_eigenvalues"][i, 2] - d["truth_eigenvalues"][i, 1]
        for dep, e in (("full", d["base_prediction_eigenvalues"][i]), ("fold", ctx[ph])):
            gap[f"{ph}_{dep}_gap23_bias"] = float(np.average(e[:, 2] - e[:, 1] - tg, weights=w))
    atomic_json(OUT / "CONTEXTS.json", dict(parity=parity, encoder_gap23_bias=gap,
                                            fold_contexts_sha256=sha256(OUT / "fold_contexts.npz")))


def deployment_context(d, r, dep):
    allrows = np.concatenate(r)
    c = d["context"][allrows].copy()
    if dep == "fold":
        with np.load(OUT / "fold_contexts.npz") as f:
            c[:, :3] = np.vstack([f[ph] for ph in PH])
    return allrows, c


def draw():
    from workflows.sbi.p12a_blind_inference import reconstruct_fmpe
    rank = int(os.environ["SLURM_PROCID"])
    assert int(os.environ["SLURM_NTASKS"]) == 16 and torch.cuda.device_count() == 1
    d, r = rows()
    shas = estimator_sha()
    (OUT / "draws").mkdir(exist_ok=True)
    for est, ck in ESTIMATORS.items():
        assert sha256(ck) == shas[est]
        posterior, c = reconstruct_fmpe(ck, "cuda")
        assert c["dataset_marker_sha256"] == sha256(FIT / "P12A_DATASET_READY.json")
        for dep in DEPLOYMENTS:
            allrows, ctx = deployment_context(d, r, dep)
            x = ((ctx[rank::16] - c["context_mean"]) / c["context_std"]).astype("f4")
            torch.manual_seed(4788 + rank)  # same seeds as the locked development draws
            arr = sample_posterior(posterior, x, 256, 128, "cuda")
            assert np.isfinite(arr).all()
            np.savez(OUT / "draws" / f"{est}_{dep}_rank{rank}.npz", idx=allrows[rank::16], samples=arr)
        print(rank, est, "done", flush=True)


def score():
    from scipy.stats import kstest
    d, r = rows()
    shas = estimator_sha()
    locked = read(LOCKED_DEV)
    result = dict(requirements_sha256=REQ_SHA, table_sha256=DIGEST, estimators=shas,
                  contexts=read(OUT / "CONTEXTS.json"), configs={})
    for est, ck in ESTIMATORS.items():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        for dep in DEPLOYMENTS:
            allrows, ctx = deployment_context(d, r, dep)
            draws = np.empty((len(allrows), 256, 3), "f4")
            for rank in range(16):
                with np.load(OUT / "draws" / f"{est}_{dep}_rank{rank}.npz") as f:
                    assert np.array_equal(f["idx"], allrows[rank::16])
                    draws[rank::16] = f["samples"]
            n0 = NS[0]
            a = draws[:n0, :, 0]; m = a.mean(1)
            lo, hi = np.quantile(a, [.16, .84], axis=1)
            z = (d["truth_eigenvalues"][r[0], 0] - c["theta_mean"][0]) / c["theta_std"][0]
            w = d["natural_weight"][r[0]]
            l, h = .25, 8.
            for _ in range(40):
                t = (l + h) / 2
                if np.average((z >= m + t * (lo - m)) & (z <= m + t * (hi - m)), weights=w) < .68: l = t
                else: h = t
            tau = (l + h) / 2
            phases = {}
            for j in (1, 2):
                i = r[j]; s0 = sum(NS[:j]); a = draws[s0:s0 + NS[j]]; cx = ctx[s0:s0 + NS[j]]
                y = (d["theta_softplus"][i] - c["theta_mean"]) / c["theta_std"]
                report = report_samples(a, d["truth_eigenvalues"][i], cx[:, :3], y, c["theta_mean"], c["theta_std"],
                                        d["shell"][i], d["cap"][i], cx[:, -1], d["natural_weight"][i], tau)
                mm = a.mean(1, keepdims=True); tempered = mm + tau * (a - mm)
                tarp = tarp_diagnostic(tempered[:10000], y[:10000], 42)
                gates = dict(marginal=bool(np.all(np.abs(np.array(report["coverage68"]) - .68) <= .03)
                                           and np.all(np.abs(np.array(report["coverage90"]) - .90) <= .03)),
                             shell=all(abs(v - .68) <= .06 for row in report["by_shell"].values() for v in row["coverage68"]),
                             mean=report["posterior_mean_r2"][0] >= report["base_r2"][0] - .02,
                             sbc=all(v > .01 for v in report["sbc_ks_p"]), tarp=tarp["pass_0p05"])
                ranks = (tempered < y[:, None, :]).mean(1)
                eig = theta_to_eigenvalues(tempered * c["theta_std"] + c["theta_mean"])
                req = requirements(eig, d["truth_eigenvalues"][i], d["natural_weight"][i], cx,
                                   d["shell"][i], d["cap"][i], gates)
                phases[PH[j]] = dict(gates=gates, locked_pass=all(gates.values()), requirements=req,
                                     ks_distance=[float(kstest(ranks[:, k], "uniform").statistic) for k in range(3)],
                                     mean_rank=ranks.mean(0).tolist(), report=report, tarp=tarp)
            replay = None
            if est == "current" and dep == "full":  # must replay the locked development draws
                diff = 0.0
                for rank in range(16):
                    with np.load(LOCKED_DEV.parent / f"rank{rank}.npz") as f:
                        assert np.array_equal(f["idx"], allrows[rank::16])
                        diff = max(diff, float(np.abs(f["samples"] - draws[rank::16]).max()))
                replay = dict(max_abs_sample_diff=diff, tau_locked=locked["tau"],
                              sbc_ks_p_locked={ph: locked["phases"][ph]["report"]["sbc_ks_p"] for ph in ("ph012", "ph013")})
                assert diff < 1e-4 and abs(tau - locked["tau"]) < 1e-4, replay
            result["configs"][f"{est}/{dep}"] = dict(tau=tau, phases=phases, locked_replay=replay,
                                                     locked_pass=all(p["locked_pass"] for p in phases.values()),
                                                     requirements_pass=all(p["requirements"]["all"] for p in phases.values()))
            print(f"{est}/{dep} tau={tau:.4f}", {ph: (p["requirements"]["pass"], p["gates"],
                                                       [round(k, 4) for k in p["ks_distance"]]) for ph, p in phases.items()},
                  flush=True)
    atomic_json(OUT / "DEPLOYMENT_RESULT.json", result)


if __name__ == "__main__":
    {"prepare": prepare, "infer": infer, "contexts": contexts, "draw": draw, "score": score}[sys.argv[1]]()
