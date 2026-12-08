"""Frozen Paper II source bindings and compute-node figure inputs."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SCR = Path(os.environ.get("SCRATCH", "/pscratch/sd/d/dkololgi"))
B = SCR / "abacus"
VAC = SCR / "graphweb_desi/catalogs/loa_v2_recovery_62254230"
DEV = B / "p12a_dev_deploy_9205ab6"
TABLE = B / "p12a_development_table_62094904/selection_sample.npz"
BLIND = B / "p12a_blind_v2_62190393"
CFG = ROOT / "configs/p12a_lowz_blind_v2_freeze.json"
CK = B / "p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt"
PH = ("ph018", "ph019")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compute():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run catalogue and draw reads inside a CPU allocation.")


def estimator():
    import torch
    cfg = read(CFG)
    assert digest(CK) == cfg["estimator"]
    c = torch.load(CK, map_location="cpu", weights_only=False)
    return cfg["tau"], np.asarray(c["theta_mean"]), np.asarray(c["theta_std"])


def example():
    from workflows.sbi.p12_train_base_response_fmpe import theta_to_eigenvalues
    compute()
    tau, mu, sd = estimator()
    assert digest(TABLE) == read(DEV/"PREPARED.json")["table_sha256"]
    idx = np.load(DEV / "ph012_rows.npz")["idx"]
    chosen = None
    seen = []
    with np.load(TABLE) as tab:
        ids, caps = tab["parent_node_id"], tab["cap"]
        for path in sorted((DEV / "draws").glob("adopted_fold_rank*.npz")):
            with np.load(path) as f:
                rows = f["idx"]
                mask = np.isin(rows, idx)
                rows, a = rows[mask], f["samples"][mask]
            seen.extend(rows)
            m = a.mean(1, keepdims=True)
            e = theta_to_eigenvalues((m + tau*(a-m))*sd + mu)
            classes = (e > .2).sum(2)
            probs = np.stack([(classes == k).mean(1) for k in range(4)], axis=1)
            for j in np.flatnonzero(((probs[:, 2:] >= .25) & (probs[:, 2:] <= .65)).all(1)):
                r = rows[j]
                key = int(ids[r]), int(caps[r]), int(r)
                if chosen is None or key < chosen[0]:
                    chosen = key, e[j].copy(), probs[j].copy(), path
        assert np.array_equal(np.sort(seen), np.sort(idx))
        key, draws, probs, path = chosen
        truth = tab["truth_eigenvalues"][key[2]]
    return draws, probs, truth, dict(parent_node_id=key[0], cap=key[1], table_index=key[2], shard=str(path))


def ranks():
    from workflows.sbi.p12_prepare_base_response_dataset import softplus_coordinates
    from workflows.sbi.p12_train_base_response_fmpe import theta_to_eigenvalues
    from scipy.stats import kstest
    compute()
    tau, mu, sd = estimator()
    receipt = read(BLIND/"readout/BLIND_RESULT.json")
    seal = read(BLIND/"predictions/BOTH_PHASES_FROZEN.json")
    result = {}
    row_hash = {}
    shell_ref = read(B/"p12a_blind_shell_diag/SHELL_DIAG.json")
    for ph in PH:
        with np.load(BLIND/f"inputs/{ph}.npz") as f:
            ids, weights, shell = f["targetid"], f["w"], f["shell"]
        truthfile = BLIND/f"truth/{ph}.npz"
        assert digest(truthfile) == receipt[ph]["truth_receipt"]["sha256"]
        with np.load(truthfile) as f:
            assert np.array_equal(ids, f["targetid"])
            ok = f["eligible"]
            truth = f["eigenvalues"][ok]
            y = (softplus_coordinates(truth)-mu)/sd
        target = np.zeros((len(ids), 3), dtype=y.dtype)
        target[ok] = y
        rank = []
        pm = np.zeros_like(target,dtype="f8")
        for i in range(16):
            path = BLIND/f"predictions/{ph}_v2_{i}.npz"
            assert digest(path) == seal["artifacts"][path.name]
            with np.load(path) as f:
                assert np.array_equal(f["targetid"], ids[i::16])
                keep = ok[i::16]
                a = f["raw"][keep]
            m = a.mean(1, keepdims=True)
            rank.append(((m+tau*(a-m)) < target[i::16][keep, None]).mean(1))
            a = a.astype("f8")
            m = a.mean(1,keepdims=True)
            pm[i::16][keep] = theta_to_eigenvalues((m+tau*(a-m))*sd+mu).mean(1)
        r = np.vstack(rank)
        np.testing.assert_allclose([kstest(x,"uniform").statistic for x in r.T],
                                   receipt[ph]["v2"]["ks"], atol=1e-10)
        bias = pm[ok]-truth
        for j in range(3):
            shell_bias = [np.average(bias[shell[ok]==i,j],weights=weights[ok][shell[ok]==i].astype("f8")) for i in range(4)]
            np.testing.assert_allclose(np.round(shell_bias,4),shell_ref[ph]["v2"][f"l{j+1}"]["shell_mean_bias"])
        row_hash[ph] = hashlib.sha256(np.sort(ids[ok]).astype("<i8").tobytes()).hexdigest()
        result[ph] = r
    return result, row_hash


def slice_data():
    from astropy.io import fits
    compute()
    rec = read(VAC/"FULL_VAC_COMPLETE.json")
    path = VAC/rec["catalogue"]
    assert digest(path) == rec["sha256"]
    with fits.open(path, memmap=True) as h:
        t = h[1].data
        assert len(t) == rec["rows"] == 7813715
        assert t["SUPPORTED"].sum() == rec["supported"] == 7749237
        assert rec["posterior_draws"] == 256
        mask = ((t["CAP"] == 1) & (t["RA"] >= 130) & (t["RA"] < 150) &
                (t["DEC"] >= -9) & (t["DEC"] < -8) & (t["Z"] >= .10) & (t["Z"] < .25))
        ids = t["TARGETID"][mask]
        assert len(np.unique(ids)) == len(ids)
        return dict(ra=t["RA"][mask], z=t["Z"][mask], support=t["SUPPORTED"][mask],
                    p=t["P_WEB"][mask, 2], width=t["Q84"][mask, 0]-t["Q16"][mask, 0], ids=ids)


def verify_knot(ph, reference):
    """Replay the original natural weights, precision and bin boundaries."""
    from workflows.sbi.p12_train_base_response_fmpe import theta_to_eigenvalues
    compute()
    tau, mu, sd = estimator()
    with np.load(BLIND/f"inputs/{ph}.npz") as f:
        ids, weights = f["targetid"], f["w"].astype("f8")
    with np.load(BLIND/f"truth/{ph}.npz") as f:
        assert np.array_equal(f["targetid"], ids)
        ok, truth = f["eligible"], f["eigenvalues"]
    probs = np.zeros((len(ok),4))
    for i in range(16):
        with np.load(BLIND/f"predictions/{ph}_v2_{i}.npz") as f:
            assert np.array_equal(f["targetid"], ids[i::16])
            a = f["raw"].astype("f8")
        m = a.mean(1,keepdims=True)
        classes = (theta_to_eigenvalues((m+tau*(a-m))*sd+mu)>.2).sum(2)
        probs[i::16] = np.stack([(classes==k).mean(1) for k in range(4)],axis=1)
    weights, probs, l1 = weights[ok], probs[ok], truth[ok,0].astype("f8")
    pk, knots = probs[:,3], l1>.2
    bins = np.minimum(np.digitize(pk,np.linspace(0,1,11))-1,9)
    for entry in reference["knot_reliability"]:
        mask = bins==round(10*entry["p"][0])
        assert mask.sum()==entry["n"]
        np.testing.assert_allclose([np.average(x[mask],weights=weights[mask]) for x in (pk,knots)],
                                   [entry["mean_p"],entry["observed"]])
    counts=[]
    for entry in reference["true_knots_by_truth_l1"]:
        lo,hi=entry["l1"]
        mask=knots & (l1>=lo) & (l1<hi)
        counts.append(int(mask.sum()))
        np.testing.assert_allclose(np.average(probs[mask].argmax(1)==3,weights=weights[mask]),entry["recall"])
    return counts
