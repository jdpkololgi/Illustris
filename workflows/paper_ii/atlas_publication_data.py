"""Reconstruct the frozen atlas summaries on a Perlmutter CPU node."""
import hashlib
import json
import os
from pathlib import Path

import fitsio
import h5py
import numpy as np

SCR = Path(os.environ["SCRATCH"])
B = SCR / "abacus"
BLIND = B / "p12a_blind_v2_62190393"
LOA = SCR / "Loa_TWeb_VAC_v2"
TRAIN = B / "p12a_oof_fmpe_20261128_f036ce3"
SHEAR = B / "shear_63360604"
GEOM = B / "shear_63364291"
PH = ["ph018", "ph019"]
EDGES = [.01, .25, .35, .45, .55]
OUT = SCR / "paper2_posterior_shear_figures_20261217"


def read(path):
    return json.loads(path.read_text())


def verify(path, expected):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, path
    return path


def physical(e):
    delta = e.sum(-1)
    q = np.sqrt(1.5 * e.var(-1) * 3)
    return np.concatenate([e, delta[..., None], q[..., None]], axis=-1)


def reference():
    receipt = read(TRAIN/"P12A_DATASET_READY.json")["training"]
    with np.load(verify(TRAIN/"training_sample.npz", receipt["sha256"])) as f:
        truth = physical(f["truth_eigenvalues"].astype(float))
        cap, shell, weights = f["cap"], f["shell"], f["natural_weight"]
    assert len(truth) == receipt["rows"] == 2000000
    ref = np.empty((2, 4, 5))
    for c, s in np.ndindex(2, 4):
        use = (cap == c) & (shell == s)
        x, w = truth[use], weights[use]
        mean = np.average(x, axis=0, weights=w)
        ref[c, s] = np.sqrt(np.average((x-mean)**2, axis=0, weights=w))
    return ref


def mock(ph, ck, tau):
    inputs = read(BLIND/"inputs/ROWS_READY.json")["phases"][ph]
    truth = read(BLIND/"truth/TRUTH_JOIN_COMPLETE.json")["phases"][ph]
    assert truth["identity_verified"] and truth["r7_own_galaxy_verified"]
    with np.load(verify(BLIND/f"inputs/{ph}.npz", inputs["sample_sha256"])) as f:
        ids, z, cap, w = (f[k] for k in ("targetid", "z", "cap", "w"))
    with np.load(verify(BLIND/f"truth/{ph}.npz", truth["sha256"])) as f:
        np.testing.assert_array_equal(ids, f["targetid"])
        keep = f["eligible"]
        y = f["eigenvalues"][keep]
    raw = np.empty((len(ids), 256, 3), dtype="f4")
    seal = read(BLIND/"predictions/BOTH_PHASES_FROZEN.json")["artifacts"]
    for i in range(16):
        p = BLIND/f"predictions/{ph}_v2_{i}.npz"
        with np.load(verify(p, seal[p.name])) as shard:
            np.testing.assert_array_equal(shard["targetid"], ids[i::16])
            raw[i::16] = shard["raw"]
    raw = raw[keep]
    mean = raw.mean(1, keepdims=True)
    theta = ((mean+tau*(raw-mean))*np.asarray(ck["theta_std"])+np.asarray(ck["theta_mean"])).astype(float)
    theta[:, :, 1:] = np.logaddexp(0, theta[:, :, 1:])
    draws = theta.cumsum(2)
    with np.load(SHEAR/f"{ph}.npz") as f, np.load(GEOM/f"{ph}.npz") as g:
        for key, value in dict(ids=ids[keep], w=w[keep], y=y, e=draws).items():
            np.testing.assert_array_equal(f[key], value)
        np.testing.assert_array_equal(g["rad"][:, :7], f["x"])
        np.testing.assert_array_equal(f["x"][:, 2], cap[keep])
    return ids[keep], z[keep], cap[keep], w[keep], draws, y


def observed():
    cat = fitsio.read(LOA/"LOA_TWEB.fits", columns=["TARGETID", "Z", "CAP", "SUPPORTED"])
    cat = cat[cat["SUPPORTED"].astype(bool)]
    assert len(cat) == read(LOA/"manifest.json")["supported"]
    blocks = np.random.default_rng(817).choice(len(cat)//256, 400, replace=False)
    slices = [slice(i*256, (i+1)*256) for i in sorted(blocks)]
    rows = np.concatenate([cat[s] for s in slices])
    with h5py.File(LOA/"LOA_TWEB_POSTERIORS.h5") as h:
        np.testing.assert_array_equal(rows["TARGETID"], np.concatenate([h["TARGETID"][s] for s in slices]))
        draws = np.concatenate([h["EIGENVALUE_SAMPLES"][s] for s in slices])
    return rows["TARGETID"], rows["Z"], rows["CAP"], np.ones(len(rows)), draws, None


def summarise(sample, ref):
    ids, z, cap, w, e, y = sample
    assert len(np.unique(ids)) == len(ids) and e.shape == (len(ids), 256, 3)
    assert np.isfinite(e).all() and (np.diff(e, axis=2) >= 0).all() and (w > 0).all()
    shell = np.digitize(z, EDGES)-1
    assert set(shell) == set(range(4))
    sd = np.concatenate([physical(a).std(1) for a in np.array_split(e, 24)])
    contraction = 1-sd/ref[cap.astype(int), shell]
    result = dict(n=len(ids), id_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                  shell_n=np.bincount(shell).tolist(), contraction=[], minimum=contraction.min(0).tolist())
    if y is not None:
        error = e.mean(1)-y
        widths = e.std(1)
        result.update(bias=[], reliability=[])
    for s in range(4):
        b = np.flatnonzero(shell == s)
        quantiles = []
        for v in contraction.T:
            order = b[np.argsort(v[b])]
            weights = w[order]
            cdf = (weights.cumsum()-.5*weights)/weights.sum()
            quantiles.append(np.interp([.16,.5,.84], cdf, v[order]).tolist())
        result["contraction"].append(quantiles)
        if y is None:
            continue
        result["bias"].append(np.average(error[b], axis=0, weights=w[b]).tolist())
        curves = []
        for j in range(3):
            groups = np.array_split(b[np.argsort(widths[b,j])], 6)
            curves.append([[float(np.sqrt(np.average(a[g,j]**2, weights=w[g]))) for a in (widths,error)]
                           + [len(g), float(w[g].sum())] for g in groups])
        result["reliability"].append(curves)
    return result


if __name__ == "__main__":
    import torch
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run the frozen row replay on a CPU allocation")
    OUT.mkdir(exist_ok=True)
    manifest = read(LOA/"manifest.json")
    ck = torch.load(verify(B/"p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt",
                           manifest["fmpe_sha256"]), map_location="cpu", weights_only=False)
    ref = reference()
    data = dict(edges=EDGES, training_sd=ref.tolist(), quantities=["lambda1","lambda2","lambda3","delta","q"],
                reliability_fields=["rms_sd","rmse","n","sum_w"], contraction_percentiles=[16,50,84])
    for ph in PH:
        data[ph] = summarise(mock(ph, ck, manifest["tau"]), ref)
        bias = read(B/"p12a_blind_shell_diag/SHELL_DIAG.json")[ph]["v2"]
        expected = [bias[k]["shell_mean_bias"] for k in ("l1","l2","l3")]
        np.testing.assert_allclose(np.array(data[ph]["bias"]).T, expected, atol=5.1e-5)
    data["Loa"] = summarise(observed(), ref)
    (OUT/"posterior.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
