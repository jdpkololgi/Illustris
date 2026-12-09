"""Replay sealed rank, TARP and class-frequency diagnostics with original weights."""
import hashlib
from pathlib import Path

import numpy as np

from revision_data import B, BASE, BLIND, CACHE, COLS, OUT, PH, VAC, digest, estimator, fingerprint, jsonout, mask_for, pixels, read
from scipy.stats import kstest
from tarp import get_tarp_coverage
import tarp.drp
from workflows.sbi.p12_prepare_base_response_dataset import softplus_coordinates
from workflows.sbi.p12_train_base_response_fmpe import theta_to_eigenvalues


def calibration():
    tau,mu,sd=estimator()
    record=read(BLIND/"readout/BLIND_RESULT.json")
    assert digest(BLIND/"readout/BLIND_RESULT.json")==read(VAC/"FULL_VAC_COMPLETE.json")["blind_result_sha256"]
    seal=read(BLIND/"predictions/BOTH_PHASES_FROZEN.json")
    ref=read(B/"p12a_knot_diag/KNOT_DIAG.json")
    bins=np.linspace(0,1,11);result={}
    for ph in PH:
        with np.load(BLIND/f"inputs/{ph}.npz") as f: ids,w=f["targetid"],f["w"]
        with np.load(BLIND/f"truth/{ph}.npz") as f:
            assert np.array_equal(ids,f["targetid"])
            ok=f["eligible"];truth=f["eigenvalues"][ok]
        raw=np.empty((len(ok),256,3),"f4")
        for i in range(16):
            path=BLIND/f"predictions/{ph}_v2_{i}.npz"
            assert digest(path)==seal["artifacts"][path.name]
            with np.load(path) as f:
                np.testing.assert_array_equal(f["targetid"],ids[i::16]);raw[i::16]=f["raw"]
        raw=raw[ok];weights=w[ok].astype("f8")
        y=(softplus_coordinates(truth)-mu)/sd
        mean=raw.mean(1,keepdims=True);s=mean+tau*(raw-mean)
        rank=(s<y[:,None]).mean(1)
        ks=[kstest(r,"uniform") for r in rank.T]
        frozen=record[ph]["v2"]
        np.testing.assert_allclose([r.statistic for r in ks],frozen["ks"])
        np.testing.assert_allclose([r.pvalue for r in ks],frozen["report"]["sbc_ks_p"])
        ecp,alpha=get_tarp_coverage(s[:10000].transpose(1,0,2),y[:10000],norm=True,bootstrap=False,seed=42)
        delta=ecp-alpha; np.testing.assert_allclose(np.max(abs(delta)),frozen["tarp_max"])
        # Original class diagnostic promoted raw samples to float64 before tempering.
        raw=raw.astype("f8");mean=raw.mean(1,keepdims=True)
        ev=theta_to_eigenvalues((mean+tau*(raw-mean))*sd+mu)
        cls=(ev>.2).sum(2);tc=(truth>.2).sum(1)
        prob=np.column_stack([(cls==c).mean(1) for c in range(4)])
        rel={}
        for c,name in enumerate(COLS):
            bi=np.minimum(np.digitize(prob[:,c],bins)-1,9); rows=[]
            for j in range(10):
                k=bi==j
                rows.append(dict(n=int(k.sum()),p=np.average(prob[k,c],weights=weights[k]) if k.any() else None,
                                 frequency=np.average(tc[k]==c,weights=weights[k]) if k.any() else None))
            rel[name]=rows
        for r in ref[ph]["knot_reliability"]:
            row=rel["Knot"][round(10*r["p"][0])]
            np.testing.assert_allclose([row["n"],row["p"],row["frequency"]],[r["n"],r["mean_p"],r["observed"]])
        h=np.stack([np.histogram(r,bins)[0] for r in rank.T])
        np.savez(CACHE/f"{ph}_cal.npz",alpha=alpha,ecp=ecp,hist=h)
        result[ph]=dict(n=len(rank),row_sha256=fingerprint(ids[ok]),tarp_order_sha256=hashlib.sha256(ids[ok][:10000].astype("<i8").tobytes()).hexdigest(),
                        rank_mean=rank.mean(0),ks=frozen["ks"],ks_p=frozen["report"]["sbc_ks_p"],sbc_pass=frozen["gates"]["sbc"],
                        tarp_max=frozen["tarp_max"],tarp_signed_extreme=delta[np.argmax(abs(delta))],tarp_alpha_extreme=alpha[np.argmax(abs(delta))],
                        tarp_pass=frozen["gates"]["tarp"],reliability=rel,hist=h)
    jsonout(OUT/"blind_readout.json",dict(artifact_id=str(BLIND),metric="SBC ranks, TARP, reliability",phase_set=list(PH),
        z_range="[0.01,0.55)",split_type="frozen truth-eligible blind rows",phases=result,tarp_source=str(tarp.drp.__file__),
        tarp_source_sha256=digest(Path(tarp.drp.__file__)),seed=42,tau=tau,bins=bins,
        coordinates="standardized lambda1 and two inverse-softplus gaps, checkpoint affine scaling",
        tarp="first 10000 eligible in archived input order, equal weights, min-max by truths per phase, one uniform 3-cube reference per row, Euclidean, 1000 empirical bins, no bootstrap"))


def mock_population():
    from workflows.sbi.p12a_parent_response import sample_centres
    result={}
    for ph in ("ph006","ph012","ph013"):
        root=BASE/ph; fields=read(root/"p3_fields/field_manifest.json")
        geom=read(root/"p12a_lowz_geometry_response/GEOMETRY.json")
        with np.load(fields["angular_support"]["source"]) as f: ang=dict(f)
        with np.load(root/"p1_canonical/canonical_index.npz") as f:
            parent=f["parent_node_id"][f["active"]]
        pts=np.load(root/"p1_canonical/points.npy",mmap_mode="r")
        old=np.load(root/"p12a_lowz_geometry_response/support_by_parent.npy",mmap_mode="r")
        cross=np.zeros((2,2),int)
        for i in range(0,len(parent),200000):
            ids=parent[i:i+200000];p=pts[ids]
            for c,name in enumerate(("SGC","NGC")):
                k=p[:,3]==c
                if not k.any():continue
                mask=mask_for(ang,c); sky=mask[pixels(p[k,:3])]
                _,ctr=sample_centres(p[k],fields["components"][name],mask,np.zeros(len(mask)),geom)
                np.testing.assert_array_equal(ctr,old[ids[k]])
                cross+=np.bincount(2*sky.astype(int)+ctr,minlength=4).reshape(2,2)
        result[ph]=dict(n=len(parent),cross_target_by_centre_false_true=cross,angular=fields["angular_support"]["source"])
    jsonout(OUT/"mock_support_population.json",result)
