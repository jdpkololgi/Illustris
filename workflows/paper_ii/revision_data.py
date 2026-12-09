"""Audits and compact plotting data for the December 9 Paper II revision."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fitsio
import healpy as hp
import numpy as np
from astropy.io import fits
from prepare import B, BLIND, CFG, CK, DEV, ROOT, SCR, TABLE, VAC, PH, compute, digest, estimator, read
from workflows.abacus_tweb.p10_build_phase_index import cartesian_points

BASE = B/"p12a_lowz_20261029_v1"
OBS = B/"e2e_field_v3/lowz_loa_preparation_61911547"
CACHE = SCR/"paper_ii_revision_20261209"
OUT = ROOT/"docs/figures/paper_ii_20261209"
INPUT = VAC/"inputs"
READY = read(INPUT/"INPUTS_READY.json")
FULL = Path("/global/cfs/cdirs/desi/survey/catalogs/DA2/LSS/loa-v1/LSScats/v2.1/BGS_BRIGHT_full_HPmapcut.dat.fits")
SRC = VAC/"src/workflows/p12a_vac"
COLS = ("Void","Sheet","Filament","Knot")


def jsonout(path, data):
    def convert(x):
        if isinstance(x,Path): return str(x)
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(data,indent=2,default=convert,allow_nan=False)+"\n")


def pixels(v):
    return hp.vec2pix(256,*np.asarray(v).T)


def grid_pixels(xyz,g):
    org=np.array(g["origin_mpc"])
    cell=g["cell_mpc"]
    return pixels(org+(np.floor((xyz-org)/cell)+.5)*cell)


def mask_for(a,c):
    return a["support"] & (a["domain"]//2==c)


def fingerprint(ids):
    return hashlib.sha256(np.asarray(np.sort(ids),dtype="<i8").tobytes()).hexdigest()


def audit():
    receipt=read(VAC/"FULL_VAC_COMPLETE.json")
    vac=VAC/receipt["catalogue"]
    assert digest(vac)==receipt["sha256"] and digest(INPUT/"INPUTS_READY.json")==receipt["input_sha256"]
    assert digest(OBS/"ANGULAR.npz")==READY["angular_sha256"]
    with np.load(OBS/"ANGULAR.npz") as f: a=dict(f)
    mask=mask_for(a,1)
    ra,dec=hp.pix2ang(256,np.arange(len(mask)),lonlat=True)
    angular=(ra>=130)&(ra<150)&(dec>=-9)&(dec< -8)
    edges=np.arange(130.,151.)
    hist=lambda x:np.histogram(x,edges)[0]
    # Random map stores raw counts by cap/photometric domain.
    rand=hist(ra[angular & mask])
    nr=np.histogram(ra[angular],edges,weights=a["raw_counts_by_domain"][2:].sum(0)[angular])[0]
    with fits.open(vac,memmap=True) as h:
        t=h[1].data
        assert len(t)==receipt["rows"]==7813715 and t["SUPPORTED"].sum()==receipt["supported"]==7749237
        assert receipt["posterior_draws"]==256
        base=(t["CAP"]==1)&(t["RA"]>=130)&(t["RA"]<150)&(t["Z"]>=.1)&(t["Z"]<.25)
        pick=base&(t["DEC"]>=-9)&(t["DEC"]< -8)
        rows=t[pick]; ids=rows["TARGETID"]; ok=rows["SUPPORTED"]
        assert fingerprint(ids)==read(ROOT/"docs/figures/paper_ii/manifest.json")["figures"]["6"]["details"]["id_sha256"]
        point=hp.ang2pix(256,rows["RA"],rows["DEC"],lonlat=True)
        centre=grid_pixels(cartesian_points(rows["RA"],rows["DEC"],rows["Z"])[:,:3],READY["caps"][1]["grid"])
        assert np.array_equal(mask[centre],ok)
        zz=np.arange(.1,.250001,.001)
        strips=[t[base&(t["DEC"]>=lo)&(t["DEC"]<lo+1)]["Z"] for lo in (-10,-9,-8)]
        zh=np.array([np.histogram(z,zz)[0] for z in strips])
        # Highest raw-redshift bin in original strip, independent of posterior.
        j=int(zh[1].argmax())
        feature=(rows["Z"]>=zz[j])&(rows["Z"]<zz[j+1])
        feat=dict(z_bounds=zz[j:j+2],counts=zh[:,j],unique_z=[len(np.unique(z[(z>=zz[j])&(z<zz[j+1])])) for z in strips],
                  ra_bins=hist(rows["RA"][feature]),z_examples=rows["Z"][feature][:10])
        order=np.argsort(ids)
        choices=[]
        for tc,cc in [(True,False),(False,True),(False,False),(True,True)]:
            ix=order[(mask[point]==tc)[order]&(ok==cc)[order]]
            choices.extend(ix[:5])
        choices=list(dict.fromkeys(choices+list(order[:12])))[:20]
        trace=[(int(ids[i]),float(rows["RA"][i]),float(rows["DEC"][i]),float(rows["Z"][i]),"NGC",int(point[i]),int(centre[i]),int(mask[point[i]]),int(ok[i])) for i in choices]
        quality=hist(rows["RA"]); supported=hist(rows["RA"][ok])
        cross=[[int(((mask[point]==i)&(ok==j)).sum()) for j in (False,True)] for i in (False,True)]
        qmap=(ids.copy(),rows["Z"].copy())
    parent=np.zeros(20,int); allparent=parent.copy(); checked=[]
    with fits.open(FULL,memmap=True) as h:
        t=h[1].data
        for l in range(0,len(t),200000):
            r=t[l:l+200000]
            sky=(r["RA"]>=130)&(r["RA"]<150)&(r["DEC"]>=-9)&(r["DEC"]< -8)&((r["BGS_TARGET"]&2)!=0)
            g=r[sky]
            cap=cartesian_cap(g["RA"],g["DEC"])
            g=g[cap]; allparent+=hist(g["RA"])
            z=g["Z_not4clus"]; g=g[(z>=.1)&(z<.25)]
            parent+=hist(g["RA"])
            good=(g["ZWARN"]==0)&(np.char.strip(g["SPECTYPE"].astype("U"))=="GALAXY")&(g["DELTACHI2"]>=25)
            checked.extend(zip(g["TARGETID"][good],g["Z_not4clus"][good]))
    checked.sort()
    ix=np.argsort(qmap[0])
    np.testing.assert_array_equal(np.array([k for k,v in checked]),qmap[0][ix])
    np.testing.assert_array_equal(np.array([v for k,v in checked]),qmap[1][ix])
    with (OUT/"old_slice_rows.csv").open("w") as f:
        w=csv.writer(f); w.writerow(["TARGETID","RA","DEC","Z_not4clus","cap","target_pixel","centre_pixel","target_supported","posterior_reported"]);w.writerows(trace)
    with (OUT/"old_slice_ra.csv").open("w") as f:
        w=csv.writer(f);w.writerow(["ra_lo","ra_hi","randoms","occupied_pixel_centres","parent_all_z","parent_with_z","quality","supported"]);w.writerows(zip(edges[:-1],edges[1:],nr,rand,allparent,parent,quality,supported))
    np.savez(CACHE/"old.npz",ra=rows["RA"],z=rows["Z"],ok=ok,edges=edges,nr=nr,parent=parent,quality=quality,supported=supported,zh=zh,zz=zz)
    jsonout(OUT/"old_slice.json",dict(original_sha256=fingerprint(ids),parent=FULL,angular=OBS/"ANGULAR.npz",cross_target_by_centre_false_true=cross,
            counts=[parent.sum(),quality.sum(),supported.sum()],feature=feat,src=SRC/"lowz_full_inputs.py",rand_ra="sum of NGC random counts by pixel centre; target and quality counts by exact coordinates",grid=READY["caps"][1]["grid"]))


def cartesian_cap(ra,dec):
    from workflows.abacus_tweb.p10_build_phase_index import ICRS_TO_GAL
    lon,lat=np.deg2rad(ra),np.deg2rad(dec)
    return np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))@ICRS_TO_GAL[2]>0


def development():
    from workflows.sbi.p12_train_base_response_fmpe import theta_to_eigenvalues
    tau,mu,sd=estimator()
    results={}
    for ph in ("ph006","ph012","ph013"):
        root=BASE/ph
        fields=read(root/"p3_fields/field_manifest.json")
        meta=read(root/"p12a_lowz_geometry_response/GEOMETRY_RESPONSE_COMPLETE.json")
        ang=Path(fields["angular_support"]["source"])
        assert digest(ang)==meta["angular_map_sha256"]
        with np.load(ang) as f: angular=dict(f)
        with np.load(DEV/f"{ph}_rows.npz") as f: idx,par=f["idx"],f["p"]
        pts=np.load(root/"p1_canonical/points.npy",mmap_mode="r")[par]
        archived=np.load(root/"p12a_lowz_geometry_response/support_by_parent.npy",mmap_mode="r")[par].astype(bool)
        target=np.zeros(len(par),bool); center=target.copy()
        for c,name in enumerate(("SGC","NGC")):
            k=pts[:,3]==c; mask=mask_for(angular,c); xyz=pts[k,:3]
            target[k]=mask[pixels(xyz)]
            center[k]=mask[grid_pixels(xyz,fields["components"][name]["grid"])]
        # Include the radial component of the actual centre policy for the low-z tail.
        from workflows.sbi.p12a_parent_response import sample_centres
        geom=read(root/"p12a_lowz_geometry_response/GEOMETRY.json")
        for c,name in enumerate(("SGC","NGC")):
            k=pts[:,3]==c
            _,center[k]=sample_centres(pts[k],fields["components"][name],mask_for(angular,c),np.zeros(len(mask)),geom)
        assert np.array_equal(center,archived)
        with np.load(TABLE) as f:
            truth=f["truth_eigenvalues"][idx]; w=f["natural_weight"][idx]
            np.testing.assert_array_equal(f["parent_node_id"][idx],par)
        pm=np.empty_like(truth);seen=np.zeros(len(par),bool)
        order=np.argsort(idx)
        for path in sorted((DEV/"draws").glob("adopted_fold_rank*.npz")):
            with np.load(path) as f:
                rows=f["idx"]; keep=np.isin(rows,idx); pos=order[np.searchsorted(idx[order],rows[keep])]
                a=f["samples"][keep]
            m=a.mean(1,keepdims=True)
            pm[pos]=theta_to_eigenvalues((m+tau*(a-m))*sd+mu).mean(1);seen[pos]=True
        assert seen.all()
        groups={}
        for t in (False,True):
            for c in (False,True):
                k=(target==t)&(center==c)
                groups[f"target{int(t)}_centre{int(c)}"]=dict(n=int(k.sum()),parent_sha=fingerprint(par[k]),
                    mean_bias=np.average(pm[k]-truth[k],axis=0,weights=w[k]).tolist() if k.any() else None,
                    mae=np.average(abs(pm[k]-truth[k]),axis=0,weights=w[k]).tolist() if k.any() else None)
        results[ph]=dict(groups=groups,inputs=[str(ang),str(root/"p3_fields/field_manifest.json"),str(DEV/f"{ph}_rows.npz")])
    jsonout(OUT/"development_edges.json",dict(metric="mean posterior minus truth and mean absolute error per eigenvalue",split_type="locked development, adopted fold, natural weights",phase_set=list(results),z_range="[0.01,0.55)",artifact_id=str(DEV/"draws/adopted_fold_rank*.npz"),phases=results))
