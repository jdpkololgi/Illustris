"""Select geometry independently of environments and replay a production patch."""
from types import SimpleNamespace
from unittest.mock import patch
import sys

import hashlib
from pathlib import Path

import healpy as hp
import numpy as np
from astropy.io import fits

from revision_data import B, CACHE, CFG, INPUT, OBS, OUT, READY, ROOT, SRC, VAC, cartesian_points, digest, jsonout, mask_for, pixels, read


def footprint():
    with np.load(OBS/"ANGULAR.npz") as f: a=dict(f)
    sky=[]
    for c in range(2):
        pix=np.flatnonzero(mask_for(a,c))
        # Coarsen for the locator artwork only.
        ang=hp.pix2ang(256,pix)
        small=np.unique(hp.ang2pix(64,*ang))
        sky.append(hp.pix2ang(64,small,lonlat=True))
    np.savez(CACHE/"locator.npz",sgc=sky[0],ngc=sky[1])
    return a


def opening():
    a=footprint(); mask=mask_for(a,1)
    # Largest fully occupied circular angular neighbourhood on a fixed grid.
    candidates=[]
    for ra in range(145,196,10):
        for dec in range(15,46,5):
            vec=hp.ang2vec(ra,dec,lonlat=True)
            disc=hp.query_disc(256,vec,np.deg2rad(13))
            candidates.append((mask[disc].mean(),-ra,-dec))
    fraction,mra,mdec=max(candidates);ra,dec=-mra,-mdec
    lon,lat=np.deg2rad([ra,dec])
    axis=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    east=np.array([-np.sin(lon),np.cos(lon),0])
    north=np.cross(axis,east)
    # Verify a single supported angular component across the actual rectangular field.
    from scipy.ndimage import label
    u,v=np.meshgrid(np.linspace(-90,90,151),np.linspace(-10,10,41))
    rays=550*axis+u[...,None]*east+v[...,None]*north
    mask_grid=mask[pixels(rays.reshape(-1,3))].reshape(u.shape)
    components=label(mask_grid)[1]
    with fits.open(VAC/read(VAC/"FULL_VAC_COMPLETE.json")["catalogue"],memmap=True) as h:
        t=h[1].data
        sel=(t["CAP"]==1)&(abs(t["RA"]-ra)<24)&(abs(t["DEC"]-dec)<12)&(t["Z"]>.10)&(t["Z"]<.22)
        ix=np.flatnonzero(sel)
        xyz=cartesian_points(t["RA"][ix],t["DEC"][ix],t["Z"][ix])[:,:3]
        x,y,z=xyz@east,xyz@axis,xyz@north
        keep=(abs(x)<90)&(y>=550)&(y<750)&(abs(z)<10)
        ix=ix[keep]
        np.savez(CACHE/"opening.npz",east=x[keep],los=y[keep],north=z[keep],ids=t["TARGETID"][ix],
                 q=t["Q50"][ix],ok=t["SUPPORTED"][ix],ra=t["RA"][ix],dec=t["DEC"][ix])
    jsonout(OUT/"opening_selection.json",dict(ra=ra,dec=dec,axis=axis,east=east,north=north,
        fraction_13deg=float(fraction),components=components,rectangular_ray_coverage=mask_grid.mean(),
        selection="maximise fraction of NGC random-supported nside256 pixels within 13 degrees among fixed RA 145:195 step 10, Dec 15:45 step 5; smallest RA,Dec wins ties. No posterior or target density in choice.",
        radial_mpc=[550,750],east_mpc=[-90,90],trial_thickness_mpc=[10,20],candidate_n=len(ix)))


def fold_bindings():
    cfg=read(CFG)
    result={}
    for name,(ck_hash,sel_hash,summary_hash) in cfg["fold_bindings"].items():
        summary=B/f"oof_campaign_20261125/summaries/{name}/OOF_SUMMARY_COMPLETE.json"
        assert digest(summary)==summary_hash
        fold=read(summary);ck=Path(fold["checkpoint"])
        assert digest(ck)==ck_hash and fold["terminal_epochs"]==4
        completion=ck.parent/"ARM_A_TRAINING_COMPLETE.json"
        assert digest(completion)==fold["completion_sha256"]
        root=Path(fold["contract_root"])/"transforms/field"
        sel=root/"selection_manifest.json";transform=root/"field_transform.json"
        assert digest(sel)==sel_hash and digest(transform)==read(completion)["field_transform_sha256"]
        tr=read(transform);norm=tr["normalization"]["channels"]["counts"]
        assert tr["selection_manifest_sha256"]==sel_hash and norm["policy"]=="zscore"
        result[name]=dict(checkpoint=str(ck),checkpoint_sha256=ck_hash,selection_sha256=sel_hash,field_transform_sha256=digest(transform),
                          normalization=norm,epsilon=read(sel)["contrast_epsilon"])
    assert len(result)==20 and {r["epsilon"] for r in result.values()}=={.001}
    jsonout(OUT/"deployed_folds.json",result)


def input_patch():
    import torch
    torch.use_deterministic_algorithms(True)
    fold_bindings()
    sys.path.insert(0,str(SRC))
    import loa_v2_model as prod
    import loa_lowz_pilot as production
    c=1; cap=READY["caps"][c];g=cap["grid"];org=np.array(g["origin_mpc"]);cell=g["cell_mpc"]
    dpath=INPUT/"NGC_rows.npz"; fp=INPUT/"NGC_field.npy"
    assert digest(dpath)==cap["rows_sha256"] and digest(fp)==cap["field_sha256"]
    with np.load(dpath) as f: d=dict(f)
    field=np.load(fp,mmap_mode="r")
    pitch=64/.6766
    ci=np.floor(((d["frac"][d["starts"]]+.5)*cell)/pitch).astype(int)
    lookup={tuple(idx):k for k,idx in enumerate(ci)}
    anchor=cartesian_points([145],[-3],[.17])[0,:3]
    centres=org+(ci+.5)*pitch
    for k in np.argsort(np.linalg.norm(centres-anchor,axis=1)):
        nbr=lookup.get(tuple(ci[k]+[1,0,0]))
        if nbr is None: continue
        i=d["starts"][k];j=d["starts"][k+1] if k+1<len(ci) else len(d["ids"])
        good=np.flatnonzero(d["support"][i:j])+i
        if not len(good): continue
        idx=good[np.argmin(np.linalg.norm(org+(d["frac"][good]+.5)*cell-centres[k],axis=1))]
        z=int(np.floor(d["frac"][idx,2]+.5))
        ll,hh=d["lo"][k],d["hi"][k]
        binary=field[2,ll[0]:hh[0],ll[1]:hh[1],z]
        if .15<binary.mean()<.85: break
    else: raise ValueError("No mixed-footprint core")
    def bounds(k):
        align=production.unet_impl.ALIGNMENT_VOXELS
        return np.maximum(0,(d["lo"][k]-48)//align*align),np.minimum(g["shape"],(d["hi"][k]+48+align-1)//align*align)
    lo,hi=bounds(k); nlo,nhi=bounds(nbr); slices=tuple(slice(x,y) for x,y in zip(lo,hi))
    raw=field[(slice(None),)+slices]
    fi=int(d["fold"][k]);fold=prod.folds[fi]
    # Device placement is the only adaptation of the archived production encoder call.
    with patch.object(torch.nn.Module,"cuda",lambda self,*args,**kwargs:self):
        state,model,sel=prod.encoder(fi)
    patch_data=SimpleNamespace(values=prod.channels(raw,sel,c),channel_names=production.unet_impl.CHANNELS,
        authoritative_frac_index_local=d["frac"][[idx]]-lo)
    x,pt=production.unet_impl.model_inputs(patch_data,state["normalization"],"cpu")
    captured=[]
    hook=model.unet.register_forward_pre_hook(lambda _,args: captured.append(args[0][0,:,:, :,z-lo[2]].detach().numpy().copy()))
    with torch.inference_mode():
        pred=production.increments_to_eigenvalues(production.unscale_increments(model.head(model.sample_latent(x,pt)).numpy(),state["scaler"]))[0]
    hook.remove()
    vals=captured[0]; plane=raw[:,:,:,z-lo[2]]
    norm=state["normalization"]["channels"]["counts"]
    eps=sel["contrast_epsilon"]; bins=plane[6].astype(int)
    valid=(plane[2]>0)&np.asarray(sel["selection"]["valid"][c])[bins]
    np.testing.assert_array_equal(vals[0],(np.log1p(np.maximum(plane[0],0))-np.float32(norm["mean"]))/np.float32(max(norm["std"],1e-6)))
    np.testing.assert_array_equal(vals[1],np.clip(np.expm1(np.clip(patch_data.values[2,:,:,z-lo[2]],-20,4)),-1,20))
    from workflows.sbi.p12a_cic_response_basis import expected_counts
    expected=expected_counts(plane[3:6],bins,np.asarray(sel["selection"]["density"][c],float),np.asarray(sel["selection"]["valid"][c],bool))
    independent=np.zeros_like(expected)
    independent[valid]=np.log((plane[0][valid]+eps)/(expected[valid]+eps))
    np.testing.assert_allclose(vals[1],np.clip(np.expm1(np.clip(independent.astype("f4"),-20,4)),-1,20),rtol=1e-6,atol=1e-6)
    np.testing.assert_array_equal(vals[2],plane[1]);assert np.all(vals[1][~valid]==0)
    with fits.open(VAC/read(VAC/"FULL_VAC_COMPLETE.json")["catalogue"],memmap=True) as h:
        t=h[1].data;r=t[np.flatnonzero(t["TARGETID"]==d["ids"][idx])[0]]
        assert r["CORE_ID"]==d["core_id"][k] and r["FOLD_IDX"]==fi
        np.testing.assert_allclose(pred,r["BASE"],rtol=3e-4,atol=3e-5)
    xyz=org+(d["frac"][idx]+.5)*cell
    nearby=np.all((ci>=ci[k]-[3,3,0])&(ci<=ci[k]+[3,3,0]),axis=1)
    np.savez(CACHE/"tensor.npz",vals=vals,valid=valid,near=org+ci[nearby]*pitch)
    ck,selection_hash,completion=read(CFG)["fold_bindings"][fold]
    summary=read(B/f"oof_campaign_20261125/summaries/{fold}/OOF_SUMMARY_COMPLETE.json")
    jsonout(OUT/"encoder_manifest.json",dict(fold=fold,checkpoint=summary["checkpoint"],checkpoint_sha256=ck,selection_sha256=selection_hash,
        terminal_summary_sha256=completion,normalization=norm,epsilon=eps,core=int(d["core_id"][k]),neighbour=int(d["core_id"][nbr]),
        query=int(d["ids"][idx]),ra=d["ra"][idx],dec=d["dec"][idx],z=d["z"][idx],xyz=xyz,core_lower=org+ci[k]*pitch,neighbour_lower=org+ci[nbr]*pitch,
        pitch_mpc=pitch,cell_mpc=cell,alignment=production.unet_impl.ALIGNMENT_VOXELS,halo_cells=48,grid=g,
        voxel_start=d["lo"][k],voxel_stop=d["hi"][k],patch_lo=lo,patch_hi=hi,neighbour_patch_lo=nlo,neighbour_patch_hi=nhi,
        plane_z_mpc=(org[2]+(z+np.array([0,1]))*cell),fraction_binary_in_core=binary.mean(),
        channel_order=["standardised log1p CIC counts","clipped count contrast","apodized exposure"],
        tensor_sha256=hashlib.sha256(vals.copy(order="C").tobytes()).hexdigest(),replay_prediction=pred,catalogue_prediction=r["BASE"],
        field_sha256=cap["field_sha256"],production_code={str(p):digest(p) for p in [SRC/"lowz_full_vac.py",SRC/"loa_v2_model.py",ROOT/"workflows/abacus_tweb/p8_train_unet_patch.py",ROOT/"workflows/abacus_tweb/p6_field_patch_utils.py"]}))
