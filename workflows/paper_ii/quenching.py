"""Recover the pooled jackknife omitted from the saved GraphWeb JSON.

Replay the 6-by-8 angular partition, 0.05-dex matching and cell population
cuts from loa_v2_ssfr_env_v2.py. Check the implementation on every saved
fixed-mass estimate and error, then check each pooled estimate.
"""
import numpy as np
from astropy.io import fits
from prepare import SCR, VAC, compute, read, digest

JOIN = SCR/"graphweb_desi/outputs/loa_v2_cigale_62261394/join/DESI_LOA_P12A_CIGALE_JOIN.fits"


def matched(weight, quenched, counts):
    fraction = quenched/np.where(weight>0,weight,np.nan)
    contrast = fraction[1]-fraction[0]
    good = (counts>=50) & np.isfinite(contrast)
    return np.average(contrast[good],weights=counts[good])


def estimate(ra, dec, mass, prob, quenched, edges):
    regions = np.zeros(len(mass),dtype=int)
    bounds = np.quantile(dec,np.linspace(0,1,7))
    for j,(lo,hi) in enumerate(zip(bounds,bounds[1:])):
        mask = (dec>=lo) & (dec<=hi)
        rb = np.quantile(ra[mask],np.linspace(0,1,9))
        regions[mask]=8*j+np.clip(np.searchsorted(rb,ra[mask],side="right")-1,0,7)
    nm=len(edges)-1
    cells=regions*nm+np.clip(np.digitize(mass,edges)-1,0,nm-1)
    def hist(weights=None):
        return np.bincount(cells,weights=weights,minlength=48*nm).reshape(48,nm)
    w=np.stack([hist(p) for p in prob.T])
    q=np.stack([hist(p*quenched) for p in prob.T])
    n=hist()
    wt,qt,nt=w.sum(1),q.sum(1),n.sum(0)
    draws=np.array([matched(wt-w[:,i],qt-q[:,i],nt-n[i]) for i in range(48)])
    err=np.sqrt(47/48*np.sum((draws-draws.mean())**2))
    return 100*matched(wt,qt,nt),100*err


def pooled_errors(saved):
    compute()
    receipt=read(JOIN.with_name("JOIN.json"))
    assert digest(JOIN)==receipt["joined_sha256"]
    assert receipt["vac_sha256"]==read(VAC/"FULL_VAC_COMPLETE.json")["sha256"]
    with fits.open(JOIN,memmap=True) as h:
        t=h[1].data
        z=t["Z"].astype("f8")
        mass=np.log10(np.clip(t["MASS_CG_15"].astype("f8"),1,None))
        ssfr=np.log10(np.clip(t["SFR_CG_15"].astype("f8"),1e-5,None))-mass
        mag=22.5-2.5*np.log10(np.clip(t["FLUX_R"].astype("f8"),1e-9,None))-2.165*t["EBV"].astype("f8")
        p=t["P_WEB"].astype("f8")
        ok=t["SUPPORTED"].astype(bool)&np.isfinite(p).all(1)&(ssfr>-14)&(ssfr<-7)&np.isfinite(mag)&(mass>6)
        ra=t["TARGET_RA" if "TARGET_RA" in t.names else "RA"].astype("f8")
        dec=t["TARGET_DEC" if "TARGET_DEC" in t.names else "DEC"].astype("f8")
    def point(lo,hi,edges):
        keep=ok&(z>=lo)&(z<hi)&(mass>=edges[0])&(mass<edges[-1])
        return estimate(ra[keep],dec[keep],mass[keep],p[keep][:,[0,3]],ssfr[keep]<saved["qcut"],edges)
    for key,series in saved["slices"].items():
        low,high=map(float,key.split("-"))
        edges=np.round(np.arange(low,high+1e-9,.05),3)
        for center,value,err in zip(*(series["Knot"][k] for k in ("z","pp","err"))):
            np.testing.assert_allclose(point(round(center-.01,3),round(center+.01,3),edges),[value,err],atol=1e-8)
    result=[]
    for key,v in saved["raw_vs_matched"].items():
        lo,hi=map(float,key.split("-"))
        edges=np.round(np.arange(np.ceil(v["limit"]*20)/20,12.0001,.05),3)
        value,err=point(lo,hi,edges)
        np.testing.assert_allclose(value,v["matched_pp"],atol=1e-8)
        result.append(float(err))
    return result
