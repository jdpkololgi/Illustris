"""Loa quenching: original replay, matched labels and independent reselection."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from efficiency_data import SCR, VAC, JOIN, OUT, compute, read, digest, reproduce
from efficiency import calculate
from efficiency_check import check

DEST = SCR / "paper2_quenching_robustness_202612"
NAMES = ["void", "sheet", "filament", "knot"]
FIELDS = NAMES + ["excess", "efficiency"]


def replay():
    compute()
    folder = DEST / "baseline"
    reproduce(folder)
    calculate(folder)
    check(folder)
    for name in ("measurements.csv", "reproduction.csv", "jackknife.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(folder/name), pd.read_csv(OUT/name),
                                      rtol=0, atol=1e-12)
    old = read(OUT/"checks.json")
    for key, value in read(folder/"checks.json").items():
        assert value == old[key], key
    assert read(VAC/"FULL_VAC_COMPLETE.json")["class_order"] == ["void","wall","filament","cluster"]


def regions(ra, dec):
    lab = np.zeros(len(ra), int)
    db = np.quantile(dec, np.linspace(0,1,7))
    for j in range(6):
        sel = (dec >= db[j]) & (dec <= db[j+1])
        rb = np.quantile(ra[sel], np.linspace(0,1,9))
        lab[sel] = j*8 + np.clip(np.searchsorted(rb, ra[sel], side="right")-1,0,7)
    return lab


def stats(m, p, q, lab, lo, hi):
    edges = np.round(np.arange(lo,hi+1e-9,.05),3)
    k = len(edges)-1
    ix = lab*k + np.digitize(m,edges)-1
    def h(w):
        return np.bincount(ix, weights=w, minlength=48*k).reshape(48,k)
    mat = np.stack([h(None)] + [h(v) for a in p.T for v in (a,a*q,a*a,a*a*(~q))])
    total = mat.sum(1,keepdims=True)
    ar = np.concatenate((total,total-mat),axis=1)
    n = ar[0]
    w,y,w2,sf2 = ar[1:].reshape(4,4,49,k).transpose(1,0,2,3)
    keep = (n>=50)&(w>0).all(0)
    N = (n*keep).sum(1)
    f = np.divide(n*keep,w,out=np.zeros_like(w,dtype=float),where=w>0)
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = (f*y).sum(2)/N
        neff = N**2 / (f*f*w2).sum(2)
        sf = ((w-y)*f).sum(2)**2/(f*f*sf2).sum(2)
        d = frac[3]-frac[0]
        eff = np.divide(d,1-frac[0],out=np.full_like(d,np.nan),where=frac[0]<1)
    return np.vstack([frac,d,eff]).T, neff[:,0], sf[0,0], N, keep


def se(a):
    return np.std(a[1:],axis=0)*np.sqrt(47)


def load():
    compute()
    with fits.open(JOIN,memmap=True) as h:
        t=h[1].data
        cols="TARGETID RA DEC Z SUPPORTED P_WEB FLUX_R EBV CIGALE_SOURCE_ROW".split()
        cols += [x+"_CG_"+s for s in ("15","5") for x in ("MASS","SFR")]
        a={k:np.array(t[k],dtype='i8' if k in ('TARGETID','CIGALE_SOURCE_ROW') else 'f8') for k in cols}
    r=22.5-2.5*np.log10(a['FLUX_R'].clip(1e-9))-2.165*a['EBV']
    z=a['Z']
    for s in ('15','5'):
        m=np.log10(a['MASS_CG_'+s].clip(1))
        ss=np.log10(a['SFR_CG_'+s].clip(1e-5))-m
        ok=(a['SUPPORTED']>0)&np.isfinite(a['P_WEB']).all(1)&(ss>-14)&(ss<-7)&np.isfinite(r)&(m>6)
        a['m'+s],a['ss'+s],a['ok'+s]=m,ss,ok
        lim=[]
        for j in range(1,55):
            b=ok&(z>=j/100)&(z<(j+1)/100)
            faint=b&(r>=np.quantile(r[b],.8))
            lim.append(np.quantile(m[faint]+.4*(r[faint]-19.5),.95))
        a['lim'+s]=np.array(lim)
    return a

def main():
    replay()
    a=load()
    z,p=a['Z'],a['P_WEB']
    ra,dec=a['RA'],a['DEC']
    union=a['ok15']|a['ok5']
    sky=np.full(len(z),-1)
    sky[union]=regions(ra[union],dec[union])
    original=pd.read_csv(OUT/'measurements.csv')
    coverage=pd.read_csv(OUT/'coverage.csv')
    rows=[]; deletes=[]; paired=[]; changes=[]; support=[]
    def record(key,arm,idx,m,q,local,prob=None):
        vals={}
        for method,lab in [('fixed',sky[idx]),('original',local)]:
            if lab is None: continue
            x,ne,sf,n,mask=stats(m[idx],p[idx] if prob is None else prob,q[idx],lab,key['lo'],key['hi'])
            vals[method]=x
            tag=dict(**key,arm=arm,regions=method)
            err=se(x)
            rows.append(dict(**tag,n=len(idx),used=n[0],sf_neff=sf,
                mask=''.join(map(str,mask[0].astype(int))),
                changed=int(np.any(mask[1:]!=mask[0],axis=1).sum()),
                unstable=not np.isfinite(x).all() or sf<50 or np.max(x[:,0])>.95 or err[-1]>.10,
                **dict(zip(FIELDS,x[0])),**dict(zip([k+'_se' for k in FIELDS],err)),
                **dict(zip([k+'_neff' for k in NAMES],ne))))
            deletes.extend(dict(**tag,region=i,**dict(zip(FIELDS,u))) for i,u in enumerate(x[1:]))
        return vals
    def difference(key,arm,x):
        paired.append(dict(**key,contrast=arm,**dict(zip(FIELDS,x[0])),
                           **dict(zip([k+'_se' for k in FIELDS],se(x)))))
    for r in coverage.itertuples():
        if r.panel=='h': continue
        key=dict(z=r.z,lo=r.mass_lo,hi=r.mass_hi)
        ix=np.flatnonzero((z>=r.z_lo)&(z<r.z_hi))
        result={}
        for s,arm in [('15','A'),('5','C')]:
            m=a['m'+s]; q=a['ss'+s]<-11
            limit=max(a['lim'+s][round(100*r.z_lo)-1:round(100*r.z_hi)-1])
            idx=ix[a['ok'+s][ix]&(m[ix]>=r.mass_lo)&(m[ix]<r.mass_hi)]
            eligible=limit<=r.mass_lo and len(idx)>=1500
            support.append(dict(**key,arm=arm,limit=limit,n=len(idx),eligible=eligible))
            if arm=='A': assert eligible==r.eligible
            if not eligible: continue
            lab=regions(ra[idx],dec[idx])
            result[arm]=record(key,arm,idx,m,q,lab)
            if arm=='C': continue
            old=original[(original.panel==r.panel)&(original.z==r.z)].iloc[0]
            v=result['A']['original']
            if rows[-1]['mask']==str(old['mask']).zfill(len(rows[-1]['mask'])):
                np.testing.assert_allclose(v[0,[0,3,4,5]],old[['void','knot','excess','efficiency']].astype(float),atol=1e-12)
            valid=a['ok5'][idx]; j=idx[valid]
            for name,qq in [('paired15',q),('B',a['ss5']<-11)]:
                result[name]=record(key,name,j,m,qq,lab[valid])
            for method in result['B']:
                difference(key,'B-paired15_'+method,result['B'][method]-result['paired15'][method])
            u=q[j]; v=a['ss5'][j]<-11
            delta=dict(**key,n=len(j),lost=len(idx)-len(j),flip=np.mean(u!=v),only15=np.mean(u&~v),only5=np.mean(~u&v))
            for k,d in [('mass',a['m5'][j]-m[j]),('ssfr',a['ss5'][j]-a['ss15'][j]),
                        ('sfr',np.log10(a['SFR_CG_5'][j]/a['SFR_CG_15'][j]))]:
                delta.update(zip([k+str(i) for i in (16,50,84)],np.percentile(d,[16,50,84])))
            changes.append(delta)
            # Fine bins are formed below across eligible parent boundaries.
        if 'A' in result and 'C' in result:
            difference(key,'C-A_reselected',result['C']['fixed']-result['A']['fixed'])
    m=a['m15']; q=a['ss15']<-11
    for centre, bins in coverage[(coverage.panel!='h')&coverage.eligible].groupby('z'):
        ix=np.flatnonzero(a['ok15']&(z>=bins.z_lo.iloc[0])&(z<bins.z_hi.iloc[0]))
        for l in range(90,120):
            lo,hi=l/10,(l+1)/10
            span=sum(max(0,min(hi,r.mass_hi)-max(lo,r.mass_lo)) for r in bins.itertuples())
            if not np.isclose(span,.1): continue
            sub=ix[(m[ix]>=lo)&(m[ix]<hi)]
            if len(sub)>=1500: record(dict(z=centre,lo=lo,hi=hi),'fine',sub,m,q,None)
    for name,data in [('estimates',rows),('deletions',deletes),('paired',paired),('changes',changes),('support',support)]:
        pd.DataFrame(data).to_csv(DEST/(name+'.csv'),index=False)


if __name__=='__main__':
    main()
