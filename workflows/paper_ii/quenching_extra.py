"""Descriptive within-cell diagnostics and support of class comparisons."""
from quenching_robustness import *
from quenching_diagnostics import cache

def more():
    compute()
    f=pd.read_pickle(cache)
    f['flip']=f.group>=2
    code=np.floor(f.m*20)*100+np.floor(f.z*100)
    # Matched deviations relative to each cell; not a fitted mechanism.
    for k in ['SHAPE_R','fibre','FLUX_SCALE','SNR_MED','FAGN_CG_15','AV_CG_15']:
        f[k+'_resid']=f[k]-f.groupby(code)[k].transform('median')
    f.groupby(['bin','MORPHTYPE']).agg(count=('flip','size'),flip=('flip','mean')).to_csv(DEST/'morphology.csv')
    f.groupby(['bin','group'])[[k for k in f if k.endswith('_resid')]].median().to_csv(DEST/'residuals.csv')
    rows=[]
    for b,g in f.groupby('bin'):
        for k in NAMES:
            reg=g.region.to_numpy()
            w=g[k].to_numpy()
            n=np.bincount(reg,weights=w,minlength=48)
            for label in range(4):
                y=np.bincount(reg,weights=w*(g.group.values==label),minlength=48)
                vals=np.r_[y.sum()/n.sum(),(y.sum()-y)/(n.sum()-n)]
                rows.append(dict(bin=b,environment=k,group=label,fraction=vals[0],se=se(vals),neff=w.sum()**2/(w@w)))
    pd.DataFrame(rows).to_csv(DEST/'group_errors.csv',index=False)
    t=pd.read_csv(DEST/'environment.csv')
    t['unstable']=(t.sf_neff<50)|(t.efficiency_se>.10)|(t.void>.95)|~np.isfinite(t.efficiency_se)
    t['small']=t[[k+'_neff' for k in NAMES]].min(axis=1).fillna(0)<50
    t.to_csv(DEST/'environment_flags.csv',index=False)
    complete=t[~t.small & t.excess_se.notna()].groupby(['lo','z']).filter(lambda u:len(u)==4)
    complete.groupby('arm').excess.agg(['min','max','median','count',lambda x:(x>0).sum()]).rename(columns={'<lambda_0>':'positive'}).to_csv(DEST/'well_populated.csv')
    print(t.groupby('arm')[['unstable','small']].sum())
    ref=pd.read_csv(DEST/'estimates.csv')
    for k in NAMES:
        a=ref[ref.arm.isin(['A','fine'])]
        print(k,(a[k]+a[k+'_se']).max(),(a[k]-a[k+'_se']).min())
    print('valid bins',t.groupby('arm').excess_se.count())

if __name__=='__main__':more()

def spectral_precision():
    f=pd.read_pickle(SCR/('quench_sub_63951238.pkl' if 'subset' in sys.argv else 'quench_fast_63951238.pkl'))
    # Quality sensitivity only: uncertainty <0.2 on Dn; positive finite IVAR for EW.
    rows=[]
    good=(f.DN4000_IVAR>25)&np.isfinite(f.DN4000_IVAR)&np.isfinite(f.DN4000)
    ew=(f.HALPHA_EW_IVAR>0)&np.isfinite(f.HALPHA_EW_IVAR)&np.isfinite(f.HALPHA_EW)
    f['dn']=f.DN4000.where(good)
    f['ew']=f.HALPHA_EW.where(ew)
    f['cell']=(np.floor(f.m*20)*100+np.floor(f.z*100)).astype(int)
    f['ur']=f.ABSMAG01_SDSS_U-f.ABSMAG01_SDSS_R
    f['sn']=f.HALPHA_FLUX*np.sqrt(f.HALPHA_FLUX_IVAR.where(np.isfinite(f.HALPHA_FLUX_IVAR)&(f.HALPHA_FLUX_IVAR>0)))
    for k in ['dn','ew','ur','sn']:
        t=f.loc[f[k].notna()&(f.group!=3),['cell','group','region',k]].copy()
        # Within-cell medians, standardised to the CG15-only mass/redshift mix.
        u=t.groupby(['cell','group'])[k].agg(['size','median'])
        med=u['median'].unstack()
        n=u['size'].unstack().fillna(0)
        take=n.min(1)>=20
        for g in range(3):
            rows.append(dict(feature=k,group=g,all_valid=len(t[t.group==g]),raw_median=t.loc[t.group==g,k].median(),
                          matched_n=n.loc[take,g].sum(),cells=take.sum(),mean_cell_median=np.average(med.loc[take,g],weights=n.loc[take,2])))
    pd.DataFrame(rows).to_csv(DEST/'spectral_precision.csv',index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
if __name__=='__main__' and 'precision' in sys.argv:
    spectral_precision()
