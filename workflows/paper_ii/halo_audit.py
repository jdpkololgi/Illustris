"""Source receipts, transfer limits and numeric QA."""
from halo_summary import *
from concurrent.futures import ThreadPoolExecutor
def audit():
    a=pd.read_pickle(H/'loa.pkl')
    assert a.TARGETID.is_unique
    old=pd.read_pickle(W/'rows.pkl').query('A>=0')
    np.testing.assert_allclose(a[a.original][['d','q']],old[['d','q']],atol=1e-8)
    tr=readcsv('loa_trace.csv')
    np.testing.assert_allclose(tr.M,tr.r-tr.dm-tr.kr+.8*(tr.Z-.1),atol=1e-10)
    assert len(tr)>=10
    print('Loa',len(a),a.multi.value_counts(),a.loc[~a.good,['TARGETID','Z','err']])
    rows=[];matches=[];errs=[]
    for ph in ['Loa']+phases:
        b=a if ph=='Loa' else get(ph)
        if ph!='Loa':
            test=readcsv(ph+'_hosts.csv')
            assert test.source.nunique()==b.sat.sum()
            assert test.loc[test.cmass.notna(),'match'].all()
            matches.append(dict(phase=ph,rows=len(b),satellites=int(b.sat.sum()),no_central=test.cmass.isna().sum(),
                host_keys=b.host.nunique(),unresolved=(b.RES==0).sum(),ambiguous=(b.multi!=1).sum(),
                max_mag_error=max(abs(b.M-b.recovered)),mass_min_resolved=b.mass[b.RES==1].min(),mass_max_unresolved=b.mass[b.RES==0].max()))
            for sat,g in b.groupby('sat'):
                errs.append(dict(phase=ph,sat=sat,n=len(g),**{k:np.average(g[k],weights=g.w) for k in ['ed','eq']},
                                 **{k+'rms':np.sqrt(np.average(g[k]**2,weights=g.w)) for k in ['ed','eq']}))
        # Approximate safe faint envelope over all tabulated rest colours at the bin endpoints and centre.
        for iz,g in b.groupby(np.floor((b.Z-.01)/.02)):
            zl=.01+.02*iz;zh=zl+.02
            z,c=np.meshgrid(np.linspace(zl,zh,9),np.linspace(.13,1.07,101))
            limit=absolute(19.5,z.ravel(),c.ravel()).min()
            use=g.selected if ph=='Loa' else g.R_MAG_APP<19.5
            rows.append(dict(phase=ph,zlo=zl,zhi=zh,catalogue=len(g),numeric_cut=use.sum(),M_safe=limit,brighter=((g.M<=limit)&use).sum(),
                             M50=g.M[use].median(),M95=g.M[use].quantile(.95)))
    pd.DataFrame(rows).to_csv(P/'selection.csv',index=False)
    pd.DataFrame(matches).to_csv(P/'matches.csv',index=False)
    pd.DataFrame(errs).to_csv(P/'errors_by_type.csv',index=False)
    print(pd.DataFrame(errs))
    v=readcsv('mock_posterior.csv')
    for k in ['mass','sat']:
        p=v.pivot(index='j',columns='level',values=k)
        print(k,p[2][0]-p[0][0],se((p[2]-p[0]).values))
    # Preserve compact evidence of the actual paired row sets.
    for ph in phases+['dev']:
        g=get(ph) if ph!='dev' else pd.concat([get(p) for p in phases[:3]],ignore_index=True)
        b=paired(g,width)
        with open(P/(ph+'_paired.sha256'),'w') as f:
            f.write(hashlib.sha256(b[['TARGETID','source','prediction_key']].values.astype('<i8').tobytes()).hexdigest())
    j=read(JOIN.with_name('JOIN.json'))
    inputs=[JOIN,JOIN.with_name('JOIN.json'),L/'LOA_TWEB_POSTERIORS.h5',TABLE,CFG,CK,W/'rows.pkl',W/'pairs.npy',
            GW/'workflows/p12a_vac/photometry_recipe_fingerprint.py',*sorted((KDIR/'source').glob('k_corr*dat')),
            *sorted(DEV.glob('ph???_rows.npz')),*sorted((DEV/'draws').glob('adopted_fold_rank*.npz')),
            S/'ph018.npz',S/'ph019.npz']
    for ph in phases:
        u=read(P/(ph+'_join.json'))
        inputs.extend([Path(u['raw']),Path(u['source'])])
    with ThreadPoolExecutor(6) as pool:h=dict(zip(map(str,inputs),pool.map(digest,inputs)))
    assert h[str(JOIN)]==j['joined_sha256']
    assert h[str(L/'LOA_TWEB_POSTERIORS.h5')]==read(W/'review/inputs.json')['sha256'][str(L/'LOA_TWEB_POSTERIORS.h5')]
    (P/'sources.json').write_text(json.dumps(dict(sha256=h,cigale=j['source'],cigale_archive_hash=j['source_sha256'],
        loa=read(L/'manifest.json')),indent=2))
if __name__=='__main__':
    compute();audit()
