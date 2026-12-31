"""Group-blocked, six-fold tests on the Loa x BGS group overlap."""
from assembly_groups import D,H,P,pd,np,compute,balance,thirds,sha256
from multiprocessing import get_context

def estimate(task):
    arm,j=task
    keep=frame.region.values!=j-1
    if arm=='spec':keep &= frame.cen_spec.values
    if arm=='rich':keep &= frame.cen_spec.values & (frame.N_SAT.values>=2)
    a=frame.loc[keep]
    c=a.k.values
    n=np.bincount(c,minlength=len(tab))
    l=3*(np.arange(len(a))-(n.cumsum()-n)[c])//n[c]
    wt=balance(c,l,np.ones(len(a)),20,tab.target.values)
    contrast=wt*(l-1)/wt[l==0].sum()
    assert abs(contrast.sum())<1e-9
    y=a.Y.values
    f=a.region.values%6
    sat=a.sat.values
    out=dict(arm=arm,j=j,n=int((wt>0).sum()),support=wt.sum()/3/tab.target.sum(),
             observed=contrast@y,sat=contrast@sat,psat=contrast@a.P_SAT.values,
             logh=contrast@a.logh.values,stellar=contrast@a.m15.values)
    # Hierarchical rates with fixed pseudo-counts, fitted only on the other folds.
    # Do not use the inferred density, shear, DR1 quiescence or colour.
    pred=None
    for k in ['mz','type','mass','radius','orbit']:
        v=a[k].values
        def train(x):
            parts=np.bincount(6*v+f,x,minlength=(v.max()+1)*6).reshape(-1,6)
            return parts.sum(1)[v]-parts[v,f]
        num=train(y)
        den=train(None)
        if pred is None:
            pred=(num+.5)/(den+1)
        else:
            tmp=(num+20*pred)/(den+20)
            pred=np.where(sat,tmp,pred) if k in ['radius','orbit'] else tmp
        out[k]=contrast@pred
        out['res_'+k]=out['observed']-out[k]
        out['brier_'+k]=np.average((pred-y)**2,weights=wt)
    out['radial_change']=out['radius']-out['mass']
    out['velocity_change']=out['orbit']-out['radius']
    out['orbit_change']=out['orbit']-out['mass']
    # Within satellite-only strata at common luminosity,z,d,assigned mass,
    # retain original third labels; also measure the radial quenching gradient.
    use=sat==1
    code=a.km.values[use]
    for test,lev in [('shear',l[use]),('outward',np.digitize(a.r.values[use],[.2,.5]))]:
        v=balance(code,lev,np.ones(len(code)),15)
        sign=v*(lev-1)/v[lev==0].sum()
        out[test+'_n']=int((v>0).sum())
        out[test+'_qfrac']=sign@y[use]
        out[test+'_rp']=sign@a.r.values[use]
    return out

def main():
    global frame,tab
    frame=pd.read_pickle(D/'groups.pkl').sort_values(['k','q'])
    tab=pd.read_csv(P/'common_cells.csv').query('strict').reset_index(drop=True)
    def code(names):return frame.groupby(names).ngroup().values
    frame['hbin']=np.floor(frame.logh/.4)
    frame['rbin']=np.digitize(frame.r,[.2,.5])
    frame['mbin']=np.floor((frame.M+40)*2)
    frame['zbin']=np.floor((frame.Z-.01)/.04)
    frame['mz']=code(['mbin','zbin'])
    frame['type']=code(['mz','sat'])
    frame['mass']=code(['type','hbin'])
    frame['radius']=code(['mass','rbin'])
    # Projected phase space is an orbital proxy, NOT an infall clock.
    from assembly_groups import src,fitsio
    t=fitsio.read(src,columns=['IGRP','IS_SAT','Z'])
    m=~t['IS_SAT']
    host_z=pd.Series(t['Z'][m].astype(float),index=t['IGRP'][m].astype(int)).loc[frame.IGRP].values
    speed=299792.458*abs(frame.Z_dr1.values-host_z)/(1+host_z)
    r200=(3*frame.M_HALO/(4*np.pi*200*2.77537e11*.3152))**(1/3)
    v200=np.sqrt(4.30091e-9*frame.M_HALO*(1+host_z)/r200)
    frame['vbin']=np.digitize(speed/v200,[.5,1])
    frame['orbit']=code(['radius','vbin'])
    frame['km']=code(['k','hbin'])
    assert frame.region.between(0,47).all()
    ids=frame[frame.cen_spec].TARGETID.to_numpy(dtype='<i8')
    print('spec IDs sorted by cell and q',sha256(ids.tobytes()).hexdigest())
    with get_context('fork').Pool(12) as pool:
        df=pd.DataFrame(pool.map(estimate,[(a,j) for a in ['spec','all','rich'] for j in range(49)],chunksize=1))
    df.to_csv(D/'groups_jk.csv',index=False)
    stats=df[df.j==0].set_index('arm').drop(columns='j').join(
        (df[df.j>0].groupby('arm').std(ddof=0)*np.sqrt(47)).drop(columns='j').add_suffix('_se'))
    print(stats.T.to_string())
    stats.to_csv(D/'groups_summary.csv')
if __name__=='__main__':
    compute()
    main()
