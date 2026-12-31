"""DR1 groups x Loa CG15: no shear in training, group-blocked predictions."""
from assembly_hosts import D,P,H,compute,pd,np,fitsio
from halo_null import cell,width,thirds,balance
from scipy.spatial.distance import cdist
from halo_inputs import grid,dl
from hashlib import sha256
import json
src='/global/cfs/cdirs/desi/vac/dr1/bgs-groups/v1.0/bgs-groups-dr1-v1.0.fits'

def prepare():
    a=pd.read_pickle(H/'loa.pkl').query('selected')
    tab=pd.read_csv(P/'common_cells.csv').query('strict').reset_index(drop=True)
    a['k']=pd.Index(tab.key).get_indexer(cell(a,width))
    a=a[a.k>=0][['TARGETID','RA','DEC','Z','Y','M','d','q','sky','k','cap','m15']]
    assert len(a)==4232088 and a.TARGETID.is_unique
    cols='TARGETID RA DEC Z M_HALO IS_SAT IGRP Z_ASSIGNED_FLAG P_SAT N_SAT'.split()
    t=fitsio.read(src,columns=cols)
    g=pd.DataFrame({k:t[k].astype(t[k].dtype.newbyteorder('=')) for k in cols})
    print(g.dtypes,g.Z_ASSIGNED_FLAG.value_counts().head(),g.IS_SAT.value_counts(),flush=True)
    cen=g[~g.IS_SAT].set_index('IGRP')
    assert cen.index.is_unique
    g=g[g.Z_ASSIGNED_FLAG==0]
    assert g.TARGETID.is_unique
    a=a.merge(g,how='inner',on='TARGETID',suffixes=('','_dr1'),validate='1:1')
    sep=np.hypot((a.RA-a.RA_dr1)*np.cos(np.deg2rad(a.DEC)),a.DEC-a.DEC_dr1)*3600
    dz=abs(a.Z-a.Z_dr1)/(1+a.Z)
    print('matched',len(a),'sep',sep.quantile([.5,.999,1]),'dz',dz.quantile([.5,.999,1]),flush=True)
    a=a[(sep<1)&(dz<.001)&(a.M_HALO>0)&np.isfinite(a.M_HALO)].copy()
    host=cen.reindex(a.IGRP)
    assert host.TARGETID.notna().all()
    ra,dec,ra0,dec0=map(np.deg2rad,[a.RA.values,a.DEC.values,host.RA.values,host.DEC.values])
    chord=2*np.sqrt(np.sin((dec-dec0)/2)**2+np.cos(dec)*np.cos(dec0)*np.sin((ra-ra0)/2)**2)
    rp=chord*np.interp(host.Z.values,grid,dl)/(1+host.Z.values)
    a['r']=rp/(3*a.M_HALO/(4*np.pi*200*2.77537e11*.3152))**(1/3)
    a['logh']=np.log10(a.M_HALO)
    a['cen_spec']=host.Z_ASSIGNED_FLAG.values==0
    a['region']=a.groupby('IGRP').sky.transform('first')
    a['sat']=a.IS_SAT.astype(int)
    print('accepted',len(a),a.groupby('sat').r.describe(),flush=True)
    a.groupby(['sat','cap']).head(5).to_csv(D/'group_trace.csv',index=False)
    a.to_pickle(D/'groups.pkl')

if __name__=='__main__':
    compute()
    prepare()
