"""Verify native host links by centre and mass, not by raw CutSky HALO_INDEX."""
from halo_demo import P,H,SCR,phases,get,compute,read
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import fitsio
from multiprocessing import get_context
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'abacus_tweb'))
from galaxy_position_mapping import reconstruct_native, periodic_delta
D=SCR/'paper2_assembly_20261231'
ROOT=Path('/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit')

def centres(ph):
    a=get(ph)
    pos=reconstruct_native(a.RA,a.DEC,a.Z_COSMO)
    a[['cx','cy','cz']]=pos
    a['radius']=np.nan
    a['centre']=a.source
    sat=a.sat==1
    a.loc[sat,['cx','cy','cz','centre']]=np.nan
    hosts=pd.read_csv(P/(ph+'_hosts.csv')).dropna(subset=['central'])
    src=read(P/(ph+'_join.json'))['raw']
    ix=pd.Index(a.source).get_indexer(hosts.source)
    assert ix.min()>=0 and sat.values[ix].all()
    with fitsio.FITS(src) as f:
        raw=f[1].read(rows=hosts.central.to_numpy(dtype='i8'))
    for name in ['HALO_MASS','RES','FILE_NUM','HALO_INDEX']:
        np.testing.assert_array_equal(raw[name],a[name].values[ix])
    assert (raw['CEN']==1).all()
    x=reconstruct_native(raw['RA'],raw['DEC'],raw['Z_COSMO'])
    dr=np.linalg.norm(periodic_delta(pos[ix],x),axis=1)
    # R200m proxy in comoving Mpc/h
    r=(3*1.e10*a.HALO_MASS.values[ix]/(4*np.pi*200*2.77537e11*.3152))**(1/3)
    z=pd.DataFrame(dict(row=ix,centre=hosts.central.values,cx=x[:,0],cy=x[:,1],cz=x[:,2],radius=dr/r))
    z=z.sort_values('radius').drop_duplicates('row').set_index('row')
    z=z[z.radius<2]
    a.loc[z.index,z.columns]=z
    print(ph,'satellites',sat.sum(),'matched',len(z),z.radius.quantile([.1,.5,.9,.999]).to_dict(),flush=True)
    return a

def link(task):
    import asdf
    from abacusnbody.data import compaso_halo_catalog
    ph,s=task
    name='AbacusSummit_base_c000_'+ph
    rows=table[(table.phase==ph)&(table.FILE_NUM==s)&(table.RES==1)&table.cx.notna()]
    loc=rows[['cx','cy','cz']].values
    hp=ROOT/name/f'halos/z0.200/halo_info/halo_info_{s:03d}.asdf'
    cp=ROOT/'cleaning'/name/f'z0.200/cleaned_halo_info/cleaned_halo_info_{s:03d}.asdf'
    with asdf.open(cp,lazy_load=True) as f, asdf.open(hp,lazy_load=True) as raw:
        head=f['header']
        z=np.array(head['TimeSliceRedshiftsPrev'])
        assert head['SimName']==name and np.all(np.diff(z)>0)
        n=np.asarray(f['data']['N_total'])
        pos=np.asarray(raw['data']['x_L2com'])
        assert len(n)==len(pos)
        # Prefilter by possible particle counts; independently require position.
        want=rows.HALO_MASS.values*1.e10/head['ParticleMassHMsun']
        sel=np.flatnonzero(np.isin(n,np.rint(want).astype(n.dtype),kind='table'))
        tree=cKDTree((pos[sel].astype(float)*2000)%2000,boxsize=2000)
        dist,idx=tree.query(loc%2000,k=2)
        at=sel[idx[:,0]]
        good=(dist[:,0]<.005)&(dist[:,1]>=.005)&(abs(n[at]/want-1)<1.e-5)
        out=rows.loc[good,['phase','source','centre','TARGETID','RA','DEC','Z_COSMO','sat','mass','FILE_NUM']].copy()
        at=at[good]
        out['index']=at
        out['dist']=dist[good,0]
        out['N']=n[at]
        if len(at):
            history=np.asarray(f['data']['N_mainprog'])[at].astype(float)
            for v in [.5,.8]:
                j=np.nonzero(np.isclose(z,v))[0].item()
                out['f'+str(int(v*10))]=history[:,j]/n[at]
        print(ph,s,len(rows),len(out),flush=True)
        return out

def main():
    global table
    D.mkdir(exist_ok=True)
    if 'resume' in sys.argv:
        table=pd.read_pickle(D/'centres.pkl')
    else:
        table=pd.concat([centres(ph) for ph in phases[:3]],ignore_index=True)
        table.to_pickle(D/'centres.pkl')
    work=[(ph,s) for ph in phases[:3] for s in range(34)]
    if 'probe' in sys.argv:
        print(link(('ph006',32)).head(10).to_string(index=False))
        return
    with get_context('fork').Pool(8) as pool:
        out=pd.concat(pool.map(link,work,chunksize=1))
    assert not out.duplicated(['phase','source']).any()
    out.to_csv(D/'links.csv',index=False)
    print(out.groupby(['phase','sat'])[['f5','f8']].describe().to_string())
if __name__=='__main__':
    compute()
    main()
