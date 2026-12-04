"""Observation-only high-z view freeze and independent native ph006 host coordinate gate."""
import os
from pathlib import Path
import json
import h5py
import fitsio
import healpy as hp
import numpy as np
from scipy.spatial import cKDTree
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
from workflows.sbi import e2e_coupled_coordinates as coord
from workflows.sbi.cfm_sampling_views_v1 import digest
from workflows.abacus_tweb.p3br_build_random_response import galactic_cap

c=coord.c
read=lambda p: json.loads(p.read_text())
root=Path(os.environ['SCRATCH'])/'abacus'
phase='ph006'
caps=('SGC','NGC')
edges=np.arange(45,56)/100


def bins(ra,dec,z,domain):
    cap=galactic_cap(ra,dec).astype(int)
    pix=hp.ang2pix(256,ra,dec,lonlat=True)
    keep=(domain[pix]>=0)&(domain[pix]//2==cap)&(z>=edges[0])&(z<edges[-1])
    return keep,cap,np.searchsorted(edges,z,side='right')-1


def run():
    c.require_compute()
    out=root/('cfm_jade_highz_'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=False)
    stage=c.REPO/'docs/figures/jade_ph006_da2_20261130/stage_counts.json'
    evidence=read(stage)
    common=root/'astra_nz_62294727/common_domain.npy'; domain=np.load(common)
    assert digest(domain)==evidence['mask_sha256']
    campaign=root/'e2e_field_v3'
    angrec=campaign/'coupled_20phase_20261027_v1/observations/ph006/angular/ANGULAR_COMPLETE.json'
    ar=read(angrec)['outputs'][0]; assert c.sha256(ar['path'])==ar['sha256']
    with np.load(ar['path']) as f:
        active=(domain>=0)&f['support'].astype(bool)&(domain//2==f['domain']//2)
        response=f['angular_response'].copy()
    domain=np.where(active,domain,-1); assert active.any()
    sel=campaign/'cfm_lowz_selection_20261029_v1/point_selection_candidates_v1/full.json'
    sr=read(sel);assert sr['fit_phases']==list(c.TRAIN) and sr['omitted_phase'] is None
    loa=campaign/'lowz_loa_preparation_61911547/OBSERVED.fits'
    cols=['RA','DEC','Z']
    a=fitsio.read(loa,columns=cols)
    keep,cap,j=bins(*(a[k] for k in cols),domain)
    l=np.bincount((cap*10+j)[keep],minlength=20).reshape(2,10)
    del a
    jade=root/'jade_ph006_62302024/mock6/BGS_BRIGHT_full_HPmapcut.dat.h5'
    indices=[];cats=[];ids=[];js=[]
    with h5py.File(jade) as f:
        t=f['LSS']
        for off in range(0,len(t['RA']),400000):
            sl=slice(off,off+400000)
            use,k,b=bins(*(t[col][sl] for col in cols),domain)
            use&=((t['BGS_TARGET'][sl]&2)!=0)&(t['ZWARN'][sl]==0)&t['LOCATION_ASSIGNED'][sl].astype(bool)
            indices.extend(np.flatnonzero(use)+off);cats.extend(k[use]);js.extend(b[use]);ids.extend(t['TARGETID'][sl][use])
        idx,cap,j,tid=map(np.asarray,(indices,cats,js,ids))
        assert len(np.unique(tid))==len(tid)
        n=np.bincount(cap*10+j,minlength=20).reshape(2,10)
        se=np.asarray(sr['bin_edges']); ind=np.flatnonzero((se[:-1]>=.45)&(se[:-1]<.55))
        assert len(ind)==20 and np.asarray(sr['valid'])[:,ind].all()
        vol=np.diff(coord.radius_mpc_h(se)**3)/3
        target=np.array([np.sum(response[active&(domain//2==k)],dtype=float)*hp.nside2pixarea(256)*
                         (np.array(sr['density'])[k,ind]*vol[ind]).reshape(10,2).sum(1) for k in range(2)])
        target=np.rint(target).astype(int)
        # Second equal-N shape: scale Loa shape down to training total using largest remainders.
        shape=l*(target.sum(1)/l.sum(1))[:,None]
        eq=np.floor(shape).astype(int)
        for k in range(2):
            rem=target[k].sum()-eq[k].sum()
            eq[k,np.argsort(-(shape[k]-eq[k]),kind='stable')[:rem]]+=1
        assert np.array_equal(eq.sum(1),target.sum(1)) and np.all(np.any(eq!=target,axis=1))
        quotas=np.stack((l,target,eq)); feasible=bool(np.all(quotas<=n)&np.all(n>0))
        info=dict(edges=edges.tolist(),caps=caps,n=n.tolist(),profiles=['Loa','training','Loa_shape_training_total'],
                  quotas=quotas.tolist(),probabilities=(quotas/n).tolist(),mask_sha256=digest(domain),
                  training_selection=c.file_record(sel,content_hash=True),angular=ar,common_mask=c.file_record(common,content_hash=True),
                  parent=c.file_record(jade,content_hash=True),loa=c.file_record(loa,content_hash=True),supply_pass=feasible,
                  context='membership applies only inside [0.45,0.55); all arms must use identical parent context outside')
        if feasible:
            bits=np.zeros((3,len(tid)),np.uint8)
            for s,seed in enumerate((27183,27184,27185)):
                for k in range(2):
                    for b in range(10):
                        ii=np.flatnonzero((cap==k)&(j==b)); ii=ii[np.argsort(tid[ii])]
                        order=np.random.default_rng(np.random.SeedSequence([seed,k,b])).permutation(ii)
                        for v,q in enumerate(quotas[:,k,b]):bits[s,order[:q]]|=1<<v
            path=out/'VIEWS.npz'
            np.savez(path,parent_rows=idx,targetid=tid,cap=cap,bin=j,bits=bits,common_query=tid[np.all(bits==7,axis=0)],domain=domain)
            info.update(seeds=[27183,27184,27185],view_payload=c.file_record(path,content_hash=True))
        c.atomic_json(out/'PROFILE_CHECK.json',info)
        print('high-z assigned supply gate:',feasible,flush=True)
        # Sample resolved centrals in each cap without selecting on position agreement.
        rc=(t['RES'][:][idx]!=0)&(t['CEN'][:][idx]!=0)&(t['BOX_INDEX'][:][idx]>=0)
        rng=np.random.default_rng(27183); rr=np.sort(np.concatenate([rng.choice(idx[rc&(cap==k)],128,replace=False) for k in range(2)]))
        data={name:t[name][rr] for name in ('TARGETID','FILE_NUM','HALO_ID','RA','DEC','TRUEZ','x_box','y_box','z_box')}
    # Check actual high-z score locations, not a region-centre redshift proxy.
    geom=coord.ROOT/'geometry/ph006/GEOMETRY_COMPLETE.json'
    pairsets={}
    for row in read(geom)['pairs']:
        tr=coord.ROOT/'targets/ph006'/(row['pair_id']+'.json')
        src=read(tr)['outputs'][0]; assert c.sha256(src['path'])==src['sha256']
        grid=row['grid']; start=np.array(row['center'])-16; dx=grid['cell_mpc_h']
        native=coord.ROOT/'observations/ph006'/(row['cap']+'_COMPLETE.json')
        labels=np.indices((32,16,16)).reshape(3,-1).T
        xyz=np.array(grid['origin_mpc_h'])+(start+2*labels+1)*dx
        rad=np.linalg.norm(xyz,axis=1);z=coord.redshift(rad);pix=hp.vec2pix(256,*xyz.T)
        from workflows.sbi.e2e_coupled_condition_products import padded_extract
        with h5py.File(read(native)['outputs'][0]['path']) as f:
            support=padded_extract(f['support_random'],start,(64,32,32)).reshape(32,2,16,2,16,2).sum((1,3,5)).ravel()>0
        m=(z>=.45)&(z<.55)&support&(domain[pix]>=0)&(domain[pix]//2==caps.index(row['cap']))
        if m.any():
            cells=np.flatnonzero(m);np.save(out/(row['pair_id']+'.npy'),cells)
            pairsets[row['pair_id']]=dict(n=int(m.sum()),cell_hash=digest(cells),truth=src)
    c.atomic_json(out/'CELLS.json',dict(pairs=pairsets,geometry=c.file_record(geom,content_hash=True)))
    # Phase-independent mapping fixed by the CFM Cartesian authority. No fitted translation/rotation.
    sky=coord.sky_mpc_h(data['RA'],data['DEC'],data['TRUEZ']); box=(sky-1000+1000)%2000
    native_box=np.column_stack([data[k] for k in ('x_box','y_box','z_box')])
    residual=np.full(len(rr),np.inf); control=residual.copy(); byid=residual.copy()
    # Native L2 centres in the catalogue's declared slab; a non-match fails closed.
    for slab in np.unique(data['FILE_NUM']):
        i=np.flatnonzero(data['FILE_NUM']==slab)
        path=c.paths(phase)['snapshot_root']/'halo_info'/f'halo_info_{slab:03d}.asdf'
        if not path.exists():continue
        cat=CompaSOHaloCatalog(path,fields=['id','x_L2com'],cleaned=False,subsamples=False,convert_units=True,verbose=False)
        assert cat.header['SimName']=='AbacusSummit_base_c000_ph006' and abs(float(cat.header['Redshift'])-.2)<.001
        pos=(np.asarray(cat.halos['x_L2com'],dtype=float)+1000)%2000
        tree=cKDTree(pos,boxsize=2000)
        residual[i]=tree.query(box[i])[0]; control[i]=tree.query((box[i]+137)%2000)[0]
        hid=np.asarray(cat.halos['id']);order=np.argsort(hid); j=np.searchsorted(hid[order],data['HALO_ID'][i]).clip(0,len(hid)-1)
        ok=hid[order[j]]==data['HALO_ID'][i]; byid[i[ok]]=np.linalg.norm((box[i[ok]]-pos[order[j[ok]]]+1000)%2000-1000,axis=1)
    def summary(x):
        v=x[np.isfinite(x)]
        return dict(n=len(v),p95=float(np.quantile(v,.95)) if len(v) else None,maximum=float(v.max()) if len(v) else None)
    np.savez(out/'CENTRAL_TRACE.npz',**data,sky=sky,native_box=native_box,nearest=residual,id_distance=byid,displaced=control)
    align=bool(np.isfinite(byid).all() and np.quantile(byid,.95)<.001 and byid.max()<.01 and np.median(control)>1)
    c.atomic_json(out/'PREPARATION.json',dict(phase=phase,views_feasible=feasible,paired_regions=pairsets,
        direct_id=summary(byid),nearest=summary(residual),displaced=summary(control),native_frame_pass=align,
        ready_for_inference=bool(align and feasible and all(any(cap in k for k in pairsets) for cap in caps)),
        note='No inference. Do not use nearest-only matches to override failed native identity.'))


if __name__=='__main__':run()
