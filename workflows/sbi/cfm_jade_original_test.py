"""ph006 regional stress test; original EMA only. One frozen thinning seed, three profiles.

Outside the intervention the Jade tracers and nominal training response remain fixed:
this is a conditional stress test, not a fitted Jade selection or full-cap reconstruction.
"""
import itertools, os, time, multiprocessing as mp
from pathlib import Path
import h5py, healpy as hp, numpy as np, torch
from scipy.spatial import cKDTree
from workflows.sbi.cfm_thinning_cpu_pilot import L,Tile,RetainedCounts,pool,lowz,exterior
from workflows.sbi.cfm_jade_highz_prepare import caps,edges
from workflows.sbi.cfm_sampling_views_v1 import digest
from workflows.sbi.cfm_cic_quadrature import project
from workflows.abacus_tweb.p3a_build_canonical_fields import GridSpec
from workflows.abacus_tweb.p3br_build_random_response import angular_boundary_distance
from workflows.sbi.prepare_cfm_lowz_local_condition_canary import density_at

root=Path(os.environ['SCRATCH'])/'abacus'
prep=root/'cfm_jade_highz_62609128'
out=root/('cfm_jade_test_'+os.environ.get('SLURM_JOB_ID','UNALLOCATED'))
P=L.products
geomkeys=('support_random','angular_response','exposure_apodized_random','distance_to_support_boundary')
def as_sl(a,b):return tuple(map(slice,a,b))
G={}


def tile(task):
    a,b=map(np.asarray,task); grid,cap,ang,plan,sel,scale,spec,bound,changed,rawpath=G['setup']
    dx=spec.cell_mpc; shape=np.array(grid['shape']); phys=np.minimum(shape,b)-a
    if 'h' not in G:G['h']=h5py.File(rawpath)
    raw=G['h']; s=as_sl(a,a+phys); shape3=tuple(b-a)
    geo,z=lowz.response_chunk(spec,s,ang,cap,plan,boundary=bound)
    old=raw['expected_counts_random'][s]
    # Use archived CIC masses only if every contributing source point has identical
    # angular membership and identical radial multiplier. Otherwise reproject.
    ori=np.asarray(grid['origin_mpc_h'])+dx*a
    ctr=ori+dx*phys/2; r=np.linalg.norm(ctr); rad=dx*np.linalg.norm(phys/2+1)
    safe=(changed is None or (r>rad and changed.query(ctr/r)[0]>2*rad/r+2*hp.max_pixrad(256)))
    re=L.coord.radius_mpc_h(edges)
    noedge=not np.any((re>=r-rad)&(re<=r+rad))
    k=np.searchsorted(re,r)-1
    def padded(v):
        res=np.zeros(shape3,dtype='f4');res[as_sl(np.zeros(3,int),phys)]=v;return res
    vals={key:padded(geo[key]) for key in geomkeys}
    expect=[]; nb=[]
    for v in range(3):
        den,valid=density_at(z,sel[v],cap);nb.append(padded(den))
        if not old.any():e=np.zeros_like(old)
        elif safe and (noedge or v==1):e=old*(scale[v,k] if 0<=k<10 else 1.)
        else:e=project(ori,phys,dx,ang,cap,plan,sel[v])
        expect.append(padded(e))
    return a,b,vals,expect,nb,padded(valid & (geo['support_random']>0))


def prepare(row,cap,xyz,bits,ang,old_ang,profile,regions):
    g=row['grid'];mid=np.array(row['center'])+[16,0,0];shape=np.array(g['shape']);dx=g['cell_mpc_h']
    start=np.maximum(0,mid-224);end=np.minimum((shape+3)//4*4,mid+224)
    ls=np.maximum(0,mid-[96,64,64]); le=np.minimum(end,mid+[96,64,64])
    # local arrays and wide masses are accumulated on the same lattice
    static={k:np.zeros(le-ls,'f4') for k in geomkeys}
    widegeo={k:np.zeros((end-start)//4,'f4') for k in P.AVERAGED if k!='ntilde_h3_mpc3'}
    store=[{k:np.zeros(le-ls,'f4') for k in ('expected_counts_random','ntilde_h3_mpc3','valid')} for _ in range(3)]
    wstore=[{k:np.zeros((end-start)//4,'f4') for k in ('expected_counts_random','ntilde_h3_mpc3')} for _ in range(3)]
    get=lambda kind,suffix:L.checked(L.read(L.coord.ROOT/kind/'ph006'/suffix))
    rawpath=get('observations',cap+'_COMPLETE.json'); widepath=get('conditions',cap+'_FACTOR4.json')
    plan,_,_=lowz.load_plan(); sr=L.read(Path(profile['training_selection']['path'])); k=caps.index(cap)
    q=np.array(profile['quotas'])[:,k,:]; scale=q/q[1]; scale[1]=1
    se=(np.array(sr['bin_edges'])[:-1]+np.array(sr['bin_edges'])[1:])*.5
    sels=[]
    for factors in scale:
        ss=dict(sr); n=np.array(sr['density']);idx=np.searchsorted(edges,se)-1
        use=(idx>=0)&(idx<10);n[k,use]*=factors[idx[use]];ss['density']=n.tolist();sels.append(ss)
    mask=ang['support']&(ang['domain']//2==k)
    removed=old_ang['support'].astype(bool)&(old_ang['domain']//2==k)&~mask
    changed=cKDTree(np.array(hp.pix2vec(256,np.flatnonzero(removed))).T) if removed.any() else None
    spec=GridSpec(tuple(g['origin_mpc_h']),tuple(shape),dx,0.)
    G['setup']=(g,cap,ang,plan,sels,scale,spec,angular_boundary_distance(mask),changed,rawpath)
    tasks=[(a,np.minimum(np.array(a)+32,end)) for a in itertools.product(*(range(i,j,32) for i,j in zip(start,end)))]
    with mp.get_context('fork').Pool(16) as workers:
        for a,b,vals,expect,nb,valid in workers.imap_unordered(tile,tasks,chunksize=2):
            sw=as_sl((a-start)//4,(b-start)//4)
            for key in widegeo:widegeo[key][sw]=pool(vals[key],4)/64
            lo=np.maximum(ls,a);hi=np.minimum(le,b);inside=(hi>lo).all()
            if inside:
                cut=as_sl(lo-a,hi-a); dst=as_sl(lo-ls,hi-ls)
                for key in static:static[key][dst]=vals[key][cut]
            for v in range(3):
                for key,value in [('expected_counts_random',expect[v]),('ntilde_h3_mpc3',nb[v])]:
                    wstore[v][key][sw]=pool(value,4)/(64 if key=='ntilde_h3_mpc3' else 1)
                    if inside:store[v][key][dst]=value[cut]
                if inside:store[v]['valid'][dst]=valid[cut]
    chart=L.p.views.load_chart(L.NORM);cache=[]
    with h5py.File(rawpath) as raw,h5py.File(widepath) as wide:
        for v in range(3):
            n=dict(raw); w=dict(wide)
            cnt=P.padded_extract(RetainedCounts(g,xyz[(bits&(1<<v))!=0]),start,end-start)
            cc=cnt[as_sl(ls-start,le-start)];loc=store[v];wc=wstore[v]
            for key,value in dict(**static,counts=cc,expected_counts_random=loc['expected_counts_random'],ntilde_h3_mpc3=loc['ntilde_h3_mpc3'],
                    log_count_ratio_random=np.where(loc['valid'],np.log((cc+.001)/(loc['expected_counts_random']+.001)),0)).items():
                n[key]=Tile(value,ls,shape)
            cw=pool(cnt,4).astype('f4')
            for key,value in dict(**widegeo,**wc,counts=cw,log_count_ratio_random=np.log((cw+.5)/(wc['expected_counts_random']+.5))).items():
                w[key]=Tile(value,start//4,(shape+3)//4)
            small=P.extract_pair(row,n,w);obs=L.p.views.observation_view(small,'ph006',(0,0,0),chart)
            x=L.wd.build_lowz_fine_observations(g,mid,n)
            p=out/(row['pair_id']+f'_view{v}.npz')
            joint=L.p.views.scale_channels(x,chart['joint']);sup=x[P.LOCAL_CHANNELS.index('support_random')]
            np.testing.assert_allclose(joint[(slice(None),*L.wd.OLD_CROP)],obs['joint'],rtol=0,atol=1e-5)
            np.savez(p,joint=joint,core=obs['joint'],wide=obs['wide'],offset=obs['joint_center_from_wide_mpc_h'],support=sup)
            cache.append(p)
    return cache


def init_models():
    chart=L.p.views.load_chart(L.NORM)
    models=[L.p.CoupledBackbone('coarse','wide',base=24,levels=3),L.m.fine.t.FineModel('unet','x')]
    for model,name,h in zip(models,['lowz_coarse_velocity_seed17_v1','lowz_unet_endpoint_20261118_seed17'],
            ['b79083d1df2a4129dc9511d1aa7a9d29ededa61d6b139656f66086520f75e6dd','90a6f257c013160c330f75a7e2effbfa441ac39b025b241dd2f50907c96259c7']):
        p=L.c.ROOT.parent/name/'LATEST.pt'; assert L.c.sha256(p)==h
        model.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['ema']);model.eval()
    return chart,models


@torch.inference_mode()
def score_region(row,cache,cells,chart,models,draws=32,first=None):
    cap=row['cap'];mid=np.array(row['center'])+[16,0,0]
    cg=L.Geometry.make([mid],'coarse');fg=L.canvas.geometry([mid])
    origin=np.array(row['grid']['origin_mpc_h'])+np.array(fg.origin)*6.766;sl=L.cuts(row,origin)
    shape=tuple(s.stop-s.start for s in sl);offset=tuple(32+s.start for s in sl)
    prior=exterior.SpatialPrior(tuple(n+64 for n in fg.shape),L.read(L.prior/'PRIOR.json'),workers=8)
    kernels=L.tidal.kernel(prior.shape,shape,offset=offset)
    binding=L.read(L.coord.ROOT/'targets/ph006'/(row['pair_id']+'.json'))
    tr=L.read_target(L.checked(binding),'ph006',row['pair_id'])
    truth=np.concatenate([L.owned_core_arrays(tr['rho_joint']).reshape(*shape,1),L.tidal.eigensystem(tr['fullbox_tensor_cores']).reshape(*shape,3)],axis=-1).reshape(-1,4)[cells]
    ten=lambda a:torch.as_tensor(a,dtype=torch.float32)[None]
    views=[]
    for p in cache:
        with np.load(p) as f:views.append((ten(f['joint']),L.p.FieldCondition(ten(f['core']),ten(f['wide']),ten(f['offset']),'wide'),f['support']))
    assert (views[0][2][sl].ravel()[cells]>0).all()
    collected=[[] for _ in views]
    if first is not None:
        with np.load(first) as f:
            np.testing.assert_array_equal(f['cells'],cells)
            np.testing.assert_array_equal(f['truth'],truth)
            pred=f['pred']
            assert pred.shape==(len(views),*truth.shape) and np.isfinite(pred).all()
            for xx,p in zip(collected,pred):xx.append(p)
        os.link(first,out/first.name)
    for draw in range(int(first is not None),draws):
        def noise(g,stage):
            seed=int(L.c.digest(['ph006_cap_draw_v1',cap,stage,draw])[:15],16)
            return torch.randn((1,1,*g.shape),generator=torch.Generator().manual_seed(seed))
        cn,fn=noise(cg,'coarse'),noise(fg,'fine')
        for v,(joint,cond,sup) in enumerate(views):
            def mark(stage):
                print(row['pair_id'],draw,v,stage,time.monotonic(),flush=True)
            mark('start coarse')
            z,_=L.coarse_run(models[0],'coarse',[cond],cn.clone(),cg,64)
            mark('end coarse / start fine')
            fc=L.m.fine_models.Condition(joint,cond.wide,z[cg.crop(0)],'sampled')
            u,_=L.canvas.integrate(models[1],[fc],fn.clone(),fg,64)
            mark('end fine / start decode')
            a=np.array(fg.origin)//4-cg.origin;b=a+np.array(fg.shape)//4;cs=chart['coarse_logrho']
            mass=(z[(...,*map(slice,a,b))].double()*cs['std'][0]+cs['mean'][0]).exp()
            rho=L.m.decode_density(mass,u.double()*chart['fine_residual']['std'][0])
            assert ((L.block_mean(rho)/mass-1).abs().max()<1e-10) and rho.min()>0
            rho=rho[0,0].numpy()
            seed=int(L.c.digest(['spatial-exterior-cap-v1','ph006',cap,draw])[:15],16)
            mark('start exterior and tides')
            f,_=exterior.complete_density(rho,sup,prior,np.random.default_rng(seed),'learned',32)
            t=L.tidal.convolve(f-1,kernels,shape,workers=8)
            np.testing.assert_allclose(t[...,[0,3,5]].sum(-1),rho[sl]-1,atol=2e-8)
            collected[v].append(np.concatenate([rho[sl][...,None],L.tidal.eigensystem(t)],axis=-1).reshape(-1,4)[cells])
            if draws==1:
                path=out/(row['pair_id']+f'_draw{draw:02d}_view{v}.npz')
                tmp=path.with_suffix('.partial.npz')
                np.savez(tmp,pred=collected[v][-1],truth=truth,cells=cells)
                os.replace(tmp,path)
            mark('end profile')
        np.savez(out/(row['pair_id']+f'_draw{draw:02d}.npz'),pred=np.stack([x[-1] for x in collected]),truth=truth,cells=cells)
        if draw+1 in (8,16,32):
            rows=[]
            for xx in collected:
                x=np.stack(xx); lo,hi=np.quantile(x,[.05,.95],axis=0)
                # registered metrics require 32 for their full interval table
                pair=sum(np.abs(x[i]-x[j]) for i in range(len(x)) for j in range(i))/(len(x)*(len(x)-1))
                rows.append(dict(bias=(x.mean(0)-truth).mean(0).tolist(),fair_crps=(np.abs(x-truth).mean(0)-pair).mean(0).tolist(),
                        coverage=((lo<=truth)&(truth<=hi)).mean(0).tolist(),width=(hi-lo).mean(0).tolist()))
            L.c.atomic_json(out/(row['pair_id']+f'_scores{draw+1}.json'),dict(draws=draw+1,profiles=['Loa','training','Loa_shape_training_total'],
                pair=row['pair_id'],cells=len(cells),cell_sha=digest(cells),scores=rows,scope='one-window pad32, ph006, fixed thinning 27183; unchanged nominal selection outside high-z'))
        print('paired draw complete',row['pair_id'],draw,flush=True)


def main():
    L.c.require_compute();L.phase='ph006';L.freeze()
    gate=L.read(root/'cfm_jade_test_62610486/LINKAGE.json')
    assert gate['passed'] and gate['n_exact']==256 and gate['trace_sha256']==L.c.sha256(prep/'CENTRAL_TRACE.npz')
    out.mkdir(exist_ok=True)
    profile=L.read(prep/'PROFILE_CHECK.json')
    assert profile['supply_pass']
    for rec in [profile[k] for k in ('view_payload','training_selection','angular','parent')]:
        assert L.c.sha256(rec['path'])==rec['sha256']
    with np.load(profile['view_payload']['path']) as f:vr=dict(f)
    with np.load(profile['angular']['path']) as f:old=dict(f)
    ang=dict(old,support=old['support'].astype(bool)&(vr['domain']>=0))
    assert digest(vr['domain'])==profile['mask_sha256']
    plan,_,_=lowz.load_plan(); xyz=[];bs=[];cs=[]; highidx=[];highids=[]
    with h5py.File(profile['parent']['path']) as f:
        t=f['LSS']; pr=vr['parent_rows']
        for off in range(0,len(t['RA']),400000):
            s=slice(off,off+400000);ra,dec,z=(t[k][s] for k in ('RA','DEC','Z'))
            cap=L.galactic_cap(ra,dec).astype(int);pix=hp.ang2pix(256,ra,dec,lonlat=True)
            keep=(vr['domain'][pix]>=0)&(vr['domain'][pix]//2==cap)&lowz.radial_mask(z,plan)&((t['BGS_TARGET'][s]&2)!=0)&(t['ZWARN'][s]==0)&t['LOCATION_ASSIGNED'][s].astype(bool)
            high=keep&(z>=.45)&(z<.55);i=np.flatnonzero(high);j=np.searchsorted(pr,off+i)
            np.testing.assert_array_equal(pr[j],off+i);np.testing.assert_array_equal(vr['targetid'][j],t['TARGETID'][s][i])
            bits=np.full(len(z),7,np.uint8);bits[i]=vr['bits'][0,j]
            xyz.append(L.coord.sky_mpc_h(ra[keep],dec[keep],z[keep]));cs.append(cap[keep]);bs.append(bits[keep]);highidx.append(j)
    np.testing.assert_array_equal(np.concatenate(highidx),np.arange(len(pr)))
    for k,capname in enumerate(caps):
        for v in range(3):
            kept=(vr['cap']==k)&((vr['bits'][0]&(1<<v))!=0)
            np.testing.assert_array_equal(np.bincount(vr['bin'][kept],minlength=10),profile['quotas'][v][k])
    xyz=np.concatenate(xyz);bs=np.concatenate(bs);cs=np.concatenate(cs)
    regions=L.read(prep/'CELLS.json')['pairs'];rr={r['pair_id']:r for cap in caps for r in L.rows(cap)}
    # Balanced first look: one interior in each cap before boundary/partial regions.
    order=sorted(regions,key=lambda k:('s3_interior' not in k,'s3_boundary' not in k,k))
    print('input ID and quota checks passed:',order,flush=True)
    for key in order:
        row=rr[key];cap=row['cap'];k=caps.index(cap);cells=np.load(prep/(key+'.npy'))
        assert digest(cells)==regions[key]['cell_hash']
        cache=prepare(row,cap,xyz[cs==k],bs[cs==k],ang,old,profile,regions)
        print('validated native/wide inputs',key,flush=True)
        # Fork tiles only before Torch thread pools have been initialized for a region.
        pid=os.fork()
        if pid==0:
            try:
                chart,models=init_models();score_region(row,cache,cells,chart,models)
            except BaseException:
                import traceback;traceback.print_exc();os._exit(1)
            os._exit(0)
        _,status=os.waitpid(pid,0)
        if status:raise RuntimeError(f'failed region {key}: {status}')
    L.c.atomic_json(out/'COMPLETE.json',dict(regions=order,draws=32,phase='ph006',seed=27183))


def timing(ensemble=False):
    L.c.require_compute();L.phase='ph006';L.freeze()
    key='ph006_NGC_s3_interior_00'
    row=next(r for r in L.rows('NGC') if r['pair_id']==key)
    cells=np.load(prep/(key+'.npy'))
    assert digest(cells)==L.read(prep/'CELLS.json')['pairs'][key]['cell_hash']
    cache=[root/'cfm_jade_test_62611075'/(key+f'_view{v}.npz') for v in range(3)]
    out.mkdir(exist_ok=False)
    L.c.atomic_json(out/'INPUTS.json',{str(p):L.c.sha256(p) for p in cache})
    chart,models=init_models()
    prev=root/'cfm_jade_test_62625423'
    if ensemble:
        assert L.read(out/'INPUTS.json')==L.read(prev/'INPUTS.json')
    score_region(row,cache,cells,chart,models,draws=32 if ensemble else 1,
                 first=prev/(key+'_draw00.npz') if ensemble else None)

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--time-one']:timing()
    elif sys.argv[1:]==['--cached-ensemble']:timing(True)
    elif not sys.argv[1:]:main()
    else:raise SystemExit('expected --time-one or no arguments')
