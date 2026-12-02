"""P12-coordinate patches from corrected low-z contracts and shared tracer views."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from workflows.abacus_tweb.p10_training_contract import P10PhaseBalancedLoader
from workflows.abacus_tweb.p3a_build_canonical_fields import GridSpec, cic_deposit
from workflows.abacus_tweb.p8_train_unet_patch import grid_coordinates
from workflows.sbi.cfm_sampling_views_v1 import CONFIG, EDGES
from workflows.sbi.p12a_cic_response_basis import expected_counts

ROOT = Path(__file__).resolve().parents[2]
READ = lambda p: json.loads(Path(p).read_text())
SHELLS = (.01,.25,.35,.45,.55)

def parent_rows(parent_ids,view_ids):
    """Identity join, never assume that two independently built catalogues share row order."""
    parent_ids=np.asarray(parent_ids);view_ids=np.asarray(view_ids)
    order=np.argsort(parent_ids);ordered=parent_ids[order]
    if len(ordered)==0 or np.any(ordered[1:]==ordered[:-1]):
        raise ValueError('nonunique/empty P12 parent IDs')
    j=np.searchsorted(ordered,view_ids)
    if np.any(j>=len(ordered)) or not np.array_equal(ordered[j],view_ids):
        raise ValueError('shared tracer missing from P12 parent')
    return order[j]

def checked(path, digest):
    with Path(path).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise ValueError(f'changed artifact: {path}')
    return Path(path)

def load_contract(fit):
    cfg=READ(ROOT/'configs/lowz_retraining_binding_20261118.json')['p12a_encoder']
    entry=READ(checked(cfg['manifest'],cfg['sha256']))['contracts'][fit]
    root=Path(entry['path'])
    ready=READ(checked(root/'TRAINING_LOADER_READY.json',entry['sha256']))
    if not ready['pass'] or ready['field_adapter']!='matched_cic':
        raise ValueError('incorrect field adapter')
    return P10PhaseBalancedLoader(root)

def radial_density(selection, cap, rates):
    rates=np.asarray(rates)
    if rates.shape!=(5,) or not np.isfinite(rates).all() or np.any((rates<0)|(rates>1)):
        raise ValueError('invalid radial inclusion probabilities')
    edges=np.asarray(selection['bin_edges'])
    if not all(np.any(np.isclose(edges,x,rtol=0,atol=1e-12)) for x in EDGES):
        raise ValueError('thinning boundary cuts a response basis bin')
    shell=EDGES.searchsorted((edges[1:]+edges[:-1])/2,'right')-1
    return np.asarray(selection['density'][cap])*np.where((shell>=0)&(shell<5),rates[shell.clip(0,4)],1.)

def structural(obs,exp,mask,cell):
    # Same physical kernel as the registered survey apodization (6 Mpc,
    # not the 7 Mpc/h truth smoothing). Extra extraction halo is trimmed.
    obs,exp,mask=map(np.asarray,(obs,exp,mask))
    if (obs.shape!=exp.shape or exp.shape!=mask.shape or cell<=0
            or not all(np.isfinite(x).all() for x in (obs,exp,mask))
            or np.any(obs<0) or np.any(exp<0)):
        raise ValueError('invalid deposited fields')
    smooth=lambda x:gaussian_filter(np.asarray(x,dtype='f8'),6./cell,mode='constant',truncate=4.)
    a,b=smooth(obs),smooth(exp)
    valid=(mask>0)&(b>0)
    contrast=np.divide(a,b,out=np.ones_like(b),where=valid)-1
    return np.stack([np.clip(contrast,-1,20),valid]).astype('f4'), b.astype('f4')

class ViewCap:
    def __init__(self,loader,views,phase,cap):
        if phase not in (*loader.training_phases,*loader.validation_phases):
            raise ValueError('unregistered phase')
        self.adapter=loader.field_adapter(phase)
        self.cap=cap
        name=('SGC','NGC')[cap]
        self.grid=self.adapter.manifest['caps'][name]
        path=Path(views)/phase/name
        receipt=READ(path.with_suffix('.json'))
        if receipt['phase']!=phase or receipt['cap']!=name:
            raise ValueError('wrong view receipt')
        checked(CONFIG,receipt['recipe_sha256'])
        with np.load(checked(path.with_suffix('.npz'),receipt['payload_sha256'])) as v:
            ids=v['TARGETID']
            self.bits=v['membership_bits'];self.common=v['common_query']
        self.probs=np.array(receipt['probabilities'])
        if self.probs.shape!=(4,5) or np.any((self.probs<0)|(self.probs>1)):
            raise ValueError('invalid inclusion probabilities')
        if len(self.common)==0 or np.any(np.diff(self.common)<=0):
            raise ValueError('common queries must be nonempty, sorted and unique')
        root=loader.root/'phases'/phase
        self.ids=np.load(root/'parent_targetid.npy',mmap_mode='r')
        ii=parent_rows(self.ids,ids)
        self.truth=loader.targets_by_parent(phase)
        self.z=np.load(root/'parent_redshift.npy',mmap_mode='r')
        assignment=loader.phase_records[phase]['inputs']
        with np.load(checked(assignment['assignment'],assignment['assignment_sha256'])) as a:
            self.weight=np.zeros(len(self.ids),dtype='f4')
            self.weight[a['parent_node_id']]=loader.row_weights(phase)
        self.xyz=np.load(self.adapter.manifest['points'],mmap_mode='r')[ii,:3]
        self.tree=cKDTree(self.xyz)

    def patch(self,core,bit,stale=False):
        """bit 0=parent, 1..9=shared seed/profile order; same queries throughout."""
        if not 0<=bit<=9 or self.adapter.core_cap[core]!=self.cap:raise ValueError('view/core')
        names=('counts','exposure_binary','basis_0','basis_1','basis_2','radial_bin')
        p=self.adapter.extract(core,56,names,alignment_voxels=8)
        raw=dict(zip(names,p.values))
        cell=self.grid['cell_mpc'];shape=np.array(raw['counts'].shape)
        origin=np.array(self.grid['origin_mpc'])+p.context_start*cell
        centre=origin+shape*cell/2
        ii=np.asarray(self.tree.query_ball_point(centre,(shape.max()/2+1)*cell,p=np.inf),int)
        spec=GridSpec(tuple(origin),tuple(shape),cell,0.)
        def deposit(ix):return cic_deposit(self.xyz[ix],spec)[0]
        if not np.allclose(deposit(ii),raw['counts'],rtol=1e-4,atol=1e-5):
            raise ValueError('parent view fails frozen CIC replay')
        obs=raw['counts'] if bit==0 else deposit(ii[(self.bits[ii]&(1<<bit))!=0])
        s=self.adapter.matched_manifest['selection']
        rates=np.ones(5) if stale or bit==0 else self.probs[1+(bit-1)%3]
        bins=raw['radial_bin'].astype('i4')
        exp=expected_counts(p.values[2:5],bins,radial_density(s,self.cap,rates),s['valid'][self.cap])
        x,depth=structural(obs,exp,raw['exposure_binary'],cell)
        if bit and not stale:
            parent_exp=expected_counts(p.values[2:5],bins,radial_density(s,self.cap,np.ones(5)),s['valid'][self.cap])
            parent_support=structural(raw['counts'],parent_exp,raw['exposure_binary'],cell)[0][1]
            if not np.array_equal(x[1],parent_support):
                raise ValueError('thinning changed supported cells; fixed-support contract violated')
        # Remove extra smoothing halo; preserve zeros only at true grid edges.
        lo=np.maximum(0,(p.core_start-48)//8*8)-p.context_start
        hi=np.minimum(self.grid['shape'],((p.core_stop+48+7)//8)*8)-p.context_start
        sl=tuple(slice(i,j) for i,j in zip(lo,hi))
        rows=p.authoritative_parent_id
        ids=self.ids[rows];j=np.searchsorted(self.common,ids)
        keep=(j<len(self.common))&(self.common[j.clip(max=len(self.common)-1)]==ids)
        rows=rows[keep];frac=p.authoritative_frac_index_local[keep]-lo
        x=x[(slice(None),)+sl];d=depth[sl]
        shell=np.searchsorted(SHELLS,self.z[rows],'right')-1
        if np.any((shell<0)|(shell>=4)) or not np.isfinite(self.truth[rows]).all():
            raise ValueError('invalid science rows')
        return dict(x=x,points=grid_coordinates(frac,d.shape,'cpu'),depth=d,weight=self.weight[rows],
                    ids=self.ids[rows],truth=self.truth[rows],shell=shell)
