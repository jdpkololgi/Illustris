"""Sampling-robust seed-17 challenger. No changes to deployed CFM modules.

The U-Nets see only contrast and geometry (plus shared coarse for fine).
Explicit depth acts on the residual coordinate, never as a network input.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from workflows.sbi.cfm_sampling_response_v1 import structure, pool
from workflows.sbi.e2e_vdm_context_models import block_mean, replicate, project, decode_density
from workflows.sbi.e2e_coupled_benchmark_models import CoupledBackbone, FieldCondition
from workflows.sbi.e2e_wholefield_pilot_models import FineModel, Condition
from workflows.sbi.e2e_global_canvas import integrate as coarse_integrate
from workflows.sbi.lowz_endpoint_canvas import integrate as fine_integrate


@dataclass(frozen=True)
class View:
    structural: torch.Tensor  # B,2: contrast, valid fraction
    depth: torch.Tensor       # B,1, expected count per response cell


def read_view(grid, midpoint, stage, device='cpu'):
    """grid: view-specific unsquashed counts, expected masses, random geometry.

    Fine reads native response; coarse reads factor-4 summed masses *before*
    smoothing/division. Padded halo is in physical grid cells, not tile cells.
    """
    from workflows.sbi.e2e_coupled_condition_products import padded_extract
    if stage not in ('fine','coarse'): raise ValueError(stage)
    stride,shape=(1,np.array([96,64,64])) if stage=='fine' else (4,np.array([48]*3))
    mid=np.asarray(midpoint)
    if mid.shape!=(3,) or not np.issubdtype(mid.dtype,np.integer) or (mid%8).any():
        raise ValueError('Expected registered raw-grid midpoint')
    dx=3.383*stride; h=int(np.ceil(4*14/dx))
    start=mid//stride-shape-h
    arrays=[padded_extract(grid[key],start,2*shape+2*h)
            for key in ('counts','expected_counts_random','support_random')]
    x,m,d=structure(*arrays,dx)
    cut=(slice(h,-h),)*3
    frac=pool(m[cut],2)/8
    # Invalid ratio voxels do not dilute the contrast of valid neighbours.
    c=pool(x[cut],2)/np.maximum(1,8*frac)
    tensor=lambda v:torch.from_numpy(np.asarray(v,dtype='f4')).to(device)
    return View(tensor(np.stack([c,frac]))[None],tensor(pool(d[cut],2)/8)[None,None])


def packed(view):
    x=view.structural
    if (x.ndim!=5 or x.shape[1]!=2 or not torch.isfinite(x).all()
            or (x[:,1]<0).any() or (x[:,1]>1).any()):
        raise ValueError('Only finite contrast and validity in [0,1] allowed')
    return torch.cat([x,x.new_zeros((len(x),10,*x.shape[2:]))],1)


def depth_gain(depth, reference):
    if not torch.isfinite(depth).all() or (depth<0).any() or reference<=0:
        raise ValueError('Invalid depth or reference')
    return .25+.75*torch.rsqrt(1+depth/reference)


def training_targets(rho, coarse_wide):
    """Unstandardized physical targets; not an observation-input constructor."""
    if any(not torch.isfinite(a).all() or (a<=0).any() for a in (rho,coarse_wide)):
        raise ValueError('Positive finite training truth required')
    return coarse_wide.log(),project(rho.log())


def center(a,shape):
    delta=np.array(a.shape[-3:])-shape
    if (delta<0).any() or (delta%2).any():raise ValueError('unaligned centre')
    return a[(...,*[slice(int(d//2),int(d//2+n)) for d,n in zip(delta,shape)])]


class Stage(nn.Module):
    def __init__(self,stage,depth_ref):
        super().__init__()
        if stage not in ('coarse','fine') or not np.isfinite(depth_ref) or depth_ref<=0:
            raise ValueError('Positive training-bound depth reference required')
        self.stage=stage
        self.register_buffer('depth_ref',torch.tensor(float(depth_ref)))
        self.flow=(CoupledBackbone('coarse','wide',base=24,levels=3) if stage=='coarse'
                   else FineModel('unet','x'))
        self.location=nn.Sequential(nn.Conv3d(2 if stage=='coarse' else 3,16,3,padding=1),
                                    nn.SiLU(),nn.Conv3d(16,1,1))

    def parts(self,local,wide,coarse_log=None,*,oracle=False):
        j,w=packed(local),packed(wide)
        if self.stage=='coarse':
            if coarse_log is not None: raise ValueError('Coarse model cannot condition on matter')
            cond=FieldCondition(center(j,(64,48,48)),w,w.new_zeros(len(w),3),'wide')
            loc=self.location(wide.structural); depth=wide.depth
        else:
            if coarse_log is None or coarse_log.shape!=w[:,:1].shape:raise ValueError('Aligned coarse draw required')
            cond=Condition(j,w,coarse_log,'training_truth' if self.training else ('oracle_diagnostic' if oracle else 'sampled'))
            loc=project(self.location(torch.cat([local.structural,cond.coarse_joint()],1)))
            depth=replicate(block_mean(local.depth))
        if depth.shape!=loc.shape or not torch.isfinite(depth).all() or (depth<0).any():
            raise ValueError('Bad expected mass')
        return cond,loc,depth_gain(depth,self.depth_ref)

    def objective(self,local,wide,target,coarse_log=None,*,noise=None,t=None,validation=False):
        """Physical training coarse log-mass or fine block-centred log fractions."""
        if validation:
            if self.training or torch.is_grad_enabled() or noise is None or t is None:
                raise ValueError('Validation requires eval, fixed noise/time and disabled gradients')
            cond,loc,gain=self.parts(local,wide,coarse_log,oracle=True)
        else:
            if not self.training:raise ValueError('Training mode required')
            cond,loc,gain=self.parts(local,wide,coarse_log)
        if target.shape!=loc.shape or not torch.isfinite(target).all():raise ValueError('Bad target')
        eps=torch.randn_like(target) if noise is None else noise
        if eps.shape!=target.shape or not torch.isfinite(eps).all():
            raise ValueError('Invalid paired noise')
        if self.stage=='fine':
            eps=project(eps);target=project(target)
        residual=(target-loc.detach())/gain
        time=torch.rand(len(target),device=target.device) if t is None else t
        if time.shape!=(len(target),) or not torch.isfinite(time).all() or ((time<0)|(time>1)).any():
            raise ValueError('Invalid flow time')
        z=torch.lerp(eps,residual,time[:,None,None,None,None])
        if self.stage=='coarse':
            err=self.flow(z,self.flow.schedule(time),cond)-(residual-eps)
        else:
            endpoint=self.flow.network.prediction(z,time,self.flow.prepare(cond))
            err=project(endpoint)-residual
        return err.square().mean()+(loc-target).square().mean()


@torch.no_grad()
def stage_canvas(stage,pairs,noise,geom,nfe=64,coarse_crops=None):
    """Integrate residual on ONE canvas; apply the affine transform once per cell."""
    if stage.training or len(pairs)!=len(geom.starts):raise ValueError('Wrong mode or geometry')
    if coarse_crops is not None and len(coarse_crops)!=len(pairs):
        raise ValueError('Coarse crop count mismatch')
    cond=[];loc=torch.zeros_like(noise);g=torch.zeros_like(noise)
    for i,(local,wide) in enumerate(pairs):
        c,l,s=stage.parts(local,wide,None if coarse_crops is None else coarse_crops[i])
        sl=geom.crop(i);loc[sl]+=l;g[sl]+=s;cond.append(c)
    if stage.stage=='coarse':
        r,w=coarse_integrate(stage.flow,'coarse',cond,noise,geom,nfe)
    else:
        r,w=fine_integrate(stage.flow,cond,noise,geom,nfe)
    return (loc+g*r)/w.clamp_min(1),w


@torch.no_grad()
def draw_pair(coarse,fine,pairs,cg,fg,coarse_noise,fine_noise,nfe=64):
    """No truth argument. Both noises live on parent-frozen cap lattices."""
    logmass,cw=stage_canvas(coarse,pairs,coarse_noise,cg,nfe)
    u,fw=stage_canvas(fine,pairs,fine_noise,fg,nfe,[logmass[cg.crop(i)] for i in range(len(pairs))])
    if np.any(np.array(fg.origin)%4) or np.any(np.array(fg.shape)%4):
        raise ValueError('Fine lattice not aligned to coarse cells')
    ofs=np.array(fg.origin)//4-cg.origin; size=np.array(fg.shape)//4
    if np.any(ofs<0) or np.any(ofs+size>cg.shape):raise ValueError('coarse/fine misalignment')
    sl=(...,*[slice(a,a+b) for a,b in zip(ofs,size)])
    if ((block_mean(fw)>0)&(cw[sl]==0)).any():raise ValueError('uncovered coarse parent')
    mass=logmass[sl].double().exp()
    rho=decode_density(mass,u.double())
    if not torch.isfinite(rho).all() or (rho<=0).any() or ((block_mean(rho)/mass-1).abs().max()>1e-10):
        raise FloatingPointError('density or mass closure failed')
    return logmass.masked_fill(cw==0,float('nan')),rho.masked_fill(fw==0,float('nan'))
