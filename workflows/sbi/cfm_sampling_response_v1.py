"""Challenger-only operators; no modifications to frozen baseline imports."""
import numpy as np
from scipy.ndimage import gaussian_filter
from workflows.sbi.cfm_sampling_views_v1 import EDGES

def probability(z, rates):
    rates=np.asarray(rates,float)
    if rates.shape!=(5,) or not np.all((rates>=0)&(rates<=1)):raise ValueError('invalid rates')
    j=EDGES.searchsorted(z,'right')-1
    return np.where((j>=0)&(j<5),rates[j.clip(0,4)],1.)

def project(origin,shape,cell,angular,cap,plan,selection,rates):
    """Thin the source intensity at the actual factor-four CIC quadrature nodes."""
    import healpy as hp
    from workflows.sbi import cfm_lowz_selection_response as lowz,e2e_coupled_coordinates as coord
    from workflows.sbi.cfm_cic_quadrature import contract_lattice
    from workflows.sbi.prepare_cfm_lowz_local_condition_canary import density_at
    axes=[origin[i]-cell+(np.arange((shape[i]+2)*4)+.5)*cell/4 for i in range(3)]
    xyz=np.meshgrid(*axes,indexing='ij',sparse=True)
    r=np.sqrt(sum(v*v for v in xyz));z=coord.redshift(r)
    dens,m=density_at(z,selection,cap);m &= (r>0)&lowz.radial_mask(z,plan)
    a=np.zeros_like(r)
    if m.any():
        pix=hp.vec2pix(256,*[np.broadcast_to(v,r.shape)[m] for v in xyz])
        good=angular['support'].astype(bool)&(angular['domain']//2==lowz.CAPS.index(cap))
        a[m]=dens[m]*angular['angular_response'][pix]*good[pix]*probability(z[m],rates)
    return contract_lattice(a,4,cell)

def pool(a,f):
    # Aligned crop; caller supplies a true cap halo incl. zero padding at physical edges.
    x,y,z=a.shape
    return a.reshape(x//f,f,y//f,f,z//f,f).sum((1,3,5),dtype='f8')

def structure(n,e,support,dx,f=1,radius=14.):
    n,e,m=map(lambda a:np.asarray(a,dtype='f8'),(n,e,support))
    if n.shape!=e.shape or e.shape!=m.shape or not all(np.isfinite(a).all() for a in (n,e,m)) or np.any(n<0) or np.any(e<0) or np.any((m<0)|(m>1)):raise ValueError('bad mass or geometry')
    obs,exp,geom=pool(n,f),pool(e,f),pool(m,f)/f**3
    smooth=lambda a:gaussian_filter(a,radius/(dx*f),mode='constant',truncate=4)
    a,b=smooth(obs),smooth(exp)
    valid=(geom>0)&(smooth(geom)>=.20)&(b>1e-12)
    # No division by observed shell averages. Depth unavailable to structural net.
    contrast=np.zeros_like(b);contrast[valid]=a[valid]/b[valid]-1
    return contrast,valid,b

def depth_mix(location, stochastic, expected, ref, floor=.25):
    """Physical-space convex residual scaling, never multiply density logits.

    Fine templates must each have unit block mean; use one gain per coarse
    cell before multiplying by the sampled coarse mass. No additive offsets.
    """
    if ref<=0 or np.any(expected<0):raise ValueError('invalid frozen depth scale')
    gain=floor+(1-floor)/np.sqrt(1+expected/ref)
    return location+gain*(stochastic-location)
