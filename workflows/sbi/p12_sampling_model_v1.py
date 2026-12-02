"""Two-channel structural U-Net with restricted scalar depth-to-spread path.

Depth never conditions the location or velocity networks. Its fixed positive
scale acts on ordered-softplus residual coordinates; physical means can move
after the nonlinear transform and must be measured in evaluation.
"""
import torch
from torch import nn
from torch.nn import functional as F
from workflows.abacus_tweb.p8_train_unet_patch import UNet3D

class Encoder(nn.Module):
    def __init__(self,base=24,features=32):
        super().__init__()
        self.unet=UNet3D(2,features,base)
        self.location=nn.Sequential(nn.Linear(features,128),nn.SiLU(),nn.Linear(128,3))

    def forward(self,x,points):
        from shared.deterministic_interpolation import sample_points_trilinear
        h=sample_points_trilinear(self.unet(x),points)[0].T
        return h,self.location(h)

def eigenvalues(theta):
    return torch.cat((theta[...,:1],F.softplus(theta[...,1:])),dim=-1).cumsum(-1)

def ordered_theta(e):
    gap=e[...,1:]-e[...,:-1]
    if not torch.isfinite(e).all() or (gap<=0).any():raise ValueError('invalid eigenvalues')
    return torch.cat((e[...,:1],gap+torch.log(-torch.expm1(-gap))),-1)

class Posterior(nn.Module):
    def __init__(self,features=32,hidden=256):
        super().__init__()
        self.velocity=nn.Sequential(nn.Linear(features+4,hidden),nn.SiLU(),
            nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,3))
    @staticmethod
    def spread(depth,reference):
        if reference<=0 or not torch.isfinite(depth).all() or (depth<0).any():
            raise ValueError('invalid expected-count depth')
        # bounded, monotone and exactly one at the training reference
        return torch.sqrt(2*reference/(depth+reference)).clamp(.25,2.)[:,None]
    def loss(self,theta,h,location,depth,reference):
        scale=self.spread(depth,reference)
        residual=(theta-location)/scale
        noise=torch.randn_like(residual);t=torch.rand(len(h),1,device=h.device)
        state=(1-t)*residual+t*noise
        v=self.velocity(torch.cat((state,h,t),-1))
        return ((v-(noise-residual))**2).mean(-1)
    @torch.no_grad()
    def draw(self,h,location,depth,reference,noise,steps=128):
        # Noise shape (draws, galaxies, 3); callers reuse it across paired views.
        if steps<1 or noise.ndim!=3 or noise.shape[-1]!=3:
            raise ValueError('positive integration steps and (draws, rows, 3) noise required')
        shape=noise.shape;d,n,_=shape
        if n!=len(h):raise ValueError('noise/row mismatch')
        state=noise.reshape(-1,3).clone();cond=h.repeat(d,1)
        def v(x,t):
            return self.velocity(torch.cat((x,cond,x.new_full((len(x),1),t)),-1))
        for j in range(steps):
            t=1-j/steps;dt=-1/steps;k=v(state,t)
            state+=dt*(k+v(state+dt*k,t+dt))/2
        return location[None]+self.spread(depth,reference)[None]*state.reshape(shape)
