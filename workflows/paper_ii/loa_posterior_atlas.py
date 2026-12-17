"""Reproduce six observational and blind-mock posterior diagnostics on a CPU node."""
import os
from pathlib import Path
import numpy as np
import torch, fitsio, h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.backends.backend_pdf import PdfPages

root=Path(os.environ['SCRATCH'])
base=root/'abacus'
blind=base/'p12a_blind_v2_62190393'
loa=root/'Loa_TWeb_VAC_v2'
out=root/('Loa_atlas_'+os.environ['SLURM_JOB_ID'])
out.mkdir()
pdf=PdfPages(out/'Posterior_atlas.pdf')
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.titleweight':'bold','axes.labelcolor':'#334155','pdf.fonttype':42})
colors=['#146baf','#d46021','#088477']
labels=['ph018','ph019','Loa']
web=['Void','Wall','Filament','Knot']
edges=np.array([.01,.25,.35,.45,.55])
shells=['0.01–0.25','0.25–0.35','0.35–0.45','0.45–0.55']
lam=['λ₁','λ₂','λ₃']
def save(fig,name,title,note):
    fig.suptitle(title,x=.055,y=.986,ha='left',size=18,weight='bold',color='#132a42')
    fig.text(.055,.018,note,fontsize=9,color='#43566c')
    fig.tight_layout(rect=(.025,.05,.99,.94),h_pad=1.5)
    fig.savefig(out/(name+'.png'),dpi=170)
    pdf.savefig(fig,dpi=160);plt.close(fig)
    print(name,flush=True)

ck=torch.load(base/'p12a_fmpe_sweep_20261128_095646/runs/cos150_s42/raw_e150.pt',map_location='cpu',weights_only=False)
def mock(ph):
    f=np.load(blind/'inputs'/f'{ph}.npz')
    t=np.load(blind/'truth'/f'{ph}.npz')
    np.testing.assert_array_equal(t['targetid'],f['targetid'])
    keep=t['eligible']; y=t['eigenvalues'][keep]
    a=np.empty((len(keep),256,3),'f4')
    for i in range(16):
        with np.load(blind/'predictions'/f'{ph}_v2_{i}.npz') as p:
            np.testing.assert_array_equal(p['targetid'],f['targetid'][i::16])
            a[i::16]=p['raw']
    a=a[keep];m=a.mean(1,keepdims=True)
    e=((m+1.0013011472195785*(a-m))*np.asarray(ck['theta_std'])+np.asarray(ck['theta_mean'])).astype('d')
    e[:,:,1:]=np.logaddexp(0,e[:,:,1:])
    return dict(e=e.cumsum(2),y=y,z=f['z'][keep],w=f['w'][keep],ids=f['targetid'][keep],cap=f['cap'][keep])

data=[mock(ph) for ph in labels[:2]]
cols=['TARGETID','Z','CAP','RA','DEC','DIST_MPC','POST_ROW','SUPPORTED','P_VOID','P_WALL','P_FILAMENT','P_CLUSTER']
cat=fitsio.read(loa/'LOA_TWEB.fits',columns=cols)
cat=cat[cat['SUPPORTED'].astype(bool)]
rng=np.random.default_rng(817)
# Sample contiguous HDF5 chunks at random, for efficient unbiased block sampling.
blocks=rng.choice(len(cat)//256,400,replace=False)
with h5py.File(loa/'LOA_TWEB_POSTERIORS.h5') as h:
    sl=[slice(i*256,i*256+256) for i in sorted(blocks)]
    rows=np.concatenate([cat[s] for s in sl])
    np.testing.assert_array_equal(rows['TARGETID'],np.concatenate([h['TARGETID'][s] for s in sl]))
    data.append(dict(e=np.concatenate([h['EIGENVALUE_SAMPLES'][s] for s in sl]),z=rows['Z'],
                     ids=rows['TARGETID'],cap=rows['CAP'],w=np.ones(len(rows))))
for d in data:
    e=d['e'];d['mu']=e.mean(1);d['sd']=e.std(1);d['shell']=np.digitize(d['z'],edges)-1
    d['prob']=np.stack([((e>.2).sum(2)==i).mean(1) for i in range(4)],1)
    assert np.isfinite(e).all() and np.all(np.diff(e,axis=2)>=0)

fig,axes=plt.subplots(3,4,figsize=(14,8))
for i,d in enumerate(data):
    for k,ax in enumerate(axes[i]):
        pool=np.flatnonzero(d['prob'].argmax(1)==k)
        j=pool[np.argsort(d['prob'][pool,k])[len(pool)//2]]
        for l,c in enumerate(colors):
            x=d['e'][j,:,l]
            ax.hist(x,bins=20,density=True,histtype='step',lw=1.6,color=c)
            ax.axvspan(*np.quantile(x,[.16,.84]),color=c,alpha=.09)
            if i<2:ax.axvline(d['y'][j,l],ls='--',color=c)
        ax.axvline(.2,color='black',lw=.9);ax.set_yticks([])
        ax.set_title(f"{web[k]}   {d['prob'][j,k]:.0%}   ·   z={d['z'][j]:.3f}",size=10)
        ax.set_xlabel(str(d['ids'][j]),size=8)
        if not k:ax.set_ylabel(labels[i]+'  /  density')
save(fig,'01_gallery','One galaxy per inferred environment  |  λ₁ blue · λ₂ orange · λ₃ green',
     'Median confidence in each predicted class. Shading: central 68%. Dashed: mock truth. Black: 0.2 threshold. Labels: TARGETID. Independent horizontal scales.')

for i,d in enumerate(data[:2]):
    fig,axes=plt.subplots(4,3,figsize=(11,12))
    for s,row in enumerate(axes):
        b=d['shell']==s
        for j,ax in enumerate(row):
            x=d['y'][b,j];y=d['mu'][b,j];w=d['w'][b]
            lo,hi=[(-.6,.7),(-.4,1.),(-.2,1.6)][j]
            ax.hexbin(x,y,gridsize=45,bins='log',mincnt=1,cmap='Blues',extent=(lo,hi,lo,hi),rasterized=True)
            ax.plot([lo,hi],[lo,hi],color='#344859',ls='--',lw=1)
            for line in (ax.axhline,ax.axvline):line(.2,color='#999999',lw=.6)
            groups=np.array_split(np.argsort(x),14)
            ax.plot([np.median(x[g]) for g in groups],[np.median(y[g]) for g in groups],color=colors[1],lw=2)
            r=1-np.average((y-x)**2,weights=w)/np.average((x-np.average(x,weights=w))**2,weights=w)
            ax.set(xlim=(lo,hi),ylim=(lo,hi),title=f'{lam[j]}    R² {r:.2f}   bias {np.average(y-x,weights=w):+.3f}')
            if j==0:ax.set_ylabel(shells[s]+'\nPosterior mean')
            if s==3:ax.set_xlabel('True eigenvalue')
    save(fig,'02_'+labels[i],labels[i]+'  |  How well are the tides recovered?',
         'Orange: binned median. Dashed: equality. Grey: classification threshold. Log counts; fixed display limits. Metrics use all rows and selection weights.')

fig,axes=plt.subplots(2,3,figsize=(13,8))
for i,d in enumerate(data[:2]):
    for j,ax in enumerate(axes[i]):
        for s,c in enumerate(['#126782','#159e86','#de9023','#bb4060']):
            b=np.flatnonzero(d['shell']==s);g=np.array_split(b[np.argsort(d['sd'][b,j])],6)
            rms=lambda a:[np.sqrt(np.average(a[t]**2,weights=d['w'][t])) for t in g]
            ax.plot(rms(d['sd'][:,j]),rms(d['mu'][:,j]-d['y'][:,j]),'o-',ms=4,color=c,label=shells[s])
        top=max(ax.get_xlim()[1],ax.get_ylim()[1]);ax.plot([0,top],[0,top],'k--',lw=.8)
        ax.set(xlim=(0,top),ylim=(0,top),title=lam[j],xlabel='RMS posterior σ')
        if not j:ax.set_ylabel(labels[i]+'  /  realised RMSE')
axes[0,0].legend(fontsize=8)
save(fig,'03_uncertainty','Does the predicted uncertainty track the observed error?',
     'Above equality: errors exceed predicted scatter. Six equal-count bins per shell. Selection-weighted RMS; includes systematic error.')

def physical(e):
    return np.concatenate([e,e.sum(-1,keepdims=True),np.sqrt(1.5*e.var(-1,keepdims=True)*3)],-1)
with np.load(base/'p12a_oof_fmpe_20261128_f036ce3/training_sample.npz') as f:
    tr=physical(f['truth_eigenvalues'].astype('d'));tw=f['natural_weight']
    tc=f['cap'];ts=f['shell']
ref=np.empty((2,4,5))
for cap in range(2):
    for s in range(4):
        b=(tc==cap)&(ts==s);x=tr[b];w=tw[b]
        ref[cap,s]=np.sqrt(np.average((x-np.average(x,axis=0,weights=w))**2,axis=0,weights=w))
fig,axes=plt.subplots(1,5,figsize=(15,5.5),sharey=True)
for i,d in enumerate(data):
    sd=np.concatenate([physical(e).std(1) for e in np.array_split(d['e'],24)])
    contraction=1-sd/ref[d['cap'].astype(int),d['shell']]
    for j,ax in enumerate(axes):
        vals=[]
        for s in range(4):
            b=d['shell']==s;v=contraction[b,j];order=np.argsort(v);w=d['w'][b][order]
            vals.append(np.interp([.16,.5,.84],(w.cumsum()-.5*w)/w.sum(),v[order]))
        l,m,h=np.array(vals).T
        ax.errorbar(np.arange(4)+(i-1)*.16,m,yerr=[m-l,h-m],fmt='o',color=colors[i],label=labels[i],capsize=3)
for j,ax in enumerate(axes):
    ax.set_xticks(range(4),shells,rotation=45,ha='right');ax.axhline(0,color='grey',ls='--')
    ax.set_title((lam+['Density δ','Shear q'])[j])
axes[0].set_ylabel('1 − posterior σ / training σ');axes[-1].legend(fontsize=8)
save(fig,'04_contraction','How much narrower are the posteriors than the training population?',
     'Median and central 68% across galaxies, not confidence intervals. Reference: training truth within cap and shell. Narrower need not mean better calibrated.')

fig,axes=plt.subplots(4,3,figsize=(13,11))
for s,row in enumerate(axes):
    for j,ax in enumerate(row):
        bins=np.linspace(*[(-.6,.7),(-.4,1.),(-.2,1.6)][j],48)
        for i,d in enumerate(data):
            b=d['shell']==s;w=d['w'][b]
            for key,ls in ([('mu','-'),('y',':')] if i<2 else [('mu','-')]):
                h=np.histogram(d[key][b,j],bins,weights=w)[0]/w.sum()/np.diff(bins)
                ax.stairs(h,bins,color=colors[i],ls=ls,lw=1.6,label=labels[i] if key=='mu' else None)
        if not j:ax.set_ylabel(shells[s]+'\nDensity')
        if s==0:ax.set_title(lam[j])
        if s==3:ax.set_xlabel('Eigenvalue')
axes[0,2].legend()
save(fig,'05_transfer','Loa and blind mocks  |  Posterior means versus mock truth',
     'Solid: posterior means. Dotted: mock truth. Native selections within shell; Loa uses 400 random blocks of 256 supported rows. Differences do not establish Loa bias.')

b=(cat['CAP']==1)&(cat['RA']>=110)&(cat['RA']<170)&(cat['DEC']>=21)&(cat['DEC']<24)
a=cat[b];ix=np.flatnonzero(b)
with h5py.File(loa/'LOA_TWEB_POSTERIORS.h5') as h:
    delta=np.empty((len(ix),256),'f4')
    for k in np.unique(ix//4096):
        l,r=ix.searchsorted([4096*k,4096*(k+1)])
        delta[l:r]=h['EIGENVALUE_SAMPLES'][4096*k:4096*(k+1)][ix[l:r]%4096].sum(-1)
np.testing.assert_array_equal(ix,a['POST_ROW'])
prob=np.column_stack([a[k] for k in cols[-4:]])
entropy=-(prob*np.log(np.maximum(prob,1e-12))).sum(1)/np.log(4)
angle=np.deg2rad((a['RA']-140)*np.cos(np.deg2rad(22.5)))
x=-a['Z']*np.sin(angle);y=a['Z']*np.cos(angle)
fig,axes=plt.subplots(2,3,figsize=(13,10),facecolor='white')
items=[('Observed galaxies',None,None,None),('Mean density contrast',delta.mean(1),'coolwarm',(-1,2)),
       ('Most probable class',prob.argmax(1),ListedColormap(['#537ed6','#ddc264','#ef7b36','#e169b5']),(-.5,3.5)),
       ('Density uncertainty σ',delta.std(1),'magma',(0,.9)),('Class entropy',entropy,'viridis',(0,1)),
       ('Boundary distance · Mpc',a['DIST_MPC'],'cividis',(0,np.percentile(a['DIST_MPC'],99)))]
for ax,(title,val,cmap,lim) in zip(axes.flat,items):
    ax.set_facecolor('black');ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title)
    if val is None:ax.scatter(x,y,s=.2,c='white',alpha=.55,rasterized=True)
    else:
        sc=ax.scatter(x,y,s=.6,c=val,cmap=cmap,vmin=lim[0],vmax=lim[1],rasterized=True)
        bar=fig.colorbar(sc,ax=ax,orientation='horizontal',fraction=.045,pad=.025)
        if title=='Most probable class':bar.set_ticks(range(4),labels=web)
    for radius in [.15,.35,.55]:
        t=np.linspace(-.483,.483,120)
        ax.plot(radius*np.sin(t),radius*np.cos(t),color='white',alpha=.45,lw=.5)
        ax.text(0,radius,f'z={radius}',color='white',fontsize=8,ha='center')
save(fig,'06_wedge','Loa  |  Where are the inferred environments uncertain?',
     f'NGC · RA 170° to 110° · Dec 21°–24° · radius = redshift · {len(a):,} supported galaxies · points only, not a continuous field. Entropy: 0 certain, 1 uniform.')
pdf.close()
