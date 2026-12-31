"""Paper II: two different populations and two separate observed references."""
from assembly_hosts import D,pd,np,compute
from halo_null import SCR
from paper_style import BLUE,RED,TEAL,WIDTH,apply
import matplotlib.pyplot as plt

def main():
    apply()
    a=pd.read_csv(D/'assembly_summary.csv').iloc[0].to_dict()
    f=pd.read_csv(SCR/'paper2_halo_null_20261231'/'scores.csv')
    r=f.query("sample=='strict' and mode=='local' and lum==0").iloc[0]
    a['observed'],a['observed_se']=r.observed,r.observed_se
    b=pd.read_csv(D/'groups_summary.csv').set_index('arm').loc['spec'].to_dict()
    nn=pd.read_csv(D/'near.csv')
    b['near']=nn.near[0]
    b['near_se']=nn.near[1:].std(ddof=0)*np.sqrt(47)
    fig,axes=plt.subplots(2,1,figsize=(WIDTH,4.55),layout='constrained')
    arms=[('observed','Loa • matched target'),('host','Type + host mass'),
          ('radius','Add 3D radius'),('age','Add host growth'),('both','Add radius and growth')]
    obs=[('observed','Loa • spectroscopic overlap'),('type','Type only'),('mass','Type + group mass'),
         ('radius','Add projected radius'),('orbit','Add orbital speed proxy'),('near','Neighbour count alone')]
    for ax,data,items,title in zip(axes,[a,b],[arms,obs],
                ['(a)  Abacus development mocks  /  Loa matched by luminosity, redshift and density',
                 '(b)  Loa galaxies with DESI DR1 spectroscopic group centres  /  held-out sky regions']):
        for i,(k,label) in enumerate(items):
            x,e=100*data[k],100*data[k+'_se']
            c='black' if i==0 else (TEAL if k=='near' else BLUE)
            ax.errorbar(x,i,xerr=e,fmt='o' if i==0 else 's',color=c,ms=4,capsize=2)
            ax.text(.98,i,f'{x:+.2f} ± {e:.2f}',transform=ax.get_yaxis_transform(),
                    ha='right',va='center',color=c)
            if not i:ax.axvspan(x-e,x+e,color='.9',zorder=-1)
        ax.set(yticks=range(len(items)),yticklabels=[n for k,n in items],ylim=(len(items)-.4,-.6),
               xlim=(-2.65,.84),xticks=np.arange(-2.5,.1,.5))
        ax.axvline(0,color='.5',ls=':',lw=.8)
        ax.set_title(title,loc='left')
    axes[-1].set_xlabel('High minus low shear: quenched fraction (percentage points)')
    for ext in ['pdf','png']:fig.savefig(D/('comparison.'+ext),dpi=190)
if __name__=='__main__':
    compute()
    main()
