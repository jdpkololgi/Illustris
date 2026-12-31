"""Forward comparison; fit diagnostics are not a second shear test."""
from halo_null import D,compute
from paper_style import apply,WIDTH,RED,BLUE,TEAL
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot():
    apply()
    t=pd.read_csv(D/'scores.csv')
    a=t.query("sample=='strict' and mode=='local'").sort_values('lum')
    g=a[a.lum==0].iloc[0]
    b=a[a.lum!=0]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(WIDTH,2.98),layout='constrained',
                             gridspec_kw={'width_ratios':[.98,1.12]})
    style=[('observed','Loa (CG15)','black','o'), ('type','Type only',TEAL,'^'),
           ('host','Type + mass',BLUE,'s'),('sdss','SDSS shape',RED,'D')]
    ax.set_title('(a)  Matched sample',loc='left')
    bx.set_title('(b)  By absolute magnitude',loc='left')
    for i,(k,label,c,m) in enumerate(style):
        ax.errorbar(g[k]*100,3-i,xerr=g[k+'_se']*100,fmt=m,color=c,ms=4,capsize=2)
        bx.errorbar(b.lum+.5+(i-1.5)*.11,b[k]*100,yerr=b[k+'_se']*100,fmt=m,
                    color=c,ms=4,capsize=2,label=label)
    ax.axvline(0,ls=':',lw=.8,c='.4')
    ax.set(ylim=(-.6,3.6),yticks=range(4),yticklabels=[r[1] for r in style[::-1]],
           xlabel='High − low shear: quenched fraction (pp)')
    bx.axhline(0,ls=':',lw=.8,c='.4')
    bx.set(xticks=range(-22,-17),xlabel=r'$^{0.1}M_r-5\log_{10}h$',
           ylabel='High − low shear (pp)')
    for ext in ('pdf','png'):
        fig.savefig(D/('halo_null.'+ext),dpi=200)
    plt.close(fig)

if __name__=='__main__':
    compute()
    plot()
