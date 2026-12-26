"""Render Figure 11 extensions at the shared MNRAS width."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from paper_style import WIDTH, CLASSES, COLOURS, apply
from quenching_robustness import DEST, NAMES


def series(ax,t,k,i,col):
    t=t.sort_values("lo")
    x=(t.lo+t.hi)/2
    for j in range(1,len(t)):
        if np.isclose(t.hi.iloc[j-1],t.lo.iloc[j]):
            ax.plot(x.iloc[j-1:j+1],100*t[k].iloc[j-1:j+1],color=col,lw=.9)
    ax.errorbar(x,100*t[k],yerr=100*t[k+'_se'],fmt='os^D'[i],ms=3,
                capsize=1.8,color=col,lw=.8,markeredgewidth=.65)


def grid(tab,zz,ncol,name,metrics=None):
    nr=int(np.ceil(len(zz)/ncol))
    fig,axes=plt.subplots(nr,ncol,figsize=(WIDTH,1.48*nr+.91),squeeze=False)
    colors=COLOURS if metrics else CLASSES
    labels=['CG15 paired','CG5 labels only','CG5 reselected'] if metrics else [k.title() for k in NAMES]
    for j,ax in enumerate(axes.flat):
        if j>=len(zz):
            ax.axis('off')
            continue
        z=zz[j]
        t=tab[tab.z==z]
        if metrics:
            k,desc=metrics[j//ncol]
            for i,arm in enumerate(['paired15','B','C']):
                series(ax,t[t.arm==arm],k,i,colors[i])
            if j%ncol==0: ax.set_ylabel(desc)
            ax.axhline(0,color='.7',lw=.5)
        else:
            for i,k in enumerate(NAMES): series(ax,t,k,i,colors[i])
            ax.set_ylim(0,100)
            if j%ncol==0: ax.set_ylabel('Quenched (%)')
        ax.set_title(r'$%.2f\leq z < %.2f$'%(z-.01,z+.01))
        ax.set_xlim(8.94,11.56)
        ax.set_xticks([9,10,11] if ncol>2 else np.arange(9,11.6,.5))
    fig.legend([Line2D([],[],color=c,marker=m,ms=3) for c,m in zip(colors,'os^D')],
               labels,ncol=len(labels),loc='upper center')
    fig.supxlabel(r'$\log_{10}(M_\star/M_\odot)$',fontsize=9,y=.012)
    fig.subplots_adjust(left=.104,right=.973,top=1-.52/fig.get_figheight(),
                        bottom=.43/fig.get_figheight(),hspace=.52,wspace=.35)
    fig.savefig(DEST/(name+'.pdf'))
    fig.savefig(DEST/(name+'.png'),dpi=190)
    plt.close(fig)


if __name__=='__main__':
    apply()
    df=pd.read_csv(DEST/'estimates.csv')
    primary=df.query("arm=='A' and regions=='original'")
    # Three six-slice panels plus the most distant with four slices.
    grid(primary,[.04,.06,.08,.18],2,'mass')
    grid(primary,sorted(primary.z.unique()),4,'all')
    fine=df.query("arm=='fine'")
    grid(fine,sorted(fine.z.unique()),4,'fine')
    grid(df.query("regions=='fixed'"),[.04,.06,.18]*3,3,'solutions',
         [('void','Void quenched (%)'),('excess','Excess (pp)'),('efficiency','Efficiency (%)')])
