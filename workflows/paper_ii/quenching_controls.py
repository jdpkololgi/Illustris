"""Paired controls, calculated in fractional units and plotted as percentages."""
from quenching_robustness import *
from paper_style import apply,WIDTH,CLASSES,COLOURS
import matplotlib.pyplot as plt
apply()
def save(f,name):
    f.savefig(DEST/(name+'.pdf'))
    f.savefig(DEST/(name+'.png'),dpi=160)
    plt.close(f)

def env():
    t=pd.read_csv(DEST/'environment.csv')
    f,ax=plt.subplots(2,2,figsize=(WIDTH,4.6),layout='constrained')
    names=['WebNet probabilities','WebNet maximum','Galaxy tides','Fifth neighbour']
    for i,(arm,name) in enumerate(zip(['posterior','hard','galaxy','density'],names)):
        a=t[t.arm==arm]
        print(name,len(a.dropna(subset=['excess'])),(a.excess>0).sum(),(a.excess>2*a.excess_se).sum())
        for j,z in enumerate([.06,.18]):
            b=a[a.z==z].sort_values('lo')
            for k,metric in enumerate(['excess','efficiency']):
                ax[k,j].errorbar((b.lo+b.hi)/2+.012*(i-1.5),100*b[metric],100*b[metric+'_se'],
                                 fmt='os^D'[i],ms=3,color=CLASSES[i],capsize=2,label=name)
            ax[0,j].set_title(r'$%.2f\leq z<%.2f$'%(z-.01,z+.01))
    ax[0,0].set_ylabel('Extreme contrast (pp)')
    ax[1,0].set_ylabel('Efficiency (%)')
    for a in ax.flat:a.axhline(0,c='.65',lw=.5)
    for a in ax[1]:a.set_xlabel(r'$\log_{10}(M_\star/M_\odot)$')
    ax[0,0].legend(loc='upper center',bbox_to_anchor=(1.1,1.45),ncol=4,handletextpad=.1,columnspacing=.6)
    save(f,'estimators')
    print(pd.read_csv(DEST/'rank.csv').median())
    f,axes=plt.subplots(1,3,figsize=(WIDTH,2.6),layout='constrained')
    a=pd.read_csv(DEST/'estimates.csv').query("regions=='fixed' and lo==11.25")
    for ax,k,label in zip(axes,['void','excess','efficiency'],['Void quenched (%)','Excess (pp)','Efficiency (%)']):
        for i,(arm,n) in enumerate(zip(['paired15','B','C'],['CG15 paired','CG5 labels only','CG5 reselected'])):
            b=a[a.arm==arm].sort_values('z')
            ax.errorbar(b.z+.002*(i-1),100*b[k],100*b[k+'_se'],fmt='os^'[i],ms=2.8,capsize=1.3,color=COLOURS[i],label=n)
        ax.set(xlabel='Redshift',ylabel=label)
    axes[1].legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
    save(f,'redshift')
    f,axes=plt.subplots(1,3,figsize=(WIDTH,2.6),layout='constrained')
    t=pd.read_csv(DEST/'sdss.csv')
    for ax,k,label in zip(axes,['CG15','CG5','dn'],['CG15 quenched (%)','CG5 quenched (%)',r'$D_n(4000)$']):
        for i,n in enumerate(['sheet','filament','cluster']):
            b=t[t.class_name==n]
            u=1 if k=='dn' else 100
            ax.errorbar((b.lo+b.hi)/2+.012*(i-1),u*b[k],u*b[k+'_se'],fmt='os^'[i],ms=3,capsize=2,color=CLASSES[i+1],label=n.title())
        ax.set(xlabel=r'$\log_{10}(M_\star/M_\odot)$',ylabel=label)
    axes[1].legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
    save(f,'magnitude')
if __name__=='__main__':env()
