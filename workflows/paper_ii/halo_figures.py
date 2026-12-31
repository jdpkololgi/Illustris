"""Publication-size vector proofs and suggested captions."""
from halo_summary import *
import matplotlib.pyplot as plt
from paper_style import apply,WIDTH,BLUE,RED,TEAL
import subprocess
apply()
M=r'$^{0.1}M_r-5\log_{10}h$'
Q=r'$100\,\Delta f_{\rm Q}$ (pp)'
S=r'$100\,\Delta f_{\rm sat}$ (pp)'
captions={}
def panels(titles,zero=()):
    f,axs=plt.subplots(2,2,figsize=(WIDTH,4.96),layout='constrained')
    for j,ax in enumerate(axs.flat):
        ax.set_title('('+chr(97+j)+')  '+titles[j],loc='left')
        if j in zero:ax.axhline(0,c='.45',lw=.7,ls=':')
    return f,axs.ravel()
def save(f,key,text):
    for ext in ['pdf','png']:f.savefig(P/(key+'.'+ext),dpi=190)
    plt.close(f);captions[key]=text
def line(ax,x,y,e,c=BLUE,name=None,marker='o',ls='-'):
    ax.errorbar(x,y,e,color=c,marker=marker,ms=3.2,capsize=2,ls=ls,label=name,lw=1)
def figA():
    f,axs=panels(['Luminosity and redshift','Adding inferred density','Quenching contrast','Stellar mass contrast'],range(4))
    for j in range(2):
        for s,col,marker in [('original',BLUE,'o'),('selected',RED,'s')]:
            v=readcsv(f'{s}_M{j}.csv')
            a=v[v.j==0].query('n>=1000 and bin<19')
            err=v[v.j>0].groupby('bin').residual.std(ddof=0)*np.sqrt(47)
            line(axs[j],a.q,100*a.residual,100*err.loc[a.bin],col,'Mass complete' if s=='original' else 'Bright cut',marker)
        axs[j].set(xlabel=r'Inferred shear $\bar q$',ylabel=r'$100\,\langle Q-\hat p\rangle$ (pp)')
    axs[0].legend(loc='upper left',fontsize=7)
    for ax,k,scale,label in zip(axs[2:],['Y','m15'],[100,1],[Q,r'$\Delta\log_{10} M_\star$ (dex)']):
        for name,c,m in [('lum',BLUE,'o'),('bright',RED,'s')]:
            a=readcsv('loa_contrasts.csv').query("sample==@name and axis=='lum' and neff>=1000")
            line(ax,(a.bin+.5)/2,scale*a[k],scale*a[k+'_se'],c,None,m)
        ax.set(xlabel=M,ylabel=label)
    save(f,'A',r'Loa Bright: colour-based luminosity proxy on the Abacus convention. Top: cross-fitted residuals in 0.1 shear bins with at least 1000 galaxies. Bottom: high minus low inferred shear thirds at fixed luminosity, redshift and inferred density; minimum effective count 1000 per third. Blue retains the mass-complete parent, orange uses the photometric $r<19.5$ cut. Quenching is defined by CG15 specific star formation below $10^{-11}\,{\rm yr}^{-1}$. Differences in fractions are multiplied by 100 to give percentage points (pp). Bars here and below show 48-region spatial jackknife standard errors.')
def figB():
    f,a=panels(['Satellite fraction','Mean host mass','Centrals','Satellites'])
    t=readcsv('demographics.csv').query("phase=='dev' and variant=='paired'")
    jk=readcsv('demographics_jk.csv.gz').query("phase=='dev' and variant=='paired' and j>0 and pop=='all'")
    for j,(arm,c,label) in enumerate([('A',BLUE,'Truth'),('B',RED,'WebNet')]):
        v=t[(t.arm==arm)&(t['pop']=='all')]
        for i,k in enumerate(['sat','mass']):
            e=jk[jk.arm==arm].groupby('level')[k].std(ddof=0)*np.sqrt(47)
            s=100 if not i else 1
            line(a[i],v.level+(j-.5)*.06,v[k]*s,e*s,c,label,'os'[j])
            a[i].set(xticks=range(3),xticklabels=['Low','Middle','High'],xlabel='Conditional shear third',ylabel='Satellites (%)' if not i else r'Mean $\log_{10} M_{\rm host}$')
        for ax,pop in zip(a[2:],['central','satellite']):
            for level,ls in [(0,'-'),(2,'--')]:
                r=t[(t.arm==arm)&(t['pop']==pop)&(t.level==level)].iloc[0]
                grid=np.arange(10,16.01,.1)
                ax.plot(grid,[r[f'cdf{x:.1f}'] for x in grid],c=c,ls=ls,label=('Low' if level==0 else 'High') if not j else None)
            ax.set(xlabel=r'$\log_{10}[M_{\rm host}/(h^{-1}M_\odot)]$',ylabel='Cumulative fraction',xlim=(10.5,15.5))
    a[0].legend();a[2].legend()
    save(f,'B',r'Abacus development skies 006, 012 and 013, matched on the same galaxies for all four inference combinations. Control cells are 0.5 mag by 0.04 in redshift by 0.2 in overdensity. Host masses in $h^{-1}M_\odot$. Cumulative distributions compare low (solid) and high (dashed) shear. Within-type distributions require that type in all three thirds; this additional support can differ by arm. Blue and orange denote true and WebNet environments throughout.')
def figC():
    f,a=panels(['Loa: quenched fraction','Abacus: satellite fraction','Abacus: central hosts','Abacus: satellite hosts'],range(4))
    t=readcsv('common_contrasts.csv').query("sample=='strict' and bin!=0")
    for ax,pop,k,lab in zip(a,['loa','all','central','satellite'],['Y','sat','mass','mass'],[Q,S,r'$\Delta\log_{10} M_{\rm host}$ (dex)',r'$\Delta\log_{10} M_{\rm host}$ (dex)']):
        for j,mode in enumerate(['local','physical']):
            r=t[(t['pop']==pop)&(t['mode']==mode)&(t.neff>=50)&t.bin.between(-22,-19)]
            fac=1 if k=='mass' else 100
            line(ax,r.bin+.5+.08*(j-.5),fac*r[k],fac*r[k+'_se'],[BLUE,RED][j],['Local thirds','Shared cuts'][j],'os'[j],['-','--'][j])
        ax.set(xlabel=M,ylabel=lab,xticks=range(-22,-17),xlim=(-22,-18))
    a[0].legend(loc='upper right',ncol=2,fontsize=7)
    save(f,'C',r'High minus low inferred shear in common luminosity, redshift and inferred density cells, weighted to the development mocks. Local thirds are ranked separately; shared cuts use the same physical shear boundaries derived in each mock cell for both catalogues. Horizontal offsets aid visibility. One-magnitude bins require at least 50 effective galaxies in each third in all panels. The top panels show percentage points; bottom panels show differences in mean log host mass. These are different outcomes, not a fitted explanation for quenching.')

def figD():
    f,a=panels(['Satellite fraction','All host masses','Central host masses','Satellite host masses'],range(4))
    t=readcsv('demographic_contrasts.csv').query("phase=='dev' and variant=='paired'")
    for i,(ax,pop,k) in enumerate(zip(a,['all','all','central','satellite'],['sat','mass','mass','mass'])):
        r=t[t['pop']==pop].set_index('arm')
        for l,(pair,c,lbl) in enumerate([(['A','D'],BLUE,'True shear'),(['C','B'],RED,'Inferred shear')]):
            s=100 if i==0 else 1
            line(ax,np.arange(2)+.07*(l-.5),s*r.loc[pair,k],s*r.loc[pair,k+'_se'],c,lbl,'os'[l])
        ax.set(xticks=[0,1],xticklabels=['True density','Inferred density'],xlim=(-.18,1.18),ylabel=S if not i else r'$\Delta\log_{10} M_{\rm host}$ (dex)')
    a[0].legend(fontsize=7)
    save(f,'D',r'Abacus development: effect of substituting inferred density (horizontal) or shear (colour) on high minus low contrasts. All-galaxy comparisons use the identical matched set. Population-specific cells require support in each third and can change. The four combinations are paired, not independent. Density substitution also changes cell membership; this is not a causal decomposition.')
def supplement():
    f,a=panels(['Control on identical galaxies','Population sensitivity','Spatial stability: mocks','Host-mass decomposition'],range(4))
    t=readcsv('loa_contrasts.csv').query("axis=='all'").set_index('sample')
    for ax,ids,labels in [(a[0],['paired_mass','paired_lum'],['Mass','Luminosity']),(a[1],['mass','lum','bright','joint'],['Mass','Lum.','Bright','Both'])]:
        line(ax,np.arange(len(ids)),100*t.loc[ids,'Y'],100*t.loc[ids,'Y_se'],ls='none')
        ax.set(xticks=range(len(ids)),xticklabels=labels,ylabel=Q,xlim=(-.5,len(ids)-.5))
    v=readcsv('demographic_contrasts.csv').query("variant=='paired' and pop=='all'")
    m=readcsv('decomposition.csv')
    for j,arm in enumerate('AB'):
        r=v[v.arm==arm].set_index('phase').loc[phases]
        line(a[2],np.arange(5)+.15*(j-.5),100*r.sat,100*r.sat_se,[BLUE,RED][j],['Truth','WebNet'][j],'os'[j],'none')
        s=m[m.arm==arm].set_index('j')[['mix','central','satellite']]
        line(a[3],np.arange(3)+.15*(j-.5),s.loc[0],s.loc[1:].std(ddof=0)*np.sqrt(47),[BLUE,RED][j],None,'os'[j],'none')
    a[2].axvline(2.5,ls=':',color='.5');a[2].set_ylim(-5.3,.35);a[2].legend(fontsize=7,loc='lower left',ncol=2)
    a[2].set(xticks=range(5),xticklabels=[s[-3:] for s in phases],ylabel=S)
    a[3].set(xticks=range(3),xticklabels=['Mix','Centrals','Satellites'],ylabel='Contribution (dex)',xlim=(-.4,2.4))
    save(f,'S',r'Upper left: matched Loa controls on identical support. Upper right: separate native mass, luminosity, flux-limited luminosity and joint-control analyses. Bottom left: phase-specific contrasts, with the two previously examined evaluation skies to the right. Bottom right: symmetric decomposition of the high minus low mean log host mass into a mixture term and two within-type contributions on native cells containing both populations in every third. No quenching model was applied.')
if __name__=='__main__':
    compute()
    figA();figB();figC();figD();supplement()
    # Single manuscript-format proof, including the supplementary page
    src=Path('efficiency_proof.tex').read_text().replace('{10}','{0}')
    (P/'proof.tex').write_text(src)
    (P/'captions.tex').write_text('\n'.join(r'\begin{figure*}\centering\includegraphics[width=\textwidth]{'+key+r'.pdf}\caption{'+cap+r'}\label{fig:halo-'+key+r'}\end{figure*}\clearpage' for key,cap in captions.items()))
    subprocess.run(['/global/common/software/nersc9/texlive/2024/bin/x86_64-linux/pdflatex','-interaction=batchmode','-halt-on-error','proof.tex'],cwd=P,check=True)
    sys.path.insert(0,str(Path.home()/'book_chapter_dis_cdt_20260915/tools/python'))
    import pymupdf
    doc=pymupdf.open(P/'proof.pdf')
    assert len(doc)==5
    for page in doc:
        assert not page.get_images() and 'Figure' in page.get_text()
        page.get_pixmap().save(str(H/f'proof{page.number}.png'))
