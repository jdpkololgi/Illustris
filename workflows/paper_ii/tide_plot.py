"""Paper II: residual quenching, density and conditional shear."""
from tide_score import *
import matplotlib.pyplot as plt
from paper_style import WIDTH,apply,CLASSES,BLUE,RED,TEAL
from matplotlib.colors import LogNorm
import subprocess, shutil
apply()
mass=r'$\log_{10}(M_\star/M_\odot)$'
den=r'Inferred overdensity $\bar\delta$'
shear=r'Shear amplitude $\bar q$'
frac=r'$f_{\rm Q}$ (%)'
delta=r'$100\,\Delta f_{\rm Q}$ (pp)'
names=['Void','Sheet','Filament','Knot']
colors=[BLUE,TEAL,RED]
caps={}
def save(fig,key,cap):
    for ext in ['pdf','png']:fig.savefig(O/f'{key}.{ext}',dpi=180)
    plt.close(fig)
    caps[key]=cap

def readout(key,jk=False):
    return pd.read_csv(O/(key+('_jk.csv.gz' if jk else '.csv')))

def contrast(a,t1,t0,field):
    def part(t):
        return a[a.tag==t].pivot(index='lo',columns='j',values=field)
    x=part(t1)-part(t0)
    return x[0],np.sqrt(47)*x.iloc[:,1:].std(axis=1,ddof=0,skipna=False)

def line(ax,t,k,x,label,col,marker='o'):
    ax.errorbar(x,100*t[k],100*t[k+'_se'],color=col,marker=marker,label=label,capsize=1.7,ms=3)
def axes(titles):
    fig,axs=plt.subplots(2,2,figsize=(WIDTH,5.05),layout='constrained')
    for i,(ax,title) in enumerate(zip(axs.flat,titles)):ax.set_title('('+chr(97+i)+') '+title,loc='left')
    return fig,axs.ravel()

def subset(a,k,n=200):return a[(a.tag==k)&(a.neff>=n)]
def mid(t):return (t.lo+t.hi)*.5
def figureA(a):
    fig,axs=axes(['0.03 ≤ z < 0.05','0.09 ≤ z < 0.11','Population residual','Mass dependence'])
    cov=pd.read_csv(O/'intervals.csv')
    for ax,z in zip(axs,[.04,.10]):
        for l,(name,c) in enumerate(zip(names+['Population'],[*CLASSES,'black'])):
            t=subset(a,'slice'+str(l) if l<4 else 'reliability',10)
            t=t[t.lo.isin(cov.index[cov.z==z])]
            r=cov.loc[t.lo]
            line(ax,t,'y',(r.mass_lo+r.mass_hi)/2,name,c,'os^Dx'[l])
        ax.set(xlabel=mass,ylabel=frac,ylim=(0,104))
    axs[0].legend(ncol=2,fontsize=7)
    for ax in axs[2:]:ax.axhline(0,color='grey',lw=.6)
    for j,k in enumerate(['simple','standard']):
        t=subset(a,k)
        line(axs[2],t,'m0',t.lo+.06*(2*j-1),['Weighted','Standardised'][j],colors[j],'os'[j])
    axs[2].set(xticks=range(4),xticklabels=names,ylabel=delta)
    axs[2].legend()
    for l,c in enumerate(CLASSES):
        t=subset(a,'class'+str(l))
        line(axs[3],t,'m0',mid(t),names[l],c,'os^D'[l])
    axs[3].set(xlabel=mass,ylabel=delta)
    save(fig,'classes',r'Loa Bright, both caps. Top: CG15 quenched fractions (specific star formation below $10^{-11}\,{\rm yr}^{-1}$) weighted by web probabilities, and the observed population in each eligible interval. Bottom: $100\Delta f_{\rm Q}$ is the percentage-point mean of the label minus the spatially cross-fitted mass--redshift prediction. Standardisation gives each environment the same distribution in 0.05 dex by 0.01 cells. Panel (d) uses simple weights. Errors throughout are 48-region spatial jackknife standard errors.')

def heat(fig,ax,b,tag,k,label,limit=5):
    t=subset(b,tag,200)
    v=np.full((len(D)+1,len(Q)+1),np.nan)
    v.ravel()[t.lo.astype(int)]=t[k]*(1 if k=='neff' else 100)
    opt=dict(cmap='viridis',norm=LogNorm()) if k=='neff' else (dict(cmap='magma',vmin=0,vmax=3) if k.endswith('se') else dict(cmap='RdBu_r',vmin=-limit,vmax=limit))
    im=ax.pcolormesh(D,Q,v[1:-1,1:-1].T,**opt)
    ax.set(xlabel=den if tag=='means' else r'Draw $\delta$',ylabel=r'$\bar q$' if tag=='means' else r'Draw $q$')
    fig.colorbar(im,ax=ax,label=label,pad=.02).solids.set_rasterized(False)

def figureB(a,b):
    fig,axs=axes(['0.09 ≤ z < 0.11','Density','Shear','Joint residual'])
    t=subset(b,'slice0.1')
    for j,c in enumerate(CLASSES):
        v=t[(t.lo%6==j+2)&(t.lo//6>0)&(t.lo//6<len(D))]
        if len(v):line(axs[0],v,'y',D[(v.lo//6).astype(int)]-.25,f'{10+.5*j:g}–{10.5+.5*j:g}',c,'os^D'[j])
    axs[0].set(xlabel=den,ylabel=frac)
    axs[0].legend(title='Log mass',title_fontsize=7,fontsize=7)
    for ax,k,s,x,label in [(axs[1],'density','d',D,den),(axs[2],'shear','q',Q,shear)]:
        t=subset(a,k)
        line(ax,t,'m0',mid(t),'Means',BLUE)
        v=subset(b,s);v=v[(v.lo>0)&(v.lo<len(x))]
        line(ax,v,'m0',x[v.lo.astype(int)]-(x[1]-x[0])/2,'Draw weights',RED,'s')
        ax.axhline(0,c='grey',lw=.6)
        ax.set(xlabel=label,ylabel=delta)
    axs[1].legend()
    heat(fig,axs[3],b,'means','m0','pp',15)
    save(fig,'continuous',r'Quenching and continuous inferred tides at $7\,h^{-1}$ Mpc. Panel (a) uses 0.5 dex intervals. Elsewhere $100\Delta f_{\rm Q}$ is the mass--redshift residual in percentage points. Blue assigns galaxies using posterior means; orange weights by the fraction of draws in each bin on the corresponding draw axis. Blank cells have effective count below 200. Map colour saturates at $\pm15$ points. A marginal shear trend need not persist at fixed density.')

def figureC(a,b):
    fig,axs=axes(['Matched shear thirds','After density adjustment','Matched difference','After density adjustment'])
    for i,c in enumerate(colors):
        t=subset(a,'D'+str(i))
        line(axs[0],t,'y',mid(t),['Low','Middle','High'][i],c,'os^'[i])
    axs[0].set(xlabel=den,ylabel=frac)
    axs[0].legend()
    t=subset(a,'shear')
    line(axs[1],t,'m1',mid(t),'Means',BLUE)
    t=subset(a,'shearRank')
    line(axs[1],t,'m1',t.q,'Deciles',TEAL,'s')
    axs[1].legend()
    axs[1].set(xlabel=shear,ylabel=delta)
    v,s=contrast(readout('A',True),'M2','M0','y')
    axs[2].errorbar(v.index+.25,100*v,100*s,color=RED,marker='o',ms=3,capsize=2)
    axs[2].set(xlabel=mass,ylabel='High − low (pp)')
    for ax in axs[1:3]:ax.axhline(0,c='grey',lw=.6)
    heat(fig,axs[3],b,'means','m1','pp',3)
    save(fig,'conditional',r'At fixed inferred density, does shear distinguish quenched galaxies? (a,c) Within 0.1 dex, 0.02 redshift and 0.05 overdensity cells containing at least 30 galaxies, shear thirds are weighted to a common population. Panel (c) shows $100(f_{\rm Q,high}-f_{\rm Q,low})$ with paired errors. Panels (b,d) instead show $100\Delta f_{\rm Q}$ relative to the cross-fitted model including density. Deciles use mean shear within each interval; the map saturates at $\pm3$ points. Neither estimate conditions on exact true density.')

def diagnostics(a,b):
    fig,axs=axes(['Mean assignment','Spatial error','Joint draw weights','Joint draw weights'])
    for ax,t,k,label in zip(axs,['means','means','joint','joint'],['neff','m1_se','neff','m0'],['Effective N','pp','Effective N','pp']):
        heat(fig,ax,b,t,k,label,15)
    save(fig,'support',r'Effective galaxy count $(\sum w)^2/\sum w^2$ and uncertainty. Top right: spatial error of the density-adjusted residual. Bottom right: $100\Delta f_{\rm Q}$ after mass and redshift adjustment using joint posterior probabilities (colour limit 15 percentage points). Joint weights are calculated before averaging, not products of marginals.')
    t=readout('mock')
    v=t[t.subset=='all'].drop(columns='subset').set_index(['ph','level'])
    diff=v.xs(2,level=1)-v.xs(0,level=1)
    fig,axs=axes(['True minus inferred density','True-density variance','Upper tail','Density-only responses'])
    for ax,k,lab in zip(axs,['error','variance','upper'],[r'$\Delta(\delta-\bar\delta)$',r'$\Delta\,{\rm Var}(\delta)$',r'$100\,\Delta P(\delta>2)$']):
        ax.bar(range(5),diff[k]*(100 if k=='upper' else 1),color=[BLUE]*3+[TEAL]*2)
        ax.set_ylabel(lab)
    for i,k in enumerate(['gentle','rising','saturated']):
        axs[3].plot(np.arange(5)+.15*(i-1),100*diff[k],'os^'[i],ms=4,color=colors[i],label=k.title())
    axs[3].set_ylabel('High − low (pp)')
    axs[3].legend(fontsize=7,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.15))
    for ax in axs:
        ax.axhline(0,lw=.6,c='grey')
        ax.set_xticks(range(5),[s[-3:] for s in diff.index])
        ax.axvline(2.5,c='grey',ls=':')
    save(fig,'controls',r'Abacus only. High minus low shear thirds matched by shell and inferred density, using natural weights. Left of the dotted line: development phases; right: previously opened evaluation phases. Bottom right: expected changes for three logistic responses depending only on true matter density, not simulated star formation. Phase variation is shown directly; these are not Loa jackknife errors.')

def proof():
    sys.path.insert(0,str(Path.home()/'book_chapter_dis_cdt_20260915/tools/python'))
    import pymupdf as pdf
    for stem,keys in [('primary',list(caps)[:3]),('diagnostics',list(caps)[3:])]:
        tex=''
        for key in keys:
            tex+=r'\begin{figure*}\centering\includegraphics[width=\textwidth]{'+key+r'.pdf}\caption{'+caps[key]+r'}\label{fig:tide-'+key+r'}\end{figure*}\clearpage'+'\n'
        (O/(stem+'-captions.tex')).write_text(tex)
        template=Path('efficiency_proof.tex').read_text().replace('captions.tex',stem+'-captions.tex').replace('{10}','{0}')
        (O/(stem+'.tex')).write_text(template)
        subprocess.run(['/global/common/software/nersc9/texlive/2024/bin/x86_64-linux/pdflatex','-interaction=batchmode','-halt-on-error',stem+'.tex'],cwd=O,check=True)
        doc=pdf.open(O/(stem+'.pdf'))
        assert len(doc)==len(keys)
        for page in doc:
            assert not page.get_images()
            assert 'Figure' in page.get_text()
            assert all(doc.extract_font(f[0])[3] for f in page.get_fonts() if 'DejaVu' in f[3])
            page.get_pixmap().save(str(W/f'{stem}{page.number}.png'))

if __name__=='__main__':
    compute()
    a,b=readout('A'),readout('ADraw')
    figureA(a)
    figureB(a,b)
    figureC(a,b)
    diagnostics(a,b)
    proof()
