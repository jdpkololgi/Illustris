"""Build and inspect two-column proof from real catalogue outputs."""
from quenching_robustness import *
import subprocess
import matplotlib.pyplot as plt
from paper_style import apply, WIDTH,CLASSES
apply()
def diag():
    a=pd.read_csv(DEST/'aperture.csv').set_index('feature')
    f=plt.figure(figsize=(WIDTH,5.35),layout='constrained')
    gs=f.add_gridspec(2,6,height_ratios=[1.5,1])
    axes=[f.add_subplot(gs[0,:3]),f.add_subplot(gs[0,3:])]
    show=['SHAPE_R','fibre','FLUX_SCALE','exp','AV_CG_15','FAGN_CG_15','dn','ew','z']
    v=a.loc[show]
    ax=axes[0]
    ax.errorbar(100*v.delta,range(len(v)),xerr=100*v.error,fmt='o',ms=3,capsize=2)
    ax.set_yticks(range(len(v)),['Radius','Fibre fraction','Spectrum scale','Exponential','Attenuation','AGN fraction','4000 Å break','Hα EW','Redshift'])
    ax.axvline(0,c='grey',lw=.6)
    ax.set_xlabel('Disagreement difference (pp)')
    ax.invert_yaxis()
    t=pd.read_csv(DEST/'changes.csv')
    ax=axes[1]
    for i,z in enumerate([.04,.06,.18,.28]):
        u=t[t.z==z].sort_values('lo')
        ax.plot((u.lo+u.hi)/2,100*u.flip,marker='os^D'[i],ms=3,color=CLASSES[i],label=f'{z-.01:.2f}–{z+.01:.2f}')
    ax.legend(title='Redshift',loc='upper left',title_fontsize=8)
    ax.set(xlabel=r'$\log_{10}(M_\star/M_\odot)$',ylabel='Labels disagreeing (%)',ylim=(0,56))
    p=pd.read_csv(DEST/'spectral_precision.csv')
    for i,(key,label) in enumerate([('dn',r'$D_n(4000)$'),('ur',r'$u-r$ (mag)'),('ew',r'H$\alpha$ EW (Å)')]):
        ax=f.add_subplot(gs[1,2*i:2*i+2])
        v=p[p.feature==key].set_index('group').loc[[0,2,1],'mean_cell_median']
        ax.bar(range(3),v,color=['#653954','#b87929','#167f89'],width=.67)
        ax.set_xticks(range(3),['Both Q','Q15','Both SF'])
        ax.set_ylabel(label)
        ax.set_ylim(0,1.22*v.max())
        for j,value in enumerate(v):ax.text(j,value+.03*v.max(),f'{value:.2f}',ha='center')
    f.savefig(DEST/'disagreement.pdf')
    f.savefig(DEST/'disagreement.png',dpi=160)

caps={
'mass':r'Quenched fraction of supported Loa Bright galaxies by stellar mass and inferred tidal environment. Points show posterior-weighted fractions for $\log_{10}({\rm sSFR}/{\rm yr}^{-1})<-11$ using the five photometric and ten spectrophotometric bands. All classes share the observed mass distribution in 0.05 dex cells within each complete interval. Bars show spatial jackknife standard errors (48 regions), often smaller than the symbols. Lines join adjacent measurements only. Panels were chosen by the number of eligible intervals, not their measured fractions.',
'all':r'All eligible fixed-mass intervals, with the same selection, standardisation and errors as the four-panel figure. A single point per environment indicates that only one interval passes the completeness and population requirements.',
'fine':r'Alternative 0.1 dex intervals within the original eligible intervals. At least 1500 galaxies are required per displayed interval. Errors use one common sky partition rather than partitions fitted separately to each bin.',
'solutions':r'Changing the stellar population fit. The paired samples use identical galaxies, masses and class probabilities, changing only the quenching label. The reselected analysis also changes stellar masses and completeness. Excess is the knot minus void fraction in percentage points (pp); efficiency divides this difference by the star-forming void fraction. Each ratio is recomputed in every spatial deletion.',
'redshift':r'As in the mass comparison, for $11.25\leq\log_{10}(M_\star/M_\odot)<11.50$. Symbols are displaced slightly for visibility. Scarcity of star-forming void galaxies makes the normalised contrast uncertain at low redshift.',
'disagreement':r'Left: change in disagreement rate between the upper and lower quartiles of each observable at fixed mass and redshift. Exponential profiles are compared to other profiles; redshift is controlled for mass alone. Bars show paired spatial errors. Dust and AGN estimates come from the fit including spectra. Right: fraction changing label on identical galaxies. A spectral diagnostic is not independent of the spectrophotometric fit.',
'estimators':r'Highest minus lowest environment fractions on identical galaxies and common mass cells. For WebNet and the galaxy tidal field the extremes are knots and voids; neighbour density uses upper and lower quartiles. The galaxy field uses a zero threshold and $7\,h^{-1}$ Mpc Gaussian smoothing. Errors are not clipped, including where small reference populations destabilise the ratio. Symbols are offset horizontally.',
'magnitude':r'Separate magnitude-selected comparison at $0.0434\le z\le0.1175$, $-23\le M_r\le-21$. The same mass-matched galaxies and galaxy-density web are used in all panels. Errors are conditional spatial jackknife errors, not uncertainties from repeating the match. Only 18 sheets, 21 filaments and 19 clusters enter the final bin; all 19 clusters are quenched under the first fit, so the zero jackknife error is not evidence of certainty.'}

def proof():
    import shutil
    sys.path.insert(0,str(Path.home()/'book_chapter_dis_cdt_20260915/tools/python'))
    import pymupdf as pdf
    if (DEST/'aperture.csv').exists():diag()
    caps['disagreement']+=' Bottom: mass- and redshift-standardised averages of cell medians for galaxies quenched in both fits, quenched only with the added spectral bands (Q15), or star-forming in both. The rare reverse disagreement is tabulated separately. Spectral panels use the FastSpecFit matched subset.'
    tex=''
    for name,cap in caps.items():
        if not (DEST/(name+'.pdf')).exists(): continue
        tex+=r'\begin{figure*}\centering'+'\n'+r'\includegraphics[width=\textwidth]{'+name+r'.pdf}'+'\n'+r'\caption{'+cap+r'}\label{fig:loa-'+name+r'}\end{figure*}'+'\n'+r'\clearpage'+'\n'
    (DEST/'captions.tex').write_text(tex)
    shutil.copyfile(Path(__file__).with_name('efficiency_proof.tex'),DEST/'proof.tex')
    subprocess.run(['/global/common/software/nersc9/texlive/2024/bin/x86_64-linux/pdflatex','-halt-on-error','-interaction=batchmode','proof.tex'],cwd=DEST,check=True)
    doc=pdf.open(DEST/'proof.pdf')
    for j,page in enumerate(doc):
        print(j,page.get_text()[:55])
        page.get_pixmap(matrix=pdf.Matrix(1.2,1.2)).save(str(DEST/f'page{j+1}.png'))
        assert not page.get_images()
        assert all(doc.extract_font(f[0])[3] for f in page.get_fonts() if 'DejaVu' in f[3])
    assert len(doc)==tex.count('includegraphics')

if __name__=='__main__':proof()
