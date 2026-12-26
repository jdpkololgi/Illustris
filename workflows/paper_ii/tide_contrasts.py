"""Paired descriptive contrasts and common-delete covariance."""
from tide_plot import *

def summarize(arms):
    v={}
    for k in arms:
        a=readout(k,True)
        for t,r in a.groupby('tag'):
            if t=='skill':
                for f in ['log10','log21','br10','br21']:
                    v[k+'_'+f]=r.set_index('j')[f]
            if t.startswith('cond') or t in ['simple','original','standard','densityRank','shearRank','alphaRank','resRank']:
                for f in ['y','m0','m1','emp','wide','m','z','d','q']:
                    if f not in r:continue
                    x=r.pivot(index='j',columns='lo',values=f)
                    v[k+'_'+t+'_'+f]=x.iloc[:,-1]-x.iloc[:,0]
    a=pd.DataFrame(v)
    if 'shared' in arms:
        for k in ['cond_all_y','cond_all_m1','log10','log21','br10','br21']:
            a['labels_'+k]=a['B_'+k]-a['shared_'+k]
    a.to_csv(O/'differences_jk.csv')
    c=a.iloc[1:].cov(ddof=0)*47
    c.to_csv(O/'covariance.csv')
    out=pd.DataFrame(dict(value=a.iloc[0],se=np.sqrt(np.diag(c))))
    out.to_csv(O/'differences.csv')
    print(out.loc[out.index.str.contains('cond_.*_y$|conditional_y|^A_(log|br|standard_y|original_y|cond_all_)')])
    m=readout('mock')
    x=m.set_index(['ph','subset','level'])
    d=x.xs(2,level=2)-x.xs(0,level=2)
    d.to_csv(O/'mock_differences.csv')
    print(d.xs('all',level=1).iloc[:,-5:])

if __name__=='__main__':
    summarize(sys.argv[1:])
