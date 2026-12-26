"""Cross-bin contrasts with the same spatial deletion in both terms."""
from quenching_robustness import *
from paper_style import apply,WIDTH,CLASSES
import matplotlib.pyplot as plt

def contrast():
    t=pd.read_csv(DEST/'estimates.csv')
    d=pd.read_csv(DEST/'deletions.csv')
    s=t.query("regions=='original' and arm=='A'").sort_values(['z','lo'])
    old=pd.read_csv(OUT/'measurements.csv').query("panel!='h'").sort_values(['z','mass_lo'])
    print('extra restrictions',np.sum(s.used.values!=old.n_used.values))
    np.testing.assert_allclose(s[['excess','excess_se','efficiency','efficiency_se']],old[['excess','excess_se','efficiency','efficiency_se']],atol=1e-12)
    t=t.query("regions=='fixed' and arm!='fine'").set_index(['arm','z','lo']).sort_index()
    d=d.query("regions=='fixed' and arm!='fine'").set_index(['arm','z','lo','region']).sort_index()
    changes=pd.read_csv(DEST/'changes.csv')
    print('shared, lost',changes.n.sum(),changes.lost.sum())
    rows=[]
    for arm in ['A','B','C','paired15']:
        a=t.loc[arm].reset_index()
        def val(k):
            return np.vstack([t.loc[k,FIELDS].values.astype(float),d.loc[k,FIELDS].values.astype(float)])
        def row(name,b):
            b=b.sort_values(['z','lo'])
            if len(b)<2:return
            lo,hi=b.iloc[0],b.iloc[-1]
            x=val((arm,hi.z,hi.lo))-val((arm,lo.z,lo.lo))
            rows.append(dict(arm=arm,axis=name,z1=lo.z,z2=hi.z,m1=lo.lo,m2=hi.lo,**dict(zip(FIELDS,x[0])),**dict(zip([k+'_se' for k in FIELDS],se(x)))))
        for z,g in a.groupby('z'):row('mass',g)
        row('redshift',a[a.lo==11.25])
        print(arm,len(a),a.excess.min(),a.excess.max(),(a.excess>2*a.excess_se).sum())
    results=[]
    for name,x,y in [('mass',(.04,9.),(.04,11.)),('redshift',(.06,11.25),(.38,11.25)),('common_z',(.08,11.25),(.38,11.25))]:
        def trend(arm):
            return val((arm,*y))-val((arm,*x))
        for arm in ['paired15','B','C']:
            if (arm,*x) not in t.index:continue
            v=trend(arm)
            for metric,w in [('trend',v),('minus_paired15',v-trend('paired15'))]:
                results.append(dict(axis=name,test=metric,arm=arm,x=x,y=y,**dict(zip(FIELDS,w[0])),**dict(zip([k+'_se' for k in FIELDS],se(w)))))
    pd.DataFrame(results).to_csv(DEST/'differences.csv',index=False)
    out=pd.DataFrame(rows)
    out.to_csv(DEST/'endpoints.csv',index=False)
    print(out.query("axis=='redshift' or z1==.04").round(4).to_string(index=False))
    print(out.query("axis=='mass'").groupby('arm').apply(lambda g:((g.excess<0).sum(),(g.efficiency>0).sum(),len(g))))
    print(t.reset_index().query("z==.04 and lo==11")[['arm','void','sheet','filament','knot','excess','efficiency']])

if __name__=='__main__':contrast()
