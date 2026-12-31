"""Paired spatial contrasts, reconstruction and sample diagnostics."""
from halo_demo import *
readcsv=lambda f:pd.read_csv(P/f)
def summarise(a,keys,measures):
    out=[]
    for k,v in a.groupby(keys):
        r=dict(zip(keys,k))
        g=v[v.j==0]
        if len(g)!=3:continue
        r.update(n=g.n.sum(),neff=g.neff.min())
        for f in measures:
            if f not in g or g[f].isna().all():continue
            x=v.pivot(index='j',columns='level',values=f)
            if len(x.columns)!=3:continue
            diff=x[2]-x[0]
            r.update({f:diff[0],f+'_se':se(diff.values) if len(x)==49 else np.nan})
        out.append(r)
    return pd.DataFrame(out)
def run():
    fields='Y m15 M ml Z d q dt qt mass sat gt12 gt13 gt14 p10 p50 p90'.split()
    a=readcsv('demographics_jk.csv.gz')
    demo=summarise(a,['phase','arm','variant','axis','bin','pop'],fields)
    demo.to_csv(P/'demographic_contrasts.csv',index=False)
    print(demo.query("phase=='dev' & variant=='paired'")[['arm','pop','n','mass','mass_se','sat','sat_se','M','Z','dt','d']].round(5).to_string(index=False))
    print(demo.query("phase!='dev' & variant=='paired' & pop=='all' & arm in ['A','B']")[['phase','arm','sat','sat_se','mass','mass_se']].round(4).to_string(index=False))
    print(demo.query("phase=='dev' & pop=='all' & axis=='all' & variant!='paired'")[['variant','arm','n','sat','mass']].round(4).to_string(index=False))
    p=a.query("variant=='paired' & pop=='all'")
    pairs=[]
    for (ph,),v in p.groupby(['phase']):
        for field in ['mass','sat']:
            x=v.pivot(index='j',columns=['arm','level'],values=field)
            for first,last in ['AB','AC','BD','AD','CB','CD']:
                val=x[last,2]-x[last,0]-x[first,2]+x[first,0]
                pairs.append(dict(phase=ph,metric=field,change=last+'-'+first,value=val[0],se=se(val.values)))
    pd.DataFrame(pairs).to_csv(P/'paired_inference.csv',index=False)
    l=[];diffs={}
    for k in ['mass','lum','paired_mass','paired_lum','bright','joint','draw']:
        v=readcsv(k+'_jk.csv')
        l.append(summarise(v.assign(sample=k),['sample','axis','bin'],fields))
        y=v.query("axis=='all'").pivot(index='j',columns='level',values='Y')
        diffs[k]=y[2]-y[0]
    r=pd.concat(l);r.to_csv(P/'loa_contrasts.csv',index=False)
    print(r.query("axis=='all'").round(6).to_string(index=False))
    diff=diffs['paired_lum']-diffs['paired_mass']
    print('paired',diff[0],se(diff.values))
    assert (P/'paired_lum_ids.txt').read_text()==(P/'paired_mass_ids.txt').read_text()
    pd.DataFrame(diffs).assign(change=diff).to_csv(P/'paired_loa.csv')
    v=readcsv('common_jk.csv.gz')
    r=summarise(v,['pop','mode','sample','bin'],fields)
    r.to_csv(P/'common_contrasts.csv',index=False)
    print(r.query("bin==0")[['pop','sample','mode','n','neff','Y','Y_se','mass','mass_se','sat','sat_se','M','Z','d','q','dt']].round(5).to_string(index=False))
if __name__=='__main__':run()
