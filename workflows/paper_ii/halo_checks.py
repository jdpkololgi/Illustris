"""Closing QA and compact selection/provenance evidence."""
from halo_summary import *
def main():
    paths={}
    root=Path('/global/cfs/cdirs/desi/cosmosim/SecondGenMocks/AbacusSummit/CubicBox/BGS/v0.1/z0.200')
    for ph in phases:
        path=root/('AbacusSummit_base_c000_'+ph)/('BGS_box_'+ph+'.fits')
        paths[str(path)]=fitsio.FITS(str(path))[1].get_colnames()
    print(next(iter(paths.values())))
    (P/'upstream.json').write_text(json.dumps(paths,indent=2))
    b=pd.concat([get(p) for p in phases[:3]],ignore_index=True)
    raw=readcsv('common_cells.csv')
    for label,cat in [('mock',b),('Loa',pd.read_pickle(H/'loa.pkl').query('selected'))]:
        u=np.isin(cell(cat,width),raw[raw.strict].key)
        print(label,u.sum(),cat.Z.values[u].min(),cat.Z.values[u].max())
    a=readcsv('common_jk.csv.gz')
    t=a.query("sample=='strict' and bin==0 and mode=='local'")
    print(t.groupby('pop').weight.agg(['min','max']))
    for group in ['ph006','ph012','ph013','ph018','ph019']:
        assert len(readcsv(group+'_trace.csv'))>=10
    # Phase-to-phase scatter is not the spatial standard error.
    df=readcsv('demographic_contrasts.csv')
    scatter=df[(df.variant=='paired')&df.phase.isin(phases[:3])].groupby(['arm','pop'])[['mass','sat']].std()
    scatter.to_csv(P/'phase_scatter.csv')
    print(scatter)
    for arm in ['original','selected']:
        for level in [0,1]:
            v=readcsv(f'{arm}_M{level}.csv')
            x=v.pivot(index='j',columns='bin',values='residual')
            print(arm,level,'q1.0-1.1 minus 0.3-0.4',x[10][0]-x[3][0],se((x[10]-x[3]).values))
if __name__=='__main__':
    compute();main()
