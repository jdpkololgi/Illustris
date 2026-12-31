"""Occupancy only. Choose by development retention before demographic scoring."""
from halo_inputs import *
from itertools import product
spec=[(.25,.02,.05,30),(.5,.04,.1,30),(.5,.04,.2,20),(.5,.06,.2,15),(1.,.06,.25,15)]
def cell(b,width,d='d',label='M'):
    m,z,r,_=width
    return ((np.floor((b[label].values+40)/m)*1000+np.floor((b.Z.values-.01)/z))*10000+np.floor(b[d].values/r)).astype('i8')
def occupancy():
    rows=[]
    for ph in phases[:3]:
        b=pd.read_pickle(H/(ph+'.pkl'))
        for j,s in enumerate(spec):
            for v in ['dt','d']:
                _,cnt=np.unique(cell(b,s,v),return_counts=True)
                rows.append(dict(ph=ph,spec=j,axis=v,retained=cnt[cnt>=s[-1]].sum()/len(b),cells=(cnt>=s[-1]).sum()))
    a=pd.DataFrame(rows);a.to_csv(P/'occupancy.csv',index=False)
    g=a.groupby('spec').retained.min()
    # Narrowest candidate keeping at least half of each development sky.
    selected=int(g[g>=.5].index.min()) if max(g)>=.5 else len(spec)-1
    print(a,selected)
    (P/'widths.json').write_text(json.dumps(dict(spec=spec,selected=selected)))
if __name__=='__main__':occupancy()
