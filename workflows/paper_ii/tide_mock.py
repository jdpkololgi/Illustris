"""Prespecified density-only negative controls; no star formation in these tables."""
from tide_data import *
from scipy.special import expit

def controls():
    from workflows.sbi.p12_train_base_response_fmpe import theta_to_eigenvalues
    tau,mu,sd=estimator()
    assert digest(TABLE)==read(DEV/'PREPARED.json')['table_sha256']
    tab=np.load(TABLE)
    allrows=[];allpred=[]
    for path in sorted((DEV/'draws').glob('adopted_fold_rank*.npz')):
        f=np.load(path)
        a=f['samples'];m=a.mean(1,keepdims=True)
        allpred.append(theta_to_eigenvalues((m+tau*(a-m))*sd+mu))
        allrows.append(f['idx'])
    ids=np.concatenate(allrows);pred=np.concatenate(allpred)
    assert len(np.unique(ids))==len(ids)
    for ph in ['ph006','ph012','ph013']:
        j=np.load(DEV/(ph+'_rows.npz'))['idx']
        use=np.isin(ids,j)
        i=ids[use]
        np.testing.assert_array_equal(np.sort(i),np.sort(j))
        yield ph,tab['context'][i,3:7],tab['truth_eigenvalues'][i],tab['natural_weight'][i],pred[use],i
    for ph in ['ph018','ph019']:
        f=np.load(S/(ph+'.npz'))
        yield ph,f['x'],f['y'],f['w'],f['e'],f['ids']

def mock():
    rows=[]
    for ph,x,y,w,e,ids in controls():
        z=x[:,0];truth=y.sum(1);D=e.sum(2);d=D.mean(1);q=np.sqrt(4.5*e.var(2)).mean(1)
        assert (z>=.01).all() and (z<.55).all()
        np.savez(W/(ph+'_control.npz'),ids=ids,z=z,d=d,q=q,truth=truth,w=w)
        shell=np.digitize(z,[.25,.35,.45])
        for tag,sub in [('all',np.ones(len(d),bool))]+[('z'+str(j),shell==j) for j in range(4)]+[
                (k+str(j),(a>np.median(a))==j) for k,a in [('width',D.std(1)),('response',x[:,1]),('edge',x[:,3])] for j in range(2)]:
            cells=shell*10000+np.floor(d/.05).astype(int)
            for cell in np.unique(cells[sub]):
                a=np.flatnonzero(sub&(cells==cell))
                if len(a)<30:continue
                for l,i in enumerate(np.array_split(a[np.argsort(q[a])],3)):
                    t=truth[i]
                    vals=[d[i],q[i],t,t-d[i],t*t,t>2,t<0,expit(.4+.5*t),expit(-1+1.5*t),expit(1+1.5*t)]
                    rows.append(dict(ph=ph,subset=tag,cell=cell,level=l,n=len(i),wt=w[i].sum(),w2=w[i]@w[i],
                        **dict(zip('d q truth error second upper lower gentle rising saturated'.split(),np.average(vals,axis=1,weights=w[i])))))
        print(ph,len(d))
    a=pd.DataFrame(rows)
    a['variance']=a.second-a.truth**2
    a.to_csv(O/'mock_cells.csv',index=False)
    a['pop']=a.groupby(['ph','subset','cell']).wt.transform('sum')
    res=[]
    for (ph,tag,l),f in a.groupby(['ph','subset','level']):
        res.append(dict(ph=ph,subset=tag,level=l,n=f.n.sum(),neff=f['pop'].sum()**2/np.sum(f.w2*(f['pop']/f.wt)**2),
                   **dict(zip(a.columns[7:-1],np.average(f.iloc[:,7:-1],axis=0,weights=f['pop'])))))
    pd.DataFrame(res).to_csv(O/'mock.csv',index=False)

if __name__=='__main__':
    compute()
    mock()
