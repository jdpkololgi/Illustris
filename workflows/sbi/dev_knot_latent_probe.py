"""Paired held-phase probes in a single frozen encoder coordinate system."""
import os,sys,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import json

def run(out):
    assert os.environ.get('SLURM_STEP_ID') is not None
    root=Path(os.environ['SCRATCH'])/'abacus/p12a_lowz_development_summaries_61930825'
    datasets=[];edges=np.array([-np.inf,0,.1,.15,.20,.25,.35,np.inf]);checks=[]
    for ph in ['ph006','ph012','ph013']:
        dr=root/ph;rec=json.loads((dr/'OOF_SUMMARY_COMPLETE.json').read_text())
        assert rec['pass'] and ph not in rec['training_phases'];checks.append(rec['checkpoint_sha256'])
        def take(name):return np.load(dr/(name+'.npy'),mmap_mode='r')
        ix=np.sort(np.random.default_rng(241).choice(rec['rows'],250000,False))
        y=(take('truth_eigenvalues')[ix]>.2).sum(1);k=y>=2;ix=ix[k]
        x=take('base_prediction_eigenvalues')[ix];h=take('latent_32d')[ix]
        datasets.append((x,h,y[k]==3))
    assert len(set(checks))==1
    xx,hh,yy=datasets[0];models=[]
    for features in [xx,np.column_stack((xx,hh))]:
        model=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,learning_rate=.08,random_state=1)
        models.append(model.fit(features,yy))
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained');records=[]
    for ph,(x,h,y),ax in zip(['ph012','ph013'],datasets[1:],axes):
        sc=[m.predict_proba(features)[:,1] for m,features in zip(models,[x,np.column_stack((x,h))])]
        vals=[[],[]]
        for j,(l,r) in enumerate(zip(edges,edges[1:])):
            k=(x[:,0]>=l)&(x[:,0]<r)
            auc=[roc_auc_score(y[k],s[k]) if min(y[k].sum(),(~y[k]).sum())>=15 else np.nan for s in sc]
            records.append([ph,l,r,k.sum(),y[k].sum(),*auc])
            for v,a in zip(vals,auc):v.append(a)
        for v,label in zip(vals,['3 eigenvalue predictions','3 predictions + 32 features']):ax.plot(range(7),v,'o-',label=label)
        ax.set(xticks=range(7),xticklabels=['<0','0–.1','.1–.15','.15–.2','.2–.25','.25–.35','≥.35'],xlabel='Predicted λ₁ bin',title=ph,ylim=(.45,1));ax.tick_params(axis='x',rotation=35);ax.axhline(.5,color='grey',ls=':')
    axes[0].set_ylabel('Knot vs filament ROC AUC');axes[0].legend(fontsize=8)
    fig.suptitle('Frozen full encoder · probes fitted on ph006 · held-phase discrimination')
    fig.savefig(out/'dev_latent.png',dpi=160)
    with (out/'dev_latent.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['phase','lambda1_low','lambda1_high','rows','knots','auc_baseline','auc_augmented']);w.writerows(records)

if __name__=='__main__':run(Path(sys.argv[1]))
