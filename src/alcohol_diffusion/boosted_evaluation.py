"""V6 development: boosting and diverse-model averaging, fully grouped selection.

This is an adaptive continuation on the same cohort, not an untouched validation
study. Protocol and grid are written before outer evaluation. No random-row
validation or early stopping is used. The high-level-weighted candidates change
training loss only; no target-dependent inference rule is permitted.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from .cross_context import balanced_score,summary_stats,fit as fit_trees
from .nested_evaluation import columns,weights,paired_bootstrap
from .experiments import save_json

class Blend:
    def __init__(self,components):self.components=components
    def predict(self,X):
        with threadpool_limits(limits=2):
            return sum(w*np.maximum(0,m.predict(X[c])) for w,m,c in self.components)

def candidates():
    return [{'kind':'boost','family':f,'leaves':n,'high_weight':w} for f in ['sensor','hybrid'] for n in [7,15] for w in [1.,3.]] + [{'kind':'trees','family':'hybrid','leaf':5,'weighting':'uniform'}]

def fit(table,spec):
    if spec['kind']=='blend':
        m,c=fit(table,spec['boost']);e,ec=fit(table,spec['trees'])
        return Blend([(.5,m,c),(.5,e,ec)]),sorted(set(c+ec))
    if spec['kind']=='trees':return fit_trees(table,spec)
    cols=columns(table,spec['family']);w=weights(table.group)*np.where(table.target>.06,spec['high_weight'],1.)
    # Preserve equal group total weight after emphasizing high values.
    sums=pd.Series(w).groupby(table.group.reset_index(drop=True)).transform('sum').to_numpy()
    w=w/sums;w*=len(w)/w.sum()
    model=HistGradientBoostingRegressor(loss='squared_error',max_iter=250,max_leaf_nodes=spec['leaves'],min_samples_leaf=20,
        learning_rate=.05,l2_regularization=1.,early_stopping=False,random_state=307)
    with threadpool_limits(limits=2):model.fit(table[cols],table.target,sample_weight=w)
    return model,cols

def predict(model,cols,table):
    with threadpool_limits(limits=2):return np.maximum(0,model.predict(table[cols]))

def inner(table):
    choices=candidates();splits=list(GroupKFold(3,shuffle=True,random_state=6407).split(table,groups=table.group));predictions=[];scores=[]
    for spec in choices:
        p=np.full(len(table),np.nan)
        for tr,va in splits:
            a=table.iloc[tr].reset_index(drop=True);b=table.iloc[va];assert set(a.group).isdisjoint(b.group)
            m,c=fit(a,spec);p[va]=predict(m,c,b)
        predictions.append(p);scores.append({'spec':spec,'score':balanced_score(table,p)})
    for spec,p in zip(choices[:-1],predictions[:-1]):
        blended=(p+predictions[-1])/2
        scores.append({'spec':{'kind':'blend','boost':spec,'trees':choices[-1]},'score':balanced_score(table,blended)})
    return scores

def run(features,v5,out):
    folder=Path(out);folder.mkdir(parents=True,exist_ok=True);t=pd.read_pickle(features).reset_index(drop=True);v5=Path(v5)
    protocol={'version':'6.0','source':'adaptive internal development on the same public cohort; external confirmation still required',
      'feature_hash':hashlib.sha256(Path(features).read_bytes()).hexdigest(),'outer_seed':20261124,'inner_seed':6407,'outer_folds':5,'inner_folds':3,
      'candidates':candidates(),'ensemble':'also score a 50:50 mean of each booster and the fixed ExtraTrees candidate using inner out-of-fold predictions',
      'selection':'equal mean of lab, positive-field and zero-field participant-macro MAE; unchanged from v5',
      'boosting':'250 iterations, learning_rate .05, min_leaf 20, L2=1, no early stopping; optional high-level weight 3 above .06 g/dL, normalized within participant'}
    path=folder/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:raise ValueError('protocol mismatch')
    save_json(path,protocol);records=[];folds=[]
    for k,(tr,te) in enumerate(GroupKFold(5,shuffle=True,random_state=20261124).split(t,groups=t.group)):
        print('Boosted outer fold',k+1,flush=True);a=t.iloc[tr].reset_index(drop=True);b=t.iloc[te].reset_index(drop=True)
        sp=folder/f'fold_{k}_inner.json'
        if sp.exists():scores=json.loads(sp.read_text())
        else:scores=inner(a);save_json(sp,scores)
        winners={kind:min([s for s in scores if s['spec']['kind']==kind],key=lambda s:s['score']) for kind in ['boost','trees','blend']}
        best=min(scores,key=lambda s:s['score']);r=b[['pid','group','episode','context','time_s','target']].copy();r['fold']=k
        for kind,w in winners.items():
            model,cols=fit(a,w['spec']);r[kind+'_prediction']=predict(model,cols,b)
            joblib.dump({'model':model,'columns':cols,'spec':w['spec'],'train_groups':sorted(a.group.unique()),'test_groups':sorted(b.group.unique()),'version':'6.0'},folder/f'fold_{k}_{kind}.joblib')
        r['selected_prediction']=r[best['spec']['kind']+'_prediction'];r['selected_family']=best['spec']['kind']
        prior=pd.read_csv(v5/f'fold_{k}_predictions.csv',dtype={'group':str,'pid':str})
        assert list(prior.group)==list(b.group) and list(prior.episode)==list(b.episode) and np.allclose(prior.target,b.target) and np.allclose(prior.time_s,b.time_s)
        for col in ['shift_prediction','mean_prediction','zero_prediction']:r[col]=prior[col].to_numpy()
        r['v5_prediction']=prior.selected_prediction.to_numpy()
        r.to_csv(folder/f'fold_{k}_predictions.csv',index=False);records.append(r)
        folds.append({'fold':k,'train_groups':sorted(a.group.unique()),'test_groups':sorted(b.group.unique()),'selected':best})
        print('Completed boosted fold',k+1,flush=True)
    r=pd.concat(records,ignore_index=True);r.to_csv(folder/'out_of_fold_predictions.csv',index=False);save_json(folder/'folds.json',folds)
    subsets={'all':r,'lab':r[r.context=='lab'],'field':r[r.context=='field'],'field_positive':r[(r.context=='field')&(r.target>0)],'field_zero':r[(r.context=='field')&(r.target==0)],'high_above_0_06':r[r.target>.06]}
    metrics={section:{name:summary_stats(d,name+'_prediction') for name in ['selected','boost','trees','blend','shift','v5','mean','zero']} for section,d in subsets.items()}
    summary={'status':protocol['source'],'metrics':metrics,'selected_families':[f['selected']['spec'] for f in folds],
        'pass_overall_baseline_gate':metrics['all']['selected']['bootstrap']['baseline_minus_model_macro_mae_95_ci'][0]>0,
        'pass_positive_field_baseline_gate':metrics['field_positive']['selected']['bootstrap']['baseline_minus_model_macro_mae_95_ci'][0]>0,
        'comparison_with_v5':{name:paired_bootstrap(d,'selected_prediction','v5_prediction') for name,d in subsets.items()}}
    save_json(folder/'metrics.json',summary)
    final=inner(t);save_json(folder/'final_selection.json',final);best=min(final,key=lambda s:s['score']);model,cols=fit(t,best['spec'])
    joblib.dump({'model':model,'columns':cols,'spec':best['spec'],'version':'6.0','feature_version':'4.0','status':protocol['source'],'train_groups':sorted(t.group.unique())},folder/'development_estimator.joblib')
    return {k:{name:metrics[k][name]['macro_mae'] for name in ['selected','shift','v5']} for k in metrics}
