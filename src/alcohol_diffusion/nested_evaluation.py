"""Nested, participant-grouped evaluation of sensor and PDE-feature estimators.

Outer held-out groups are excluded from preprocessing, hyperparameter tuning,
family selection and calibration. Development on the same cohort in previous
versions is disclosed: this is stronger internal evidence, not external validation.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from .experiments import save_json

def columns(table,family):
    if family=='ridge' or family=='sensor':prefix=('r_','c_')
    elif family=='hybrid':prefix=('r_','c_','p_')
    elif family=='physics':prefix=('p_',)
    elif family=='tac_only':prefix=('r_',)
    else:raise ValueError(f'unknown family {family}')
    return [c for c in table.columns if c.startswith(prefix)]

def weights(groups):
    s=pd.Series(groups);counts=s.value_counts();w=s.map(lambda g:1/counts[g]).to_numpy()
    return w*len(w)/w.sum()

def macro_mae(y,p,groups):
    return float(pd.DataFrame({'g':groups,'error':abs(np.asarray(y)-p)}).groupby('g').error.mean().mean())

def specs():
    candidates=[]
    for family in ['sensor','hybrid','physics','tac_only']:
        for leaf,mf in [(5,.7),(15,1.),(30,1.)]:candidates.append({'family':family,'leaf':leaf,'max_features':mf})
    for alpha in [1.,100.,10000.]:candidates.append({'family':'ridge','alpha':alpha})
    return candidates

def estimator(spec,seed=307):
    if spec['family']=='ridge':
        return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=spec['alpha']))
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
        ExtraTreesRegressor(n_estimators=200,min_samples_leaf=spec['leaf'],max_features=spec['max_features'],random_state=seed,n_jobs=2))

def train(table,spec):
    cols=columns(table,spec['family']);m=estimator(spec);step=list(m.named_steps)[-1]
    m.fit(table[cols],table.target,**{f'{step}__sample_weight':weights(table.group)})
    return m,cols

def predict(model,cols,table):return np.maximum(0,model.predict(table[cols]))

def fit_shift(table):
    """Simple retrospectively shifted sensor baseline, equal group weighting."""
    best=None;w=weights(table.group);y=table.target.to_numpy()
    for col in [c for c in table if c.startswith('shift_')]:
        v=table[col].to_numpy(float);median=float(np.nanmedian(v)) if np.isfinite(v).any() else 0.;x=np.where(np.isfinite(v),v,median)
        X=np.column_stack([x,np.ones(len(x))]);coef=np.linalg.lstsq(X*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0]
        # A negative gain is not a meaningful positive source/sensor calibration.
        if coef[0]<0:coef=np.array([0,np.average(y,weights=w)])
        score=macro_mae(y,np.maximum(0,X@coef),table.group)
        row={'column':col,'median':median,'slope':float(coef[0]),'intercept':float(coef[1]),'score':score}
        if best is None or score<best['score']:best=row
    return best

def predict_shift(fit,table):
    x=table[fit['column']].fillna(fit['median']).to_numpy()
    return np.maximum(0,fit['slope']*x+fit['intercept'])

def tune_inner(training,candidates,n_splits=3,seed=1407):
    splitter=GroupKFold(n_splits=n_splits,shuffle=True,random_state=seed);scores=[]
    splits=list(splitter.split(training,groups=training.group))
    for spec in candidates:
        preds=np.full(len(training),np.nan)
        for tr,va in splits:
            a=training.iloc[tr];b=training.iloc[va]
            assert set(a.group).isdisjoint(b.group)
            model,cols=train(a,spec);preds[va]=predict(model,cols,b)
        scores.append({'spec':spec,'macro_mae':macro_mae(training.target,preds,training.group),'pooled_rmse':float(np.sqrt(np.mean((training.target-preds)**2)))})
    return scores

def paired_bootstrap(table,prediction,baseline='shift_prediction',seed=307,n=2000):
    per=table.assign(model_abs=abs(table[prediction]-table.target),base_abs=abs(table[baseline]-table.target),squared=(table[prediction]-table.target)**2).groupby('group')[['model_abs','base_abs','squared']].mean()
    rng=np.random.default_rng(seed);a=per.to_numpy();samples=a[rng.integers(0,len(a),size=(n,len(a)))].mean(axis=1)
    return {'macro_mae_95_ci':np.quantile(samples[:,0],[.025,.975]).tolist(),'macro_rmse_95_ci':np.quantile(np.sqrt(samples[:,2]),[.025,.975]).tolist(),
            'baseline_minus_model_macro_mae_95_ci':np.quantile(samples[:,1]-samples[:,0],[.025,.975]).tolist(),'clusters':len(per),'resamples':n}

def run(features,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);table=pd.read_pickle(features);candidates=specs()
    outer=GroupKFold(n_splits=5,shuffle=True,random_state=20261123)
    protocol={'version':'4.0','outer_folds':5,'inner_folds':3,'outer_seed':20261123,'inner_seed':1407,'candidates':candidates,'selection':'minimum participant-macro MAE within inner grouped CV',
        'primary_algorithm':'choose between sensor, hybrid and ridge families by inner CV only',
        'ablations':['physics-only features','TAC-only features without temperature or motion'],
        'accuracy_criteria':['paired participant bootstrap improvement over shift baseline excludes zero','also improve over training-mean baseline','report absolute error, no universal accuracy claim'],
        'status':'prespecified nested CV after earlier development on this cohort; independent external confirmation remains necessary',
        'features_sha256':hashlib.sha256(Path(features).read_bytes()).hexdigest()}
    protocolpath=out/'protocol.json'
    if protocolpath.exists() and json.loads(protocolpath.read_text())!=protocol:raise ValueError('existing protocol differs; use new output folder')
    save_json(protocolpath,protocol);allrows=[];folds=[]
    for fold,(tr,te) in enumerate(outer.split(table,groups=table.group)):
        a=table.iloc[tr].reset_index(drop=True);b=table.iloc[te].reset_index(drop=True)
        assert set(a.group).isdisjoint(b.group)
        print('Outer fold',fold+1,'train groups',a.group.nunique(),'test groups',b.group.nunique(),flush=True)
        scorepath=out/f'fold_{fold}_inner.json'
        if scorepath.exists():scores=json.loads(scorepath.read_text())
        else:scores=tune_inner(a,candidates);save_json(scorepath,scores)
        winners={family:min([r for r in scores if r['spec']['family']==family],key=lambda r:r['macro_mae']) for family in ['sensor','hybrid','ridge','physics','tac_only']}
        selected=min([winners[x] for x in ['sensor','hybrid','ridge']],key=lambda r:r['macro_mae'])['spec']['family']
        pred=b[['pid','group','episode','time_s','target']].copy();pred['fold']=fold
        for family,win in winners.items():
            model,cols=train(a,win['spec']);pred[family+'_prediction']=predict(model,cols,b)
            joblib.dump({'model':model,'columns':cols,'spec':win['spec'],'train_groups':sorted(a.group.unique()),'test_groups':sorted(b.group.unique())},out/f'fold_{fold}_{family}.joblib')
        pred['selected_prediction']=pred[selected+'_prediction'];pred['selected_family']=selected
        shift=fit_shift(a);pred['shift_prediction']=predict_shift(shift,b);pred['mean_prediction']=np.average(a.target,weights=weights(a.group))
        pred.to_csv(out/f'fold_{fold}_predictions.csv',index=False);allrows.append(pred)
        folds.append({'fold':fold,'train_groups':sorted(a.group.unique()),'test_groups':sorted(b.group.unique()),'selected':selected,'winners':winners,'shift':shift})
        # Do not print outer errors while choosing later folds; their procedures are frozen.
        print('Completed outer fold',fold+1,flush=True)
    result=pd.concat(allrows,ignore_index=True);result.to_csv(out/'out_of_fold_predictions.csv',index=False);save_json(out/'folds.json',folds)
    metrics={}
    for name in ['selected','sensor','hybrid','ridge','physics','tac_only','shift','mean']:
        col=name+'_prediction';err=result[col]-result.target
        metrics[name]={'macro_mae':macro_mae(result.target,result[col].to_numpy(),result.group),'pooled_mae':float(abs(err).mean()),'pooled_rmse':float(np.sqrt(np.mean(err**2))),'bias':float(err.mean()),'bootstrap':paired_bootstrap(result,col)}
    summary={'status':protocol['status'],'rows':len(result),'episodes':int(result.episode.nunique()),'participant_groups':int(result.group.nunique()),'models':metrics,
             'selected_families':[f['selected'] for f in folds]}
    chosen=metrics['selected'];summary['pass_baseline_gate']=bool(chosen['bootstrap']['baseline_minus_model_macro_mae_95_ci'][0]>0 and chosen['macro_mae']<metrics['mean']['macro_mae'])
    # Hybrid contribution must beat the sensor-only ablation, not just a weak baseline.
    summary['hybrid_minus_sensor_comparison']=paired_bootstrap(result,'hybrid_prediction','sensor_prediction')
    save_json(out/'metrics.json',summary)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    names=['mean','shift','physics','sensor','hybrid','selected'];values=[metrics[n]['macro_mae'] for n in names]
    cis=[metrics[n]['bootstrap']['macro_mae_95_ci'] for n in names]
    ax[0].bar(names,values,color=['gray','gray','#77aabd','#147d92','#bd593a','#17365c']);ax[0].errorbar(range(len(names)),values,yerr=np.array([[v-c[0] for v,c in zip(values,cis)],[c[1]-v for v,c in zip(values,cis)]]),fmt='none',ecolor='black',capsize=3);ax[0].set(ylabel='Participant-macro MAE (g/dL)',title='Nested group CV; 95% participant bootstrap')
    ax[1].scatter(result.target,result.selected_prediction,s=8,alpha=.2);mx=max(result.target.max(),result.selected_prediction.max());ax[1].plot([0,mx],[0,mx],color='black',ls='--');ax[1].set(xlabel='Measured breath equivalent (g/dL)',ylabel='Out-of-fold estimate (g/dL)',title='Every participant predicted out of sample')
    fig.savefig(out/'nested_accuracy.png',dpi=180);plt.close(fig)
    # Fit deployable development model only AFTER nested evaluation. Final choice
    # is made by grouped inner CV across all data, not outer-test winner counts.
    final_scores=tune_inner(table,[s for s in candidates if s['family'] in ['sensor','hybrid','ridge']]);save_json(out/'final_selection.json',final_scores)
    final=min(final_scores,key=lambda r:r['macro_mae']);model,cols=train(table,final['spec'])
    joblib.dump({'model':model,'columns':cols,'spec':final['spec'],'feature_version':'4.0','status':protocol['status']},out/'development_estimator.joblib')
    return summary
