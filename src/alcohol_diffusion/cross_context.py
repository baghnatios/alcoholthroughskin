"""Development extension: representative lab + measured field supervision.

Every outer split holds out complete participant groups across both contexts.
Inner selection balances laboratory, positive field, and zero field regimes to
avoid selecting a model merely because sober observations are common.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator,RegressorMixin
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier
from .nested_evaluation import weights,macro_mae,columns,fit_shift,predict_shift,paired_bootstrap,train as legacy_train,predict as legacy_predict
from .experiments import save_json

def assemble(lab_features,field_data,field_results,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);lab=pd.read_pickle(lab_features);lab['context']='lab'
    folder=Path(field_data);audit=json.loads((folder/'audit.json').read_text());frames=[]
    for meta in audit['episodes']:
        features=pd.read_pickle(Path(field_results)/'feature_cache'/f"{meta['id']}.pkl")
        with np.load(folder/f"{meta['id']}.npz") as z:
            features['target']=z['breath'];features['time_s']=z['breath_time'];support=z['support']
        features['pid']=meta['pid'];features['group']=meta['group'];features['episode']=meta['id'];features['context']='field';frames.append(features.loc[support].copy())
    field=pd.concat(frames,ignore_index=True)
    # A valid transfer run already computed all PDE features for these records.
    missing=set(lab.columns)-set(field.columns)
    if missing:raise ValueError(f'field features missing columns: {missing}')
    table=pd.concat([lab,field[lab.columns]],ignore_index=True);table.to_pickle(out/'combined_features.pkl')
    save_json(out/'manifest.json',{'lab_rows':len(lab),'field_rows':len(field),'total_rows':len(table),'participant_groups':int(table.group.nunique()),'source':'same published study, actual breath observations only','lab_field_overlap':'excluded all lab session spans +/-2h from field records','metadata_not_predictors':['context','pid','group','episode','time_s','target']})
    return table

def regimes(table):
    return np.where(table.context=='lab','lab',np.where(table.target>0,'field_positive','field_zero'))

def sample_weights(table,scheme):
    if scheme=='uniform':return weights(table.group)
    reg=regimes(table);df=pd.DataFrame({'g':table.group.to_numpy(),'r':reg})
    count=df.groupby(['g','r']).g.transform('size').to_numpy();nr=df.groupby('g').r.transform('nunique').to_numpy()
    w=1/(count*nr);return w*len(w)/w.sum()

def balanced_score(table,prediction):
    r=regimes(table);scores=[]
    for name in ['lab','field_positive','field_zero']:
        s=r==name
        if s.any():scores.append(macro_mae(table.target.to_numpy()[s],np.asarray(prediction)[s],table.group.to_numpy()[s]))
    return float(np.mean(scores))

class HurdleRegressor(RegressorMixin,BaseEstimator):
    """Zero-versus-positive classifier followed by positive-only regression.

    Threshold is selected in grouped inner CV. Class probabilities are model
    scores, not asserted calibrated clinical probabilities.
    """
    def __init__(self,threshold=.5,leaf=5,n_estimators=200,random_state=307):
        self.threshold=threshold;self.leaf=leaf;self.n_estimators=n_estimators;self.random_state=random_state
    def fit(self,X,y,sample_weight=None):
        y=np.asarray(y);positive=y>0
        args={'n_estimators':self.n_estimators,'min_samples_leaf':self.leaf,'max_features':.7,'random_state':self.random_state,'n_jobs':2}
        self.classifier_=ExtraTreesClassifier(**args).fit(X,positive.astype(int),sample_weight=sample_weight)
        self.positive_=ExtraTreesRegressor(**args).fit(X[positive],y[positive],sample_weight=None if sample_weight is None else sample_weight[positive])
        self.n_features_in_=X.shape[1];return self
    def predict(self,X):
        classes=list(self.classifier_.classes_)
        p=self.classifier_.predict_proba(X)[:,classes.index(1)] if 1 in classes else np.zeros(len(X))
        return np.where(p>=self.threshold,np.maximum(0,self.positive_.predict(X)),0.)

def candidates():
    out=[{'family':family,'leaf':leaf,'weighting':w} for family in ['sensor','hybrid','physics'] for leaf in [5,15] for w in ['uniform','balanced']]
    out += [{'family':'hurdle','leaf':5,'threshold':v,'weighting':'uniform'} for v in [.3,.5,.7]]
    return out

def fit(table,spec):
    cols=columns(table,'hybrid' if spec['family']=='hurdle' else spec['family'])
    reg=HurdleRegressor(threshold=spec['threshold'],leaf=spec['leaf']) if spec['family']=='hurdle' else ExtraTreesRegressor(n_estimators=200,min_samples_leaf=spec['leaf'],max_features=.7,random_state=307,n_jobs=2)
    model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),reg);last=list(model.named_steps)[-1]
    model.fit(table[cols],table.target,**{f'{last}__sample_weight':sample_weights(table,spec['weighting'])})
    return model,cols

def inner(training,choices):
    scores=[];splits=list(GroupKFold(3,shuffle=True,random_state=6407).split(training,groups=training.group))
    for spec in choices:
        pred=np.full(len(training),np.nan)
        for tr,va in splits:
            a=training.iloc[tr];b=training.iloc[va];assert set(a.group).isdisjoint(b.group)
            model,cols=fit(a,spec);pred[va]=np.maximum(0,model.predict(b[cols]))
        scores.append({'spec':spec,'balanced_score':balanced_score(training,pred),'macro_mae':macro_mae(training.target,pred,training.group)})
    return scores

def summary_stats(table,col):
    e=table[col]-table.target
    return {'observations':len(table),'groups':int(table.group.nunique()),'macro_mae':macro_mae(table.target,table[col].to_numpy(),table.group),'pooled_mae':float(abs(e).mean()),'pooled_rmse':float(np.sqrt(np.mean(e**2))),'bias':float(e.mean()),'fraction_within_0_01':float((abs(e)<=.01).mean()),'fraction_within_0_02':float((abs(e)<=.02).mean()),'bootstrap':paired_bootstrap(table,col)}

def run(features,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);t=pd.read_pickle(features);choices=candidates();allrows=[];folds=[]
    protocol={'version':'5.0','outer_folds':5,'inner_folds':3,'outer_seed':20261124,'inner_seed':6407,'candidates':choices,'selection':'equal-weight mean of group-macro MAE in lab / positive field / zero field observations','source':'same cohort after exploratory field-transfer failure; internal development evidence, not external confirmation','metadata_not_features':['context','pid','group','episode','time_s'],'feature_hash':hashlib.sha256(Path(features).read_bytes()).hexdigest()}
    path=out/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:raise ValueError('protocol mismatch')
    save_json(path,protocol)
    for k,(tr,te) in enumerate(GroupKFold(5,shuffle=True,random_state=20261124).split(t,groups=t.group)):
        a=t.iloc[tr].reset_index(drop=True);b=t.iloc[te].reset_index(drop=True);assert set(a.group).isdisjoint(b.group)
        print('Combined-context outer fold',k+1,flush=True);scorepath=out/f'fold_{k}_inner.json'
        if scorepath.exists():scores=json.loads(scorepath.read_text())
        else:scores=inner(a,choices);save_json(scorepath,scores)
        winners={family:min([s for s in scores if s['spec']['family']==family],key=lambda s:s['balanced_score']) for family in ['sensor','hybrid','physics','hurdle']}
        selected=min([winners[n] for n in ['sensor','hybrid','hurdle']],key=lambda s:s['balanced_score'])['spec']['family']
        pred=b[['pid','group','episode','context','time_s','target']].copy();pred['fold']=k
        for name,winner in winners.items():
            model,cols=fit(a,winner['spec']);pred[name+'_prediction']=np.maximum(0,model.predict(b[cols]))
            joblib.dump({'model':model,'columns':cols,'spec':winner['spec'],'train_groups':sorted(a.group.unique()),'test_groups':sorted(b.group.unique()),'feature_version':'4.0','version':'5.0'},out/f'fold_{k}_{name}.joblib')
        pred['selected_prediction']=pred[selected+'_prediction'];pred['selected_family']=selected
        base=fit_shift(a);pred['shift_prediction']=predict_shift(base,b);pred['mean_prediction']=np.average(a.target,weights=weights(a.group));pred['zero_prediction']=0.
        # Is representative training the source of improvement? Freeze the v4
        # hybrid specification and train it on lab data of these same groups.
        lab=a[a.context=='lab'];labmodel,labcols=legacy_train(lab,{'family':'hybrid','leaf':5,'max_features':.7})
        pred['lab_only_prediction']=legacy_predict(labmodel,labcols,b)
        allrows.append(pred);pred.to_csv(out/f'fold_{k}_predictions.csv',index=False)
        folds.append({'fold':k,'train_groups':sorted(a.group.unique()),'test_groups':sorted(b.group.unique()),'selected':selected,'winners':winners,'baseline':base})
        print('Completed combined fold',k+1,flush=True)
    r=pd.concat(allrows,ignore_index=True);r.to_csv(out/'out_of_fold_predictions.csv',index=False);save_json(out/'folds.json',folds)
    sections={'all':r,'lab':r[r.context=='lab'],'field':r[r.context=='field'],'field_positive':r[(r.context=='field')&(r.target>0)],'field_zero':r[(r.context=='field')&(r.target==0)],'high_above_0_06':r[r.target>.06]}
    metrics={name:{model:summary_stats(d,model+'_prediction') for model in ['selected','hybrid','sensor','physics','hurdle','shift','mean','zero','lab_only']} for name,d in sections.items()}
    summary={'status':protocol['source'],'selected_families':[f['selected'] for f in folds],'metrics':metrics,
             'hybrid_vs_sensor':paired_bootstrap(r,'hybrid_prediction','sensor_prediction')}
    selected=metrics['all']['selected'];summary['pass_overall_baseline_gate']=selected['bootstrap']['baseline_minus_model_macro_mae_95_ci'][0]>0
    summary['pass_positive_field_baseline_gate']=metrics['field_positive']['selected']['bootstrap']['baseline_minus_model_macro_mae_95_ci'][0]>0
    save_json(out/'metrics.json',summary)
    # All-data development fit only after nested evaluation.
    final=inner(t,[s for s in choices if s['family'] in ['sensor','hybrid','hurdle']]);save_json(out/'final_selection.json',final);best=min(final,key=lambda s:s['balanced_score']);model,cols=fit(t,best['spec'])
    joblib.dump({'model':model,'columns':cols,'spec':best['spec'],'feature_version':'4.0','version':'5.0','status':protocol['source'],'train_groups':sorted(t.group.unique())},out/'development_estimator.joblib')
    return {'selected_families':summary['selected_families'],'overall':metrics['all']['selected'],'lab':metrics['lab']['selected'],'field_positive':metrics['field_positive']['selected'],'field_zero':metrics['field_zero']['selected'],'high':metrics['high_above_0_06']['selected'],'overall_pass':summary['pass_overall_baseline_gate'],'field_positive_pass':summary['pass_positive_field_baseline_gate']}
