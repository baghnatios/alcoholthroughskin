"""Chronological per-person calibration on top of out-of-group predictions.

The first eligible session supplies calibration labels and is not scored.
Shrinkage strength is selected using only outer-training groups. Later sessions
of outer-test groups are evaluated without refitting. Numeric-ID aliases are
grouped for training, but distinct exported IDs are not assumed identical for
personal calibration.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.model_selection import GroupKFold
from .nested_evaluation import train,predict,macro_mae,paired_bootstrap
from .experiments import save_json

def affine_fit(pred,truth,strength):
    # Normalize both axes into units of 0.05 g/dL; identity prior [1,0].
    X=np.column_stack([np.asarray(pred)/.05,np.ones(len(pred))]);y=np.asarray(truth)/.05
    A=np.vstack([X,np.sqrt(strength)*np.eye(2)]);rhs=np.r_[y,np.sqrt(strength)*np.array([1.,0.])]
    fit=lsq_linear(A,rhs,bounds=([0,-np.inf],[np.inf,np.inf]),method='bvls')
    return fit.x

def chronological_predictions(table,episode_order,strength):
    rows=[]
    for pid,g in table.groupby('pid'):
        episodes=sorted(g.episode.unique(),key=lambda e:episode_order[e])
        if len(episodes)<2:continue
        calibration=g[g.episode==episodes[0]]
        if len(calibration)<4:continue
        coef=affine_fit(calibration.base_prediction,calibration.target,strength)
        follow=g[g.episode.isin(episodes[1:])].copy()
        follow['personal_prediction']=np.maximum(0,coef[0]*follow.base_prediction+.05*coef[1])
        follow['calibration_episode']=episodes[0];follow['personal_slope']=coef[0];follow['personal_offset']=.05*coef[1];follow['strength']=strength
        rows.append(follow)
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()

def run(features,processed,nested,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);nested=Path(nested)
    t=pd.read_pickle(features);folds=json.loads((nested/'folds.json').read_text());audit=json.loads((Path(processed)/'audit.json').read_text());order={e['id']:e['t0'] for e in audit['episodes']}
    strengths=[2.,10.,30.,100.];records=[];choices=[]
    save_json(out/'protocol.json',{'first_session':'calibration only, not scored','later_sessions':'score with frozen personal affine adjustment','strengths':strengths,'selection':'grouped inner OOF predictions in outer training cohort','prior':'shrink slope/offset toward identity','scope':'same-person later-session accuracy, not calibration-free accuracy'})
    original=pd.read_csv(nested/'out_of_fold_predictions.csv',dtype={'pid':str,'group':str})
    for f in folds:
        trainrows=t[t.group.isin(f['train_groups'])].reset_index(drop=True);spec=f['winners'][f['selected']]['spec']
        oof=np.full(len(trainrows),np.nan)
        for a,b in GroupKFold(3,shuffle=True,random_state=1407).split(trainrows,groups=trainrows.group):
            model,cols=train(trainrows.iloc[a],spec);oof[b]=predict(model,cols,trainrows.iloc[b])
        trainrows['base_prediction']=oof;scores=[]
        for s in strengths:
            r=chronological_predictions(trainrows,order,s)
            scores.append({'strength':s,'macro_mae':macro_mae(r.target,r.personal_prediction.to_numpy(),r.group)})
        best=min(scores,key=lambda r:r['macro_mae'])['strength']
        held=original[original.fold==f['fold']].copy();held['base_prediction']=held.selected_prediction
        r=chronological_predictions(held,order,best)
        if len(r):records.append(r)
        choices.append({'fold':f['fold'],'scores':scores,'selected_strength':best})
    result=pd.concat(records,ignore_index=True);result.to_csv(out/'predictions.csv',index=False);save_json(out/'fold_choices.json',choices)
    summary={'scope':'chronological later-session evaluation after labeled first-session calibration','rows':len(result),'groups':int(result.group.nunique()),'later_episodes':int(result.episode.nunique()),
       'personal_macro_mae':macro_mae(result.target,result.personal_prediction.to_numpy(),result.group),'uncalibrated_macro_mae_same_rows':macro_mae(result.target,result.base_prediction.to_numpy(),result.group),
       'personal_pooled_rmse':float(np.sqrt(np.mean((result.target-result.personal_prediction)**2))),
       'bootstrap':paired_bootstrap(result,'personal_prediction','base_prediction')}
    save_json(out/'metrics.json',summary);return summary
