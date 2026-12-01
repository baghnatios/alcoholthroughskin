"""Group split-conformal companion with participant-level calibration scores.

Within every outer-training set, whole groups are held aside for calibration.
Model selection and preprocessing use only the remaining proper-training groups.
The score is the largest absolute error per calibration group, targeting coverage
of a new group's entire evaluated record, under exchangeability assumptions.
Empirical coverage is reported; this does not establish external validity.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from .nested_evaluation import specs,tune_inner,train,predict,macro_mae
from .experiments import save_json

def group_radius(truth,prediction,groups,alpha=.1):
    scores=pd.DataFrame({'group':groups,'error':abs(np.asarray(truth)-np.asarray(prediction))}).groupby('group').error.max().to_numpy()
    rank=int(np.ceil((len(scores)+1)*(1-alpha)))
    if rank>len(scores):raise ValueError('not enough calibration groups for requested coverage')
    return float(np.sort(scores)[rank-1]),scores

def companion(training,candidates,seed,alpha=.1):
    groups=np.array(sorted(training.group.unique()));rng=np.random.default_rng(seed);rng.shuffle(groups)
    ncal=max(10,int(np.ceil(.25*len(groups))));calgroups=set(groups[:ncal]);proper=training[~training.group.isin(calgroups)].reset_index(drop=True);cal=training[training.group.isin(calgroups)].reset_index(drop=True)
    assert set(proper.group).isdisjoint(cal.group)
    scores=tune_inner(proper,candidates);best=min(scores,key=lambda r:r['macro_mae'])
    model,cols=train(proper,best['spec']);p=predict(model,cols,cal);radius,s=group_radius(cal.target,p,cal.group,alpha)
    return {'model':model,'columns':cols,'spec':best['spec'],'radius_g_dl':radius,'alpha':alpha,'proper_groups':sorted(proper.group.unique()),'calibration_groups':sorted(calgroups),'calibration_scores':s.tolist(),'selection':scores}

def run(features,nested,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);t=pd.read_pickle(features);folds=json.loads((Path(nested)/'folds.json').read_text());candidates=[s for s in specs() if s['family'] in ['sensor','hybrid','ridge']];records=[];radii=[]
    save_json(out/'protocol.json',{'alpha':.1,'calibration_fraction_of_outer_training_groups':.25,'score':'maximum absolute error within each calibration group','selection':'inner grouped CV on proper-training groups only','interpretation':'group simultaneous split-conformal companion; exchangeability assumption; empirical internal coverage only'})
    for f in folds:
        a=t[t.group.isin(f['train_groups'])].reset_index(drop=True);b=t[t.group.isin(f['test_groups'])].reset_index(drop=True)
        path=out/f"fold_{f['fold']}.joblib"
        if path.exists():bundle=joblib.load(path)
        else:bundle=companion(a,candidates,seed=4307+f['fold']);joblib.dump(bundle,path)
        assert set(b.group).isdisjoint(bundle['proper_groups']) and set(b.group).isdisjoint(bundle['calibration_groups'])
        p=predict(bundle['model'],bundle['columns'],b);radius=bundle['radius_g_dl'];d=b[['group','pid','episode','time_s','target']].copy();d['prediction']=p;d['lower']=np.maximum(0,p-radius);d['upper']=p+radius;d['fold']=f['fold'];records.append(d);radii.append(radius)
        print('Uncertainty fold',f['fold']+1,'complete',flush=True)
    result=pd.concat(records,ignore_index=True);result['covered']=(result.target>=result.lower)&(result.target<=result.upper);result.to_csv(out/'predictions.csv',index=False)
    summary={'scope':'group split-conformal companion; point estimates differ from full-training estimator','nominal_group_coverage':.9,'empirical_group_simultaneous_coverage':float(result.groupby('group').covered.all().mean()),'empirical_observation_coverage':float(result.covered.mean()),'median_interval_width_g_dl':float((result.upper-result.lower).median()),'radii_g_dl':radii,'point_macro_mae':macro_mae(result.target,result.prediction.to_numpy(),result.group),'groups':int(result.group.nunique())}
    save_json(out/'metrics.json',summary)
    final=companion(t,candidates,seed=5307);joblib.dump(final,out/'development_companion.joblib')
    return summary
