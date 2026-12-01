from pathlib import Path
import json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
features=pd.read_pickle(root/'results/combined_v5_features/combined_features.pkl')
checks=[]
for name in ['nested_v5','nested_v6']:
 folder=root/'results'/name
 folds=json.loads((folder/'folds.json').read_text());r=pd.read_csv(folder/'out_of_fold_predictions.csv',dtype={'group':str,'pid':str})
 assert len(r)==len(features)==6135
 assert r.groupby('group').fold.nunique().max()==1
 assert set(r.group)==set(features.group)
 assert (r.group==r.pid.str.split('-').str[0]).all()
 for f in folds:
  assert set(f['train_groups']).isdisjoint(f['test_groups'])
  assert set(r[r.fold==f['fold']].group)==set(f['test_groups'])
 expected=features.sort_values(['pid','episode','time_s']).reset_index(drop=True)
 actual=r.sort_values(['pid','episode','time_s']).reset_index(drop=True)
 assert list(expected.episode)==list(actual.episode)
 assert np.allclose(expected.target,actual.target) and np.allclose(expected.time_s,actual.time_s)
 assert np.isfinite(r.selected_prediction).all() and (r.selected_prediction>=0).all()
 macro=r.assign(e=abs(r.selected_prediction-r.target)).groupby('group').e.mean().mean()
 m=json.loads((folder/'metrics.json').read_text())
 assert np.isclose(macro,m['metrics']['all']['selected']['macro_mae'],rtol=1e-12)
 checks.append({'version':name,'observations':len(r),'groups':r.group.nunique(),'exactly_one_outer_fold_per_group':True,'possible_aliases_grouped':True,'test_groups_disjoint_from_training':True,'all_scored_references_match_feature_table':True,'reported_mae_recomputed':float(macro)})
audit={'passed':True,'checks':checks,'limits':'Checks recorded split and score integrity; does not prove external accuracy or eliminate adaptive same-cohort development bias.'}
(root/'results/validation_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
