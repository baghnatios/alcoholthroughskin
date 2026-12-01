"""Frozen laboratory models evaluated on previously unused field observations.

This is a context-transfer challenge within the SAME study, not an external
cohort. A participant's laboratory-trained outer-fold estimator excludes their
entire numeric-ID group. Groups absent from the laboratory cohort use the final
lab estimator. Field outcomes never tune or recalibrate the model.
"""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import pandas as pd
import joblib
from .data import measured_breath
from .features import sensor_features,physics_features
from .development import observation_support
from .nested_evaluation import fit_shift,predict_shift,macro_mae,paired_bootstrap
from .experiments import save_json

def prepare_field(raw,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);labels=[]
    for d in pd.read_csv(raw,chunksize=200000,dtype={'participant_id':str},low_memory=False):labels.append(d.loc[measured_breath(d)].copy())
    b=pd.concat(labels).drop_duplicates(['participant_id','bac_unix','filename']).sort_values(['participant_id','bac_unix'])
    lab=b[b.filename.str.contains('SessionSurvey',case=False,regex=False)].copy()
    lab['session']=lab.groupby('participant_id').bac_unix.diff().gt(3*3600000).groupby(lab.participant_id).cumsum().astype(int)
    intervals=defaultdict(list)
    for (pid,_),g in lab.groupby(['participant_id','session']):intervals[pid].append((float(g.bac_unix.min()/1000)-7200,float(g.bac_unix.max()/1000)+7200))
    f=b[b.filename.str.startswith('field_')].copy();count_before=len(f);keep=np.ones(len(f),bool)
    for i,(_,row) in enumerate(f.iterrows()):keep[i]=not any(lo<=row.bac_unix/1000<=hi for lo,hi in intervals[row.participant_id])
    f=f.iloc[np.where(keep)[0]].copy();f['day']=(f.bac_unix//86400000).astype(int)
    records=[];by_pid=defaultdict(list)
    for (pid,day),g in f.groupby(['participant_id','day']):
        g=g.sort_values('bac_unix');lo=float(g.bac_unix.min()/1000)-7200;hi=float(g.bac_unix.max()/1000)+7200
        e={'id':f'{pid}_field_{day}','pid':pid,'group':pid.split('-')[0],'t0':lo,'t1':hi,'breath_time':g.bac_unix.to_numpy()/1000-lo,'breath':g.bac.to_numpy(),'frames':[]}
        records.append(e);by_pid[pid].append(e)
    cols=['time_unix','tac_ug_per_L','temperature_C','motion_g','anomaly']
    for d in pd.read_csv(raw,chunksize=200000,dtype={'participant_id':str},low_memory=False):
        d=d[d.filename.str.startswith('TAC_')]
        for pid,g in d.groupby('participant_id'):
            for e in by_pid[pid]:
                s=g[(g.time_unix>=e['t0']*1000)&(g.time_unix<=e['t1']*1000)]
                if len(s):e['frames'].append(s[cols].copy())
    manifest=[];excluded=[]
    for e in records:
        frames=e.pop('frames')
        if not frames:excluded.append({'id':e['id'],'reason':'no_sensor_data'});continue
        s=pd.concat(frames).sort_values('time_unix').drop_duplicates('time_unix');t=np.arange(0,e['t1']-e['t0']+.01,60.)
        s['bin']=np.rint((s.time_unix/1000-e['t0'])/60).astype(int);s=s[(s.bin>=0)&(s.bin<len(t))]
        clean=s.anomaly.fillna('').str.strip().eq('')&s.temperature_C.ge(30)&np.isfinite(s.tac_ug_per_L)
        y=s[clean].groupby('bin').tac_ug_per_L.median().reindex(range(len(t))).to_numpy()
        temp=s.groupby('bin').temperature_C.median().reindex(range(len(t))).to_numpy();motion=s.groupby('bin').motion_g.median().reindex(range(len(t))).to_numpy()
        e.update(time=t,y=y,mask=np.isfinite(y),temperature=temp,motion=motion)
        support=observation_support(e)
        if not support.any():excluded.append({'id':e['id'],'reason':'insufficient_clean_sensor_support'});continue
        np.savez_compressed(out/f"{e['id']}.npz",time=t,y=y,mask=e['mask'],temperature=temp,motion=motion,breath_time=e['breath_time'],breath=e['breath'],support=support)
        manifest.append({k:e[k] for k in ['id','pid','group','t0','t1']}|{'references':len(e['breath']),'supported_references':int(support.sum())})
    audit={'status':'field challenge within original study; no field labels used in training','actual_field_references_before_lab_exclusion':count_before,'actual_field_references_after_lab_exclusion':len(f),
           'lab_exclusion':'all actual laboratory-session spans plus 2 hours on each side','included_records':len(manifest),'supported_references':sum(e['supported_references'] for e in manifest),'episodes':manifest,'excluded':excluded,
           'eligibility':'same local clean-sensor support as laboratory; no threshold on breath concentration'}
    save_json(out/'audit.json',audit);return audit

def evaluate(field_data,lab_features,nested,out):
    folder=Path(field_data);nested=Path(nested);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    audit=json.loads((folder/'audit.json').read_text());folds=json.loads((nested/'folds.json').read_text())
    routing={group:f for f in folds for group in f['test_groups']};bundles={f['fold']:joblib.load(nested/f"fold_{f['fold']}_{f['selected']}.joblib") for f in folds}
    final=joblib.load(nested/'development_estimator.joblib');lab=pd.read_pickle(lab_features);baseline_final=fit_shift(lab);lab_groups=set(lab.group)
    save_json(out/'protocol.json',{'status':'frozen lab-to-field context transfer, same study; no field model selection','model_routing':'out-of-fold model for groups in lab cohort; final lab model for groups absent from lab cohort','cleaning':'unchanged anomaly/temperature/support rules','primary_metrics':'macro MAE plus positive-reference and concentration-band breakdown','field_targets_used_for_training':False})
    rows=[]
    for i,meta in enumerate(audit['episodes']):
        with np.load(folder/f"{meta['id']}.npz") as z:e={k:z[k] for k in z.files}
        e.update(meta);q=e['breath_time'];s=e['support'];group=meta['group']
        if group in routing:
            f=routing[group];bundle=bundles[f['fold']];base=f['shift'];assert group not in bundle['train_groups']
        else:bundle=final;base=baseline_final;assert group not in lab_groups
        cache=out/'feature_cache';cache.mkdir(exist_ok=True);path=cache/f"{meta['id']}.pkl"
        if path.exists():features=pd.read_pickle(path)
        else:
            features=sensor_features(e,q)
            if any(c.startswith('p_') for c in bundle['columns']):features=pd.concat([features,physics_features(e,q)],axis=1)
            features.to_pickle(path)
        pred=np.maximum(0,bundle['model'].predict(features[bundle['columns']]));bp=predict_shift(base,features)
        for j in np.where(s)[0]:rows.append({'group':group,'pid':meta['pid'],'episode':meta['id'],'time_s':float(q[j]),'target':float(e['breath'][j]),'prediction':float(pred[j]),'shift_prediction':float(bp[j]),'model_family':bundle['spec']['family'],'group_seen_in_lab_cohort':group in lab_groups})
        if (i+1)%100==0:print('Field challenge',i+1,'/',len(audit['episodes']),flush=True)
    r=pd.DataFrame(rows);r.to_csv(out/'predictions.csv',index=False)
    def stats(d):
        if d.empty:return {'observations':0}
        return {'observations':len(d),'groups':int(d.group.nunique()),'macro_mae':macro_mae(d.target,d.prediction.to_numpy(),d.group),'pooled_mae':float(np.mean(abs(d.prediction-d.target))),'pooled_rmse':float(np.sqrt(np.mean((d.prediction-d.target)**2))),'bias':float(np.mean(d.prediction-d.target)),'baseline_macro_mae':macro_mae(d.target,d.shift_prediction.to_numpy(),d.group)}
    summary={'status':'frozen lab-to-field transfer; same study, held-out person groups for model training','all':stats(r),'zero_reference':stats(r[r.target==0]),'positive_reference':stats(r[r.target>0]),'high_reference_above_0_06':stats(r[r.target>.06]),'new_groups_absent_from_lab':stats(r[~r.group_seen_in_lab_cohort]),'bootstrap':paired_bootstrap(r,'prediction')}
    save_json(out/'metrics.json',summary)
    return summary
