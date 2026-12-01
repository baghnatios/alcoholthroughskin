"""Deterministic retrospective features; this module never reads source labels.

Only time, sensor output/mask, temperature and motion are allowed into feature
construction. Query times are externally supplied. No participant/device ID,
session start/end position, dose label or minutes_into_episode is a predictor.
"""
from pathlib import Path
from dataclasses import replace
import hashlib,json
import numpy as np
import pandas as pd
from .transport import Parameters,TransportModel
from .inverse import reconstruct
from .data import load_episodes
from .development import observation_support
from .experiments import save_json

FEATURE_VERSION='4.0'
PHYSICS_BANK=[('flux',.5,10.),('flux',1.,10.),('flux',2.,10.),('chamber',.5,10.),('chamber',1.,10.),('chamber',.5,100.)]

def window_stats(t,y,q,lo,hi):
    sel=(t>=q+lo)&(t<=q+hi)&np.isfinite(y)
    if sel.sum()<3:return np.full(7,np.nan)
    x=t[sel]-q;v=y[sel];x=x-x.mean()
    slope=float(x@(v-v.mean())/max(x@x,1)*3600)
    return np.r_[np.mean(v),np.std(v),np.quantile(v,[.1,.5,.9]),np.min(v),slope]

def sensor_features(record,query_times,include_covariates=True):
    """Fixed windows around query times; all windows are retrospective."""
    t=np.asarray(record['time']);y=np.where(record['mask'],record['y'],np.nan)
    channels={'r_tac':y}
    if include_covariates:
        channels.update(c_temperature=record.get('temperature',np.full(len(t),np.nan)),c_motion=record.get('motion',np.full(len(t),np.nan)))
    windows=[(-7200,-3600),(-3600,-1800),(-1800,0),(0,1800),(1800,3600),(3600,7200),(-600,600),(-3600,3600)]
    names=['mean','sd','q10','median','q90','min','slope_per_hour'];rows=[]
    for q in query_times:
        row={}
        for channel,values in channels.items():
            for lo,hi in windows:
                stats=window_stats(t,values,q,lo,hi)
                for name,v in zip(names,stats):row[f'{channel}_{lo}_{hi}_{name}']=float(v)
        # Ratios separate signal shape from highly variable absolute amplitude.
        for lo,hi in windows:
            a=row[f'r_tac_{lo}_{hi}_mean'];ref=row['r_tac_-3600_3600_q90'];
            row[f'r_ratio_{lo}_{hi}']=a/(max(abs(ref),5.)) if np.isfinite(a) and np.isfinite(ref) else np.nan
        for lag in range(0,121,5):
            v=y[(t>=q+lag*60-120)&(t<=q+lag*60+120)];v=v[np.isfinite(v)]
            row[f'shift_{lag}']=float(np.median(v)) if len(v)>=2 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

def physics_features(record,query_times):
    """Fixed PDE bank with no learned gain or held-out target-dependent tuning."""
    t=record['time'];features={}
    for boundary,factor,lam in PHYSICS_BANK:
        m=TransportModel(replace(Parameters(),D_s=Parameters().D_s*factor),cells=(15,30),boundary=boundary)
        r=reconstruct(m,t,record['y'],gain=1000,regularization=lam,ridge=.05,mask=record['mask'],initial=True)
        tag=f'p_{boundary}_D{factor}_L{lam}'
        for shift in [-1800,0,1800]:features[f'{tag}_source_{shift}']=np.interp(np.asarray(query_times)+shift,t,r['blood'])
        residual=record['y']-r['predicted']
        features[f'{tag}_reforward']=np.interp(query_times,t,r['predicted'])
        features[f'{tag}_local_residual_mean']=[window_stats(t,residual,q,-1800,1800)[0] for q in query_times]
    return pd.DataFrame(features)

def build_table(processed,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);es,audit=load_episodes(processed)
    tables=[]
    for n,e in enumerate(es):
        query=e['breath_time'];support=observation_support(e)
        sensor=sensor_features(e,query);phys=physics_features(e,query)
        f=pd.concat([sensor,phys],axis=1)
        f.insert(0,'target',e['breath']);f.insert(0,'time_s',query);f.insert(0,'episode',e['id']);f.insert(0,'group',e['pid'].split('-')[0]);f.insert(0,'pid',e['pid'])
        f=f.loc[support].copy();tables.append(f)
        if (n+1)%25==0:print('Features',n+1,'/',len(es),flush=True)
    table=pd.concat(tables,ignore_index=True);table.to_csv(out/'features.csv',index=False)
    # Pickle is a local trusted cache, not loaded from the external dataset.
    table.to_pickle(out/'features.pkl')
    save_json(out/'feature_manifest.json',{'feature_version':FEATURE_VERSION,'source_sha256':audit['sha256'],'audit_sha256':hashlib.sha256((Path(processed)/'audit.json').read_bytes()).hexdigest(),
       'rows':len(table),'episodes':int(table.episode.nunique()),'participant_groups':int(table.group.nunique()),'physics_bank':PHYSICS_BANK,
       'prohibited_features':['breath value/history','participant or device identity','minutes_into_episode','time since first/last breath','session dose','session length'],
       'information_horizon':'retrospective: raw windows up to +/-2h; PDE inverse uses available full sensor record',
       'target':'measured breathalyzer blood-equivalent g/dL','eligibility':'v3 fixed clean laboratory subset, local sensor support fixed before fitting'})
    return table
