"""Run a saved research estimator on a cleaned, uniformly sampled sensor CSV.

Usage: python inference.py --input record.csv --model MODEL.joblib --out estimates.csv
Columns: time_s,sensor_output,temperature_C,motion_g[,valid].
The record must already have device artifact/nonwear checks applied; optional
valid marks usable TAC. Values are device-reported units of the study device.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import joblib
from alcohol_diffusion.features import sensor_features,physics_features

def estimate_record(frame,bundle,query_seconds=None):
    required={'time_s','sensor_output','temperature_C','motion_g'}
    if not required.issubset(frame):raise ValueError(f'required columns: {sorted(required)}')
    t=frame.time_s.to_numpy(float);y=frame.sensor_output.to_numpy(float)
    if len(t)<4 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or not np.allclose(np.diff(t),np.diff(t)[0]):raise ValueError('time_s must be finite, increasing and uniformly spaced; preserve missing samples as NaN rows')
    if not np.isclose(np.diff(t)[0],60.):raise ValueError('the learned estimator expects the study preprocessing grid of 60 seconds')
    if 'valid' in frame:
        valid=frame.valid
        if not valid.isin([True,False,0,1]).all():raise ValueError('valid must contain only Boolean/0/1 values')
        valid=valid.to_numpy(bool,copy=True)
    else:valid=np.ones(len(t),bool)
    valid&=np.isfinite(y)&(frame.temperature_C.to_numpy(float)>=30.)
    if valid.sum()<10:raise ValueError('not enough valid sensor observations')
    record={'time':t,'y':np.where(valid,y,np.nan),'mask':valid,'temperature':frame.temperature_C.to_numpy(float),'motion':frame.motion_g.to_numpy(float)}
    # Exact row-aligned times by default, with every five-minute query.
    q=np.arange(t[0],t[-1]+.01,300.) if query_seconds is None else np.asarray(query_seconds,float)
    if not np.isfinite(q).all() or np.any(q<t[0]) or np.any(q>t[-1]):raise ValueError('query times must be within the sensor record')
    features=sensor_features(record,q)
    if any(c.startswith('p_') for c in bundle['columns']):features=pd.concat([features,physics_features(record,q)],axis=1)
    pred=np.maximum(0,bundle['model'].predict(features[bundle['columns']]))
    support=[]
    for x in q:
        w=(t>=x-1800)&(t<=x+3600);future=(t>=x)&(t<=x+1800)
        support.append(x>=t[0]+1800 and x<=t[-1]-3600 and valid[w].mean()>=.6 and valid[future].mean()>=.6)
    support=np.asarray(support)
    result=pd.DataFrame({'time_s':q,'estimated_breath_equivalent_g_dl':np.where(support,pred,np.nan),'adequate_sensor_context':support})
    if 'radius_g_dl' in bundle:
        radius=bundle['radius_g_dl'];result['lower_g_dl']=np.where(support,np.maximum(0,pred-radius),np.nan);result['upper_g_dl']=np.where(support,pred+radius,np.nan)
    return result

def run(input_path,model_path,out_path):
    frame=pd.read_csv(input_path);bundle=joblib.load(model_path);result=estimate_record(frame,bundle);dest=Path(out_path);dest.parent.mkdir(parents=True,exist_ok=True);result.to_csv(dest,index=False)
    dest.with_suffix('.metadata.json').write_text(json.dumps({'model_spec':bundle['spec'],'interpretation':'retrospective research estimate of breathalyzer-equivalent g/dL; not measured blood alcohol','unsupported_rows':'NaN where record-edge or clean-sensor support is insufficient','model_status':bundle.get('status','internal development model')},indent=2))
    print('Saved',len(result),'query times;',int(result.adequate_sensor_context.sum()),'have adequate sensor context')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',required=True);ap.add_argument('--model',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    run(a.input,a.model,a.out)

if __name__=='__main__':main()
