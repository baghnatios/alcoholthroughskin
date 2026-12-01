"""Auditable ingestion of Fairbairn et al. 2025 OSF Dataset S4.

Raw human observations are downloaded on demand and are not redistributed in
the code archive. A null `interpolated` flag plus a breath-survey filename is
required for measured-reference scoring. Non-drinking labels are never truth.
"""
from pathlib import Path
import json,hashlib,collections
import numpy as np
import pandas as pd
import requests

DATA_URL='https://osf.io/download/ev2f7/?view_only=3554401322674c3ab33cecff2b7c27c9'
README_URL='https://osf.io/download/xk3mz/?view_only=3554401322674c3ab33cecff2b7c27c9'

def download(destination):
    dest=Path(destination);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError('Raw data already exists; audit it instead of overwriting')
    temp=dest.with_suffix('.partial')
    with requests.get(DATA_URL,stream=True,timeout=(30,120)) as r:
        r.raise_for_status()
        with temp.open('wb') as f:
            for chunk in r.iter_content(1024*1024):f.write(chunk)
    if not temp.open('rb').read(100).startswith(b'participant_id,filename,'):raise ValueError('unexpected data header')
    temp.rename(dest)

def measured_breath(frame, laboratory_only=False):
    name=frame.filename.fillna('')
    filename_ok=name.str.contains('SessionSurvey',case=False,regex=False)
    if not laboratory_only:filename_ok|=name.str.startswith('field_')
    return frame.bac.notna() & frame.bac_unix.notna() & frame.interpolated.isna() & filename_ok & frame.abma.ne('Yes')

def split_participants(ids,seed=3072026):
    ids=sorted(set(ids))
    # Five '-sac' IDs share numeric prefixes with other IDs. Their identity
    # relationship is undocumented in this export. Group conservatively so
    # possible aliases can NEVER cross train/validation/test boundaries.
    groups=sorted(set(str(p).split('-')[0] for p in ids))
    order=np.random.default_rng(seed).permutation(groups)
    n=len(groups);a=int(.6*n);b=int(.8*n)
    mapping={str(p):'train' if i<a else 'validation' if i<b else 'test' for i,p in enumerate(order)}
    return {str(p):mapping[str(p).split('-')[0]] for p in ids}

def prepare(raw,destination,dt=60.,context_seconds=0.):
    """Read all 5.39M rows; retain lab windows for dense measured reference.

    Eligibility uses measurement count, duration and sensor coverage, never
    prediction errors. Sessions have >=8 readings and >=2h support. Start/end
    are recorded breath-session bounds, not inferred sober endpoints. Unknown
    initial ethanol is fitted as a nuisance state; tails remain censored.
    """
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
    labels=[];counts=collections.Counter();pids=set();rows=0
    for d in pd.read_csv(raw,chunksize=200000,dtype={'participant_id':str},low_memory=False):
        rows+=len(d);pids.update(d.participant_id.unique());counts.update(d.interpolated.fillna('<null>').astype(str))
        labels.append(d.loc[measured_breath(d)].copy())
    b=pd.concat(labels).sort_values(['participant_id','bac_unix'])
    observed_before=len(b);b=b.drop_duplicates(['participant_id','bac_unix','filename'])
    splits=split_participants(pids)
    lab=b[b.filename.str.contains('SessionSurvey',case=False,regex=False)].copy()
    lab['session']=lab.groupby('participant_id').bac_unix.diff().gt(3*3600000).groupby(lab.participant_id).cumsum().astype(int)
    sessions=[];exclusions=[]
    for (pid,s),g in lab.groupby(['participant_id','session']):
        g=g.sort_values('bac_unix'); t0=float(g.bac_unix.min()/1000);t1=float(g.bac_unix.max()/1000)
        eid=f'{pid}_lab_{s}'
        if len(g)<8 or t1-t0<7200:
            exclusions.append({'episode':eid,'reason':'fewer_than_8_readings_or_under_2_hours'});continue
        sessions.append({'id':eid,'pid':pid,'split':splits[pid],'t0':t0,'t1':t1,'bt':g.bac_unix.to_numpy()/1000-t0,'bac':g.bac.to_numpy(),'frames':[]})
    by_pid=collections.defaultdict(list)
    for e in sessions:by_pid[e['pid']].append(e)
    sensor_cols=['time_unix','tac_ug_per_L','temperature_C','motion_g','anomaly','device_received_unix']
    for d in pd.read_csv(raw,chunksize=200000,dtype={'participant_id':str},low_memory=False):
        # The merge also attaches interpolated TAC to breath rows; use original TAC rows only.
        d=d[d.filename.str.startswith('TAC_')]
        for pid,g in d.groupby('participant_id'):
            for e in by_pid[pid]:
                w=g[(g.time_unix>=(e['t0']-context_seconds)*1000)&(g.time_unix<=(e['t1']+context_seconds)*1000)]
                if len(w):e['frames'].append(w[sensor_cols].copy())
    manifest=[]
    for e in sessions:
        frames=e.pop('frames')
        if not frames:exclusions.append({'episode':e['id'],'reason':'no_original_sensor_rows'});continue
        s=pd.concat(frames).sort_values('time_unix');dups=int(s.time_unix.duplicated().sum());s=s.drop_duplicates('time_unix')
        grid=np.arange(0,e['t1']-e['t0']+2*context_seconds+dt*.01,dt)
        # Minute-bin medians; gaps stay missing, no interpolation over bad readings.
        s['bin']=np.rint((s.time_unix/1000-e['t0']+context_seconds)/dt).astype(int)
        s=s[(s.bin>=0)&(s.bin<len(grid))]
        s['clean']=s.anomaly.fillna('').str.strip().eq('') & s.temperature_C.ge(30) & np.isfinite(s.tac_ug_per_L)
        all_y=s.groupby('bin').tac_ug_per_L.median().reindex(range(len(grid))).to_numpy()
        clean=s[s.clean].groupby('bin').tac_ug_per_L.median().reindex(range(len(grid))).to_numpy()
        mask=np.isfinite(clean);core=(grid>=context_seconds)&(grid<=e['t1']-e['t0']+context_seconds);coverage=float(mask[core].mean())
        if coverage<.60:
            exclusions.append({'episode':e['id'],'reason':'clean_sensor_coverage_below_60_percent','coverage':coverage});continue
        # Do not drop missing source sections: eligibility limits maximum breath gap to 30min.
        if np.max(np.diff(e['bt']))>1800:
            exclusions.append({'episode':e['id'],'reason':'breath_gap_over_30_minutes'});continue
        temperature=s.groupby('bin').temperature_C.median().reindex(range(len(grid))).to_numpy()
        motion=s.groupby('bin').motion_g.median().reindex(range(len(grid))).to_numpy()
        np.savez_compressed(dest/f"{e['id']}.npz",time=grid,y=clean,y_all=all_y,mask=mask,temperature=temperature,motion=motion,
                            breath_time=e['bt']+context_seconds,breath=e['bac'])
        manifest.append({k:e[k] for k in ['id','pid','split','t0','t1']}|{'breath_count':len(e['bac']),'coverage':coverage,'sensor_duplicates':dups,
                         'first_breath':float(e['bac'][0]),'last_breath':float(e['bac'][-1]),'context_seconds':context_seconds,'total_sensor_coverage':float(mask.mean()),'device_ship_dates':sorted(s.device_received_unix.dropna().unique().tolist())})
    digest=hashlib.file_digest(open(raw,'rb'),'sha256').hexdigest()
    audit={'source_url':DATA_URL,'sha256':digest,'bytes':Path(raw).stat().st_size,'raw_rows':rows,'participants':len(pids),
           'measured_breath_before_dedup':observed_before,'measured_breath_after_dedup':len(b),
           'actual_lab_readings':len(lab),'candidate_lab_sessions':int(lab.groupby(['participant_id','session']).ngroups),
           'included_sessions':len(manifest),'context_seconds':context_seconds,'split_seed':3072026,'split_participants':splits,'participant_grouping':'numeric prefix; possible -sac aliases kept together','episodes':manifest,'excluded':exclusions,
           'interpolated_value_counts':dict(counts),'time_unit':'milliseconds since Unix epoch',
           'reference_unit':'breathalyzer-reported blood-equivalent g/dL','sensor_unit':'device-reported ug/L; gain fitted, not literal gas assumption',
           'limitations':['Laboratory subset only; field observations retained in audit but not scored.',
             'Most session records start above zero: initial state is unknown, not a sober start.',
             'No guaranteed post-session sensor washout: tails are censored.',
             'Anomaly labels are provided by study; original heuristic preprocessing is inherited, not refit.',
             'Export lacks unique hardware serial ID; shipping date is only a partial device proxy.']}
    (dest/'audit.json').write_text(json.dumps(audit,indent=2))
    return audit

def load_episodes(folder):
    folder=Path(folder); audit=json.loads((folder/'audit.json').read_text());out=[]
    for meta in audit['episodes']:
        with np.load(folder/f"{meta['id']}.npz") as z:out.append(meta|{k:z[k] for k in z.files})
    return out,audit
