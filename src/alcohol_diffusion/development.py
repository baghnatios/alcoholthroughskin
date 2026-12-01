"""Revised inverse calibration after a failed forward-only calibration pilot.

Selection uses training/validation only. The original test set has already
been inspected in the pilot: subsequent results are explicitly development
holdout results, not an untouched confirmatory test. This provenance is saved.
"""
from pathlib import Path
from dataclasses import replace
import itertools,json,hashlib
import numpy as np
import pandas as pd
from .transport import Parameters,TransportModel
from .inverse import reconstruct,source_metrics
from .data import load_episodes
from .calibration import fit_baseline,baseline_episode,bootstrap_participants
from .experiments import save_json

def candidate_model(c):
    p=replace(Parameters(),D_s=Parameters().D_s*c['D_s_factor'])
    return TransportModel(p,cells=(15,30),boundary=c['boundary'])

def candidate_reconstruction(e,c):
    return reconstruct(candidate_model(c),e['time'],e['y'],gain=1000,offset=0,
                       regularization=c['lambda'],ridge=c['ridge'],mask=e['mask'],spacing=600,initial=True)

def observation_support(e):
    """Local sensor coverage and actual future support around each breath point."""
    t=e['time'];valid=e['mask'];bt=e['breath_time'];support=[]
    for b in bt:
        w=(t>=b-1800)&(t<=b+3600)
        future=(t>=b)&(t<=b+1800)
        support.append(w.sum()>0 and valid[w].mean()>=.6 and future.sum()>0 and valid[future].mean()>=.6)
    return np.asarray(support)

def tune(processed,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);es,_=load_episodes(processed)
    train=[e for e in es if e['split']=='train'];val=[e for e in es if e['split']=='validation']
    candidates=[dict(boundary=b,D_s_factor=d,**{'lambda':l,'ridge':r}) for b,d,l,r in itertools.product(['flux','chamber'],[.5,1,2,4],[1,100],[.01,.1])]
    save_json(out/'development_protocol.json',{'status':'exploratory development following failed pilot; original test no longer pristine',
        'changes':['actual sensor context 2h before/after recorded breath session; gaps remain missing',
                   'nonzero ridge penalizes unidentifiable affine-input nullspace',
                   'inverse-directed gain calibration on training breath; fixed physiology grid instead of ill-identified joint forward fit'],
        'candidates':candidates,'gain_estimation':'positive least squares scale against training measured breath only',
        'score_support':'60% clean sensor in [-30,+60] min and [0,+30] min relative to each measured breath',
        'selection':'participant-balanced validation MAE; 60/20/20 participants fixed from ingestion',
        'ridge_convention':'ridge * mean squared knot amplitudes; initial amplitude unpenalized',
        'zero_baseline':'device offset fixed zero; negative sensor values retained in residuals'})
    results=[];cache=out/'cache';cache.mkdir(exist_ok=True)
    signature=hashlib.sha256((Path(processed)/'audit.json').read_bytes()+json.dumps(candidates,sort_keys=True).encode()).hexdigest()
    signature_file=cache/'input_signature.txt'
    if signature_file.exists() and signature_file.read_text()!=signature:
        raise ValueError('Cache belongs to a different dataset/split; use a fresh output directory')
    signature_file.write_text(signature)
    for k,c in enumerate(candidates):
        path=cache/f'candidate_{k:02}.npz';records=[]
        if path.exists():
            with np.load(path) as z:data={x:z[x] for x in z.files}
        else:
            for e in train+val:
                r=candidate_reconstruction(e,c);pred=np.interp(e['breath_time'],e['time'],r['blood']);s=observation_support(e)
                for i in np.where(s)[0]:records.append((e['pid'].split('-')[0],e['split'],e['id'],e['breath'][i],pred[i]))
            data={'pid':np.array([r[0] for r in records]),'split':np.array([r[1] for r in records]),'episode':np.array([r[2] for r in records]),'truth':np.array([r[3] for r in records]),'raw_prediction':np.array([r[4] for r in records])}
            np.savez_compressed(path,**data)
        tr=data['split']=='train';va=data['split']=='validation';x=data['raw_prediction'];b=data['truth']
        # Equal total weight per training participant, preventing longer sessions
        # or participants with more measurements from dominating scale estimation.
        ids,counts=np.unique(data['pid'][tr],return_counts=True);weights={p:1/n for p,n in zip(ids,counts)}
        w=np.array([weights[p] for p in data['pid'][tr]])
        scale=max(0,float(np.sum(w*x[tr]*b[tr])/max(np.sum(w*x[tr]**2),1e-15)))
        mae=float(np.mean([np.mean(abs(scale*x[va & (data['pid']==p)]-b[va & (data['pid']==p)])) for p in np.unique(data['pid'][va])]))
        row={'candidate':k,**c,'scale':scale,'effective_gain':1000/scale if scale>0 else 1e12,'validation_participant_mae':mae,'validation_pooled_rmse':float(np.sqrt(np.mean((scale*x[va]-b[va])**2)))};results.append(row)
        print('Candidate',k,c,'validation MAE',round(mae,5),flush=True)
    pd.DataFrame(results).to_csv(out/'validation_candidates.csv',index=False);best=min(results,key=lambda r:r['validation_participant_mae']);save_json(out/'frozen_candidate.json',best)
    baseline=fit_baseline(train);save_json(out/'baseline_fit.json',baseline)
    # No test access here. `evaluate` is separate after freezing.
    return best

def evaluate(processed,out):
    out=Path(out);c=json.loads((out/'frozen_candidate.json').read_text());basefit=json.loads((out/'baseline_fit.json').read_text());es,_=load_episodes(processed)
    test=[e for e in es if e['split']=='test'];rows=[];ep=[];examples=[]
    for e in test:
        r=candidate_reconstruction(e,c);source=r['blood']*c['scale'];pred=np.interp(e['breath_time'],e['time'],source);base,bs=baseline_episode(e,basefit);s=observation_support(e)&bs
        if not s.any():continue
        for i in np.where(s)[0]:rows.append({'episode':e['id'],'pid':e['pid'].split('-')[0],'time_s':float(e['breath_time'][i]),'truth':float(e['breath'][i]),'prediction':float(pred[i]),'baseline':float(base[i]),'error':float(pred[i]-e['breath'][i]),'baseline_error':float(base[i]-e['breath'][i])})
        ep.append({'id':e['id'],'pid':e['pid'],'n':int(s.sum()),**source_metrics(e['breath'][s],pred[s])})
        np.savez_compressed(out/f"prediction_{e['id']}.npz",time=e['time'],source=source,observed=e['y'],reforward=r['predicted'],breath_time=e['breath_time'],breath=e['breath'],score_mask=s,initial_amplitude=r['initial_amplitude']*c['scale'],singular_values=r['singular_values'])
        examples.append((e,r,source))
    df=pd.DataFrame(rows);df.to_csv(out/'development_holdout_predictions.csv',index=False);pd.DataFrame(ep).to_csv(out/'episode_metrics.csv',index=False)
    training=[e for e in es if e['split']=='train'];mean_source=float(np.mean(np.concatenate([e['breath'] for e in training])))
    summary={'status':'development holdout after pipeline revisions; independent confirmation still required','selected':c,'episodes':len(ep),'participants':df.pid.nunique(),'observations':len(df),
             'model':source_metrics(df.truth,df.prediction),'baseline':source_metrics(df.truth,df.baseline),'bootstrap':bootstrap_participants(rows)}
    summary['training_mean_baseline']=source_metrics(df.truth,np.full(len(df),mean_source))
    summary['pass_baseline_gate']=bool(summary['model']['mae']<summary['baseline']['mae'] and summary['bootstrap']['baseline_minus_model_mae_95_ci'][0]>0)
    save_json(out/'metrics.json',summary)
    # Personalized amplitude calibration, preserving physiology and lambda.
    # First eligible session of each test participant is calibration, never scored.
    personal=[]
    for pid in sorted(set(e['pid'] for e in test)):
        ps=sorted([e for e in test if e['pid']==pid],key=lambda e:e['t0'])
        if len(ps)<2:continue
        e=ps[0];r=candidate_reconstruction(e,c);x=np.interp(e['breath_time'],e['time'],r['blood']);s=observation_support(e)
        if s.sum()<4:continue
        scale=float(x[s]@e['breath'][s]/max(x[s]@x[s],1e-15))
        for e in ps[1:]:
            r=candidate_reconstruction(e,c);pred=np.interp(e['breath_time'],e['time'],r['blood'])*scale;s=observation_support(e)
            for i in np.where(s)[0]:personal.append({'pid':pid,'episode':e['id'],'truth':float(e['breath'][i]),'prediction':float(pred[i]),'calibration_episode':ps[0]['id'],'personal_scale':scale})
    pd.DataFrame(personal).to_csv(out/'personalized_predictions.csv',index=False)
    if personal:save_json(out/'personalized_metrics.json',{'status':'exploratory chronological personalization','participants':len(set(r['pid'] for r in personal)),'observations':len(personal),'metrics':source_metrics([r['truth'] for r in personal],[r['prediction'] for r in personal])})
    import matplotlib.pyplot as plt
    ranking=sorted(ep,key=lambda r:r['rmse']);ids=[ranking[len(ranking)//2]['id'],ranking[-1]['id']]
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for j,eid in enumerate(ids):
        e,r,source=next(x for x in examples if x[0]['id']==eid);origin=e['breath_time'][0]
        ax[j,0].plot((e['time']-origin)/3600,source,color='#c75439',label='Reconstruction');ax[j,0].scatter((e['breath_time']-origin)/3600,e['breath'],s=20,label='Measured breath equivalent');ax[j,0].set(xlabel='Time from first breath (h)',ylabel='g/dL',title=('Median' if j==0 else 'Worst')+' development episode: '+eid);ax[j,0].legend(fontsize=8)
        ax[j,1].plot((e['time']-origin)/3600,e['y'],alpha=.5,label='Clean device output');ax[j,1].plot((e['time']-origin)/3600,r['predicted'],label='Re-forward fit');ax[j,1].set(xlabel='Time from first breath (h)',ylabel='Device µg/L');ax[j,1].legend(fontsize=8)
    fig.savefig(out/'development_examples.png',dpi=180);plt.close(fig)
    return summary
