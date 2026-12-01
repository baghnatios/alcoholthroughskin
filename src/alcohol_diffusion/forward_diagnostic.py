"""Diagnostic fits with known input, never presented as source prediction accuracy.

Can the physical response family explain sensor variation within an episode?
The measured source is interpolated only between actual breath observations.
Unknown tissue and chamber initial states are profiled as nonnegative nuisance
amplitudes. Offset is separate from stored ethanol. These are oracle diagnostics.
"""
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.signal import lfilter
from .transport import Parameters,TransportModel
from .data import load_episodes
from .experiments import save_json

def lowpass(y,dt,tau):
    if tau==0:return y
    a=np.exp(-dt/tau)
    return lfilter([1-a],[1,-a],y,axis=0)

def initial_responses(model,times):
    """Separate uniform initial amounts in each tissue layer and gas phase."""
    ne,ns=model.cells;off=int(model.capillary);vectors=[]
    for start,stop in [(off,off+ne),(off+ne,off+ne+ns)]:
        q=np.zeros(len(model.mass));q[start:stop]=1.;vectors.append(q)
    if model.boundary=='chamber':
        q=np.zeros(len(model.mass));q[-1]=1.;vectors.append(q)
    root=np.sqrt(model.mass);ex=np.exp(model.eigenvalues[:,None]*times[None,:])
    return np.column_stack([(model.modal_output*(model.eigenvectors.T@(root*q)))@ex/model.dc_gain for q in vectors])

def design(e,boundary,factor,tau,drift=False):
    first,last=e['breath_time'][0],e['breath_time'][-1]
    ix=np.where((e['time']>=first)&(e['time']<=last))[0]
    t=e['time'][ix]-e['time'][ix[0]];dt=t[1]-t[0]
    blood=np.interp(e['time'][ix],e['breath_time'],e['breath'])
    m=TransportModel(replace(Parameters(),D_s=Parameters().D_s*factor),cells=(15,30),boundary=boundary)
    p=m.predict(blood,dt,True);q=initial_responses(m,t)
    X=lowpass(np.column_stack([p,q]),dt,tau)
    # Normalize nuisance responses for numerical conditioning.
    X[:,1:]/=np.maximum(np.max(abs(X[:,1:]),axis=0),1e-12)
    X=np.column_stack([X,np.ones(len(t))])
    if drift:X=np.column_stack([X,(t-t.mean())/max(t[-1],1.)])
    nonnegative=X.shape[1]-(2 if drift else 1)
    lower=np.r_[np.zeros(nonnegative),np.full(X.shape[1]-nonnegative,-np.inf)]
    return t,e['y'][ix],e['mask'][ix],X,lower

def run(processed,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);es,_=load_episodes(processed)
    es=[e for e in es if e['split']=='train']
    candidates=[(b,d,tau,drift) for b in ['flux','chamber'] for d in [.25,.5,1,2,4] for tau in [0,300,900] for drift in [False,True]]
    # Hold out alternate 20-min blocks inside each TRAINING episode. This tests
    # interpolation of sensor shape; it is not independent episode prediction.
    rows=[];examples=[]
    for k,e in enumerate(es):
        best=None
        for boundary,factor,tau,drift in candidates:
            t,y,mask,X,lo=design(e,boundary,factor,tau,drift)
            fitmask=mask&((t//1200).astype(int)%2==0);checkmask=mask&~fitmask
            if fitmask.sum()<15 or checkmask.sum()<15:continue
            fit=lsq_linear(X[fitmask],y[fitmask],bounds=(lo,np.inf),method='bvls',tol=1e-8)
            pred=X@fit.x
            rmse=float(np.sqrt(np.mean((pred[checkmask]-y[checkmask])**2)));scale=max(float(np.std(y[checkmask])),1.)
            record={'episode':e['id'],'pid':e['pid'],'boundary':boundary,'D_s_factor':factor,'sensor_tau_s':tau,'drift':drift,'check_nrmse':rmse/scale,'check_rmse':rmse,'gain':float(fit.x[0]),'offset':float(fit.x[-2 if drift else -1]),'gain_near_zero':bool(fit.x[0]<50),'check_r2':1-(rmse/scale)**2}
            if best is None or record['check_nrmse']<best[0]['check_nrmse']:best=(record,t,y,pred,fitmask,checkmask)
        if best is not None:rows.append(best[0]);examples.append(best)
        if (k+1)%20==0:print('Forward diagnostics',k+1,'/',len(es),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'episode_oracle_fits.csv',index=False)
    summary={'scope':'training episodes only; oracle with known measured source, not inverse validation','episodes':len(df),'median_block_check_r2':float(df.check_r2.median()),'fraction_r2_above_half':float((df.check_r2>.5).mean()),'fraction_gain_near_zero':float(df.gain_near_zero.mean()),'gain_quantiles':df.gain.quantile([.1,.5,.9]).to_dict(),'drift_selected_fraction':float(df.drift.mean()),'candidates_per_episode':len(candidates),'selection_bias':'best candidate selected on block check; scores are optimistic diagnostic ceilings'}
    save_json(out/'summary.json',summary)
    import matplotlib.pyplot as plt
    ranking=sorted(examples,key=lambda z:z[0]['check_nrmse']);selected=[ranking[0],ranking[len(ranking)//2],ranking[-1]]
    fig,ax=plt.subplots(3,1,figsize=(10,9),layout='constrained')
    for a,(r,t,y,p,tr,te) in zip(ax,selected):
        a.scatter(t[tr]/3600,y[tr],s=6,alpha=.35,label='Fit blocks');a.scatter(t[te]/3600,y[te],s=9,alpha=.6,label='Check blocks');a.plot(t/3600,p,color='#c75439',label='Known-input forward fit');a.set(xlabel='Hours from first breath',ylabel='Device µg/L',title=f"{r['episode']}: check R²={r['check_r2']:.2f}; gain={r['gain']:.0f}");a.legend(fontsize=8)
    fig.savefig(out/'oracle_forward_examples.png',dpi=160);plt.close(fig)
    return summary
