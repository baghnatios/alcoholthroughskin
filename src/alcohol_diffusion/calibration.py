"""Training-only calibration and participant-disjoint empirical evaluation.

This is retrospective estimation of breathalyzer-reported blood-equivalent
concentration. Device gain is effective; fitted diffusivity is not a measured
material constant. Record bounds and initial-state assumptions are explicit.
"""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from .transport import Parameters,TransportModel
from .inverse import reconstruct,source_metrics
from .data import load_episodes
from .experiments import save_json

def make_model(theta,kind):
    p=Parameters();p=replace(p,D_s=p.D_s*np.exp(theta[0]))
    if kind=='flux':
        permeability=1/(p.L_e/(p.D_e*p.K_e)+p.L_s/(p.D_s*p.K_s))
        p=replace(p,H=permeability*np.exp(theta[1]))
        return TransportModel(p,cells=(15,30),boundary='flux')
    p=replace(p,Q_g=p.Q_g*np.exp(theta[1]))
    return TransportModel(p,cells=(1,1) if kind=='reduced' else (15,30),boundary='chamber',capillary=True)

def calibrate(episodes,kind,start=None,max_nfev=65):
    if not episodes:raise ValueError('no training episodes')
    dt=float(episodes[0]['time'][1]);nmax=max(len(e['time']) for e in episodes)
    blood=[np.interp(e['time'],e['breath_time'],e['breath']) for e in episodes]
    def residual(theta):
        m=make_model(theta,kind);h=m.kernel(dt,nmax,True);gain=np.exp(theta[2]);offset=theta[3];res=[]
        initial=1-np.cumsum(h)
        for e,b in zip(episodes,blood):
            n=len(b);pred=gain*fftconvolve(b,h)[:n]+offset;mask=e['mask'];v=initial[:n]
            # One nonnegative initial-equilibrium amplitude per training episode,
            # analytically profiled out. No source curve outside observations invented.
            c=max(0,float(v[mask]@(e['y'][mask]-pred[mask]))/max(float(v[mask]@v[mask]),1e-12))
            scale=max(20,float(np.std(e['y'][mask])))
            res.extend((pred[mask]+c*v[mask]-e['y'][mask])/scale/np.sqrt(mask.sum()))
        return np.asarray(res)
    lo=np.array([np.log(.1),np.log(.03),np.log(50),-50]);hi=np.array([np.log(30),np.log(100),np.log(50000),50])
    x0=np.array([0.,0.,np.log(2000),0.]) if start is None else np.asarray(start)
    fit=least_squares(residual,np.clip(x0,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=max_nfev,diff_step=1e-3,xtol=2e-5,ftol=2e-5,gtol=2e-5)
    singular=np.linalg.svd(fit.jac,compute_uv=False)
    return {'kind':kind,'theta':fit.x.tolist(),'gain':float(np.exp(fit.x[2])),'offset':float(fit.x[3]),'cost':float(fit.cost),'success':bool(fit.success),'message':fit.message,
            'nfev':fit.nfev,'jacobian_singular_values':singular.tolist(),'active_bounds':fit.active_mask.tolist(),
            'training_episode_ids':[e['id'] for e in episodes],'effective_D_s':float(Parameters().D_s*np.exp(fit.x[0]))}

def predict_episode(e,fit,lam):
    m=make_model(fit['theta'],fit['kind'])
    r=reconstruct(m,e['time'],e['y'],gain=fit['gain'],offset=fit['offset'],regularization=lam,spacing=600,mask=e['mask'],initial=True)
    # Exclude last 30min from primary source score: a retrospective estimate has
    # inadequate future sensor support there. All observed points are also reported.
    bt=e['breath_time'];estimate=np.interp(bt,e['time'],r['blood']);support=bt<=e['time'][-1]-1800
    return r,estimate,support

def fit_baseline(episodes):
    # Retrospective shift/scale fitted only on training breath observations.
    best=None
    for lag in range(0,121,5):
        xx=[];yy=[]
        for e in episodes:
            valid=e['mask'];st=e['time'][valid];sy=e['y'][valid]
            q=e['breath_time']+lag*60;sel=(q>=st[0])&(q<=st[-1])
            x=np.interp(q[sel],st,sy);xx.extend(x);yy.extend(e['breath'][sel])
        if not xx:continue
        X=np.column_stack([xx,np.ones(len(xx))]);coef=np.linalg.lstsq(X,yy,rcond=None)[0];coef[0]=max(0,coef[0])
        pred=np.maximum(0,X@coef);mse=float(np.mean((pred-yy)**2))
        if best is None or mse<best['training_mse']:best={'lag_s':lag*60,'slope':float(coef[0]),'intercept':float(coef[1]),'training_mse':mse}
    return best

def baseline_episode(e,fit):
    mask=e['mask'];st=e['time'][mask];sy=e['y'][mask];q=e['breath_time']+fit['lag_s']
    support=(q>=st[0])&(q<=st[-1])
    # Do not interpolate across sensor gaps longer than 5min.
    j=np.searchsorted(st,q).clip(1,len(st)-1);support&=(st[j]-st[j-1]<=300)
    y=np.maximum(0,fit['slope']*np.interp(q,st,sy)+fit['intercept'])
    return y,support

def bootstrap_participants(rows,seed=307,n=2000):
    df=pd.DataFrame(rows);groups={p:g for p,g in df.groupby('pid')};ids=list(groups);rng=np.random.default_rng(seed);values=[]
    for _ in range(n):
        chunks=[groups[p] for p in rng.choice(ids,len(ids),replace=True)]
        err=np.concatenate([g.error.to_numpy() for g in chunks]);base=np.concatenate([g.baseline_error.to_numpy() for g in chunks])
        values.append([np.mean(abs(err)),np.sqrt(np.mean(err**2)),np.mean(abs(base))-np.mean(abs(err))])
    ci=np.quantile(values,[.025,.975],axis=0)
    return {'participant_clusters':len(ids),'resamples':n,'mae_95_ci':ci[:,0].tolist(),'rmse_95_ci':ci[:,1].tolist(),'baseline_minus_model_mae_95_ci':ci[:,2].tolist()}

def empirical(processed,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);episodes,audit=load_episodes(processed)
    train=[e for e in episodes if e['split']=='train'];val=[e for e in episodes if e['split']=='validation'];test=[e for e in episodes if e['split']=='test']
    fits={};validation=[];lambdas=[.001,.01,.1,1,10,100]
    protocol={'split_seed':3072026,'test_access_rule':'Freeze model and lambda using training/validation only, then score test once.',
              'model_candidates':['flux','chamber','reduced'],'lambda_candidates':lambdas,'knot_spacing_s':600,
              'primary_endpoint':'MAE at measured breath times with >=30min future record; same baseline support',
              'minimum_clean_sensor_coverage':.6,'reference':'Measured breathalyzer blood-equivalent g/dL',
              'initial_state':'one fitted nonnegative equilibrium profile amplitude','tail':'censored, no zero padding',
              'fit_bounds':{'D_s_factor':[.1,30],'H_over_skin_permeability_or_Q_g_factor':[.03,100],'gain':[50,50000],'offset':[-50,50]},
              'eligibility':'lab sessions >=8 actual breath readings, >=2h, no breath gap >30min; not selected by prediction error'}
    save_json(out/'empirical_protocol.json',protocol)
    baseline=fit_baseline(train);save_json(out/'baseline_fit.json',baseline)
    for kind in protocol['model_candidates']:
        print('Calibrating',kind,'on',len(train),'training episodes',flush=True)
        fit=calibrate(train,kind);fits[kind]=fit;save_json(out/f'fit_{kind}.json',fit)
        for lam in lambdas:
            errors=[]
            for e in val:
                _,y,s=predict_episode(e,fit,lam);_,bs=baseline_episode(e,baseline);s&=bs
                errors.extend(y[s]-e['breath'][s])
            validation.append({'kind':kind,'lambda':lam,'mae':float(np.mean(np.abs(errors))),'rmse':float(np.sqrt(np.mean(np.square(errors)))),'observations':len(errors)})
        print(kind,fit['success'],'gain',round(fit['gain'],2),'Ds factor',round(np.exp(fit['theta'][0]),3),flush=True)
    pd.DataFrame(validation).to_csv(out/'validation_selection.csv',index=False)
    chosen=min(validation,key=lambda r:r['mae']);fit=fits[chosen['kind']];save_json(out/'frozen_model.json',fit|{'lambda':chosen['lambda'],'validation_selection':chosen})
    print('Frozen model',chosen,flush=True)
    # Test evaluation begins only here. Do not revise selection from these scores.
    rows=[];all_rows=[];episode_rows=[];examples=[]
    for e in test:
        r,pred,support=predict_episode(e,fit,chosen['lambda']);base,bs=baseline_episode(e,baseline);common=support&bs
        for i in range(len(pred)):
            row={'episode':e['id'],'pid':e['pid'],'t_s':float(e['breath_time'][i]),'truth':float(e['breath'][i]),'prediction':float(pred[i]),'baseline':float(base[i]),'error':float(pred[i]-e['breath'][i]),'baseline_error':float(base[i]-e['breath'][i]),'primary_support':bool(common[i])}
            all_rows.append(row)
            if common[i]:rows.append(row)
        episode_rows.append({'episode':e['id'],'pid':e['pid'],'n':int(common.sum()),**source_metrics(e['breath'][common],pred[common]),'initial_amplitude':r['initial_amplitude'],'sensor_rmse':float(np.sqrt(np.mean((r['predicted'][e['mask']]-e['y'][e['mask']])**2)))})
        np.savez_compressed(out/f"prediction_{e['id']}.npz",time=e['time'],observed=e['y'],mask=e['mask'],source=r['blood'],reforward=r['predicted'],breath_time=e['breath_time'],breath=e['breath'],singular_values=r['singular_values'])
        examples.append((e,r))
    pd.DataFrame(all_rows).to_csv(out/'test_predictions.csv',index=False);pd.DataFrame(episode_rows).to_csv(out/'test_episode_metrics.csv',index=False)
    df=pd.DataFrame(rows);summary={'selected_kind':chosen['kind'],'lambda':chosen['lambda'],'train_episodes':len(train),'validation_episodes':len(val),'test_episodes':len(test),'test_participants':df.pid.nunique(),'test_observations_primary':len(df),
        'model':source_metrics(df.truth,df.prediction),'baseline':source_metrics(df.truth,df.baseline),'bootstrap':bootstrap_participants(rows),
        'all_recorded_breath_points_model':source_metrics([r['truth'] for r in all_rows],[r['prediction'] for r in all_rows]),
        'accuracy_claim':'Held-out laboratory-subset performance only; not clinical validation or field validation.'}
    save_json(out/'empirical_metrics.json',summary)
    # Prespecified chronological personalized experiment: first eligible episode
    # calibrates, later episodes score. Same population-selected model/lambda.
    personal=[]
    for pid in sorted(set(e['pid'] for e in test)):
        es=sorted([e for e in test if e['pid']==pid],key=lambda e:e['t0'])
        if len(es)<2:continue
        pf=calibrate(es[:1],chosen['kind'],start=fit['theta'],max_nfev=45)
        for e in es[1:]:
            _,pred,s=predict_episode(e,pf,chosen['lambda'])
            for i in np.where(s)[0]:personal.append({'pid':pid,'episode':e['id'],'truth':float(e['breath'][i]),'prediction':float(pred[i]),'calibration_episode':es[0]['id'],'calibration_success':pf['success']})
    pd.DataFrame(personal).to_csv(out/'personalized_predictions.csv',index=False)
    if personal:save_json(out/'personalized_metrics.json',{'participants':len(set(r['pid'] for r in personal)),'observations':len(personal),'metrics':source_metrics([r['truth'] for r in personal],[r['prediction'] for r in personal]),'protocol':'calibrate first eligible session; evaluate later sessions; lambda from participant-disjoint validation'})
    # Figures: show median and worst episode, not just best-fitting examples.
    import matplotlib.pyplot as plt
    ranking=sorted(episode_rows,key=lambda r:r['rmse']);ids=[ranking[len(ranking)//2]['episode'],ranking[-1]['episode']]
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for j,eid in enumerate(ids):
        e,r=next((e,r) for e,r in examples if e['id']==eid)
        ax[j,0].scatter(e['breath_time']/3600,e['breath'],s=22,label='Measured breath equivalent',color='#17365c');ax[j,0].plot(e['time']/3600,r['blood'],label='Reconstruction',color='#c75439');ax[j,0].axvspan(max(0,e['time'][-1]/3600-.5),e['time'][-1]/3600,color='gray',alpha=.15);ax[j,0].set(xlabel='Time from first recorded breath (h)',ylabel='g/dL',title=('Median' if j==0 else 'Worst')+' held-out episode: '+eid);ax[j,0].legend(fontsize=8)
        ax[j,1].plot(e['time']/3600,e['y'],label='Observed clean sensor',alpha=.6);ax[j,1].plot(e['time']/3600,r['predicted'],label='Re-forward prediction');ax[j,1].set(xlabel='Time (h)',ylabel='Device-reported µg/L');ax[j,1].legend(fontsize=8)
    fig.savefig(out/'heldout_examples.png',dpi=180);plt.close(fig)
    return summary
