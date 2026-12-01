"""Reproducible numerical verification and controlled synthetic experiments."""
from pathlib import Path
from dataclasses import replace,asdict
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .transport import Parameters,TransportModel,bac_to_molar,molar_to_bac
from .inverse import reconstruct,source_metrics

def triangular(t,peak=.08,peak_time=3600.,decline=.018/3600):
    t=np.asarray(t);return np.maximum(0,np.where(t<=peak_time,peak*t/peak_time,peak-decline*(t-peak_time)))

def save_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False))

def verification(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);p=Parameters()
    t=np.arange(0,43201,10.);b=bac_to_molar(triangular(t));ref=TransportModel(p,cells=(80,80)).simulate(t,b)
    rows=[]
    # Independent spatial refinements at fixed dt; time refinements at fixed mesh.
    for ne,ns,dt in [(10,40,10),(20,40,10),(40,40,10),(80,40,10),(40,10,10),(40,20,10),(40,80,10),(40,40,120),(40,40,60),(40,40,30)]:
        tt=np.arange(0,43201,dt,dtype=float);m=TransportModel(p,cells=(ne,ns));r=m.simulate(tt,bac_to_molar(triangular(tt)))
        yref=np.interp(tt,t,ref['output']);den=np.sum(np.maximum(r['inflow'][1:],0)*np.diff(tt))
        rows.append(dict(ne=ne,ns=ns,dt=dt,relative_l2=float(np.linalg.norm(r['output']-yref)/np.linalg.norm(yref)),peak_relative_error=float(abs(r['output'].max()-yref.max())/yref.max()),peak_time_error_s=float(abs(tt[r['output'].argmax()]-t[ref['output'].argmax()])),mass_relative_residual=float(max(abs(r['mass_residual']))/den)))
    pd.DataFrame(rows).to_csv(out/'convergence.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ns in [10,20,40,80]:
        rr=next(r for r in rows if r['ne']==40 and r['ns']==ns and r['dt']==10)
        ax[0].scatter(ns,rr['relative_l2']*100,color='#147d92')
    ax[0].set(xlabel='Stratum-corneum cells',ylabel='Waveform error against fine reference (%)',yscale='log')
    tr=[r for r in rows if r['ne']==r['ns']==40];ax[1].plot([r['dt'] for r in tr],[r['relative_l2']*100 for r in tr],'o-')
    ax[1].set(xlabel='Backward-Euler step (s)',ylabel='Waveform error (%)',yscale='log')
    fig.savefig(out/'convergence.png',dpi=180);plt.close(fig)
    save_json(out/'verification.json',{'reference_cells':[80,80],'reference_dt':10,'convergence':rows})
    return rows

def forward(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);t=np.arange(0,43201,30.);b=triangular(t)
    model=TransportModel();r=model.simulate(t,bac_to_molar(b));np.savez_compressed(out/'forward.npz',**{k:v for k,v in r.items() if v is not None},depth_m=model.x)
    fig,ax=plt.subplots(3,1,figsize=(10,10),layout='constrained')
    im=ax[0].pcolormesh(t/3600,model.x*1e6,r['concentration'].T,shading='auto',cmap='magma');ax[0].axhline(model.p.L_e*1e6,color='cyan',lw=1)
    ax[0].set(xlabel='Time (h)',ylabel='Depth from blood (µm)',title='Tissue ethanol concentration');fig.colorbar(im,ax=ax[0],label='mol/m³ of tissue')
    ax[1].plot(t/3600,b,label='Prescribed blood input',color='#17365c');ax[1].set(ylabel='Blood input (g/dL)',xlabel='Time (h)');ax2=ax[1].twinx();ax2.plot(t/3600,r['output'],color='#c75439',label='Gas chamber');ax2.set_ylabel('Gas concentration (mol/m³)');ax[1].legend(loc='upper left');ax2.legend(loc='upper right')
    for hour in [.5,1,2,4,6]:
        i=np.argmin(abs(t-hour*3600));ax[2].plot(model.x*1e6,r['concentration'][i],label=f'{hour:g} h')
    ax[2].set(xlabel='Depth (µm)',ylabel='Tissue concentration (mol/m³)');ax[2].axvline(200,color='gray',ls='--');ax[2].legend(ncol=5)
    fig.savefig(out/'forward.png',dpi=180);plt.close(fig)
    # Full capillary PDE versus published four-compartment reduction.
    fine=TransportModel(cells=(40,40),capillary=True).predict(bac_to_molar(b),30)
    reduced=TransportModel(cells=(1,1),capillary=True).predict(bac_to_molar(b),30)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.plot(t/3600,fine,label='Spatial model + capillary');ax.plot(t/3600,reduced,label='Four-compartment reduction');ax.set(xlabel='Time (h)',ylabel='Gas concentration (mol/m³)');ax.legend();fig.savefig(out/'reduced_comparison.png',dpi=180);plt.close(fig)
    save_json(out/'reduced_comparison.json',{'relative_waveform_difference':float(np.linalg.norm(fine-reduced)/np.linalg.norm(fine)),'fine_peak_lag_min':float((t[fine.argmax()]-t[b.argmax()])/60),'reduced_peak_lag_min':float((t[reduced.argmax()]-t[b.argmax()])/60)})

def sensitivity(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);t=np.arange(0,43201,60.);b=triangular(t);p=Parameters();rows=[]
    for boundary in ['chamber','flux']:
        for name in ['L_s','D_s','K_s','V_g','Q_g']:
            if boundary=='flux' and name in ['V_g','Q_g']:continue
            for factor in [.5,.75,1,1.25,1.5,2]:
                m=TransportModel(replace(p,**{name:getattr(p,name)*factor}),boundary=boundary)
                y=m.predict(bac_to_molar(b),60)
                rows.append({'boundary':boundary,'parameter':name,'factor':factor,'peak_lag_min':float((t[y.argmax()]-t[b.argmax()])/60),'peak_output':float(y.max()),'output_unit':'mol/m3' if boundary=='chamber' else 'mol/m2/s','tail_at_12h':float(y[-1])})
    df=pd.DataFrame(rows);df.to_csv(out/'sensitivity.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for name in ['L_s','D_s','V_g','Q_g']:
        d=df[(df.boundary=='chamber')&(df.parameter==name)];ax.plot(d.factor,d.peak_lag_min,'o-',label=name)
    ax.set(xlabel='Factor relative to literature starting value',ylabel='Peak lag (min)',title='One parameter varied at a time');ax.legend();fig.savefig(out/'sensitivity.png',dpi=180);plt.close(fig)

def synthetic(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(307)
    # Independent, finer generating mesh. Freeze lambda on two tuning profiles.
    t=np.arange(0,43201,120.);generator=TransportModel(cells=(70,90),boundary='flux');inverse=TransportModel(cells=(30,40),boundary='flux')
    tune=[.06*np.exp(-((t-9000)/3000)**2),.04*np.exp(-((t-6000)/1600)**2)+.05*np.exp(-((t-18000)/4000)**2)]
    candidates=[.0001,.001,.01,.1,1,10];scores=[]
    noisy=[generator.predict(b,120,True)+rng.normal(0,.0008,len(t)) for b in tune]
    for lam in candidates:
        scores.append(np.mean([source_metrics(b,reconstruct(inverse,t,y,regularization=lam,initial=False)['blood'])['rmse'] for b,y in zip(tune,noisy)]))
    chosen=candidates[int(np.argmin(scores))]
    # Previously unseen input shapes; different grid prevents exact inverse crime.
    truth=.065*np.exp(-((t-8500)/2100)**2)+.04*np.exp(-((t-16000)/2600)**2)
    rows=[];examples={}
    for factor in [.5,1,2]:
        gen=TransportModel(replace(Parameters(),D_s=Parameters().D_s*factor),cells=(70,90),boundary='flux')
        clean=gen.predict(truth,120,True)
        for step in [120,300,900,1800]:
            # Observation mask at nearest numerical grid points; record actual intervals.
            idx=np.unique(np.rint(np.arange(0,t[-1]+1,step)/120).astype(int));idx=idx[idx<len(t)]
            mask=np.zeros(len(t),bool);mask[idx]=True
            for noise in [0,.01,.05,.1]:
                for seed in range(10):
                    y=clean+np.random.default_rng(1000+seed).normal(0,noise*.06,len(t))
                    est=reconstruct(inverse,t,y,regularization=chosen,mask=mask,initial=False)
                    metrics=source_metrics(truth,est['blood']);rows.append(dict(diffusivity_factor=factor,requested_sample_s=step,noise_fraction=noise,seed=seed,**metrics))
                    if factor==1 and step==120 and noise==.05 and seed==0:examples={'time':t,'truth':truth,'observed':y,'reconstructed':est['blood'],'reforward':est['predicted']}
    df=pd.DataFrame(rows);df.to_csv(out/'synthetic_trials.csv',index=False);np.savez_compressed(out/'synthetic_example.npz',**examples)
    save_json(out/'synthetic_protocol.json',{'tuning_lambdas':candidates,'tuning_rmse':scores,'selected_lambda':chosen,'seeds_per_setting':10,'generator_cells':[70,90],'inverse_cells':[30,40],'noise_reference_g_dl':.06,'sampling_note':'300 s requests alternate 240/360 s on the 120 s solver grid; others exact','regularization':'mean residual square + lambda mean second-difference square'})
    fig,ax=plt.subplots(2,1,figsize=(9,7),layout='constrained');ax[0].plot(t/3600,examples['truth'],label='True synthetic source');ax[0].plot(t/3600,examples['reconstructed'],label='Reconstruction');ax[0].set(ylabel='g/dL',xlabel='Time (h)');ax[0].legend()
    d=df[df.noise_fraction==.05].groupby(['diffusivity_factor','requested_sample_s']).rmse.mean().unstack();im=ax[1].imshow(d.to_numpy(),aspect='auto');ax[1].set(xticks=range(len(d.columns)),xticklabels=d.columns/60,yticks=range(len(d.index)),yticklabels=d.index,xlabel='Requested observation interval (min)',ylabel='True / assumed diffusivity');fig.colorbar(im,ax=ax[1],label='Reconstruction RMSE (g/dL)');fig.savefig(out/'synthetic.png',dpi=180);plt.close(fig)
