"""Identifiability, numerical refinement and parameter-scenario diagnostics."""
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
import pandas as pd
from .transport import TransportModel
from .inverse import reconstruct,response_matrix
from .development import candidate_model,candidate_reconstruction
from .data import load_episodes
from .experiments import save_json

def run(processed,out):
    out=Path(out);c=json.loads((out/'frozen_candidate.json').read_text());es,_=load_episodes(processed)
    # Deterministic training-only examples, independent of best/worst score.
    selected=sorted([e for e in es if e['split']=='train'],key=lambda e:e['id'])[:5]
    model=candidate_model(c);refinement=[]
    for e in selected:
        original=candidate_reconstruction(e,c);fine=TransportModel(model.p,cells=(60,100),boundary=c['boundary'])
        r=reconstruct(fine,e['time'],e['y'],gain=1000,regularization=c['lambda'],ridge=c['ridge'],mask=e['mask'])
        # Halve integration grid while preserving EXACTLY the same observations.
        tt=np.arange(0,e['time'][-1]+.01,30.);yy=np.full(len(tt),np.nan);yy[::2]=e['y']
        rtime=reconstruct(fine,tt,yy,gain=1000,regularization=c['lambda'],ridge=c['ridge'])
        scale=c['scale'];b=original['blood']*scale
        refinement.append({'episode':e['id'],'spatial_source_rms_difference_g_dl':float(np.sqrt(np.mean((b-r['blood']*scale)**2))),
                           'space_time_source_rms_difference_g_dl':float(np.sqrt(np.mean((b-rtime['blood'][::2]*scale)**2)))})
    pd.DataFrame(refinement).to_csv(out/'inverse_refinement.csv',index=False)
    e=selected[len(selected)//2];curves=[];settings=[]
    for df in [.75,1,1.25]:
        for gainf in [.8,1,1.2]:
            m=TransportModel(replace(model.p,D_s=model.p.D_s*df),cells=(30,40),boundary=c['boundary'])
            r=reconstruct(m,e['time'],e['y'],gain=c['effective_gain']*gainf,regularization=c['lambda'],ridge=c['ridge'],mask=e['mask'])
            curves.append(r['blood']);settings.append({'D_s_factor':df,'gain_factor':gainf})
    curves=np.asarray(curves);np.savez_compressed(out/'parameter_scenarios.npz',time=e['time'],source_curves=curves)
    # Identify a poorly visible source direction well BEFORE the record ends.
    t=np.arange(0,43201,120.);knots,P,G=response_matrix(model,t,600)
    keep=(knots>=3600)&(knots<=21600);U,s,Vh=np.linalg.svd(G[:,keep],full_matrices=False)
    perturb=np.zeros(len(knots));perturb[keep]=Vh[-1];perturb*=.015/max(abs(perturb))
    a=np.zeros(len(knots));a[keep]=.025;source1=P@(a+perturb);source2=P@(a-perturb)
    y1=G@(a+perturb);y2=G@(a-perturb)
    ambiguity={'source_max_difference_g_dl':float(max(abs(source1-source2))),
               'normalized_output_max_difference_g_dl':float(max(abs(y1-y2))),
               'minimum_singular_value':float(s[-1]),'maximum_singular_value':float(s[0]),
               'interpretation':'constructed nonnegative inputs differing in a weakly transmitted oscillatory direction; not human observations'}
    np.savez_compressed(out/'ambiguity_example.npz',time=t,source1=source1,source2=source2,output1=y1,output2=y2,singular_values=s)
    save_json(out/'diagnostics.json',{'refinement':refinement,'scenario_episode':e['id'],'scenario_settings':settings,
              'scenario_interpretation':'deterministic sensitivity envelope, not a confidence or credible interval','ambiguity':ambiguity})
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    ax[0,0].fill_between(e['time']/3600,curves.min(axis=0),curves.max(axis=0),alpha=.3,color='#147d92');ax[0,0].scatter(e['breath_time']/3600,e['breath'],s=15,color='#17365c');ax[0,0].set(xlabel='Record time (h)',ylabel='g/dL',title='Parameter-scenario envelope (not statistical coverage)')
    ax[0,1].semilogy(s,'o-',ms=3);ax[0,1].set(xlabel='Singular-value index',ylabel='Singular value',title='Information lost through transport')
    ax[1,0].plot(t/3600,source1,label='Source A');ax[1,0].plot(t/3600,source2,label='Source B');ax[1,0].set(xlabel='Time (h)',ylabel='g/dL');ax[1,0].legend()
    ax[1,1].plot(t/3600,y1,label='Output A');ax[1,1].plot(t/3600,y2,'--',label='Output B');ax[1,1].set(xlabel='Time (h)',ylabel='Normalized sensor response');ax[1,1].legend()
    fig.savefig(out/'identifiability.png',dpi=180);plt.close(fig)
    return ambiguity
