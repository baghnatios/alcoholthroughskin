"""Scientific diagnostics from saved out-of-fold predictions; never refits models."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(folder):
    folder=Path(folder);m=json.loads((folder/'metrics.json').read_text());r=pd.read_csv(folder/'out_of_fold_predictions.csv',dtype={'group':str,'pid':str})
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    keys=['lab','field_positive','field_zero'];labels=['Laboratory','Field: positive','Field: measured zero'];x=np.arange(3)
    for dx,key,color,label in [(-.2,'selected','#167d8d','Selected estimator'),(.2,'shift','#b86a34','Shift/scale baseline')]:
        vals=[m['metrics'][s][key]['macro_mae'] for s in keys]
        axes[0].bar(x+dx,vals,.38,label=label,color=color)
    axes[0].set_xticks(x,labels,rotation=15,ha='right');axes[0].set_ylabel('Participant-macro MAE (g/dL)');axes[0].legend(fontsize=8)
    axes[0].set_title('Errors by observation context')
    a=axes[1];a.hexbin(r.target,r.selected_prediction,gridsize=35,mincnt=1,bins='log',cmap='viridis');lim=max(r.target.max(),r.selected_prediction.max())*1.02
    a.plot([0,lim],[0,lim],color='#b86a34',ls='--');a.set(xlabel='Measured breath-equivalent (g/dL)',ylabel='Estimated (g/dL)',title='Every held-out observation',xlim=(0,lim),ylim=(0,lim))
    a=axes[2];rows=[]
    for context,color in [('lab','#167d8d'),('field','#b86a34')]:
        d=r[r.context==context].copy();d['bin']=pd.cut(d.target,[-.001,0,.02,.04,.06,.08,.10,np.inf])
        g=d.groupby('bin',observed=True).agg(measured=('target','mean'),estimated=('selected_prediction','mean'),count=('target','size'))
        a.plot(g.measured,g.estimated,'o-',color=color,label=context)
        g['context']=context;rows.append(g.reset_index())
    a.plot([0,lim],[0,lim],'--',color='gray');a.set(xlabel='Mean measured in bin (g/dL)',ylabel='Mean estimated in bin (g/dL)',title='Calibration by measured level');a.legend(fontsize=8)
    fig.suptitle('Participant-held-out, retrospective development evaluation',fontsize=13)
    fig.savefig(folder/'accuracy_diagnostics.png',dpi=180,bbox_inches='tight');plt.close(fig)
    pd.concat(rows).to_csv(folder/'calibration_by_level.csv',index=False)
    lab=r[r.context=='lab'].copy();lab['error']=abs(lab.selected_prediction-lab.target)
    errors=lab.groupby('episode').error.mean().sort_values();chosen=[]
    for quantile in [.5,.9,1.]:
        target=errors.quantile(quantile);episode=(errors-target).abs().idxmin();chosen.append((quantile,episode))
    fig,axes=plt.subplots(3,1,figsize=(10,9),layout='constrained')
    for ax,(quantile,episode) in zip(axes,chosen):
        d=lab[lab.episode==episode].sort_values('time_s');time=(d.time_s-d.time_s.min())/3600
        ax.plot(time,d.target,'o-',label='Actual breath reference',color='black',ms=3)
        ax.plot(time,d.selected_prediction,label='Held-out estimate',color='#167d8d')
        ax.plot(time,d.shift_prediction,'--',label='Shift/scale',color='#b86a34')
        ax.set(title=f'{int(quantile*100)}th percentile episode error: {episode}; MAE {errors.loc[episode]:.4f} g/dL',xlabel='Hours since first reference',ylabel='Breath-equivalent g/dL',ylim=(0,None))
        ax.legend(fontsize=8)
    fig.suptitle('Median, difficult and worst laboratory episodes (chosen by error)',fontsize=13)
    fig.savefig(folder/'held_out_examples.png',dpi=160,bbox_inches='tight');plt.close(fig)
    return {'figures':['accuracy_diagnostics.png','held_out_examples.png'],'selection_rule':'episodes nearest 50th, 90th and 100th percentile of laboratory episode MAE'}
