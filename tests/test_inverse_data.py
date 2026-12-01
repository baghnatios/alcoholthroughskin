import numpy as np
import pandas as pd
from alcohol_diffusion.transport import TransportModel
from alcohol_diffusion.inverse import reconstruct,response_matrix
from alcohol_diffusion.data import measured_breath,split_participants

def test_known_input_reconstruction_and_reforward():
    t=np.arange(0,36001,120.);m=TransportModel(cells=(15,20),boundary='flux')
    _,P,G=response_matrix(m,t,600.)
    b=.08*np.exp(-((t-10000)/2500)**2)
    y=m.predict(b,120,normalize=True)
    r=reconstruct(m,t,y,regularization=1e-5,spacing=600,initial=False)
    assert np.sqrt(np.mean((r['blood']-b)**2))<.0005
    assert np.sqrt(np.mean((r['predicted']-y)**2))<.0001
    assert np.min(r['blood'])>=0

def test_initial_state_is_not_forced_to_zero():
    t=np.arange(0,14401,120.);m=TransportModel(cells=(10,10))
    y=.04*(1-m.predict(np.ones(len(t)),120,normalize=True))
    r=reconstruct(m,t,y,regularization=1.,initial=True)
    assert abs(r['initial_amplitude']-.04)<1e-5
    assert np.max(r['blood'])<1e-5

def test_real_labels_exclude_interpolation_and_generated_zeros():
    f=pd.DataFrame({'filename':['survey_Final_SessionSurvey.csv','field_Final_Random.csv','TAC_Final.csv','field_Final_Random.csv'],
                    'bac':[.1,.1,0,.1],'bac_unix':[1,2,3,4],'interpolated':[None,'interpolated','non-drinking',None],'abma':[None,None,None,'Yes']})
    assert measured_breath(f).tolist()==[True,False,False,False]

def test_participant_splits_reproducible_and_disjoint():
    ids=[f'{i:03}' for i in range(100)];a=split_participants(ids)
    assert a==split_participants(list(reversed(ids)))
    assert [list(a.values()).count(x) for x in ['train','validation','test']]==[60,20,20]

def test_potential_participant_aliases_never_cross_splits():
    ids=[f'{i:03}' for i in range(100)]+['008-sac','047-sac']
    s=split_participants(ids)
    assert s['008']==s['008-sac']
    assert s['047']==s['047-sac']

def test_ridge_stabilizes_unobserved_tail():
    t=np.arange(0,14401,120.);m=TransportModel(cells=(10,10));y=np.ones(len(t))*.03
    mask=t<7200
    r=reconstruct(m,t,y,regularization=1,ridge=.1,mask=mask)
    assert np.isfinite(r['blood']).all()
    assert r['blood'].max()<.2
