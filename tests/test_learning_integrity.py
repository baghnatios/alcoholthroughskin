import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from alcohol_diffusion.features import sensor_features,physics_features
from alcohol_diffusion.nested_evaluation import columns,macro_mae,weights,train
from alcohol_diffusion.forward_diagnostic import initial_responses
from alcohol_diffusion.transport import TransportModel

def fixture_record():
    t=np.arange(0,21601,60.)
    y=50*np.exp(-((t-9000)/3000)**2)
    return {'time':t,'y':y,'mask':np.ones(len(t),bool),'temperature':np.ones(len(t))*33,'motion':np.ones(len(t))*.1,
            'breath':np.array([.02,.05]),'pid':'001','id':'001_lab_0'}

def test_feature_values_cannot_depend_on_source_labels_or_identity():
    e=fixture_record();q=np.array([7500.,9000.]);a=sensor_features(e,q);pa=physics_features(e,q)
    e['breath']=np.array([999.,-999.]);e['pid']='different';e['id']='unknown';e['minutes_into_episode']=999
    pd.testing.assert_frame_equal(a,sensor_features(e,q));pd.testing.assert_frame_equal(pa,physics_features(e,q))

def test_window_features_invariant_to_absolute_clock():
    e=fixture_record();q=np.array([7500.,9000.]);a=sensor_features(e,q)
    e['time']=e['time']+1.7e9
    pd.testing.assert_frame_equal(a,sensor_features(e,q+1.7e9),atol=1e-8)

def test_model_feature_selection_excludes_metadata():
    t=pd.DataFrame(columns=['pid','group','episode','time_s','target','minutes_into_episode','r_tac_mean','c_temperature','p_source','shift_0'])
    assert columns(t,'hybrid')==['r_tac_mean','c_temperature','p_source']
    assert columns(t,'sensor')==['r_tac_mean','c_temperature']

def test_grouped_nested_splits_disjoint():
    groups=np.repeat([f'{i:03}' for i in range(20)],5);X=np.arange(len(groups))
    for a,b in GroupKFold(5,shuffle=True,random_state=307).split(X,groups=groups):
        assert set(groups[a]).isdisjoint(groups[b])
        for c,d in GroupKFold(3).split(X[a],groups=groups[a]):
            assert set(groups[a[c]]).isdisjoint(groups[a[d]])
            assert set(groups[a[c]]).isdisjoint(groups[b])

def test_each_group_has_equal_total_training_weight():
    groups=['a','a','a','b'];w=weights(groups)
    assert np.isclose(w[:3].sum(),w[3])
    assert np.isclose(macro_mae(np.zeros(4),np.array([1,1,1,3]),groups),2)

def test_imputer_is_fit_on_training_rows_only():
    a=pd.DataFrame({'group':['a','a','b','b'],'target':[0,.02,.03,.01],'r_x':[1.,3.,np.nan,5.]})
    m,cols=train(a,{'family':'ridge','alpha':1.})
    assert m.named_steps['simpleimputer'].statistics_[0]==3
    b=pd.DataFrame({'r_x':[1000.,np.nan]});m.predict(b[cols])
    assert m.named_steps['simpleimputer'].statistics_[0]==3

def test_initial_compartment_responses_match_independent_simulation():
    m=TransportModel(cells=(5,8));t=np.arange(0,3601,60.);H=initial_responses(m,t)
    q=np.zeros(len(m.mass));q[:5]=1
    r=m.simulate(t,np.zeros(len(t)),method='exact_zoh',initial=q)
    assert np.allclose(H[:,0],r['output']/m.dc_gain,atol=1e-9)

def test_personal_calibration_uses_first_session_only():
    from alcohol_diffusion.personalization import chronological_predictions
    f=pd.DataFrame({'pid':['a']*8,'group':['a']*8,'episode':['first']*4+['later']*4,
                    'target':[.01,.02,.03,.04,.05,.04,.03,.02],'base_prediction':[.01,.02,.03,.04,.04,.03,.02,.01]})
    a=chronological_predictions(f,{'first':0,'later':1},10)
    f.loc[f.episode=='later','target']=999
    b=chronological_predictions(f,{'first':0,'later':1},10)
    assert np.allclose(a.personal_prediction,b.personal_prediction)
    assert set(a.episode)=={'later'}

def test_group_conformal_uses_max_per_person_and_finite_rank():
    from alcohol_diffusion.uncertainty import group_radius
    error=np.repeat(np.arange(1,11)/100,2);g=np.repeat(np.arange(10),2)
    radius,s=group_radius(error,np.zeros(20),g,.1)
    assert np.isclose(radius,.1) and len(s)==10

def test_context_weighting_equalizes_regimes_within_person():
    from alcohol_diffusion.cross_context import sample_weights
    f=pd.DataFrame({'group':['a']*6+['b']*2,'context':['lab']*3+['field']*3+['lab']*2,'target':[.1,.1,.1,.1,0,0,.1,.1]})
    w=sample_weights(f,'balanced')
    assert np.isclose(w[:6].sum(),w[6:].sum())
    assert np.isclose(w[:3].sum(),w[3])
    assert np.isclose(w[3],w[4:6].sum())

class ConstantEstimator:
    def predict(self,frame):
        return np.full(len(frame),.025)

def test_inference_abstains_at_edges_and_through_missing_sensor_context():
    from alcohol_diffusion.inference import estimate_record
    e=fixture_record()
    f=pd.DataFrame({'time_s':e['time'],'sensor_output':e['y'],'temperature_C':e['temperature'],'motion_g':e['motion']})
    bundle={'model':ConstantEstimator(),'columns':['r_tac_-1800_0_mean']}
    q=np.array([0.,9000.,21600.])
    f['valid']=True
    a=estimate_record(f,bundle,q)
    assert a.adequate_sensor_context.tolist()==[False,True,False]
    assert np.isnan(a.estimated_breath_equivalent_g_dl.iloc[0])
    f.loc[(f.time_s>=7200)&(f.time_s<=12600),'sensor_output']=np.nan
    b=estimate_record(f,bundle,q)
    assert not b.adequate_sensor_context.any()

def test_inference_rejects_deleted_time_rows_and_string_validity_flags():
    import pytest
    from alcohol_diffusion.inference import estimate_record
    e=fixture_record()
    f=pd.DataFrame({'time_s':e['time'],'sensor_output':e['y'],'temperature_C':e['temperature'],'motion_g':e['motion']})
    bundle={'model':ConstantEstimator(),'columns':['r_tac_-1800_0_mean']}
    with pytest.raises(ValueError,match='uniformly spaced'):
        estimate_record(f.drop(index=10),bundle)
    f['valid']='False'
    with pytest.raises(ValueError,match='Boolean'):
        estimate_record(f,bundle)

def test_blended_prediction_routes_only_declared_columns():
    from alcohol_diffusion.boosted_evaluation import Blend
    class FeatureEstimator:
        def predict(self,X):return X.iloc[:,0].to_numpy()
    blend=Blend([(.5,FeatureEstimator(),['a']),(.5,FeatureEstimator(),['b'])])
    t=pd.DataFrame({'a':[.01,.03],'b':[.05,.07],'target':[999,999]})
    assert np.allclose(blend.predict(t),[.03,.05])
    t.target=-999
    assert np.allclose(blend.predict(t),[.03,.05])
