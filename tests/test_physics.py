from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
from alcohol_diffusion.transport import Parameters,TransportModel,bac_to_molar,molar_to_bac

def test_units_round_trip():
    assert abs(float(bac_to_molar(.08))-17.365)<.01
    assert np.allclose(molar_to_bac(bac_to_molar([0,.02,.08])),[0,.02,.08])

def test_steady_resistance_and_partition():
    p=Parameters();m=TransportModel(p,cells=(7,11));u=m.steady()
    R=p.L_e/(p.D_e*p.K_e)+p.L_s/(p.D_s*p.K_s)+1/p.H
    expected=1/(1+p.Q_g*p.K_g*R/p.area)
    assert np.isclose(u[-1],expected,rtol=1e-10)
    fluxes=np.array([g*(u[i]-u[j]) for i,j,g in m.edges])
    assert np.allclose(fluxes, p.Q_g*p.K_g*u[-1],rtol=1e-10,atol=1e-25)
    # Face potentials extrapolated from the two cells agree; concentration jumps by K ratio.
    j=6;flow=fluxes[j]/p.area
    ul=u[j]-flow*m.dx[j]/(2*m.D[j]*m.K[j]);ur=u[j+1]+flow*m.dx[j+1]/(2*m.D[j+1]*m.K[j+1])
    assert np.isclose(ul,ur,rtol=1e-10)

def test_mass_positivity_and_zero():
    t=np.arange(0,36001,30.);b=np.maximum(0,1-abs(t-4000)/4000)
    for boundary in ['chamber','flux']:
        for capillary in [False,True]:
            m=TransportModel(cells=(12,15),boundary=boundary,capillary=capillary)
            z=m.simulate(t,np.zeros(len(t)))
            assert np.max(abs(z['potential']))==0
            r=m.simulate(t,b)
            assert r['potential'].min()>-1e-12
            influx=np.sum(np.maximum(r['inflow'][1:],0)*np.diff(t))
            assert np.max(abs(r['mass_residual']))/influx<1e-8
            assert r['storage'][-1]<r['storage'].max()*.05

def test_closed_chamber_equilibrium():
    m=TransportModel(replace(Parameters(),Q_g=0),cells=(10,10))
    assert np.allclose(m.steady(),1,rtol=1e-7)

def test_homogeneous_slab_against_series():
    p=Parameters(L_e=.5,L_s=.5,D_e=1,D_s=1,K_e=1,K_s=1,area=1)
    m=TransportModel(p,cells=(80,80),boundary='flux')
    t=np.array([0,.05,.1,.2]);r=m.simulate(t,np.ones(len(t)),method='exact_zoh')
    n=np.arange(1,1001)[:,None];x=m.x[None,:]
    exact=1-m.x-2/np.pi*np.sum(np.sin(np.pi*n*x)*np.exp(-n*n*np.pi**2*.1)/n,axis=0)
    assert np.max(abs(r['potential'][2]-exact))<3e-5

def test_exact_kernel_and_independent_ivp():
    m=TransportModel(cells=(6,8));t=np.arange(0,7201,60.);b=np.ones(len(t))
    r=m.simulate(t,b,method='exact_zoh')
    assert np.allclose(m.predict(b,60),r['output'],rtol=1e-8,atol=1e-12)
    ode=solve_ivp(lambda _,q:(m.S@q+m.f)/m.mass,(0,t[-1]),np.zeros(len(m.mass)),method='Radau',t_eval=t,rtol=1e-9,atol=1e-11)
    assert ode.success
    assert np.max(abs((ode.y.T-r['potential'])))<1e-7

def test_anderson_four_compartment_balance():
    p=Parameters();m=TransportModel(p,cells=(1,1),capillary=True);u=np.array([1.2,.8,.4,.1]);blood=1.5
    g0=p.D_e*p.K_e*p.capillary_area/(p.L_e/2)
    g1=p.area/(p.L_e/(2*p.D_e*p.K_e)+p.L_s/(2*p.D_s*p.K_s))
    g2=p.D_s*p.K_s*p.area/(p.L_s/2)
    expected=np.array([p.blood_flow*(blood-u[0])-g0*(u[0]-u[1]),g0*(u[0]-u[1])-g1*(u[1]-u[2]),g1*(u[1]-u[2])-g2*(u[2]-u[3]),g2*(u[2]-u[3])-p.Q_g*p.K_g*u[3]])
    assert np.allclose(m.S@u+m.f*blood,expected,rtol=1e-12,atol=1e-25)

def test_parameter_validation():
    import pytest
    with pytest.raises(ValueError):TransportModel(replace(Parameters(),D_s=-1))
    with pytest.raises(ValueError):TransportModel(cells=(0,2))
