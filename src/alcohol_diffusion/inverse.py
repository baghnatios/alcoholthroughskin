"""Nonnegative retrospective deconvolution on piecewise-linear input bases."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import fftconvolve

def linear_basis(times, spacing=600.):
    t=np.asarray(times,float)
    knots=np.r_[np.arange(t[0],t[-1],spacing),t[-1]]
    # Each hat function is one possible source shape with one unit knot.
    eye=np.eye(len(knots))
    return knots,np.column_stack([np.interp(t,knots,e) for e in eye])

def response_matrix(model,times,spacing=600.,normalize=True):
    t=np.asarray(times,float);dt=np.diff(t)
    if not np.allclose(dt,dt[0]):raise ValueError('uniform time grid required')
    knots,P=linear_basis(t,spacing)
    h=model.kernel(dt[0],len(t),normalize)
    # Column j is the wrist response to basis curve j. Linearity lets the
    # inverse form any candidate prediction with a matrix-vector product.
    G=fftconvolve(P,h[:,None],axes=0)[:len(t)]
    return knots,P,G

def reconstruct(model,times,observed,gain=1.,offset=0.,regularization=1.,spacing=600.,mask=None,initial=True,upper=np.inf,ridge=0.):
    """Regularization is dimensionless after sensor output is divided by gain.

    Loss = mean squared residual + lambda * mean squared second differences.
    Knot spacing is in seconds; lambda depends on this declared convention.
    An optional nonnegative initial-equilibrium amplitude captures prehistory;
    this is one initial-state family, not arbitrary initial-state identification.
    No test-source values are accepted by this function.
    """
    if gain<=0 or regularization<0:raise ValueError('gain>0 and lambda>=0 required')
    t=np.asarray(times,float);y=(np.asarray(observed,float)-offset)/gain
    if mask is None:mask=np.isfinite(y)
    else:mask=np.asarray(mask,bool)&np.isfinite(y)
    if mask.sum()<3:raise ValueError('at least three observed values required')
    knots,P,G=response_matrix(model,t,spacing)
    # Steady initial state for unit source decays as one minus the unit step response.
    initial_response=1-model.predict(np.ones(len(t)),t[1]-t[0],normalize=True)
    X=np.column_stack([G,initial_response]) if initial else G
    D=np.diff(np.eye(len(knots)),n=2,axis=0)
    if initial:D=np.pad(D,((0,0),(0,1)))
    R=np.eye(X.shape[1]);R[-1,-1]=0 if initial else 1
    # Stack the data residual and penalties as rows of one least-squares
    # system. Padding D above exempts the initial-equilibrium term from curvature.
    A=np.vstack([X[mask]/np.sqrt(mask.sum()),np.sqrt(regularization/max(1,len(D)))*D,np.sqrt(ridge/len(knots))*R])
    rhs=np.r_[y[mask]/np.sqrt(mask.sum()),np.zeros(len(D)+len(R))]
    fit=lsq_linear(A,rhs,bounds=(0,upper),method='bvls',tol=1e-9,max_iter=300)
    if not fit.success:raise RuntimeError(f'inverse fit failed: {fit.message}')
    return dict(time=t,blood=P@fit.x[:len(knots)],predicted=gain*(X@fit.x)+offset,
                coefficients=fit.x,initial_amplitude=float(fit.x[-1]) if initial else 0.,
                cost=float(fit.cost),optimality=float(fit.optimality),knots=knots,
                singular_values=np.linalg.svd(G[mask],compute_uv=False))

def source_metrics(truth,estimate):
    a,b=np.asarray(truth),np.asarray(estimate)
    return {'mae':float(np.mean(np.abs(a-b))),'rmse':float(np.sqrt(np.mean((a-b)**2))),
            'bias':float(np.mean(b-a)),'peak_error':float(abs(np.max(a)-np.max(b)))}
