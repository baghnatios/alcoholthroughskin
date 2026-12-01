"""Conservative finite volumes in the blood-equivalent potential u=c/K.

All physical parameters use SI. Each edge conductance has units m³/s;
mass coefficients have units m³; conductance times potential is mol/s.
Source convention: blood is an imposed concentration in mol/m³, not drink count.
Anderson (2024), doi:10.14814/phy2.70070, equations 1-4 and Table 1.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.linalg import eigh, lu_factor, lu_solve
from scipy.signal import fftconvolve

MW_ETHANOL = 46.06844  # g/mol

def bac_to_molar(b):
    """g/dL -> mol/m³."""
    return np.asarray(b) * 10000.0 / MW_ETHANOL

def molar_to_bac(c):
    return np.asarray(c) * MW_ETHANOL / 10000.0

@dataclass(frozen=True)
class Parameters:
    L_e: float = 2e-4
    L_s: float = 1.5e-5
    D_e: float = 5e-10
    D_s: float = 5e-14
    K_e: float = 1.0
    K_s: float = 211.0 / 232.0
    K_g: float = 0.132 / 232.0
    area: float = 1e-4
    V_g: float = 5e-7
    Q_g: float = 5e-11
    H: float = np.inf  # contact conductance per area, blood-potential basis
    capillary_area: float = 7.5e-6
    capillary_depth: float = 7e-6
    blood_flow: float = 4e-10

    def validate(self):
        for name, v in asdict(self).items():
            if name == 'Q_g':
                if not np.isfinite(v) or v < 0: raise ValueError('Q_g must be finite and nonnegative')
            elif name == 'H':
                if np.isnan(v) or v <= 0: raise ValueError('H must be positive')
            elif not np.isfinite(v) or v <= 0:
                raise ValueError(f'{name} must be finite and positive')

class TransportModel:
    """Layered skin with chamber or absorbing/Robin flux boundary.

    capillary=True adds a well-mixed perfused capillary. With one cell per
    layer this reproduces the four-compartment Anderson 2024 balance in u.
    For resolved tissue, capillary contact area is an effective base conductance;
    it is not a geometrically resolved capillary microstructure.
    """
    def __init__(self, p=None, cells=(40, 40), boundary='chamber', capillary=False):
        self.p = p or Parameters(); self.p.validate()
        if boundary not in ('chamber','flux'): raise ValueError('boundary must be chamber or flux')
        if len(cells)!=2 or any(int(n)!=n or n<1 for n in cells): raise ValueError('two positive cell counts required')
        self.boundary, self.capillary, self.cells = boundary, capillary, tuple(cells)
        # Split each physical layer into its own depth cells. K converts between
        # the conserved interface potential u and actual tissue concentration C.
        p=self.p; ne,ns=cells; n=ne+ns
        self.dx=np.r_[np.full(ne,p.L_e/ne),np.full(ns,p.L_s/ns)]
        self.K=np.r_[np.full(ne,p.K_e),np.full(ns,p.K_s)]
        self.D=np.r_[np.full(ne,p.D_e),np.full(ns,p.D_s)]
        self.x=np.cumsum(self.dx)-self.dx/2
        off=int(capillary); self.tissue=slice(off,off+n)
        size=n+off+int(boundary=='chamber'); self.mass=np.empty(size)
        self.mass[self.tissue]=p.area*self.K*self.dx
        if capillary:self.mass[0]=p.capillary_area*p.capillary_depth
        if boundary=='chamber':self.mass[-1]=p.V_g*p.K_g
        S=np.zeros((size,size)); f=np.zeros(size); self.edges=[]
        # The same interface rate leaves cell i and enters j, which cancels
        # internal transfers in the total mass balance.
        def edge(i,j,g):
            S[i,i]-=g;S[j,j]-=g;S[i,j]+=g;S[j,i]+=g
            self.edges.append((i,j,g))
        for j in range(n-1):
            r=self.dx[j]/(2*self.D[j]*self.K[j])+self.dx[j+1]/(2*self.D[j+1]*self.K[j+1])
            edge(off+j,off+j+1,p.area/r)
        base_area=p.capillary_area if capillary else p.area
        self.g_base=base_area*2*self.D[0]*self.K[0]/self.dx[0]
        # A perfused capillary stores ethanol. Without that state, blood
        # concentration directly drives flux into the first tissue cell.
        if capillary:
            edge(0,1,self.g_base); S[0,0]-=p.blood_flow;f[0]=p.blood_flow
        else:S[0,0]-=self.g_base;f[0]=self.g_base
        self.g_surface=p.area/(self.dx[-1]/(2*self.D[-1]*self.K[-1])+1/p.H)
        # The chamber stores gas-phase ethanol and vents Q_g*C_g. The flux
        # boundary instead absorbs ethanol without adding a chamber state.
        if boundary=='chamber':
            edge(off+n-1,size-1,self.g_surface);S[-1,-1]-=p.Q_g*p.K_g
        else:S[-1,-1]-=self.g_surface
        self.S,self.f=S,f
        self.output=np.zeros(size)
        if boundary=='chamber': self.output[-1]=p.K_g  # actual gas mol/m³
        else:self.output[off+n-1]=self.g_surface/p.area  # mol/m²/s
        root=np.sqrt(self.mass)
        self.eigenvalues,self.eigenvectors=eigh(S/root[:,None]/root[None,:])
        if self.eigenvalues.max()>=0: raise ValueError('transport system must be dissipative')
        self.modal_input=self.eigenvectors.T@(f/root)
        self.modal_output=(self.output/root)@self.eigenvectors
        self.dc_gain=float(self.output@np.linalg.solve(-S,f))

    def steady(self, blood=1.):
        return np.linalg.solve(-self.S,self.f*blood)

    def kernel(self, dt, n, normalize=False):
        """Exact temporal ZOH impulse response, h[0]=0.

        b[k] is held on [k*dt,(k+1)*dt). Output is at grid points.
        Spatial error remains and must be assessed by mesh refinement.
        """
        if dt<=0 or n<2:raise ValueError('dt>0 and n>=2 required')
        lam=self.eigenvalues
        bd=np.expm1(lam*dt)/lam*self.modal_input
        h=np.zeros(n)
        h[1:]=(self.modal_output*bd)@np.exp(lam[:,None]*(dt*np.arange(n-1))[None,:])
        return h/self.dc_gain if normalize else h

    def predict(self, blood, dt, normalize=False):
        b=np.asarray(blood,float)
        if b.ndim!=1 or not np.isfinite(b).all():raise ValueError('finite 1D input required')
        return fftconvolve(b,self.kernel(dt,len(b),normalize))[:len(b)]

    def simulate(self, times, blood, method='backward_euler', initial=None):
        """Return states and external mass flows; BE uses right-end forcing.

        exact_zoh uses left-end forcing and an exact modal update.
        Both methods conserve their respective discrete external balances.
        """
        t=np.asarray(times,float);b=np.asarray(blood,float)
        if t.ndim!=1 or len(t)<2 or b.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(b).all() or np.any(np.diff(t)<=0):raise ValueError('finite increasing times and matching input required')
        q=np.zeros((len(t),len(self.mass)))
        if initial is not None:
            q[0]=np.asarray(initial,float)
            if not np.isfinite(q[0]).all():raise ValueError('finite initial state required')
        last_dt=None; factor=None
        for k,dt in enumerate(np.diff(t),1):
            if method=='backward_euler':
                # (M - dt*S) u_new = M u_old + dt*f*b_new. Reuse the LU
                # factorization while dt is unchanged.
                if dt!=last_dt:factor=lu_factor(np.diag(self.mass)-dt*self.S);last_dt=dt
                q[k]=lu_solve(factor,self.mass*q[k-1]+dt*self.f*b[k])
            elif method=='exact_zoh':
                root=np.sqrt(self.mass);v=self.eigenvectors.T@(root*q[k-1]);lam=self.eigenvalues
                v=np.exp(lam*dt)*v+np.expm1(lam*dt)/lam*self.modal_input*b[k-1]
                q[k]=(self.eigenvectors@v)/root
            else:raise ValueError('unknown integration method')
        if self.capillary:inflow=self.p.blood_flow*(b-q[:,0])
        else:inflow=self.g_base*(b-q[:,0])
        tissue=q[:,self.tissue];surface=self.g_surface*(tissue[:,-1]-(q[:,-1] if self.boundary=='chamber' else 0))
        outflow=self.p.Q_g*self.p.K_g*q[:,-1] if self.boundary=='chamber' else surface
        storage=q@self.mass
        # Only the external inlet and outlet can change total stored ethanol.
        # Use the same right-end quadrature as the implicit time step.
        residual=None
        if method=='backward_euler':
            residual=storage-storage[0]-np.r_[0,np.cumsum(np.diff(t)*(inflow[1:]-outflow[1:]))]
        return dict(time=t,blood=b,potential=q,concentration=tissue*self.K,output=q@self.output,
                    surface_flux=surface/self.p.area,inflow=inflow,outflow=outflow,storage=storage,mass_residual=residual)
