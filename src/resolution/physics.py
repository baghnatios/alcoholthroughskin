"""Planar finite volumes per unit area. Potential is concentration / partition ratio."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal

from alcohol_diffusion.transport import Parameters

from .backend import native_backend


@dataclass(frozen=True)
class Layer:
    thickness: float
    diffusivity: float
    partition: float
    cells: int

    def __post_init__(self):
        if not all(
            np.isfinite(x) and x > 0
            for x in (self.thickness, self.diffusivity, self.partition)
        ):
            raise ValueError("Layer properties must be positive and finite")
        if not isinstance(self.cells, int) or self.cells < 1:
            raise ValueError("A layer needs a positive integer cell count")


class Slab:
    """Two boundary inputs: basal blood and external gas expressed as equivalent potentials."""

    def __init__(self, layers, chamber=False, contact=np.inf, p=None):
        p = p or Parameters()
        p.validate()
        if not layers or np.isnan(contact) or contact <= 0:
            raise ValueError("Require layers and positive contact conductance")
        dx, partition, diffusivity = np.concatenate(
            [
                np.tile(
                    [s.thickness / s.cells, s.partition, s.diffusivity], (s.cells, 1)
                )
                for s in layers
            ]
        ).T
        self.depth = np.cumsum(dx) - dx / 2
        self.partition = partition
        # Fick flux in u=C/K: add one half-cell resistance from each material.
        half = dx / (2 * diffusivity * partition)
        internal = 1 / (half[:-1] + half[1:])
        self.base = 1 / half[0]
        self.surface = 1 / (half[-1] + 1 / contact)
        # Stored ethanol per unit area is (K*dx) times the cell potential u.
        self.mass = dx * partition
        self.chamber = chamber
        self.outlet = self.surface
        if chamber:
            # Vg*Kg/A multiplies chamber du/dt; Qg*Kg/A sets removal by exchange.
            internal = np.r_[internal, self.surface]
            self.mass = np.r_[self.mass, p.V_g * p.K_g / p.area]
            self.outlet = p.Q_g * p.K_g / p.area
        self.scale = p.K_g if chamber else self.surface
        self.root = np.sqrt(self.mass)
        # Scale by sqrt(storage) to turn the coupled balance into a symmetric system.
        diagonal = -(np.r_[self.base, internal] + np.r_[internal, self.outlet])
        self.rates, self.modes = eigh_tridiagonal(
            diagonal / self.mass, internal / (self.root[:-1] * self.root[1:])
        )
        if np.any(self.rates >= 0):
            raise ArithmeticError("Non-dissipative transport operator")

    def kernel(self, dt, count, ambient=False):
        if dt <= 0 or count < 2:
            raise ValueError("Invalid time grid")
        index = -1 if ambient else 0
        conductance = self.outlet if ambient else self.base
        coeff = self.scale * self.modes[-1] * self.modes[index] * conductance
        coeff /= self.root[-1] * self.root[index]
        weights = coeff * np.expm1(self.rates * dt) / self.rates
        values = np.r_[
            0.0, weights @ np.exp(np.outer(self.rates * dt, np.arange(count - 1)))
        ]
        if ambient and not self.chamber:
            values[0] -= self.surface
        return values

    def states(self, dt, blood, ambient=None, initial=None):
        """Exact interval states for piecewise constant boundary histories."""
        b = np.asarray(blood, float)
        a = np.zeros_like(b) if ambient is None else np.asarray(ambient, float)
        if (
            dt <= 0
            or b.ndim != 1
            or a.shape != b.shape
            or not len(b)
            or not np.isfinite([a, b]).all()
        ):
            raise ValueError("Invalid boundary histories")
        u = np.zeros((len(b), len(self.mass)))
        if initial is not None:
            if np.shape(initial) != self.mass.shape or not np.isfinite(initial).all():
                raise ValueError("Invalid initial profile")
            u[0] = initial
        v = self.modes.T @ (u[0] * self.root)
        decay = np.exp(self.rates * dt)
        step = np.expm1(self.rates * dt) / self.rates
        basal = self.base * self.modes[0] / self.root[0]
        outer = self.outlet * self.modes[-1] / self.root[-1]
        native = native_backend()
        if native is not None:
            # Advance all modes before transforming back to cells with a single matrix multiply.
            modes = native.modal_history(decay, step * basal, step * outer, v, b, a)
            u[1:] = (modes[1:] @ self.modes.T) / self.root
            return u
        for k in range(1, len(b)):
            v = decay * v + step * (basal * b[k - 1] + outer * a[k - 1])
            u[k] = (self.modes @ v) / self.root
        return u


def skin(factor=1.0, membrane=0.0, cells=20, storage=1.0, chamber=False, thickness=1.0):
    """Hypothetical membrane resistance in units of nominal outer-skin resistance."""
    p = Parameters()
    layers = [
        Layer(p.L_e, p.D_e, p.K_e, cells),
        Layer(p.L_s * thickness, p.D_s * factor, p.K_s, cells),
    ]
    if membrane:
        # Independently prescribe R=L/DK and capacity=L*K per unit area.
        resistance = membrane * p.L_s / (p.D_s * p.K_s)
        length = 20e-6
        partition = storage * p.L_s * p.K_s / length
        layers.append(
            Layer(length, length / (resistance * partition), partition, cells)
        )
    return Slab(layers, chamber=chamber)
