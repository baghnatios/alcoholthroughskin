"""Independent continuous-layer harmonic solution versus the finite-volume solver."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alcohol_diffusion.transport import Parameters

from .physics import Layer, Slab


def transfer(layers, s, chamber, p):
    # Propagate surface potential and outward flux backward to basal potential.
    m = np.eye(2, dtype=complex)
    for layer in layers:
        resistance = layer.thickness / (layer.diffusivity * layer.partition)
        z = layer.thickness * np.sqrt(s / layer.diffusivity + 0j)
        a = np.sinh(z) / z if z else 1.0
        m = m @ np.array(
            [
                [np.cosh(z), resistance * a],
                [s * layer.thickness * layer.partition * a, np.cosh(z)],
            ]
        )
    if not chamber:
        return 1 / m[0, 1]
    admittance = p.K_g * (p.Q_g + s * p.V_g) / p.area
    return p.K_g / (m[0, 0] + admittance * m[0, 1])


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    p = Parameters()
    rows = []
    for mem in [0, 0.6]:
        for chamber in [False, True]:
            for cells in [8, 16, 32, 64]:
                layers = [
                    Layer(p.L_e, p.D_e, p.K_e, cells),
                    Layer(p.L_s, p.D_s, p.K_s, cells),
                ]
                if mem:
                    length = 20e-6
                    part = p.L_s * p.K_s / length
                    layers.append(
                        Layer(
                            length,
                            length / (mem * p.L_s / (p.D_s * p.K_s) * part),
                            part,
                            cells,
                        )
                    )
                slab = Slab(layers, chamber=chamber)
                coeff = (
                    slab.scale
                    * slab.base
                    * slab.modes[-1]
                    * slab.modes[0]
                    / (slab.root[0] * slab.root[-1])
                )
                dc = transfer(layers, 0, chamber, p)
                for period in [15, 30, 45, 60, 90, 120, 180, 360, 720]:
                    s = 2j * np.pi / (period * 60)
                    exact = transfer(layers, s, chamber, p)
                    fv = np.sum(coeff / (s - slab.rates))
                    rows.append(
                        dict(
                            membrane=mem,
                            chamber=chamber,
                            cells=cells,
                            period_min=period,
                            continuous_gain=abs(exact),
                            relative_to_dc=abs(exact / dc),
                            fv_gain=abs(fv),
                            relative_complex_error=abs(fv / exact - 1),
                            phase_error_deg=np.angle(fv / exact, deg=True),
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "response.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    run(p.parse_args().out)
