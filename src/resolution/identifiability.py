"""Exact layer equivalence and local observation sensitivity with an unknown gain."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from alcohol_diffusion.transport import Parameters

from .physics import Layer, Slab


def operator(log_ratios, membrane, chamber, count=16):
    p = Parameters()
    length, diffusivity, partition, gain = np.exp(log_ratios)
    layers = [
        Layer(p.L_e, p.D_e, p.K_e, count),
        Layer(p.L_s * length, p.D_s * diffusivity, p.K_s * partition, count),
    ]
    if membrane:
        thickness = 20e-6
        capacity = p.L_s * p.K_s
        resistance = membrane * p.L_s / (p.D_s * p.K_s)
        layers.append(
            Layer(
                thickness,
                thickness**2 / (resistance * capacity),
                capacity / thickness,
                count,
            )
        )
    return Slab(layers, chamber=chamber), gain


def response(log_ratios, membrane, chamber):
    slab, gain = operator(log_ratios, membrane, chamber)
    return gain * slab.kernel(120, 301)


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for chamber in [False, True]:
        for membrane in [0.0, 0.6]:
            ref = response(np.zeros(4), membrane, chamber)
            scale = np.linalg.norm(ref)
            # R=L/(DK) and C=L*K determine every discrete conductance and mass.
            # (aL, a^2 D, K/a) preserves both exactly for a fixed cell count.
            for a in [0.5, 0.8, 1.0, 1.4, 2.0]:
                ratios = np.log([a, a**2, 1 / a, 1.0])
                y = response(ratios, membrane, chamber)
                rows.append(
                    dict(
                        chamber=chamber,
                        membrane=membrane,
                        length_ratio=a,
                        diffusivity_ratio=a**2,
                        partition_ratio=1 / a,
                        relative_kernel_change=np.linalg.norm(y - ref) / scale,
                    )
                )
    pd.DataFrame(rows).to_csv(out / "equivalent_layers.csv", index=False)
    sensitivity = []
    directions = []
    for design, channels in [
        ("bare", [(0.0, False)]),
        ("two_flux", [(0.0, False), (0.6, False)]),
        ("flux_and_chamber", [(0.0, False), (0.0, True)]),
    ]:
        # Equal relative weighting per response. This is an ideal impulse experiment.
        # Use a common unknown gain. Separate unknown gains would add more nuisance.
        def outputs(params):
            return np.concatenate(
                [
                    response(params, m, c) / np.linalg.norm(response(np.zeros(4), m, c))
                    for m, c in channels
                ]
            )

        eps = 1e-4
        jac = np.column_stack(
            [(outputs(e * eps) - outputs(-e * eps)) / (2 * eps) for e in np.eye(4)]
        )
        _, singular, vh = np.linalg.svd(jac, full_matrices=False)
        null = np.array([1.0, 2.0, -1.0, 0.0]) / np.sqrt(6.0)
        sensitivity.append(
            dict(
                design=design,
                s1=singular[0],
                s2=singular[1],
                s3=singular[2],
                s4=singular[3],
                null_residual=np.linalg.norm(jac @ null),
                alignment=abs(vh[-1] @ null),
            )
        )
        for i, v in enumerate(vh):
            directions.append(
                dict(
                    design=design,
                    index=i + 1,
                    log_L=v[0],
                    log_D=v[1],
                    log_K=v[2],
                    log_gain=v[3],
                )
            )
    pd.DataFrame(sensitivity).to_csv(out / "spectrum.csv", index=False)
    pd.DataFrame(directions).to_csv(out / "directions.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    with threadpool_limits(1):
        run(p.parse_args().out)
