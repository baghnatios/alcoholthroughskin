"""Independent checks, temporal moment and spatial peak-attenuation experiments."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve, find_peaks
from threadpoolctl import threadpool_limits

from .histories import history
from .physics import skin


def moments(t, y):
    mass = np.trapezoid(y, t)
    mean = np.trapezoid(t * y, t) / mass
    return mass, mean, np.trapezoid((t - mean) ** 2 * y, t) / mass


def valley(t, y):
    ix, _ = find_peaks(y, prominence=max(np.max(y) * 0.025, 1e-18))
    if len(ix) < 2:
        return 0.0
    a, b = sorted(ix[np.argsort(y[ix])[-2:]])
    return 1 - np.min(y[a : b + 1]) / min(y[a], y[b])


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    mom = []
    depth = []
    num = []
    for chamber in [False, True]:
        for resistance in [0, 0.15, 0.6, 1.8]:
            for store in [0.4, 1.0, 2.0] if resistance else [1.0]:
                s = skin(membrane=resistance, cells=32, storage=store, chamber=chamber)
                t = np.arange(0, 4320.0, 2)
                h = s.kernel(120, len(t))
                m, mu, var = moments(t, h)
                b = history(t, 400, 30, 0.06, 1.0, 125, 0.7)
                y = fftconvolve(b, h)[: len(t)]
                _, by, bv = moments(t, b)
                _, yy, yv = moments(t, y)
                mom.append(
                    dict(
                        chamber=chamber,
                        resistance=resistance,
                        storage=store,
                        dc_gain=h.sum(),
                        mean_delay_min=mu,
                        spread_min=np.sqrt(var),
                        centroid_identity_error=yy - by - mu,
                        variance_identity_error=yv - bv - var,
                    )
                )
                for sep in [45, 75, 125]:
                    small = t[:430]
                    blood = history(small, 220, 30, 0.065, 1, sep, 0.7)
                    field = s.states(120, blood)
                    y = s.scale * field[:, -1]
                    for j, x in enumerate(s.depth):
                        depth.append(
                            dict(
                                chamber=chamber,
                                resistance=resistance,
                                capacity=store,
                                spacing=sep,
                                depth_um=x * 1e6,
                                valley_depth=valley(small, field[:, j]),
                                output_valley=valley(small, y),
                            )
                        )
                    if resistance in [0, 0.6] and store == 1:
                        np.savez_compressed(
                            out / f"field_{chamber}_{resistance}_{sep}.npz",
                            t_min=small,
                            blood_g_dl=blood,
                            x_m=s.depth,
                            concentration_mol_m3=field[:, : len(s.depth)]
                            * s.partition
                            * (10000 / 46.06844),
                            output_physical=y * (10000 / 46.06844),
                        )
            prev = None
            for cells in [8, 16, 32, 64]:
                md = skin(membrane=resistance, cells=cells, chamber=chamber)
                y = md.kernel(60, 1200)
                num.append(
                    dict(
                        chamber=chamber,
                        resistance=resistance,
                        cells=cells,
                        relative_change=np.nan
                        if prev is None
                        else np.linalg.norm(y - prev) / np.linalg.norm(y),
                    )
                )
                prev = y
    pd.DataFrame(mom).to_csv(out / "moments.csv", index=False)
    pd.DataFrame(depth).to_csv(out / "depth.csv", index=False)
    pd.DataFrame(num).to_csv(out / "mesh.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    with threadpool_limits(1):
        run(p.parse_args().out)
