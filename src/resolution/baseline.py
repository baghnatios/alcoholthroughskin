"""Head-to-head comparison with the original inverse on identical bare-sensor records."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from alcohol_diffusion.inverse import reconstruct
from alcohol_diffusion.transport import TransportModel, bac_to_molar

from .histories import history, peaks
from .study import Inverter, apply_kernel, calibrate, impulse, noise, score


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    t = np.arange(0.0, 602.0, 2.0)
    fine = np.arange(0.0, 600.25, 0.25)
    obs = np.arange(0, len(t), 3)
    nominal = impulse(2, len(t), 0, 1)
    sigma = 0.025 * 0.08 * nominal.sum()
    old = TransportModel(cells=(20, 20), boundary="flux")
    gain = old.dc_gain * bac_to_molar(1.0) * 1e-4
    fitter = Inverter(t, obs, [nominal], sigma, 0.55, 0.0)
    results = []
    for split, n in [("calibration", 48), ("challenge", 80)]:
        for wearer in range(n):
            rng = np.random.default_rng([810307, int(split == "challenge"), wearer])
            factor, thickness = np.exp(rng.normal(0, [0.38, 0.18]))
            gain_ratio = np.exp(rng.normal(0, 0.07))
            kernel = impulse(2, len(t), 0, 1, factor, thickness, 32)
            oracle = Inverter(t, obs, [kernel * gain_ratio], sigma, 0.55, 0.0)
            for i in range(12):
                sep = rng.choice([40, 65, 90, 125, 160]) if i % 2 else 0.0
                args = (
                    rng.uniform(165, 320),
                    rng.uniform(20, 43),
                    rng.uniform(0.035, 0.082),
                    rng.uniform(0.8, 1.6),
                    sep,
                    rng.uniform(0.5, 1.35),
                    ["gaussian", "lorentz", "absorption"][i % 3],
                )
                truth = history(t, *args)
                times = peaks(fine, history(fine, *args))[0]
                y = (
                    gain_ratio * apply_kernel(kernel, truth[:, None])[obs, 0]
                    + sigma * noise(rng, (len(obs), 1), 0.55)[:, 0]
                )
                full = np.full(len(t), np.nan)
                full[obs] = y
                legacy = reconstruct(old, t * 60, full, gain=gain)["blood"]
                for method, estimate in [
                    ("ege_default", legacy),
                    ("nominal", fitter.fit(y[None, :, None])[:, 0]),
                    ("known_wearer", oracle.fit(y[None, :, None])[:, 0]),
                ]:
                    loc, prom = peaks(t, estimate)
                    results.append(
                        dict(
                            split=split,
                            wearer=wearer,
                            episode=i,
                            design=method,
                            n_true=len(times),
                            true_times=json.dumps(times.tolist()),
                            peak_times=json.dumps(loc.tolist()),
                            prominences=json.dumps(prom.tolist()),
                            mae=np.mean(abs(estimate - truth)),
                        )
                    )
    df = pd.DataFrame(results)
    thresholds = calibrate(
        df[df.split == "calibration"],
        dict(false_split_target=0.05, truth_prominence_g_dl=0.004),
    )
    outcome = score(df[df.split == "challenge"], thresholds, 20)
    outcome.to_csv(out / "challenge.csv.gz", index=False)
    rows = []
    for name, g in outcome.groupby("design"):
        rows.append(
            dict(
                method=name,
                n=len(g),
                recovery=g[g.n_true == 2].correct.mean(),
                false_split=(g[g.n_true == 1].n_pred > 1).mean(),
                mae=g.mae.mean(),
                threshold=thresholds[name],
            )
        )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    with threadpool_limits(1):
        run(p.parse_args().out)
