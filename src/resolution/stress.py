"""Frozen operating points under mismatch; competing nuisance-aware spline inverses."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .histories import history, peaks
from .physics import skin
from .study import Inverter, apply_kernel, calibrate, impulse, noise, score


class ProfileFit:
    """Fit a physical nuisance grid. Choose by penalized deviance on observed samples.
    Comparisons are empirical: selecting minimum deviance does not certify true skin properties.
    """

    def __init__(self, t, obs, membranes, sigma, rho, shared, flex=False):
        self.candidates = []
        for factor in [0.55, 1.0, 1.8] if flex else [1.0]:
            kernels = [
                impulse(2, len(t), m, 1 / len(membranes), factor) for m in membranes
            ]
            for spacing, penalty in (
                [(10.0, 0.16), (6.0, 0.06)] if flex else [(10.0, 0.16)]
            ):
                inv = Inverter(t, obs, kernels, sigma, rho, shared, spacing, penalty)
                self.candidates.append((factor, inv))

    def fit(self, Y):
        from scipy.optimize import nnls

        best = np.full(Y.shape[-1], np.inf)
        estimates = np.empty((self.candidates[0][1].basis.shape[0], Y.shape[-1]))
        choices = np.zeros(Y.shape[-1])
        for factor, inv in self.candidates:
            z = inv.whiten(Y)
            rhs = inv.transform @ z
            co = np.stack(
                [nnls(inv.R, np.ascontiguousarray(v))[0] for v in rhs.T], axis=1
            )
            residual = z - inv.A @ co
            # Effective dimension of unconstrained smoother is an upper proxy under positivity.
            # GCV discourages finer grids fitting sample noise; no source truth used.
            df = np.sum(inv.transform**2)
            quality = np.mean(residual**2, axis=0) / (max(0.05, 1 - df / len(z)) ** 2)
            update = quality < best
            estimates[:, update] = inv.basis @ co[:, update]
            choices[update] = factor
            best[update] = quality[update]
        return estimates, choices


def simulate(cfg, scenario, calibration=False):
    v = cfg["baseline"] | cfg["scenarios"][scenario]
    t = np.arange(-120.0, 602.0, 2)
    fine = np.arange(-120.0, 600.25, 0.25)
    start = 120 if v["prehistory"] else 0
    grid = t[t >= start]
    obs = np.arange(0, len(grid), v["sample_min"] // 2)
    if v["gap"]:
        obs = obs[(grid[obs] < 215) | (grid[obs] > 270)]
    area = 1.0
    ref = impulse(2, len(t), 0, area)
    sigma = 0.08 * ref.sum() * v["noise"]
    rho = 0.45
    shared = 0.35
    designs = {
        "bare": [0.0],
        "identical": [0.0, 0.0],
        "complementary": [0.0, v["membrane"]],
    }
    fitters = {
        k: ProfileFit(grid, obs, ms, sigma, rho, shared, True)
        for k, ms in designs.items()
    }
    rows = []
    examples = []
    for wearer in range(
        cfg["calibration_wearers"] if calibration else cfg["challenge_wearers"]
    ):
        rng = np.random.default_rng([cfg["seed"], int(not calibration), wearer])
        factor = np.exp(rng.normal(0, cfg["population_sd_log_diffusivity"]))
        thick = np.exp(rng.normal(0, cfg["population_sd_log_thickness"]))
        sites = np.exp(rng.normal(0, v["site_sd"], 2))
        gains = np.exp(rng.normal(0, v["gain_sd"], 2))
        B = []
        meta = []
        for sep in cfg["spacings_min"]:
            for rep in range(cfg["within_wearer_repeats"]):
                shape = [
                    "gaussian",
                    "lorentz",
                    "gaussian" if calibration else "absorption",
                ][rep % 3]
                ratio = rng.uniform(0.45, 1.45)
                args = (
                    rng.uniform(215, 275),
                    rng.uniform(20, 42),
                    rng.uniform(0.035, 0.08),
                    rng.uniform(0.85, 1.55),
                    sep,
                    ratio,
                    shape,
                )
                b = history(t, *args)
                b0 = history(fine, *args)
                if v["prehistory"]:
                    b += history(t, 20, 50, 0.048, 1.4)
                    b0 += history(fine, 20, 50, 0.048, 1.4)
                times = peaks(
                    fine[fine >= start], b0[fine >= start], cfg["prominence"]
                )[0]
                B.append(b)
                meta.append((sep, shape, times))
        B = np.stack(B, axis=1)
        full_obs = np.searchsorted(t, grid[obs])
        # Generate AR noise before deleting a block. The inverse propagates the
        # correlation across the omitted samples on the original cadence.
        regular = np.arange(0, len(grid), v["sample_min"] // 2)
        retain = np.isin(regular, obs)
        sources = [
            noise(rng, (len(regular), B.shape[1]), rho)[retain] for _ in range(3)
        ]
        for design, ms in designs.items():
            signals = []
            for j, m in enumerate(ms):
                k = impulse(
                    2,
                    len(t),
                    m,
                    1 / len(ms),
                    factor * sites[j],
                    thick,
                    32,
                    storage=1.15,
                )
                signal = apply_kernel(k, B)
                if v["ambient"]:
                    # External gas is a blood-equivalent boundary potential (g/dL).
                    # Flux sensor reads outward gradient and may reverse under exposure.
                    from alcohol_diffusion.transport import bac_to_molar

                    amb = skin(factor * sites[j], m, 32, 1.15, thickness=thick).kernel(
                        120, len(t), ambient=True
                    )
                    signal += apply_kernel(
                        amb * bac_to_molar(1.0) * 1e-4 / len(ms),
                        (v["ambient"] * np.exp(-(((t - 320) / 12) ** 2)))[:, None],
                    )
                scale = gains[j] * (1 + v["drift"] * np.tanh((t - 235) / 25))
                signals.append(
                    scale[full_obs, None] * signal[full_obs]
                    + sigma
                    * (
                        np.sqrt(shared) * sources[0]
                        + np.sqrt(1 - shared) * sources[j + 1]
                    )
                )
            Y = np.stack(signals)
            est, choice = fitters[design].fit(Y)
            nominal = fitters[design].candidates[2][1].fit(Y)
            for variant, yhat in [("profile", est), ("fixed", nominal)]:
                for i, (sep, shape, truth) in enumerate(meta):
                    y = yhat[:, i]
                    loc, prom = peaks(grid, y, cfg["prominence"])
                    b = B[t >= start, i]
                    rows.append(
                        dict(
                            wearer=wearer,
                            episode=i,
                            scenario=scenario,
                            design=design + "_" + variant,
                            spacing=sep,
                            shape=shape,
                            n_true=len(truth),
                            true_times=json.dumps(truth.tolist()),
                            actual_spacing=np.diff(truth)[0]
                            if len(truth) == 2
                            else np.nan,
                            peak_times=json.dumps(loc.tolist()),
                            prominences=json.dumps(prom.tolist()),
                            peak_heights=json.dumps(np.interp(loc, grid, y).tolist()),
                            true_heights=json.dumps(np.interp(truth, grid, b).tolist()),
                            peak_height_error=max(y) - max(b),
                            area_error=np.trapezoid(y - b, grid),
                            selected_diffusivity=choice[i]
                            if variant == "profile"
                            else 1.0,
                        )
                    )
            if wearer == 0:
                examples.append(
                    dict(
                        design=design,
                        grid=grid,
                        obs=obs,
                        truth=B[t >= start],
                        observed=Y,
                        profile=est,
                        fixed=nominal,
                    )
                )
    return pd.DataFrame(rows), examples


def run(protocol, out):
    cfg = json.loads(Path(protocol).read_text())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cal, _ = simulate(cfg, "nominal", True)
    th = calibrate(
        cal, {"truth_prominence_g_dl": cfg["prominence"], "false_split_target": 0.05}
    )
    (out / "operating_points.json").write_text(json.dumps(th, indent=2))
    cal.to_csv(out / "calibration.csv.gz", index=False)
    summary = []
    for name in cfg["scenarios"]:
        df, examples = simulate(cfg, name)
        f = score(df, th, cfg["tolerance"])
        for eg in examples:
            design = eg.pop("design")
            np.savez_compressed(out / f"{name}_{design}.npz", **eg)
        f.to_csv(out / f"{name}.csv.gz", index=False)
        for method, g in f.groupby("design"):
            one = g[g.n_true == 1]
            two = g[g.n_true == 2]
            summary.append(
                dict(
                    scenario=name,
                    method=method,
                    n_one=len(one),
                    n_two=len(two),
                    false_split=(one.n_pred > 1).mean(),
                    recovery=two.correct.mean(),
                    exposure_mae=g.area_error.abs().mean(),
                    peak_mae=g.peak_height_error.abs().mean(),
                )
            )
        print(name, flush=True)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="protocols/stress.json")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with threadpool_limits(1):
        run(a.config, a.out)
