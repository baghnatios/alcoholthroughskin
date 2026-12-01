"""Paired virtual-wearer study. Run with python -m resolution.study --help."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.signal import fftconvolve, lfilter
from threadpoolctl import threadpool_limits

from alcohol_diffusion.transport import bac_to_molar

from .backend import BatchNNLS
from .histories import history, matched, peaks
from .physics import skin


def impulse(dt, n, membrane, area, factor=1.0, thickness=1.0, cells=20, storage=1.0):
    # mol/m²/s per g/dL -> mol/s per g/dL; area is in cm².
    return (
        skin(factor, membrane, cells, storage, thickness=thickness).kernel(dt * 60, n)
        * bac_to_molar(1.0)
        * area
        * 1e-4
    )


def apply_kernel(k, values):
    return fftconvolve(values, k[:, None], axes=0)[: len(k)]


class Inverter:
    """Whitened joint positive spline fit, with time-scaled curvature penalty."""

    def __init__(self, t, obs, kernels, sigma, rho, shared, spacing=10.0, penalty=0.16):
        # Each column is the piecewise-linear source from a unit knot amplitude.
        knots = np.r_[np.arange(t[0], t[-1], spacing), t[-1]]
        self.basis = np.column_stack(
            [np.interp(t, knots, v) for v in np.eye(len(knots))]
        )
        # Whitening puts channels and time samples on a comparable noise scale.
        count = len(kernels)
        corr = (1 - shared) * np.eye(count) + shared * np.ones((count, count))
        self.mix = np.linalg.inv(cholesky(corr, lower=True))
        steps = np.diff(np.asarray(obs))
        if not len(steps) or np.any(steps <= 0):
            raise ValueError("Expected at least two ordered observation indices")
        self.scale = sigma
        self.rho = (rho ** (steps / steps.min()))[:, None]
        # Pass every basis curve through the forward model once and keep sampled rows.
        columns = np.stack([apply_kernel(k, self.basis)[obs] for k in kernels])
        A = self.whiten(columns)
        # Integrated squared curvature approximated on uneven knot grid.
        h = np.diff(knots)
        slopes = np.diff(np.eye(len(knots)), axis=0) / h[:, None]
        curve = np.diff(slopes, axis=0) / np.sqrt((h[:-1] + h[1:]) / 2)[:, None]
        # fixed units convention: source measured in g/dL, time in minutes
        regularizer = curve * (10**1.5 / 0.005) * np.sqrt(penalty)
        self.A = A
        # A compact triangular factor shares the penalized design across trials.
        self.R = cholesky(
            A.T @ A + regularizer.T @ regularizer + 1e-8 * np.eye(len(knots))
        )
        self.transform = solve_triangular(self.R.T, A.T, lower=True)
        self.solver = BatchNNLS(self.R)

    def whiten(self, x):
        z = np.einsum("ab,btk->atk", self.mix, x) / self.scale
        z[:, 1:] = (z[:, 1:] - self.rho * z[:, :-1]) / np.sqrt(1 - self.rho**2)
        return z.reshape(-1, x.shape[-1])

    def fit(self, y):
        return self.basis @ self.coefficients(self.whiten(y))

    def coefficients(self, whitened):
        """Fit knot coefficients for each trial with the same forward operator."""
        return self.solver.solve(self.transform @ whitened)


def noise(rng, shape, rho):
    raw = rng.normal(size=shape)
    raw[1:] *= np.sqrt(1 - rho * rho)
    return lfilter([1.0], [1.0, -rho], raw, axis=0)


def run_split(cfg, split):
    dt = cfg["minute_step"]
    t = np.arange(0, cfg["duration_min"] + dt / 2, dt)
    fine = np.arange(0, t[-1] + 0.125, 0.25)
    stride = cfg["observation_interval_min"] // dt
    if stride < 1 or stride * dt != cfg["observation_interval_min"]:
        raise ValueError(
            "Observation interval must be an integer multiple of the solver step"
        )
    obs = np.arange(0, len(t), stride)
    designs = cfg["membrane_resistance_ratios"]
    area = cfg["area_cm2"]
    ref = impulse(dt, len(t), 0, area)
    sigma = cfg["noise_fraction_of_nominal_flux_at_0.08"] * 0.08 * ref.sum()
    rho, shared = cfg["noise_temporal_ar1"], cfg["shared_noise_variance_fraction"]
    nominal = {
        name: [impulse(dt, len(t), m, area / len(ms)) for m in ms]
        for name, ms in designs.items()
    }
    channel_sigma = {
        name: sigma * (1 / len(ks)) ** cfg.get("area_noise_exponent", 0.0)
        for name, ks in nominal.items()
    }
    inverses = {
        name: Inverter(t, obs, ks, channel_sigma[name], rho, shared)
        for name, ks in nominal.items()
    }
    lag_steps = int(round(ref @ np.arange(len(t)) / ref.sum()))
    rows = []
    for wearer in range(cfg["wearers_per_split"][split]):
        rng = np.random.default_rng([cfg["seed"], int(split == "challenge"), wearer])
        factor, thickness = np.exp(rng.normal(0, [0.32, 0.17]))
        local, gain = rng.normal(0, 0.12, 2), np.exp(rng.normal(0, 0.07, 2))
        params = []
        curves = []
        truths = []
        for sep in cfg["separations_min"]:
            for rep in range(cfg["episodes_per_spacing"]):
                shape = ("gaussian", "lorentz", "absorption")[rep % 3]
                args = (
                    rng.uniform(215, 350),
                    rng.uniform(19, 45),
                    rng.uniform(0.035, 0.085),
                    rng.uniform(0.8, 1.75),
                    sep,
                    rng.uniform(0.42, 1.35),
                    shape,
                )
                curves.append(history(t, *args))
                actual = peaks(
                    fine, history(fine, *args), cfg["truth_prominence_g_dl"]
                )[0]
                truths.append(actual)
                params.append((sep, shape))
        B = np.asarray(curves).T
        sources = [noise(rng, (len(obs), len(params)), rho) for _ in range(3)]
        for design, ms in designs.items():
            signals = []
            for j, m in enumerate(ms):
                k = impulse(
                    dt,
                    len(t),
                    m,
                    area / len(ms),
                    factor * np.exp(local[j]),
                    thickness,
                    36,
                )
                err = (
                    np.sqrt(shared) * sources[0] + np.sqrt(1 - shared) * sources[j + 1]
                )
                signals.append(
                    gain[j] * apply_kernel(k, B)[obs] + channel_sigma[design] * err
                )
            Y = np.stack(signals)
            fits = {design: inverses[design].fit(Y)}
            if design == "bare":
                # Shift left by nominal mean transit time; do not extrapolate the tail as zero.
                baseline = np.column_stack(
                    [
                        np.interp(t + t[lag_steps], t[obs], v / ref.sum(), right=np.nan)
                        for v in Y[0].T
                    ]
                )
                fits["shift_scale"] = baseline
            for method, est in fits.items():
                for i, (sep, shape) in enumerate(params):
                    y = est[:, i]
                    valid = np.isfinite(y)
                    loc, prom = peaks(t[valid], y[valid], cfg["truth_prominence_g_dl"])
                    truth = truths[i]
                    rows.append(
                        dict(
                            split=split,
                            wearer=wearer,
                            episode=i,
                            design=method,
                            spacing=sep,
                            shape=shape,
                            n_true=len(truth),
                            true_times=json.dumps(truth.tolist()),
                            peak_times=json.dumps(loc.tolist()),
                            prominences=json.dumps(prom.tolist()),
                            area_error=np.trapezoid(y[valid] - B[valid, i], t[valid]),
                            peak_height_error=np.max(y[valid]) - np.max(B[valid, i]),
                            coverage=valid.mean(),
                            diffusivity_factor=factor,
                            thickness_factor=thickness,
                        )
                    )
    return pd.DataFrame(rows)


def calibrate(frame, cfg):
    thresholds = {}
    for name, f in frame[frame.n_true == 1].groupby("design"):
        # A false split requires at least two peaks at/above the frozen prominence.
        seconds = [sorted(json.loads(x), reverse=True) for x in f.prominences]
        values = [v[1] if len(v) > 1 else 0.0 for v in seconds]
        cut = np.quantile(values, 1 - cfg["false_split_target"], method="higher")
        thresholds[name] = max(cfg["truth_prominence_g_dl"], np.nextafter(cut, np.inf))
    return thresholds


def score(frame, thresholds, tolerance):
    counts = []
    correct = []
    for row in frame.itertuples():
        loc = np.asarray(json.loads(row.peak_times))
        keep = np.asarray(json.loads(row.prominences)) >= thresholds[row.design]
        predicted = loc[keep]
        counts.append(len(predicted))
        correct.append(
            matched(predicted, np.asarray(json.loads(row.true_times)), tolerance)
        )
    return frame.assign(n_pred=counts, correct=correct)


def run(config, out):
    cfg = json.loads(Path(config).read_text())
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=out.parent) as tmp,
        threadpool_limits(limits=1),
    ):
        dest = Path(tmp) / "complete"
        dest.mkdir()
        development = run_split(cfg, "calibration")
        thresholds = calibrate(development, cfg)
        frame = score(
            run_split(cfg, "challenge"), thresholds, cfg["timing_tolerance_min"]
        )
        development.to_csv(dest / "calibration.csv.gz", index=False)
        frame.to_csv(dest / "challenge.csv.gz", index=False)
        df = frame[frame.n_true == 2]
        df.groupby(["design", "spacing"]).correct.agg(["size", "mean"]).to_csv(
            dest / "recovery.csv"
        )
        frame[frame.n_true == 1].assign(false_split=lambda f: f.n_pred > 1).groupby(
            "design"
        ).false_split.agg(["size", "mean"]).to_csv(dest / "false_splits.csv")
        # Paired cluster bootstrap; scenarios with no two true maxima are excluded.
        paired = df.pivot(
            index=["wearer", "episode"], columns="design", values="correct"
        ).astype(float)
        delta = paired.complementary - paired.identical
        per = delta.groupby(level="wearer").agg(["sum", "count"]).to_numpy()
        rng = np.random.default_rng(cfg["seed"] + 99)
        boot = per[rng.integers(len(per), size=(4000, len(per)))].sum(axis=1)
        ci = np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975])
        summary = dict(
            thresholds=thresholds,
            paired_recovery_difference=float(delta.mean()),
            wearer_bootstrap_95=ci.tolist(),
            config=cfg,
            python=platform.python_version(),
            source_sha256={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path(__file__).parent.glob("*.py"))
            },
        )
        (dest / "summary.json").write_text(json.dumps(summary, indent=2))
        os.rename(dest, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="protocols/resolution.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.config, args.out)
