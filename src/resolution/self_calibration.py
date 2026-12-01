"""Blind two-channel calibration on one episode; source recovery on a new episode."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from threadpoolctl import threadpool_limits

from alcohol_diffusion.transport import Parameters

from .histories import history
from .study import Inverter, apply_kernel, impulse


def skin_resistance(ratio, r1, r2):
    """Two outward steady fluxes at equal area and gain, given membrane resistances."""
    if np.isclose(ratio, 1):
        return np.nan
    return (r2 - ratio * r1) / (ratio - 1)


def cross_scores(y, k, sigma, shared):
    """Standardized cross-relation residual under common input and white channel noise.

    k has shape (candidate, channel, time). After cross convolution the noise is
    temporally correlated. This criterion is a residual score, not a likelihood.
    """
    d = fftconvolve(k[:, 1], y[0, None, :], axes=-1)[:, : y.shape[1]]
    d -= fftconvolve(k[:, 0], y[1, None, :], axes=-1)[:, : y.shape[1]]
    variance = (
        np.cumsum(k[:, 0] ** 2 + k[:, 1] ** 2 - 2 * shared * k[:, 0] * k[:, 1], axis=-1)
        * sigma**2
    )
    return np.mean(d[:, 3:] ** 2 / np.maximum(variance[:, 3:], 1e-40), axis=1)


def run(out, n=120, seed=710298, reattached=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    t = np.arange(0.0, 604.0, 4)
    obs = np.arange(len(t))
    base = impulse(4, len(t), 0, 0.5).sum()
    candidates = np.exp(np.linspace(-1, 1, 17))
    shared = 0.35
    sigma = 0.08 * 0.025
    p = Parameters()
    re = p.L_e / (p.K_e * p.D_e)
    rs = p.L_s / (p.K_s * p.D_s)
    designs = {
        "bare": [(0, 1)],
        "identical": [(0, 1), (0, 1)],
        "bare_membrane": [(0, 1), (0.6, 1)],
        "same_resistance_different_storage": [(0.6, 0.4), (0.6, 2)],
    }
    rows = []
    for design, channels in designs.items():
        area = 1 / len(channels)
        kernels = np.array(
            [
                [impulse(4, len(t), m, area, f, storage=c) / base for m, c in channels]
                for f in candidates
            ]
        )
        inverses = [Inverter(t, obs, ks, sigma, 0, shared) for ks in kernels]
        for mismatch, gain_sd in [
            (0, 0),
            (0.1, 0),
            (0.25, 0),
            (0, 0.1),
            (0.1, 0.1),
            (0.25, 0.15),
        ]:
            for wearer in range(n):
                rng = np.random.default_rng([seed, wearer])
                f = np.exp(rng.normal(0, 0.38))
                local = np.exp(rng.normal(0, mismatch))
                gain = np.exp(rng.normal(0, gain_sd))
                other = np.random.default_rng([seed, wearer, 1307])
                thick = np.exp(other.normal(0, 0.18)) if reattached else 1.0
                change, sitechange, gainchange = (
                    np.exp(other.normal(0, [0.20, 0.12, 0.08]))
                    if reattached
                    else np.ones(3)
                )

                def patch_kernel(i, m, c, visit):
                    d = (
                        f
                        * (local if i else 1)
                        * (change if visit else 1)
                        * (sitechange if i and visit else 1)
                    )
                    g = (gain if i else 1) * (gainchange if visit else 1)
                    return (
                        impulse(
                            4, len(t), m, area, d, thickness=thick, cells=36, storage=c
                        )
                        / base
                        * g
                    )

                ks = np.array(
                    [patch_kernel(i, m, c, False) for i, (m, c) in enumerate(channels)]
                )
                later = (
                    np.array(
                        [
                            patch_kernel(i, m, c, True)
                            for i, (m, c) in enumerate(channels)
                        ]
                    )
                    if reattached
                    else ks
                )
                b = np.column_stack(
                    [
                        history(
                            t,
                            rng.uniform(205, 265),
                            rng.uniform(23, 43),
                            rng.uniform(0.045, 0.08),
                            1.2,
                            rng.choice([0, 55, 80, 120]),
                            rng.uniform(0.6, 1.25),
                            shape,
                        )
                        for shape in ["gaussian", "absorption"]
                    ]
                )
                common = rng.normal(size=b.shape)
                Y = np.stack(
                    [
                        np.column_stack(
                            [
                                apply_kernel(k, b[:, [0]])[:, 0],
                                apply_kernel(k2, b[:, [1]])[:, 0],
                            ]
                        )
                        + sigma
                        * (
                            np.sqrt(shared) * common
                            + np.sqrt(1 - shared) * rng.normal(size=b.shape)
                        )
                        for k, k2 in zip(ks, later)
                    ]
                )
                scores = (
                    cross_scores(Y[:, :, 0], kernels, sigma, shared)
                    if len(channels) == 2
                    else None
                )
                # Identical transfer functions cannot identify a common skin factor.
                i0 = len(candidates) // 2
                selected = i0 if design in ("identical", "bare") else np.argmin(scores)
                y = Y[:, :, 1, None]
                pred = inverses[selected].fit(y)[:, 0]
                baseline = inverses[i0].fit(y)[:, 0]
                # Independent idealized steady plateau, 20 samples averaged per channel.
                ee = rng.normal(size=(len(channels), 20)) * np.sqrt(
                    1 - shared
                ) + rng.normal(size=20) * np.sqrt(shared)
                steady = 0.065 * ks.sum(axis=1) + sigma * ee.mean(axis=1)
                r = (
                    skin_resistance(
                        steady[0] / steady[1], channels[0][0], channels[1][0]
                    )
                    if len(channels) > 1 and channels[0][0] != channels[1][0]
                    else np.nan
                )
                rows.append(
                    dict(
                        design=design,
                        site_sd=mismatch,
                        gain_sd=gain_sd,
                        wearer=wearer,
                        factor=f,
                        estimate=candidates[selected],
                        true_R=(re + rs * thick / f) / rs,
                        plateau_R=r,
                        logD_error=abs(np.log(candidates[selected] / f)),
                        nominal_logD_error=abs(np.log(f)),
                        source_mae=np.mean(abs(b[:, 1] - pred)),
                        nominal_mae=np.mean(abs(b[:, 1] - baseline)),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "wearers.csv.gz", index=False)
    comparison = []
    for keys, g in df.groupby(["site_sd", "gain_sd"]):
        table = g.pivot(index="wearer", columns="design", values="source_mae")
        for ref in ["bare", "identical"]:
            d = (table.bare_membrane - table[ref]).to_numpy()
            boot = np.random.default_rng(192).choice(d, (4000, len(d))).mean(axis=1)
            comparison.append(
                (*keys, ref, d.mean(), *np.quantile(boot, [0.025, 0.975]))
            )
    pd.DataFrame(
        comparison,
        columns=["site_sd", "gain_sd", "control", "mae_delta", "lower", "upper"],
    ).to_csv(out / "paired_controls.csv", index=False)
    groups = []
    for keys, g in df.groupby(["design", "site_sd", "gain_sd"]):
        d = (g.source_mae - g.nominal_mae).to_numpy()
        boot = np.random.default_rng(191).choice(d, (4000, len(d))).mean(axis=1)
        groups.append(
            (
                *keys,
                g.logD_error.mean(),
                g.nominal_logD_error.mean(),
                g.source_mae.mean(),
                d.mean(),
                *np.quantile(boot, [0.025, 0.975]),
                (g.plateau_R - g.true_R).abs().median(),
            )
        )
    pd.DataFrame(
        groups,
        columns=[
            "design",
            "site_sd",
            "gain_sd",
            "mean_logD_error",
            "nominal_logD_error",
            "mae",
            "mae_delta",
            "lower",
            "upper",
            "median_R_error",
        ],
    ).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--reattached", action="store_true")
    args = p.parse_args()
    with threadpool_limits(1):
        run(
            args.out,
            seed=807411 if args.reattached else 710298,
            reattached=args.reattached,
        )
