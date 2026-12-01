"""Matched spacing sweep for the chamber sensor described in the recorded pitch."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from .histories import peaks
from .physics import skin
from .study import Inverter, apply_kernel, noise


def pulses(t, separation, width, amplitude):
    """Zero is a single-pulse control. Positive spacings preserve both pulse sizes."""

    def one(center):
        return amplitude * np.exp(-(((t - center) / width) ** 2))

    if separation < 0:
        return np.zeros_like(t, dtype=float)
    if separation == 0:
        return one(240)
    return one(240 - separation / 2) + one(240 + separation / 2)


def separated_peaks(t, y, prominence, valley=0.004):
    """Require a real intervening valley even when symmetric peaks tie exactly."""
    times, prom = peaks(t, y, prominence)
    idx = list(np.searchsorted(t, times))
    kept = list(range(len(idx)))
    j = 0
    while j + 1 < len(kept):
        a, b = idx[kept[j]], idx[kept[j + 1]]
        if min(y[a], y[b]) - np.min(y[a : b + 1]) < valley:
            kept.pop(j + int(y[a] >= y[b]))
            j = max(0, j - 1)
        else:
            j += 1
    return times[kept], prom[kept]


def sustained(spacing, success, target):
    """First tested spacing at which every larger tested spacing also qualifies."""
    good = np.logical_and.accumulate((np.asarray(success) >= target)[::-1])[::-1]
    return float(np.asarray(spacing)[good][0]) if good.any() else np.nan


def guarded_cut(values, groups, false_split):
    """Upper tolerance limit for each control type, simultaneous across types."""
    types = np.unique(groups)
    cuts = []
    for g in types:
        v = np.sort(np.asarray(values)[groups == g])
        rank = int(binom.ppf(1 - 0.05 / len(types), len(v), 1 - false_split))
        cuts.append(v[rank] if rank < len(v) else np.inf)
    return np.nextafter(max(cuts), np.inf)


def run(cfg, out, guarded=False):
    if guarded:
        cfg = dict(cfg, seed=608527, n_challenge=320)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    t = np.arange(0, 542, 2.0)
    # Score against actual source maxima on a fine grid. Nominal pulse
    # spacing alone does not guarantee that the combined source has two peaks.
    fine = np.arange(0, 540.25, 0.25)
    sep = [-1, *cfg["separations_min"]]
    width, amplitude = cfg["pulse_width_min"], cfg["pulse_amplitude_g_dl"]
    source = np.column_stack([pulses(t, s, width, amplitude) for s in sep])
    ground = [pulses(fine, s, width, amplitude) for s in sep]
    truth = [separated_peaks(fine, b, cfg["min_prominence"])[0] for b in ground]
    nominal = skin(chamber=True).kernel(120, len(t))
    dc = nominal.sum()
    lag = np.dot(nominal, t) / dc
    pd.DataFrame(
        [
            dict(
                spacing=s,
                n_true=len(loc),
                peak_times=json.dumps(loc.tolist()),
                peak_heights=json.dumps(np.interp(loc, fine, b).tolist()),
            )
            for s, loc, b in zip(sep, truth, ground)
        ]
    ).to_csv(out / "source_truth.csv", index=False)
    cases, thresholds, shift_settings = [], [], []
    for factor in cfg["diffusivity_factors"]:
        kernel = skin(factor, cells=40, chamber=True).kernel(120, len(t)) / dc
        clean = apply_kernel(kernel, source)
        for cadence in cfg["cadences_min"]:
            obs = np.arange(0, len(t), cadence // 2)
            for frac in cfg["noise_fraction"]:
                sigma = 0.08 * frac
                inv = Inverter(t, obs, [nominal / dc], sigma, 0.5, 0)

                def shifted_signal(y, delay, smooth):
                    filtered = (
                        gaussian_filter1d(y, smooth / cadence, axis=0, mode="nearest")
                        if smooth
                        else y
                    )
                    return np.stack(
                        [
                            np.interp(t + delay, t[obs], v, right=np.nan)
                            for v in filtered.T
                        ],
                        axis=1,
                    )

                # Tune delay, smoothing and scale on a development draw.
                # Threshold calibration and challenge trials have separate seeds.
                dev = np.random.default_rng([cfg["seed"], 2, cadence])
                idx = dev.integers(1, len(sep), 96)
                train = clean[obs][:, idx] + sigma * noise(
                    dev, (len(obs), len(idx)), 0.5
                )
                interior = (t >= 120) & (t <= 360)
                target = source[interior][:, idx]
                choices = []
                for delay in range(0, 101, 5):
                    for smooth in [0, 4, 8, 16]:
                        x = shifted_signal(train, delay, smooth)[interior]
                        scale = np.sum(x * target) / np.sum(x * x)
                        choices.append(
                            (np.mean((x * scale - target) ** 2), delay, smooth, scale)
                        )
                _, delay, smooth, scale = min(choices)
                shift_settings.append((factor, cadence, frac, delay, smooth, scale))

                def estimates(y):
                    shifted = np.stack(
                        [np.interp(t + lag, t[obs], v, right=np.nan) for v in y.T],
                        axis=1,
                    )
                    return {
                        "inverse": inv.fit(y[None, :, :]),
                        "shift_scale": shifted,
                        "tuned_shift": scale * shifted_signal(y, delay, smooth),
                    }

                # Calibrate independently on both single pulses and merged two-pulse inputs.
                single = np.flatnonzero([len(x) == 1 for x in truth])
                rng = np.random.default_rng([cfg["seed"], 0, cadence])
                n = 400 * len(single) if guarded else cfg["n_calibration"]
                labels = np.resize(single, n)
                y = clean[obs][:, labels] + sigma * noise(rng, (len(obs), n), 0.5)
                cuts = {}
                for method, est in estimates(y).items():
                    second = []
                    for curve in est.T:
                        valid = np.isfinite(curve)
                        _, prom = separated_peaks(
                            t[valid], curve[valid], cfg["min_prominence"]
                        )
                        second.append(
                            sorted(prom, reverse=True)[1] if len(prom) > 1 else 0.0
                        )
                    cuts[method] = max(
                        cfg["min_prominence"],
                        np.nextafter(
                            np.quantile(
                                second, 1 - cfg["target_false_split"], method="higher"
                            ),
                            np.inf,
                        ),
                    )
                    if guarded:
                        cuts[method] = max(
                            cfg["min_prominence"],
                            guarded_cut(second, labels, cfg["target_false_split"]),
                        )
                    thresholds.append((factor, cadence, frac, method, cuts[method]))
                rng = np.random.default_rng([cfg["seed"], 1, cadence])
                # Pair noise between methods, skin conditions, and separations.
                errors = noise(rng, (len(obs), cfg["n_challenge"]), 0.5)
                for j, s in enumerate(sep):
                    for method, est in estimates(
                        clean[obs, j, None] + sigma * errors
                    ).items():
                        for r, curve in enumerate(est.T):
                            ok = np.isfinite(curve)
                            loc, prom = separated_peaks(
                                t[ok], curve[ok], cfg["min_prominence"]
                            )
                            loc = loc[prom >= cuts[method]]
                            count = len(truth[j])
                            timed = False
                            dt = np.full(2, np.nan)
                            dh = dt.copy()
                            # Timing and height are separate endpoints.
                            # Only compare matched ordered peaks after a two-peak call.
                            if len(loc) == count == 2:
                                dt = loc - truth[j]
                                dh = np.interp(loc, t[ok], curve[ok]) - np.interp(
                                    truth[j], fine, ground[j]
                                )
                                timed = bool(
                                    (abs(dt) <= cfg["timing_tolerance_min"]).all()
                                )
                            cases.append(
                                (
                                    factor,
                                    cadence,
                                    frac,
                                    method,
                                    s,
                                    r,
                                    count,
                                    len(loc),
                                    timed,
                                    timed
                                    and max(abs(dh)) <= cfg["height_tolerance_g_dl"],
                                    *dt,
                                    *dh,
                                )
                            )
    df = pd.DataFrame(
        cases,
        columns=[
            "factor",
            "cadence",
            "noise",
            "method",
            "spacing",
            "rep",
            "n_true",
            "n_pred",
            "timed",
            "timed_and_sized",
            "dt1",
            "dt2",
            "dh1",
            "dh2",
        ],
    )
    df.to_csv(out / "cases.csv.gz", index=False)
    keys = ["factor", "cadence", "noise", "method"]
    pd.DataFrame(thresholds, columns=keys + ["prominence"]).to_csv(
        out / "calibration.csv", index=False
    )
    pd.DataFrame(
        shift_settings, columns=keys[:3] + ["delay", "smooth", "scale"]
    ).to_csv(out / "shift_settings.csv", index=False)
    df["false_event"] = df.n_pred > 0
    df["split"] = df.n_pred > 1
    df["height1_abs"] = df.dh1.abs()
    df["height2_abs"] = df.dh2.abs()
    summary = (
        df.groupby(keys + ["spacing", "n_true"])
        .agg(
            n=("rep", "size"),
            reported_multiple=("split", "mean"),
            reported_any=("false_event", "mean"),
            recovery=("timed", "mean"),
            joint=("timed_and_sized", "mean"),
            first_height_mae=("height1_abs", "mean"),
            second_height_mae=("height2_abs", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out / "curves.csv", index=False)
    limits = []
    for condition, part in df[df.n_true == 2].groupby(keys):
        for metric in ["timed", "timed_and_sized"]:
            panel = part.pivot(index="rep", columns="spacing", values=metric)
            z = panel.to_numpy(dtype=float)
            rng = np.random.default_rng(809)
            # The same replicate spans all spacings. Resample complete trajectories.
            draws = (
                rng.multinomial(len(z), np.full(len(z), 1 / len(z)), size=2000)
                @ z
                / len(z)
            )
            samples = np.array(
                [sustained(panel.columns, p, cfg["target_recovery"]) for p in draws]
            )
            # Unattained thresholds live above the largest tested spacing.
            distribution = np.where(np.isnan(samples), np.inf, samples)
            lo, hi = np.quantile(distribution, [0.025, 0.975], method="inverted_cdf")
            limits.append(
                (
                    *condition,
                    metric,
                    sustained(panel.columns, z.mean(axis=0), cfg["target_recovery"]),
                    lo,
                    hi,
                    np.isfinite(samples).mean(),
                )
            )
    pd.DataFrame(
        limits,
        columns=keys + ["metric", "limit_min", "lower", "upper", "bootstrap_attained"],
    ).to_csv(out / "limits.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="protocols/pitch_followup.json")
    p.add_argument("--out", required=True)
    p.add_argument("--guarded", action="store_true")
    a = p.parse_args()
    with threadpool_limits(1):
        run(json.loads(Path(a.config).read_text()), a.out, a.guarded)
