"""Joint compatibility grid. Bench timing and human peak times have distinct observation models."""

import io
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve, lfilter

from alcohol_diffusion.transport import Parameters
from resolution.external_timing import check

from .mechanisms import kernel

TAUS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
EXCHANGE = (0.125, 0.5, 1.0, 2.0, 8.0, 32.0, 128.0)
DIFF = (0.125, 0.5, 1.0, 2.0, 4.0)


def filtered(x, tau):
    if tau == 0:
        return x
    a = np.exp(-1 / tau)
    return lfilter([1 - a], [1, -a], x, axis=-1)


def bench(root):
    path = root / "data/raw/headspace/supplement.zip"
    check(path, "e2a6d1b2ca7e3a2f6d0862279a3478613824a4f577f7222e4463ef6fa41af781")
    with (
        zipfile.ZipFile(path) as z,
        zipfile.ZipFile(io.BytesIO(z.read("Data_S1.zip"))) as inner,
    ):
        df = pd.read_csv(
            inner.open("Data_S1/Data_S1_EtOH2_paired_1min_processed_1uL.csv")
        )
    df = df[df.alignment == "before_lag"].sort_values("time_min")
    if not np.array_equal(df.time_min, np.arange(121)):
        raise ValueError("Invalid bench grid")
    x = df.MQ3_sig_tm.to_numpy()
    y = df.Skyn_rel_tm.to_numpy()
    x = x - np.median(x[10:15])
    y = y - np.median(y[10:15])
    rows = []
    t = np.arange(len(x))
    physical = Parameters()
    for q in EXCHANGE:
        for path_name, extra in [
            ("direct", 0.0),
            ("full_gas_residence", physical.V_g / (physical.Q_g * q * 60)),
        ]:
            for tau in TAUS:
                response = filtered(filtered(x, extra), tau)
                choices = []
                # Clock displacement applies only to the two bench data loggers.
                for clock in range(-3, 4):
                    r = np.interp(t - clock, t, response)
                    fit = (t >= 10) & (t <= 22)
                    gain = max(0.0, (r[fit] @ y[fit]) / (r[fit] @ r[fit]))
                    pred = gain * r
                    choices.append((np.mean((pred[fit] - y[fit]) ** 2), clock, pred))
                loss, clock, p = min(choices, key=lambda c: c[0])
                scale = y[10:23].max()
                late = np.sqrt(np.mean((p[23:46] - y[23:46]) ** 2)) / scale
                rise = np.sqrt(loss) / scale
                obs_above = np.flatnonzero(y[10:46] >= 0.25 * y[10:46].max())
                pred_above = np.flatnonzero(p[10:46] >= 0.25 * p[10:46].max())
                onset_error = int(pred_above[0] - obs_above[0])
                washout_error = (
                    int(pred_above[-1] - obs_above[-1])
                    if pred_above[-1] < 35 and obs_above[-1] < 35
                    else np.nan
                )
                rows.append(
                    dict(
                        onset_error=onset_error,
                        washout_error=washout_error,
                        exchange=q,
                        path=path_name,
                        tau=tau,
                        clock=clock,
                        rise_nrmse=rise,
                        decay_nrmse=late,
                        peak_error=abs(p[15:46].argmax() - y[15:46].argmax()),
                        score=max(rise, late),
                    )
                )
    return pd.DataFrame(rows)


def compare_draws(pred, observed):
    # Each participant has equal weight regardless of simulation replicates.
    return np.quantile(pred, [0.25, 0.5, 0.75]) - np.quantile(
        observed, [0.25, 0.5, 0.75]
    )


def condition_source(t, measured_peak, width, offset, shape, rng):
    """Condition each latent history on its *sampled* breath peak, including coarse cadence."""
    target = np.asarray(measured_peak)
    observation = (t >= 0) & (t % 15 == 0)
    source = np.empty((len(target), len(t)))
    shift = offset.copy()
    unfinished = np.arange(len(target))
    for _ in range(100):
        delta = t[None, :] - (target[unfinished] + shift[unfinished])[:, None]
        curve = np.exp(
            -np.log(2)
            * (
                (np.minimum(delta, 0) / 30) ** 2
                + (np.maximum(delta, 0) / width[unfinished, None])
                ** (1 if shape == "exponential" else 2)
            )
        )
        matched = (
            t[observation][curve[:, observation].argmax(axis=1)] == target[unfinished]
        )
        source[unfinished[matched]] = curve[matched]
        unfinished = unfinished[~matched]
        if not len(unfinished):
            return source, target.copy()
        shift[unfinished] = rng.uniform(-7.4, 7.4, len(unfinished))
    raise RuntimeError("Unable to reproduce observed breath peak sampling")


def run(root, episodes, out, seed=91732, rep=48):
    measures = bench(root)
    measures.to_csv(out / "bench_grid.csv", index=False)
    path = root / "data/external/brobbin/peak_times.csv"
    check(path, "5b57cd3fa5dfac7e06ce4a3b6f5f72b401a4971fa620b5f16e119d2f830764c1")
    external = (
        pd.read_csv(path, na_values="-")
        .dropna(subset=["skyn_min"])
        .reset_index(drop=True)
    )
    assign = np.random.default_rng(50317).permutation(len(external))
    dev, test = assign[:18], assign[18:]
    external["role"] = "test"
    external.loc[dev, "role"] = "constraint"
    external.to_csv(out / "external_roles.csv", index=False)
    half = []
    for e in episodes:
        if e["split"] != "train":
            continue
        b = e["breath"]
        bt = e["breath_time"] / 60
        peak = b.argmax()
        if b[peak] < 0.015 or peak == 0:
            continue
        below = np.flatnonzero(b[peak:] <= b[peak] / 2)
        if len(below):
            j = peak + below[0]
            if bt[j] - bt[j - 1] <= 25:
                half.append((bt[j] + bt[j - 1]) / 2 - bt[peak])
    if not half:
        raise ValueError("No training washout observations")
    pd.Series(half, name="observed_half_time_min").to_csv(
        out / "training_decay.csv", index=False
    )
    rng = np.random.default_rng(seed)
    n = len(external)
    measured_peak = np.repeat(external.breath_min.to_numpy(), rep)
    peak_offset = rng.uniform(-7.4, 7.4, n * rep)
    width = rng.choice(half, n * rep)
    tiers = rng.random(n * rep)
    bins = {
        "moderate": np.select([tiers < 0.25, tiers > 0.75], [0.5, 2.0], 1.0),
        "wide_exploratory": np.select(
            [tiers < 1 / 3, tiers > 2 / 3], [0.125, 8.0], 1.0
        ),
    }
    # Source starts before observation; reproduce study end and breath sampling cadence.
    t = np.arange(-90, 211)
    obs_lag = (external.skyn_min - external.breath_min).to_numpy()
    rows = []
    predictions = []
    resplits = []
    splits = np.array([np.random.default_rng(s).permutation(n) for s in range(32)])

    def empirical_quantiles(indices):
        return np.quantile(obs_lag[indices], [0.25, 0.5, 0.75], axis=1)

    target_dev = empirical_quantiles(splits[:, :18])
    target_test = empirical_quantiles(splits[:, 18:])
    for shape in ["exponential", "rounded"]:
        B, br_t = condition_source(t, measured_peak, width, peak_offset, shape, rng)
        for spread, skin_bin in bins.items():
            for q in EXCHANGE:
                for diffusion in DIFF:
                    chamber = np.empty_like(B)
                    for z in np.unique(skin_bin):
                        k, dc = kernel(diffusion * z, q)
                        mask = skin_bin == z
                        chamber[mask] = fftconvolve(
                            B[mask], k[None, : len(t)] / dc, axes=1
                        )[:, : len(t)]
                    for tau in TAUS:
                        wrist = filtered(chamber, tau)[:, 90:].argmax(axis=1)
                        pred = (wrist - br_t).reshape(n, rep)
                        values = {}
                        for label, idx in [("dev", dev), ("test", test)]:
                            err = compare_draws(pred[idx], obs_lag[idx])
                            values.update(
                                {
                                    f"{label}_{k}_error": v
                                    for k, v in zip(["q25", "median", "q75"], err)
                                }
                            )
                            values[label + "_worst_error"] = abs(err).max()
                            values[label + "_boundary_fraction"] = (
                                wrist.reshape(n, rep)[idx] == 210
                            ).mean()
                        lo, hi = np.quantile(pred, [0.1, 0.9], axis=1)
                        values["test_80pct_coverage"] = np.mean(
                            (lo[test] <= obs_lag[test]) & (obs_lag[test] <= hi[test])
                        )
                        values["test_80pct_width"] = np.mean(hi[test] - lo[test])
                        values["test_negative_predicted"] = np.mean(pred[test] < 0)
                        for i in range(n):
                            predictions.append(
                                (
                                    spread,
                                    shape,
                                    q,
                                    diffusion,
                                    tau,
                                    external.participant.iloc[i],
                                    external.role.iloc[i],
                                    obs_lag[i],
                                    lo[i],
                                    np.median(pred[i]),
                                    hi[i],
                                )
                            )
                        rows.append(
                            dict(
                                spread=spread,
                                shape=shape,
                                exchange=q,
                                diffusion=diffusion,
                                tau=tau,
                                **values,
                            )
                        )
                        for_split = []
                        for idx, target in [
                            (splits[:, :18], target_dev),
                            (splits[:, 18:], target_test),
                        ]:
                            sample = pred[idx].reshape(len(idx), -1)
                            for_split.append(
                                np.max(
                                    abs(
                                        np.quantile(sample, [0.25, 0.5, 0.75], axis=1)
                                        - target
                                    ),
                                    axis=0,
                                )
                            )
                        for j, (a, b) in enumerate(zip(*for_split)):
                            resplits.append((spread, shape, q, diffusion, tau, j, a, b))
    pd.DataFrame(
        predictions,
        columns=[
            "spread",
            "shape",
            "exchange",
            "diffusion",
            "tau",
            "participant",
            "role",
            "observed",
            "p10",
            "p50",
            "p90",
        ],
    ).to_csv(out / "simulated_endpoints.csv.gz", index=False)
    result = pd.DataFrame(rows).merge(
        measures, on=["exchange", "tau"], validate="many_to_many"
    )
    result.to_csv(out / "joint_grid.csv", index=False)
    summary = []
    result["exchange_range"] = np.where(
        result.exchange > 8, "fast_exploratory", "original"
    )
    for (path_name, spread, exchange_range), g in result.groupby(
        ["path", "spread", "exchange_range"]
    ):
        for bench_tol in [0.15, 0.25, 0.35]:
            for quantile_tol in [15.0, 30.0]:
                passes = (g.score <= bench_tol) & (g.peak_error <= 2)
                human = g.dev_worst_error <= quantile_tol
                selected = g[passes & human]
                summary.append(
                    dict(
                        path=path_name,
                        spread=spread,
                        exchange_range=exchange_range,
                        bench_nrmse=bench_tol,
                        quantile_min=quantile_tol,
                        total=len(g),
                        bench_pass=passes.sum(),
                        human_pass=human.sum(),
                        joint=len(selected),
                        also_bench_onset_washout=(
                            (selected.onset_error.abs() <= 2)
                            & (selected.washout_error.abs() <= 2)
                        ).sum(),
                        retained_test_pass=(
                            selected.test_worst_error <= quantile_tol
                        ).sum(),
                        test_median_error_low=selected.test_median_error.min(),
                        test_median_error_high=selected.test_median_error.max(),
                    )
                )
    pd.DataFrame(summary).to_csv(out / "constraint_counts.csv", index=False)

    alt = pd.DataFrame(
        resplits,
        columns=[
            "spread",
            "shape",
            "exchange",
            "diffusion",
            "tau",
            "partition",
            "dev_error",
            "hold_error",
        ],
    ).merge(measures, on=["exchange", "tau"])
    alt = alt[(alt.score <= 0.25) & (alt.peak_error <= 2)].copy()
    alt["exchange_range"] = np.where(alt.exchange > 8, "fast_exploratory", "original")
    stats = []
    for tol in [15.0, 30.0]:
        alt["selected"] = alt.dev_error <= tol
        alt["confirmed"] = alt.selected & (alt.hold_error <= tol)
        grouped = (
            alt.groupby(["spread", "path", "exchange_range", "partition"])[
                ["selected", "confirmed"]
            ]
            .sum()
            .reset_index()
        )
        grouped["tolerance"] = tol
        stats.append(grouped)
    pd.concat(stats).to_csv(out / "split_sensitivity.csv", index=False)
