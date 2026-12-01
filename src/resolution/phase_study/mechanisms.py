"""Physical chamber exchange changes both steady gain and temporal response."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from alcohol_diffusion.transport import Parameters
from resolution.human_chamber import fit_line
from resolution.physics import Layer, Slab

EXCHANGES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


@lru_cache(maxsize=256)
def kernel(diffusion, exchange, n=1500):
    p = Parameters()
    layers = [
        Layer(p.L_e, p.D_e, p.K_e, 24),
        Layer(p.L_s, p.D_s * diffusion, p.K_s, 24),
    ]
    m = Slab(layers, chamber=True, p=replace(p, Q_g=p.Q_g * exchange))
    r = p.L_e / (p.D_e * p.K_e) + p.L_s / (p.D_s * p.K_s * diffusion)
    dc = p.K_g / (1 + r * p.Q_g * exchange * p.K_g / p.area)
    return m.kernel(60, n), dc


def feature(e, initial, exchanges=EXCHANGES):
    bt = e["breath_time"] / 60.0
    b = e["breath"]
    times = e["time"] / 60.0
    inside = (times >= bt[0]) & (times <= bt[-1])
    t = times[inside]
    y = e["y"][inside]
    if len(t) < 3:
        return None
    x = np.interp(t, bt, b)
    features = {}
    for q in exchanges:
        k, dc = kernel(1.0, q)
        ref = kernel(1.0, 1.0)[1]
        start = b[0] if initial == "equilibrium" else 0.0
        features[q] = (
            fftconvolve(x, k[: len(t)])[: len(t)]
            + start * (dc - np.cumsum(k[: len(t)]))
        ) / ref
    return t, y, features, bt, b


def macro_boot(values):
    v = np.asarray(values)
    return np.quantile(
        np.random.default_rng(2907).choice(v, (4000, len(v))).mean(axis=1),
        [0.025, 0.975],
    )


def fit_mechanisms(X, y, early, gain, offset):
    x = X[1.0][early]
    yy = y[early]

    def choose_exchange():
        return min(
            X, key=lambda q: np.mean(abs(yy - offset - gain * X[q][early]))
        )

    # All three one-parameter models minimize absolute calibration error.
    pos = x > 1e-10
    if pos.any():
        ratios = (yy[pos] - offset) / x[pos]
        order = np.argsort(ratios)
        weights = x[pos][order]
        newgain = max(
            0, ratios[order][np.searchsorted(weights.cumsum(), weights.sum() / 2)]
        )
    else:
        newgain = gain
    chosen = choose_exchange()
    variants = {
        "population": (gain, offset, 1.0),
        "offset": (gain, np.median(yy - gain * x), 1.0),
        "gain": (newgain, offset, 1.0),
        "exchange": (gain, offset, chosen),
        "persistence": (0.0, np.median(yy[-10:]), 1.0),
    }
    return variants


def analyze(episodes, out):
    rows = []
    fits = []
    coverage = []
    band_cases = []
    for initial in ["equilibrium", "empty"]:
        records = [(e, feature(e, initial)) for e in episodes]
        tr = []
        for e, f in records:
            if f is None or e["split"] != "train":
                continue
            _, y, X, _, _ = f
            ok = np.isfinite(y)
            if ok.any():
                tr.append(
                    pd.DataFrame(
                        dict(group=e["pid"].split("-")[0], signal=X[1.0][ok], y=y[ok])
                    )
                )
        frame = pd.concat(tr)
        w = 1 / frame.group.map(frame.group.value_counts()).to_numpy()
        gain, offset = fit_line(frame.signal.to_numpy(), frame.y.to_numpy(), w)
        for e, f in records:
            if f is None or e["split"] == "train":
                continue
            t, y, X, bt, b = f
            for cut in [60, 90]:
                start = bt[0] + cut
                last = bt[bt <= start][-1]
                early = (t <= last) & np.isfinite(y)
                late = (t > start) & np.isfinite(y)
                eligible = early.sum() >= 20 and late.sum() >= 20
                coverage.append(
                    (
                        e["id"],
                        e["split"],
                        initial,
                        cut,
                        early.sum(),
                        late.sum(),
                        eligible,
                    )
                )
                if not eligible:
                    continue
                variants = fit_mechanisms(X, y, early, gain, offset)
                peak = bt[np.argmax(b)]
                # Only form a zero label between two consecutive measured zeros.
                i = np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(b) - 2)
                zero = (b[i] == 0) & (b[i + 1] == 0) & (bt[i + 1] - bt[i] <= 25)
                zero_measured = np.zeros(len(t), dtype=bool)
                for minute in bt[b == 0]:
                    nearest = np.argmin(abs(t - minute))
                    if abs(t[nearest] - minute) <= 0.5:
                        zero_measured[nearest] = True
                for name, (g, o, q) in variants.items():
                    pred = g * X[q] + o
                    fits.append(
                        dict(
                            session=e["id"],
                            split=e["split"],
                            initial=initial,
                            cut=cut,
                            method=name,
                            gain=g,
                            offset=o,
                            exchange=q,
                        )
                    )
                    band_cases.append(
                        (
                            e["split"],
                            initial,
                            cut,
                            name,
                            e["pid"].split("-")[0],
                            e["id"],
                            np.abs(pred[late] - y[late]),
                        )
                    )
                    for phase, mask in [
                        ("measured_zero", late & zero_measured),
                        ("all", late),
                        ("post_breath_peak", late & (t > peak)),
                        ("zero_bracket", late & zero),
                        ("pre_breath_peak", late & (t < peak)),
                    ]:
                        if mask.any():
                            rows.append(
                                dict(
                                    session=e["id"],
                                    group=e["pid"].split("-")[0],
                                    split=e["split"],
                                    initial=initial,
                                    cut=cut,
                                    method=name,
                                    phase=phase,
                                    minutes=mask.sum(),
                                    mae=np.mean(abs(pred[mask] - y[mask])),
                                    bias=np.mean(pred[mask] - y[mask]),
                                )
                            )
    bands = pd.DataFrame(
        band_cases,
        columns=["split", "initial", "cut", "method", "group", "session", "residuals"],
    )
    bands["visit_q80"] = bands.residuals.map(
        lambda a: np.quantile(a, 0.8, method="higher")
    )
    quality = []
    for keys, part in bands.groupby(["initial", "cut", "method"]):
        calibration = (
            part[part.split == "validation"]
            .groupby("group")
            .visit_q80.max()
            .sort_values()
        )
        rank = int(np.ceil((len(calibration) + 1) * 0.9))
        radius = calibration.iloc[rank - 1] if rank <= len(calibration) else np.inf
        test = part[part.split == "test"].copy()
        test["fraction"] = test.residuals.map(lambda a: np.mean(a <= radius))
        success = test.groupby("group").fraction.min() >= 0.8
        quality.append(
            (
                *keys,
                len(calibration),
                len(success),
                2 * radius,
                test.groupby("group").fraction.mean().mean(),
                success.mean(),
            )
        )
    pd.DataFrame(
        quality,
        columns=[
            "initial",
            "cut",
            "method",
            "validation_people",
            "test_people",
            "width",
            "coverage",
            "people_meeting_80pct_every_visit",
        ],
    ).to_csv(out / "calibrated_bands.csv", index=False)
    d = pd.DataFrame(rows)
    d.to_csv(out / "visit_errors.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fits.csv", index=False)
    pd.DataFrame(
        coverage,
        columns=["session", "split", "initial", "cut", "early", "late", "eligible"],
    ).to_csv(out / "visit_coverage.csv", index=False)
    results = []
    for keys, v in d.groupby(["split", "initial", "cut", "phase"]):
        p = (
            v.pivot(index=["group", "session"], columns="method", values="mae")
            .groupby("group")
            .mean()
        )
        for name in p:
            diff = p[name] - p.population
            l, h = macro_boot(diff)
            results.append(
                (
                    *keys,
                    name,
                    v.session.nunique(),
                    len(p),
                    p[name].mean(),
                    diff.mean(),
                    l,
                    h,
                )
            )
    metrics = pd.DataFrame(
        results,
        columns=[
            "split",
            "initial",
            "cut",
            "phase",
            "method",
            "visits",
            "people",
            "mae",
            "delta_vs_population",
            "lower",
            "upper",
        ],
    )
    metrics.to_csv(out / "mechanism_metrics.csv", index=False)
    direct = []
    for (initial, cut, phase), g in d[d.split == "test"].groupby(
        ["initial", "cut", "phase"]
    ):
        p = (
            g.pivot(index=["group", "session"], columns="method", values="mae")
            .groupby(level=0)
            .mean()
        )
        for left, right in [
            ("exchange", "gain"),
            ("exchange", "offset"),
            ("gain", "offset"),
        ]:
            diff = p[left] - p[right]
            direct.append(
                (
                    initial,
                    cut,
                    phase,
                    left,
                    right,
                    len(p),
                    diff.mean(),
                    *macro_boot(diff),
                )
            )
    pd.DataFrame(
        direct,
        columns=[
            "initial",
            "cut",
            "phase",
            "first",
            "second",
            "people",
            "delta",
            "lower",
            "upper",
        ],
    ).to_csv(out / "mechanism_pairs.csv", index=False)


def challenge_initial_state(episodes, out):
    """Stress-test gain, offset and exchange against an independently fitted initial burden.

    The common static-equilibrium profile is a one-dimensional initial condition.
    Each candidate includes the same extra nuisance degree of freedom. Training
    determines the default scale. All visit-specific fits use early wrist data.
    """
    rows = []
    bank = []
    features = {e["id"]: feature(e, "empty") for e in episodes}
    training = []
    for e in episodes:
        f = features[e["id"]]
        if f is None or e["split"] != "train":
            continue
        _, y, X, _, _ = f
        ok = np.isfinite(y)
        if ok.any():
            training.append(
                pd.DataFrame(dict(y=y[ok], x=X[1.0][ok], group=e["pid"].split("-")[0]))
            )
    tr = pd.concat(training)
    w = 1 / tr.group.map(tr.group.value_counts()).to_numpy()
    gain, offset = fit_line(tr.x.to_numpy(), tr.y.to_numpy(), w)
    dc_ref = kernel(1.0, 1.0)[1]
    for e in episodes:
        f = features[e["id"]]
        if f is None or e["split"] == "train":
            continue
        t, y, X, bt, b = f
        cutoff = bt[0] + 60
        early = (t <= bt[bt <= cutoff][-1]) & np.isfinite(y)
        late = (t > cutoff) & np.isfinite(y)
        if early.sum() < 20 or late.sum() < 20:
            continue
        candidates = {key: [] for key in ["initial_only", "offset", "gain", "exchange"]}
        for q in EXCHANGES:
            k, dc = kernel(1.0, q)
            tail = (dc - np.cumsum(k[: len(t)])) / dc_ref
            for init in np.unique(
                np.r_[np.arange(0, 0.161, 0.01), np.clip(b[0], 0, 0.16)]
            ):
                x = X[q] + init * tail
                yy = y[early]
                xx = x[early]
                if q == 1.0:
                    pos = xx > 1e-10
                    g = gain
                    if pos.any():
                        values = (yy[pos] - offset) / xx[pos]
                        order = np.argsort(values)
                        weights = xx[pos][order]
                        g = max(
                            0.0,
                            values[order][
                                np.searchsorted(weights.cumsum(), weights.sum() / 2)
                            ],
                        )
                    for name, gg, oo in [
                        ("initial_only", gain, offset),
                        ("offset", gain, np.median(yy - gain * xx)),
                        ("gain", g, offset),
                    ]:
                        candidates[name].append(
                            (np.mean(abs(yy - gg * xx - oo)), init, gg, oo, q)
                        )
                candidates["exchange"].append(
                    (np.mean(abs(yy - gain * xx - offset)), init, gain, offset, q)
                )
        for name, params in candidates.items():
            _, init, g, o, q = min(params)
            bank.append(
                dict(
                    pid=e["pid"],
                    group=e["pid"].split("-")[0],
                    session=e["id"],
                    time=e["t0"],
                    split=e["split"],
                    method=name,
                    initial=init,
                    gain=g,
                    offset=o,
                    exchange=q,
                )
            )
            k, dc = kernel(1.0, q)
            pred = g * (X[q] + init * (dc - np.cumsum(k[: len(t)])) / dc_ref) + o
            rows.append(
                dict(
                    split=e["split"],
                    method=name,
                    mode="same_visit_early",
                    group=e["pid"].split("-")[0],
                    session=e["id"],
                    mae=np.mean(abs(pred[late] - y[late])),
                )
            )
    settings = pd.DataFrame(bank)
    settings.to_csv(out / "profiled_settings.csv", index=False)
    # A strict transfer control: no wrist values from the target visit enter its fit.
    for e in episodes:
        if e["split"] != "test" or features[e["id"]] is None:
            continue
        t, y, X, bt, b = features[e["id"]]
        ok = np.isfinite(y) & (t > bt[0] + 60)
        if ok.sum() < 20:
            continue
        own = settings[(settings.pid == e["pid"]) & (settings.time < e["t0"])]
        if own.empty:
            continue
        params = own[own.time == own.time.max()]
        for r in params.itertuples():
            k, dc = kernel(1.0, r.exchange)
            # Initial state belongs to this visit; initialize from its first breath.
            pred = (
                r.gain * (X[r.exchange] + b[0] * (dc - np.cumsum(k[: len(t)])) / dc_ref)
                + r.offset
            )
            rows.append(
                dict(
                    split="test",
                    method=r.method,
                    mode="prior_visit",
                    group=r.group,
                    session=e["id"],
                    mae=np.mean(abs(pred[ok] - y[ok])),
                )
            )
    errors = pd.DataFrame(rows)
    errors.to_csv(out / "initial_stress_cases.csv", index=False)
    comparisons = []
    for (split, mode), d in errors.groupby(["split", "mode"]):
        scores = (
            d.pivot(index=["group", "session"], columns="method", values="mae")
            .groupby(level=0)
            .mean()
        )
        for name in scores:
            diff = scores[name] - scores.initial_only
            comparisons.append(
                (
                    split,
                    mode,
                    name,
                    len(scores),
                    d.session.nunique(),
                    scores[name].mean(),
                    diff.mean(),
                    *macro_boot(diff),
                )
            )
    pd.DataFrame(
        comparisons,
        columns=[
            "split",
            "mode",
            "method",
            "people",
            "visits",
            "mae",
            "delta_vs_initial_only",
            "lower",
            "upper",
        ],
    ).to_csv(out / "initial_stress_metrics.csv", index=False)


def recovery_control(out):
    """Check whether the early window can discriminate known planted mechanisms."""
    rows = []
    t = np.arange(241)
    x = 0.07 * np.exp(-(((t - 60) / 40) ** 2))
    X = {}
    for q in EXCHANGES:
        k, _ = kernel(1.0, q)
        X[q] = fftconvolve(x, k[: len(t)])[: len(t)] / kernel(1.0, 1.0)[1]
    g, o = 1000.0, 4.0
    for kind, (gg, oo, q) in {
        "offset": (g, 14.0, 1.0),
        "gain": (g * 1.4, o, 1.0),
        "exchange": (g, o, 4.0),
    }.items():
        clean = gg * X[q] + oo
        for sd in [0.0, 3.0, 10.0]:
            for rep in range(100):
                y = clean + np.random.default_rng([307, rep]).normal(0, sd, len(t))
                early = t <= 60
                pars = fit_mechanisms(X, y, early, g, o)
                losses = {
                    k: np.mean(abs(aa * X[qq][early] + bb - y[early]))
                    for k, (aa, bb, qq) in pars.items()
                    if k in ["offset", "gain", "exchange"]
                }
                winner = min(losses, key=losses.get)
                aa, bb, qq = pars[winner]
                rows.append(
                    dict(
                        truth=kind,
                        noise=sd,
                        rep=rep,
                        winner=winner,
                        late_source_response_mae=np.mean(
                            abs(aa * X[qq][~early] + bb - clean[~early])
                        ),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "planted_mechanisms.csv", index=False)


def context_check(episodes, out):
    """Describe ordinary vs unusually changing temperature; freeze cutoff on training visits."""
    rows = []
    for e in episodes:
        t = e["time"] / 60.0
        bt = e["breath_time"] / 60.0
        early = (t >= bt[0]) & (t <= bt[0] + 60) & np.isfinite(e["y"])
        late = (t > bt[0] + 60) & (t <= bt[-1]) & np.isfinite(e["y"])
        z = e["temperature"]
        a = z[early & np.isfinite(z)]
        b = z[late & np.isfinite(z)]
        if min(len(a), len(b)) < 20:
            continue
        rows.append(
            dict(
                session=e["id"],
                group=e["pid"].split("-")[0],
                split=e["split"],
                abs_change=abs(np.median(a) - np.median(b)),
            )
        )
    df = pd.DataFrame(rows)
    threshold = df[df.split == "train"].abs_change.quantile(0.75)
    df["context"] = np.where(df.abs_change > threshold, "large_change", "typical")
    df["training_threshold_degC"] = threshold
    df.to_csv(out / "temperature_context.csv", index=False)
    errs = pd.read_csv(out / "visit_errors.csv")
    errs = errs[
        (errs.split == "test")
        & (errs.initial == "equilibrium")
        & (errs.cut == 60)
        & (errs.phase == "all")
    ]
    d = errs.merge(df[["session", "context"]], on="session", validate="many_to_one")
    d = d.groupby(["context", "method", "group"]).mae.mean()
    d.groupby(["context", "method"]).agg(["mean", "size"]).to_csv(
        out / "temperature_errors.csv"
    )
