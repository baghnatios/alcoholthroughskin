"""Interval-valued endpoints for sparse breath and minute-binned wrist observations."""

import numpy as np
import pandas as pd


def landmarks(t, y, fraction, floor, gap, baseline=0.0):
    t, y = np.asarray(t), np.asarray(y) - baseline
    keep = np.isfinite(y)
    t, y = t[keep], y[keep]
    names = ["onset", "peak", "washout"]

    def unavailable(reason):
        return {k: (np.nan, np.nan, reason) for k in names}

    if len(y) < 3:
        return unavailable("insufficient")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Times must increase")
    peak = float(y.max())
    if peak < floor:
        return unavailable("low_signal")
    maxima = np.flatnonzero(y == peak)
    left, right = maxima[0], maxima[-1]
    above = np.flatnonzero(y >= peak * fraction)
    a, b = above[0], above[-1]

    def bracket(i, j):
        if t[j] - t[i] > gap:
            return (np.nan, np.nan, "gap")
        return (t[i], t[j], "observed")

    result = {
        "onset": bracket(a - 1, a) if a else (-np.inf, t[0], "left_censored"),
        "washout": bracket(b, b + 1)
        if b + 1 < len(t)
        else (t[-1], np.inf, "right_censored"),
    }
    if not left or right == len(t) - 1:
        result["peak"] = (np.nan, np.nan, "boundary_peak")
    elif (
        t[right] - t[left] > gap
        or max(t[left] - t[left - 1], t[right + 1] - t[right]) > gap
    ):
        result["peak"] = (np.nan, np.nan, "gap_or_separated_maxima")
    else:
        result["peak"] = (t[left - 1], t[right + 1], "observed")
    return result


def analyze(episodes, out):
    rows = []
    for e in episodes:
        t = e["time"] / 60.0
        w = pd.Series(e["y"])
        # Local smoothing preserves the original wear/missingness mask.
        wrist = (
            w.rolling(5, center=True, min_periods=3)
            .median()
            .where(w.notna())
            .to_numpy()
        )
        for fraction in [0.1, 0.25, 0.5]:
            b = landmarks(e["breath_time"] / 60, e["breath"], fraction, 0.015, 25)
            s = landmarks(t, wrist, fraction, 10, 10)
            for endpoint in b:
                bl, bh, bs = b[endpoint]
                sl, sh, ss = s[endpoint]
                rows.append(
                    dict(
                        session=e["id"],
                        pid=e["pid"],
                        group=e["pid"].split("-")[0],
                        start=e["t0"],
                        split=e["split"],
                        fraction=fraction,
                        endpoint=endpoint,
                        breath_status=bs,
                        wrist_status=ss,
                        breath_lo=bl,
                        breath_hi=bh,
                        wrist_lo=sl,
                        wrist_hi=sh,
                        lag_lo=sl - bh,
                        lag_hi=sh - bl,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "endpoints.csv", index=False)
    df.groupby(
        ["split", "fraction", "endpoint", "breath_status", "wrist_status"]
    ).size().to_csv(out / "endpoint_coverage.csv")
    detail = []
    bounds = []
    for (fraction, endpoint), g in df.groupby(["fraction", "endpoint"]):
        ok = g[(g.breath_status == "observed") & (g.wrist_status == "observed")].copy()
        ok["lag"] = (ok.lag_lo + ok.lag_hi) / 2
        train = ok[ok.split == "train"]
        if train.empty:
            continue
        delay = train.groupby("group").lag.median().median()
        peak_rows = df[
            (df.fraction == fraction)
            & (df.endpoint == "peak")
            & (df.split == "train")
            & (df.breath_status == "observed")
            & (df.wrist_status == "observed")
        ]
        peak_delay = (
            ((peak_rows.lag_lo + peak_rows.lag_hi) / 2)
            .groupby(peak_rows.group)
            .median()
            .median()
        )
        for _, r in g[g.split == "test"].iterrows():
            a, b = r.lag_lo, r.lag_hi
            if np.isnan(a) or np.isnan(b) or (np.isneginf(a) and np.isposinf(b)):
                continue
            bounds.append(
                dict(
                    session=r.session,
                    group=r.group,
                    endpoint=endpoint,
                    fraction=fraction,
                    status="bounded" if np.isfinite([a, b]).all() else "one_sided",
                    population_shift=delay,
                    minimum_error=max(0.0, a - delay, delay - b),
                )
            )
        for _, r in ok[ok.split == "test"].iterrows():
            past = ok[(ok.pid == r.pid) & (ok.start < r.start)].sort_values("start")
            for method, estimate in [
                ("zero", 0.0),
                ("population", delay),
                ("peak_shift", peak_delay),
                ("own_prior", past.lag.iloc[-1] if len(past) else np.nan),
            ]:
                detail.append(
                    dict(
                        fraction=fraction,
                        endpoint=endpoint,
                        method=method,
                        group=r.group,
                        session=r.session,
                        shift=estimate,
                        lag=r.lag,
                        midpoint_error=abs(estimate - r.lag),
                        interval_error=max(
                            0.0, r.lag_lo - estimate, estimate - r.lag_hi
                        )
                        if np.isfinite(estimate)
                        else np.nan,
                    )
                )
    pd.DataFrame(bounds).to_csv(out / "censored_checks.csv", index=False)
    d = pd.DataFrame(detail)
    d.to_csv(out / "endpoint_predictions.csv", index=False)
    summaries = []
    for (frac, ep), g in d.groupby(["fraction", "endpoint"]):
        matched = g[(g.method == "own_prior") & g["shift"].notna()].session
        for sub, v in [("eligible", g), ("repeat_matched", g[g.session.isin(matched)])]:
            for name, q in v.dropna(subset=["shift"]).groupby("method"):
                avg = (
                    q.groupby("group")[["lag", "midpoint_error", "interval_error"]]
                    .mean()
                    .mean()
                )
                summaries.append(
                    dict(
                        fraction=frac,
                        endpoint=ep,
                        subset=sub,
                        method=name,
                        visits=len(q),
                        people=q.group.nunique(),
                        avg_lag=avg.lag,
                        mae=avg.midpoint_error,
                        interval_mae=avg.interval_error,
                    )
                )
    pd.DataFrame(summaries).to_csv(out / "endpoint_metrics.csv", index=False)


def frozen_reconstruction(episodes, root, out):
    """Evaluate previously frozen concentration estimators at their actual saved references."""
    pred = pd.read_csv(root / "results/pitch_followup/human/heldout.csv")
    rows = []
    for e in episodes:
        if e["split"] != "test":
            continue
        group = e["pid"].split("-")[0]
        q = pred[(pred.context == "lab") & (pred.session == e["id"])]
        t = e["breath_time"] / 60.0
        truth = e["breath"]
        for fraction in [0.1, 0.25, 0.5]:
            target = landmarks(t, truth, fraction, 0.015, 25)
            for method in ["inverse", "shift"]:
                found = landmarks(
                    q.seconds.to_numpy() / 60.0,
                    q[method].to_numpy(),
                    fraction,
                    0.015,
                    25,
                )
                for name in target:
                    bl, bh, bs = target[name]
                    pl, ph, ps = found[name]
                    err = np.nan
                    lower = np.nan
                    if bs == ps == "observed":
                        err = abs((pl + ph - bl - bh) / 2)
                        lower = max(0, pl - bh, bl - ph)
                    rows.append(
                        dict(
                            session=e["id"],
                            group=group,
                            method=method,
                            fraction=fraction,
                            endpoint=name,
                            eligible_references=len(q),
                            actual_references=len(t),
                            ref_status=bs,
                            pred_status=ps,
                            error=err,
                            interval_error=lower,
                        )
                    )
    d = pd.DataFrame(rows)
    d.to_csv(out / "frozen_endpoint_cases.csv", index=False)
    summaries = []
    for (f, k), g in d.groupby(["fraction", "endpoint"]):
        panel = g.pivot(
            index=["group", "session"], columns="method", values="error"
        ).dropna()
        for method in ["inverse", "shift"]:
            errors = panel[method].groupby(level=0).mean()
            summaries.append(
                dict(
                    fraction=f,
                    endpoint=k,
                    method=method,
                    all_visits=g.session.nunique(),
                    references_observed=g[
                        (g.method == method) & (g.ref_status == "observed")
                    ].session.nunique(),
                    matched_visits=len(panel),
                    people=len(errors),
                    mae=errors.mean(),
                )
            )
    pd.DataFrame(summaries).to_csv(out / "frozen_endpoint_metrics.csv", index=False)
