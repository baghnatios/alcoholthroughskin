"""Held-out wrist prediction bands from intermittent lab breath observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from threadpoolctl import threadpool_limits

from alcohol_diffusion.data import load_episodes

from .human_chamber import fit_line
from .physics import skin


def envelope(t, obs, b, rate, error):
    """Extremal nonnegative curves under a two-sided Lipschitz slope bound."""
    if rate <= 0 or error < 0:
        raise ValueError("Invalid envelope constraints")
    if np.any(
        np.abs(b[:, None] - b) > rate * np.abs(obs[:, None] - obs) + 2 * error + 1e-10
    ):
        return None
    radius = rate * np.abs(t[:, None] - obs)
    return np.maximum(0, (b - error - radius).max(axis=1)), (b + error + radius).min(
        axis=1
    )


def propagate(b, k, initial):
    # The chamber has a normalized positive impulse response. The remaining
    # response to an initial equilibrium is one minus cumulative kernel mass.
    return fftconvolve(b, k)[: len(b)] + initial * (1 - np.cumsum(k))


def grouped_padding(frame, lo, hi, coverage=0.9):
    # At least 80% of observed minutes per visit; include every eligible visit
    # for the participant. Validation and test use the same success definition.
    residual = np.maximum.reduce([lo - frame.y, frame.y - hi, np.zeros(len(frame))])
    scores = (
        pd.Series(residual, index=frame.index)
        .groupby([frame.group, frame.session])
        .quantile(0.8, interpolation="higher")
        .groupby(level=0)
        .max()
        .sort_values()
    )
    rank = int(np.ceil((len(scores) + 1) * coverage))
    return float(scores.iloc[rank - 1]) if rank <= len(scores) else np.inf


def run(data, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    episodes, _ = load_episodes(Path(data) / "lab")
    rows = []
    coverage = []
    for e in episodes:
        obs = e["breath_time"] / 60.0
        b = e["breath"]
        times = e["time"] / 60.0
        sel = (times >= obs[0]) & (times <= obs[-1])
        t = times[sel]
        y = e["y"][sel]
        if not len(t):
            continue
        for rate in [0.001, 0.003]:
            bounds = envelope(t, obs, b, rate, 0.003)
            coverage.append(
                dict(
                    session=e["id"],
                    split=e["split"],
                    rate=rate,
                    feasible=bounds is not None,
                    valid_minutes=np.isfinite(y).sum(),
                )
            )
            if bounds is None or not np.isfinite(y).any():
                continue
            mid = np.interp(t, obs, b)
            for factor in [0.5, 1.0, 2.0]:
                k = skin(factor, chamber=True).kernel(60, 2881)
                k = k[: len(t)] / k.sum()
                lo, hi = bounds
                # Fixed sensitivity convention: equilibrium initial potential within
                # [0,0.15] g/dL. This does not span all conceivable tissue prehistories.
                frame = pd.DataFrame(
                    dict(
                        group=e["pid"].split("-")[0],
                        session=e["id"],
                        split=e["split"],
                        rate=rate,
                        factor=factor,
                        minute=t,
                        y=y,
                        mid=propagate(mid, k, b[0]),
                        lo=propagate(lo, k, 0),
                        hi=propagate(hi, k, 0.15),
                        phase=np.where(
                            np.gradient(mid) > 1e-8,
                            "rise",
                            np.where(np.gradient(mid) < -1e-8, "fall", "flat"),
                        ),
                    )
                )
                rows.append(frame[np.isfinite(y)])
    pd.DataFrame(coverage).to_csv(out / "eligibility.csv", index=False)
    df = pd.concat(rows, ignore_index=True)
    outputs = []
    metrics = []
    settings = []
    for rate, r in df.groupby("rate"):
        options = []
        for factor, f in r.groupby("factor"):
            tr = f[f.split == "train"]
            w = 1 / tr.group.map(tr.group.value_counts()).to_numpy()
            slope, offset = fit_line(tr.mid.to_numpy(), tr.y.to_numpy(), w)
            mse = (
                ((slope * tr.mid + offset - tr.y) ** 2).groupby(tr.group).mean().mean()
            )
            options.append((mse, factor, slope, offset))
        _, factor, gain, offset = min(options)
        f = r[r.factor == factor].copy()
        tr = f[f.split == "train"]
        for model in ["chamber", "constant"]:
            if model == "chamber":
                lo = gain * f.lo + offset
                hi = gain * f.hi + offset
            else:
                lo = hi = pd.Series(tr.groupby("group").y.mean().mean(), index=f.index)
            val = f.split == "validation"
            padding = grouped_padding(f[val], lo[val], hi[val])
            settings.append(
                dict(
                    rate=rate,
                    model=model,
                    factor=factor,
                    gain=gain,
                    offset=offset,
                    padding=padding,
                )
            )
            q = f[f.split == "test"].copy()
            q["lower"] = lo.loc[q.index]
            q["upper"] = hi.loc[q.index]
            q["raw_covered"] = (q.y >= q.lower) & (q.y <= q.upper)
            q["lower"] -= padding
            q["upper"] += padding
            q["covered"] = (q.y >= q.lower) & (q.y <= q.upper)
            q["width"] = q.upper - q.lower
            q["model"] = model
            outputs.append(q)
            for label, g in [("all", q), *q.groupby("phase")]:
                subject = (
                    g.groupby("group")[["raw_covered", "covered", "width"]]
                    .mean()
                    .mean()
                )
                visit = g.groupby(["group", "session"]).covered.mean()
                metrics.append(
                    dict(
                        rate=rate,
                        model=model,
                        phase=label,
                        people=g.group.nunique(),
                        minutes=len(g),
                        raw_coverage=subject.raw_covered,
                        adjusted_coverage=subject.covered,
                        width_ug_l=subject.width,
                        participant_success=(
                            visit.groupby(level=0).min() >= 0.8
                        ).mean(),
                    )
                )
    pd.concat(outputs).to_csv(out / "heldout_minutes.csv.gz", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with threadpool_limits(1):
        run(a.data, a.out)
