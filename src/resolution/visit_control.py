"""Repeated lab visits with a different-person donor matched on observed session features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from alcohol_diffusion.data import load_episodes

from .forward_band import propagate
from .human_chamber import fit_line


def run(data, out):
    from .physics import skin

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    episodes, _ = load_episodes(Path(data) / "lab")
    kernels = {f: skin(f, chamber=True).kernel(60, 2881) for f in [0.5, 1.0, 2.0]}
    rows = []
    signals = {}
    for e in episodes:
        bt, b = e["breath_time"] / 60.0, e["breath"]
        raw = e["time"] / 60.0
        ok = (raw >= bt[0]) & (raw <= bt[-1])
        t = raw[ok]
        y = e["y"][ok]
        mid = np.interp(t, bt, b)
        if len(t) < 3 or np.isfinite(y).sum() < 30:
            continue
        valid = np.isfinite(y)
        start = np.searchsorted(t, t[0] + 0.55 * (t[-1] - t[0]))
        early = valid & (np.arange(len(t)) < start)
        late = valid & ~early
        if min(early.sum(), late.sum()) < 12:
            continue
        candidates = []
        signals[e["id"]] = {}
        for factor, k in kernels.items():
            x = propagate(mid, k[: len(t)] / k.sum(), b[0])
            gain, offset = fit_line(x[valid], y[valid], np.ones(valid.sum()))
            loss = np.mean((gain * x[valid] + offset - y[valid]) ** 2)
            candidates.append((loss, factor, gain, offset))
            signals[e["id"]][factor] = (x, y, early, late)
        _, f, g, o = min(candidates)
        rows.append(
            dict(
                session=e["id"],
                pid=e["pid"],
                group=e["pid"].split("-")[0],
                start=e["t0"],
                factor=f,
                gain=g,
                offset=o,
                duration=t[-1] - t[0],
                peak=b.max(),
                peak_fraction=(bt[np.argmax(b)] - bt[0]) / (bt[-1] - bt[0]),
                coverage=valid.mean(),
                breath_interval=np.median(np.diff(bt)),
            )
        )
    visits = pd.DataFrame(rows).sort_values("start")
    columns = ["duration", "peak", "peak_fraction", "coverage", "breath_interval"]
    records = []
    for _, person in visits.groupby("pid"):
        for i in range(1, len(person)):
            current = person.iloc[i]
            prior = person.iloc[i - 1]
            bank = visits[
                (visits.group != current.group) & (visits.start < current.start)
            ]
            if bank.empty:
                continue
            scale = bank[columns].std().fillna(0).replace(0, 1.0)
            distance = (
                ((bank[columns] - current[columns].astype(float)) / scale)
                .pow(2)
                .sum(axis=1)
            )
            stranger = bank.loc[distance.idxmin()]
            for label, donor in [("own_prior", prior), ("matched_other", stranger)]:
                x, y, early, late = signals[current.session][donor.factor]
                for mode in ["transfer_all", "recalibrate_gain_offset"]:
                    g, o = donor.gain, donor.offset
                    if mode == "recalibrate_gain_offset":
                        g, o = fit_line(x[early], y[early], np.ones(early.sum()))
                    records.append(
                        dict(
                            group=current.group,
                            session=current.session,
                            donor=donor.session,
                            donor_group=donor.group,
                            donor_start=donor.start,
                            start=current.start,
                            method=label,
                            mode=mode,
                            test_mae=np.mean(abs(y[late] - g * x[late] - o)),
                        )
                    )
    df = pd.DataFrame(records)
    df.to_csv(out / "visits.csv", index=False)
    rows = []
    for mode, g in df.groupby("mode"):
        table = (
            g.pivot(index=["group", "session"], columns="method", values="test_mae")
            .groupby(level=0)
            .mean()
        )
        delta = table.own_prior - table.matched_other
        boot = np.random.default_rng(281).choice(delta, (4000, len(delta))).mean(axis=1)
        rows.append(
            dict(
                mode=mode,
                visits=g.session.nunique(),
                people=len(table),
                own=table.own_prior.mean(),
                stranger=table.matched_other.mean(),
                delta=delta.mean(),
                lower=np.quantile(boot, 0.025),
                upper=np.quantile(boot, 0.975),
            )
        )
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with threadpool_limits(1):
        run(a.data, a.out)
