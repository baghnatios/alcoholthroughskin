"""Internal lab-only evaluation, grouped by participant. Never score interpolated breath."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from alcohol_diffusion.data import load_episodes

from .physics import skin


def features(e, bt, look):
    # Prepared data use bins centered on minute ticks; reserve half a bin at the cutoff.
    t = e["time"]
    dt = t[1] - t[0]
    mask = (t + dt / 2 <= bt + look * 60) & (t >= bt - 7200)

    def window(lo, hi):
        return mask & (t >= bt + lo * 60) & (t + dt / 2 <= bt + hi * 60)

    slices = [(-120, -60), (-60, -30), (-30, -10), (-10, 0)]
    if look:
        slices.append((0, look))
    values = []
    for lo, hi in slices:
        w = window(lo, hi)
        clean = w & np.isfinite(e["y"])
        if np.count_nonzero(clean) < max(2, 0.5 * (hi - lo)):
            return None
        v = e["y"][clean]
        values.extend([v.mean(), np.std(v), np.polyfit((t[clean] - bt) / 60, v, 1)[0]])
        for name in ("temperature", "motion"):
            a = e[name][clean]
            values.append(float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan)
    return values


def forward_cases(episodes):
    """Measured breath drives only the interval bounded by measured references.

    An episode-specific early observed segment estimates gain/offset. Candidate transport
    timescales are compared on a later segment. No wrist-derived reconstructed BAC is scored.
    """
    rows = []
    for e in episodes:
        bt = e["breath_time"]
        breath = e["breath"]
        t = e["time"]
        y = e["y"]
        core = (t >= bt[0]) & (t <= bt[-1])
        times = t[core]
        observed = y[core]
        split = times[0] + 0.55 * (times[-1] - times[0])
        valid = np.isfinite(observed)
        train = (times <= split) & valid
        test = (times > split) & valid
        if min(train.sum(), test.sum()) < 12:
            continue
        b = np.interp(times, bt, breath)
        for factor in [0.5, 1, 2]:
            h = skin(factor, cells=24, chamber=True).kernel(
                times[1] - times[0], len(times)
            )
            # Equilibrium prior at first breath; keep it fixed for the entire episode.
            gain_dc = skin_dc(factor)
            x = fftconvolve(b - b[0], h)[: len(b)] / gain_dc + b[0]
            X = np.column_stack((x, np.ones(len(x))))
            gain, offset = np.linalg.lstsq(X[train], observed[train], rcond=None)[0]
            gain = max(gain, 0.0)
            offset = np.mean(observed[train] - gain * x[train])
            err = observed[test] - gain * x[test] - offset
            rows.append(
                dict(
                    group=e["pid"].split("-")[0],
                    pid=e["pid"],
                    session=e["id"],
                    t0=e["t0"],
                    factor=factor,
                    gain=gain,
                    train_rmse=np.sqrt(
                        np.mean((observed[train] - gain * x[train] - offset) ** 2)
                    ),
                    test_mae=np.mean(abs(err)),
                    persistence_mae=np.mean(
                        abs(observed[test] - np.median(observed[train][-10:]))
                    ),
                )
            )
    return pd.DataFrame(rows)


def skin_dc(factor):
    s = skin(factor, cells=24, chamber=True)
    return (
        -s.scale
        * s.base
        * np.sum(s.modes[-1] * s.modes[0] / s.rates)
        / (s.root[-1] * s.root[0])
    )


def run(folder, out):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    episodes, audit = load_episodes(folder)
    if (
        audit["sha256"]
        != "c4774d764e07f81b0f6f058d0bd924868f62bd4c2ce7e0affed8cdac73c5dd9f"
    ):
        raise ValueError("Unexpected source fingerprint")
    reference = []
    columns = {k: [] for k in [0, 30, 60]}
    for e in episodes:
        for j, (bt, b) in enumerate(zip(e["breath_time"], e["breath"])):
            reference.append(
                dict(
                    group=e["pid"].split("-")[0],
                    session=e["id"],
                    seconds=bt,
                    target=b,
                    phase="unknown"
                    if j == 0
                    else (
                        "rise"
                        if b > e["breath"][j - 1]
                        else "fall"
                        if b < e["breath"][j - 1]
                        else "flat"
                    ),
                )
            )
            for look in columns:
                columns[look].append(features(e, bt, look))
    f = pd.DataFrame(reference)
    for look, values in columns.items():
        available = np.array([v is not None for v in values])
        idx = np.flatnonzero(available)
        X = np.array([v for v in values if v is not None])
        pred = np.full(len(f), np.nan)
        # Common fold assignments for all horizons, independent of eligibility.
        for train, test in GroupKFold(5).split(f, groups=f.group):
            tr = np.flatnonzero(np.isin(idx, train))
            te = np.flatnonzero(np.isin(idx, test))
            from sklearn.impute import SimpleImputer

            imputer = SimpleImputer(strategy="median")
            model = ExtraTreesRegressor(
                n_estimators=100, min_samples_leaf=5, random_state=307, n_jobs=2
            )
            weights = (
                1
                / f.group.iloc[idx[tr]]
                .map(f.group.iloc[idx[tr]].value_counts())
                .to_numpy()
            )
            model.fit(
                imputer.fit_transform(X[tr]),
                f.target.iloc[idx[tr]],
                sample_weight=weights,
            )
            if len(te):
                pred[idx[te]] = model.predict(imputer.transform(X[te]))
        f[f"prediction_{look}"] = pred
    f.to_csv(root / "breath_predictions.csv", index=False)
    cols = [f"prediction_{x}" for x in columns]
    matched = f.dropna(subset=cols)
    metrics = []
    for col in cols:
        for label, g in [
            ("common", matched),
            ("eligible", f.dropna(subset=[col])),
            *matched.groupby("phase"),
        ]:
            metrics.append(
                dict(
                    horizon=col,
                    subset=label,
                    n=len(g),
                    groups=g.group.nunique(),
                    participant_mae=(g[col] - g.target)
                    .abs()
                    .groupby(g.group)
                    .mean()
                    .mean(),
                )
            )
    pd.DataFrame(metrics).to_csv(root / "lookahead_metrics.csv", index=False)
    fw = forward_cases(episodes)
    fw.to_csv(root / "forward_cases.csv", index=False)
    # Compare within-episode choice, previous visit choice, and a population choice
    # learned without the evaluated participant. Only compare visits where all exist.
    choices = []
    for group, person in fw.groupby("group"):
        others = fw[fw.group != group]
        pop = (
            others.groupby(["group", "factor"])
            .test_mae.mean()
            .groupby("factor")
            .mean()
            .idxmin()
        )
        for pid, individual in person.groupby("pid"):
            prev = None
            for _, visit in individual.groupby("t0", sort=True):
                if prev is not None:
                    for label, factor in [
                        ("population", pop),
                        ("prior_visit", prev),
                        (
                            "early_same_visit",
                            visit.loc[visit.train_rmse.idxmin(), "factor"],
                        ),
                    ]:
                        row = visit[visit.factor == factor].iloc[0]
                        choices.append(
                            dict(
                                group=group,
                                session=row.session,
                                method=label,
                                factor=factor,
                                test_mae=row.test_mae,
                            )
                        )
                prev = visit.loc[visit.test_mae.idxmin(), "factor"]
    pd.DataFrame(choices).to_csv(root / "transfer.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    run(args.data, args.out)
