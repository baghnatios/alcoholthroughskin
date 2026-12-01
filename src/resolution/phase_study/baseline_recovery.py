"""Recover measured zero-to-zero excursions directly from the Fairbairn S4 export.

Run with python -m resolution.phase_study.baseline_recovery from the project root.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from alcohol_diffusion.data import load_episodes, measured_breath
from resolution.human_chamber import fit_line
from resolution.phase_study.endpoints import landmarks
from resolution.phase_study.mechanisms import EXCHANGES, feature, fit_mechanisms


def excursions(frame):
    """Last measured zero before a positive run and first measured zero afterward."""
    t = frame.bac_unix.to_numpy() / 1000
    b = frame.bac.to_numpy()
    for lo, hi in zip(np.flatnonzero(b == 0)[:-1], np.flatnonzero(b == 0)[1:]):
        if hi - lo < 4 or b[lo:hi].max() < 0.02:
            continue
        gap = np.diff(t[lo : hi + 1]).max() / 60
        if gap > 60:
            continue
        yield lo, hi, gap


def candidates(raw, splits):
    cols = ["participant_id", "filename", "bac_unix", "bac", "interpolated", "abma"]
    pieces = []
    for d in pd.read_csv(
        raw, usecols=cols, dtype={"participant_id": str}, chunksize=250000
    ):
        pieces.append(d.loc[measured_breath(d)])
    d = pd.concat(pieces).sort_values("bac_unix")
    out = []
    for pid, person in d.groupby("participant_id"):
        for lab, v in person.groupby(person.filename.str.startswith("survey")):
            # Conflicting duplicates cannot supply a baseline or a source value.
            conflicts = v.groupby("bac_unix").bac.nunique()
            v = v.drop_duplicates("bac_unix")
            for lo, hi, gap in excursions(v):
                g = v.iloc[lo : hi + 1]
                t = g.bac_unix.to_numpy() / 1000
                if conflicts.loc[g.bac_unix].max() > 1:
                    continue
                other = person[person.filename.str.startswith("survey") != lab]
                mixed = other[other.bac_unix.between(t[0] * 1000, t[-1] * 1000)]
                # A contradictory simultaneous or intervening source needs adjudication.
                if len(mixed) and not all(
                    ((g.bac_unix == r.bac_unix) & (g.bac == r.bac)).any()
                    for r in mixed.itertuples()
                ):
                    continue
                prev = person[(person.bac_unix < t[0] * 1000) & (person.bac > 0)]
                nxt = person[(person.bac_unix > t[-1] * 1000) & (person.bac > 0)]
                start = (
                    max(t[0] - 900, prev.bac_unix.max() / 1000 + 60)
                    if len(prev)
                    else t[0] - 900
                )
                end = (
                    min(t[-1] + 7200, nxt.bac_unix.min() / 1000 - 60)
                    if len(nxt)
                    else t[-1] + 7200
                )
                out.append(
                    dict(
                        id=f"{pid}_{int(t[0])}",
                        pid=pid,
                        split=splits[pid],
                        source="lab" if lab else "field",
                        t0=t[0],
                        end=end,
                        start=start,
                        breath_time=t - t[0],
                        breath=g.bac.to_numpy(),
                        gap=gap,
                        frames=[],
                    )
                )
    return out


def attach_wrist(raw, episodes):
    by_pid = defaultdict(list)
    for e in episodes:
        by_pid[e["pid"]].append(e)
    cols = [
        "participant_id",
        "filename",
        "time_unix",
        "anomaly",
        "temperature_C",
        "tac_ug_per_L",
    ]
    for d in pd.read_csv(
        raw, usecols=cols, dtype={"participant_id": str}, chunksize=250000
    ):
        keep = (
            d.filename.str.startswith("TAC_")
            & d.temperature_C.ge(30)
            & d.anomaly.fillna("").str.strip().eq("")
            & d.tac_ug_per_L.notna()
        )
        for pid, g in d.loc[keep].groupby("participant_id"):
            for e in by_pid[pid]:
                w = g.loc[
                    g.time_unix.between(e["start"] * 1000, e["end"] * 1000),
                    ["time_unix", "tac_ug_per_L"],
                ]
                if len(w):
                    e["frames"].append(w)
    for e in episodes:
        grid = np.arange(-15, int(np.floor((e["end"] - e["t0"]) / 60)) + 1)
        frames = e.pop("frames")
        series = pd.Series(dtype=float)
        if frames:
            w = pd.concat(frames).drop_duplicates("time_unix")
            bins = np.rint((w.time_unix / 1000 - e["t0"]) / 60)
            series = w.groupby(bins).tac_ug_per_L.median()
        e.update(time=grid * 60, y=series.reindex(grid).to_numpy())


def assess(e):
    t = e["time"] / 60
    w = pd.Series(e["y"])
    sm = w.rolling(5, center=True, min_periods=3).median().where(w.notna()).to_numpy()
    bt = e["breath_time"] / 60
    b = e["breath"]
    pre = e["y"][(t >= -15) & (t <= 0)]
    base = np.nanmedian(pre) if np.isfinite(pre).sum() >= 10 else np.nan
    end = bt[-1]
    core = (t >= 0) & (t <= end)
    good = t[core & np.isfinite(e["y"])]
    hole = np.diff(np.r_[0, good, end]).max()
    coverage = len(good) / core.sum()
    row = dict(
        session=e["id"],
        pid=e["pid"],
        source=e["source"],
        split=e["split"],
        max_breath_gap=e["gap"],
        readings=len(b),
        duration=end,
        pre_minutes=np.isfinite(pre).sum(),
        baseline=base,
        coverage=coverage,
        max_wrist_gap=hole,
        pre_span=(
            np.diff(np.nanquantile(pre, [0.1, 0.9]))[0] if np.isfinite(base) else np.nan
        ),
    )
    # Relative thresholds use observed excursion; restrict peak search to source plus
    # observed tail, censored before the next known positive breath.
    for f in (0.10, 0.25, 0.50):
        breath = landmarks(bt, b, f, 0.015, 60)
        wrist = (
            landmarks(t[t >= 0], sm[t >= 0], f, 10, 10, baseline=base)
            if np.isfinite(base)
            else {}
        )
        for phase in ("onset", "washout"):
            bl, bh, bs = breath[phase]
            sl, sh, ss = wrist.get(phase, (np.nan, np.nan, "missing_baseline"))
            tag = f"{phase}_{int(f * 100)}"
            row[tag + "_status"] = ss
            row[tag + "_lo"] = sl - bh if bs == ss == "observed" else np.nan
            row[tag + "_hi"] = sh - bl if bs == ss == "observed" else np.nan
    # Require a ten-minute observed return after BOTH the wrist peak and breath zero.
    # Gaps between the breath endpoint and return also count against continuity.
    valid = np.isfinite(sm) & (t >= 0)
    returned = False
    if valid.any() and np.isfinite(base):
        peak_t = t[valid][np.argmax(sm[valid])]
        amp = np.max(sm[valid]) - base
        for i in np.flatnonzero(t >= max(end, peak_t)):
            window = e["y"][i : i + 10]
            if len(window) < 10:
                break
            observed = t[(t >= 0) & (t <= t[i] + 9) & np.isfinite(e["y"])]
            if (
                amp >= 10
                and np.all(abs(window - base) <= max(5, 0.25 * amp))
                and np.diff(np.r_[0, observed, t[i] + 9]).max() <= 10
            ):
                returned = True
                break
    row["paired_coverage"] = np.isfinite(base) and coverage >= 0.75 and hole <= 10
    row["full_return"] = (
        row["paired_coverage"] and returned and np.isfinite(row["onset_25_lo"])
    )
    return row


def run(root):
    raw = root / "data/raw/tac_bac_merged.csv"
    lab, audit = load_episodes(root / "results/research/data/lab")
    out = root / "results/baseline_recovery"
    out.mkdir(exist_ok=True)
    episodes = candidates(raw, audit["split_participants"])
    attach_wrist(raw, episodes)
    # Freeze shared slope and intercept on the original training participants.
    training = []
    for e in lab:
        if e["split"] == "train":
            _, y, x, _, _ = feature(e, "equilibrium")
            ok = np.isfinite(y)
            training.append(
                pd.DataFrame(dict(y=y[ok], x=x[1.0][ok], group=e["pid"].split("-")[0]))
            )
    tr = pd.concat(training)
    gain, offset = fit_line(
        tr.x.to_numpy(),
        tr.y.to_numpy(),
        1 / tr.groupby("group").x.transform("size").to_numpy(),
    )
    rows = []
    errors = []
    onset = []
    # Use the original training-participant 25%-onset lag as a frozen comparator.
    prior = pd.read_csv(root / "results/phase_study/endpoints.csv")
    measured = prior[
        (prior.split == "train")
        & (prior.endpoint == "onset")
        & (prior.fraction == 0.25)
        & (prior.wrist_status == "observed")
        & (prior.breath_status == "observed")
    ].copy()
    measured["lag"] = (measured.lag_lo + measured.lag_hi) / 2
    lag = measured.groupby("group").lag.median().median()
    for e in episodes:
        row = assess(e)
        rows.append(row)
        if not row["paired_coverage"] or e["split"] == "train":
            continue
        lo, hi = row["onset_25_lo"], row["onset_25_hi"]
        if np.isfinite([lo, hi]).all():
            for name, shift in [("simultaneous", 0.0), ("original_train", lag)]:
                onset.append(
                    dict(
                        session=e["id"],
                        source=e["source"],
                        split=e["split"],
                        max_gap=e["gap"],
                        full_return=row["full_return"],
                        method=name,
                        shift=shift,
                        lag_lo=lo,
                        lag_hi=hi,
                        interval_error=max(0.0, lo - shift, shift - hi),
                    )
                )
        bt = e["breath_time"] / 60
        b = e["breath"]
        for timing in ("linear", "early_change", "late_change"):
            source = e
            if timing != "linear":
                # Sensitivity curves meet every reading. Complete each change
                # in the first or second half of the actual sampling interval.
                knots = np.empty(2 * len(bt) - 1)
                knots[::2] = bt
                knots[1::2] = (bt[:-1] + bt[1:]) / 2
                values = np.empty_like(knots)
                values[::2] = b
                values[1::2] = b[1:] if timing == "early_change" else b[:-1]
                source = dict(e, breath_time=knots * 60, breath=values)
            t, y, extended, _, _ = feature(
                source, "empty", (*EXCHANGES, 16.0, 32.0, 64.0)
            )
            x = {q: extended[q] for q in EXCHANGES}
            for cut in (60, 90):
                early = (t <= bt[bt <= cut][-1]) & np.isfinite(y)
                late = (t > cut) & np.isfinite(y)
                if min(early.sum(), late.sum()) < 20:
                    continue
                variants = fit_mechanisms(x, y, early, gain, offset)
                anchored = fit_mechanisms(x, y, early, gain, row["baseline"])
                for name in ("population", "gain", "exchange"):
                    variants["baseline_" + name] = anchored[name]
                for label, intercept in [
                    ("exchange_wide", offset),
                    ("baseline_exchange_wide", row["baseline"]),
                ]:
                    variants[label] = fit_mechanisms(
                        extended, y, early, gain, intercept
                    )["exchange"]
                for method, (g, o, q) in variants.items():
                    for phase, m in [
                        ("all", late),
                        ("decline", late & (t > bt[b.argmax()])),
                    ]:
                        if m.any():
                            errors.append(
                                dict(
                                    session=e["id"],
                                    group=e["pid"].split("-")[0],
                                    split=e["split"],
                                    source=e["source"],
                                    gap=e["gap"],
                                    full_return=row["full_return"],
                                    cut=cut,
                                    phase=phase,
                                    interpolation=timing,
                                    fitted_gain=g,
                                    fitted_offset=o,
                                    exchange_factor=q,
                                    method=method,
                                    minutes=m.sum(),
                                    mae=np.mean(abs(g * extended[q][m] + o - y[m])),
                                )
                            )
    pd.DataFrame(rows).to_csv(out / "excursions.csv", index=False)
    pd.DataFrame(onset).to_csv(out / "onset_predictions.csv", index=False)
    metrics = pd.DataFrame(errors)
    keys = ["session", "cut", "phase", "interpolation"]
    reference = metrics[metrics.method == "baseline_population"][keys + ["mae"]]
    metrics = metrics.merge(
        reference.rename(columns={"mae": "shared_baseline_mae"}),
        on=keys,
        validate="many_to_one",
    )
    metrics["delta_vs_shared_baseline"] = metrics.mae - metrics.shared_baseline_mae
    metrics.to_csv(out / "errors.csv", index=False)


if __name__ == "__main__":
    run(Path.cwd())
