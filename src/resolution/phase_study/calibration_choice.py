"""Participant-held-out choice of shared response, gain or response time scale."""

from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import pandas as pd

from alcohol_diffusion.data import measured_breath
from resolution.phase_study.baseline_recovery import attach_wrist
from resolution.phase_study.external_skyn import extract, SHARED_GAIN
from resolution.phase_study.mechanisms import kernel

METHODS = ("shared", "gain", "timing")
# One parameter per alternative; search outward from the shared response to break ties.
SCALES = (1.0, 0.8, 1.25, 2 / 3, 1.5, 0.5, 2.0, 3.0)
CUTS = (45, 60, 90, 120)


def starts(raw, splits):
    cols = ["participant_id", "filename", "bac_unix", "bac", "interpolated", "abma"]
    refs = []
    for chunk in pd.read_csv(
        raw, usecols=cols, dtype={"participant_id": str}, chunksize=250000
    ):
        refs.append(chunk.loc[measured_breath(chunk)])
    records = []
    for pid, person in (
        pd.concat(refs).sort_values("bac_unix").groupby("participant_id")
    ):
        for lab, g in person.groupby(person.filename.str.startswith("survey")):
            # Keep an excursion even if its ending is censored. Stop at a gap or a
            # contradictory measurement; never bridge a missing hour of source data.
            conflict = g.groupby("bac_unix").bac.nunique()
            g = g.drop_duplicates("bac_unix")
            t = g.bac_unix.to_numpy() / 1000
            b = g.bac.to_numpy()
            other = person[person.filename.str.startswith("survey") != lab]
            for i in np.flatnonzero((b[:-1] == 0) & (b[1:] > 0)):
                j = i
                while (
                    j + 1 < len(t)
                    and t[j + 1] - t[j] <= 3600
                    and t[j + 1] - t[i] <= 43200
                ):
                    j += 1
                    if b[j] == 0:
                        break
                if j - i < 2 or conflict.loc[g.bac_unix.iloc[i : j + 1]].max() > 1:
                    continue
                seg = g.iloc[i : j + 1]
                mixed = other[other.bac_unix.between(t[i] * 1000, t[j] * 1000)]
                if any(
                    not ((seg.bac_unix == r.bac_unix) & (seg.bac == r.bac)).any()
                    for r in mixed.itertuples()
                ):
                    continue
                prev = person[(person.bac_unix < t[i] * 1000) & (person.bac > 0)]
                start = (
                    max(t[i] - 900, prev.bac_unix.max() / 1000 + 60)
                    if len(prev)
                    else t[i] - 900
                )
                records.append(
                    dict(
                        id=f"{pid}_{int(t[i])}_{'lab' if lab else 'field'}",
                        pid=pid,
                        split=splits[pid],
                        source="lab" if lab else "field",
                        t0=t[i],
                        start=start,
                        end=t[j],
                        breath_time=t[i : j + 1] - t[i],
                        breath=b[i : j + 1],
                        frames=[],
                    )
                )
    return records


@lru_cache(maxsize=None)
def impulse(scale):
    # Resample the cumulative impulse so the DC gain is identical at every scale.
    k, dc = kernel(1.0, 1.0)
    c = np.r_[0, np.cumsum(k)] / dc
    edges = np.arange(int(np.ceil(len(k) * scale)) + 1)
    return np.diff(np.interp(edges / scale, np.arange(len(c)), c))


def responses(bt, b, last, interpolation="linear"):
    t = np.arange(last + 1)
    if interpolation != "linear":
        knots = np.sort(np.r_[bt, (bt[1:] + bt[:-1]) / 2])
        values = np.empty(len(knots))
        values[::2] = b
        values[1::2] = b[1:] if interpolation == "early_change" else b[:-1]
        bt, b = knots, values
    src = np.interp(t, bt, b)
    return {
        s: SHARED_GAIN * np.convolve(src, impulse(s)[: len(t)])[: len(t)]
        for s in SCALES
    }


def fits(x, y, mask):
    ref = x[1.0]
    pos = mask & (ref > 1e-6)
    gain = 1.0
    if pos.any():
        w = ref[pos]
        ratios = y[pos] / w
        order = np.argsort(ratios)
        gain = np.clip(
            ratios[order][np.searchsorted(w[order].cumsum(), w.sum() / 2)], 0.0, 4.0
        )
    scale = min(SCALES, key=lambda s: np.mean(abs(x[s][mask] - y[mask])))
    return {"shared": (1.0, 1.0), "gain": (gain, 1.0), "timing": (1.0, scale)}


def predict(choice, x):
    gain, scale = choice
    return gain * x[scale]


def calibrate(bt, b, wrist, cut, interpolation="linear"):
    # This API consumes ONLY baseline & prefix data. No breath after cut can
    # enter the interpolation, including in the inner chronological assessment.
    keep = bt <= cut
    bt, b = bt[keep], b[keep]
    if len(bt) < 3 or not np.any(b > 0):
        return
    last = int(np.floor(bt[-1]))
    t = np.arange(last + 1)
    y = wrist[: last + 1]
    ok = np.isfinite(y)
    if ok.sum() < 20:
        return
    x = responses(bt, b, last, interpolation)
    final = fits(x, y, ok)
    early_loss = {m: np.mean(abs(predict(v, x)[ok] - y[ok])) for m, v in final.items()}
    # Rolling-origin trials entirely before the decision: source values in each
    # fit stop at a measured breath. Score against the next observed wrist block.
    errors = {m: [] for m in METHODS}
    for f in (0.45, 0.70):
        bound = bt[bt <= cut * f][-1]
        stop = cut * (0.70 if f == 0.45 else 1.0)
        train = ok & (t <= bound)
        score = ok & (t > cut * f) & (t <= stop)
        if train.sum() < 12 or score.sum() < 6 or not np.any(b[bt <= bound] > 0):
            continue
        params = fits(x, y, train)
        for m in METHODS:
            errors[m].extend(abs(predict(params[m], x)[score] - y[score]))
    cv = {m: np.mean(v) if v else np.nan for m, v in errors.items()}
    return final, early_loss, cv, len(errors["shared"])


def evaluate(e, interpolation="linear"):
    bt = e["breath_time"] / 60
    b = e["breath"]
    keep = bt >= 0
    bt, b = bt[keep], b[keep]
    zeros = np.flatnonzero((b == 0) & (np.arange(len(b)) > 0))
    if len(zeros):
        bt, b = bt[: zeros[0] + 1], b[: zeros[0] + 1]
    t = e["time"] / 60
    pre = e["y"][(t >= -15) & (t <= 0)]
    if np.isfinite(pre).sum() < 10:
        return []
    baseline = np.nanmedian(pre)
    last = int(np.floor(bt[-1]))
    y = e["y"][(t >= 0) & (t <= last)] - baseline
    if len(y) != last + 1:
        raise ValueError("Expected consecutive one-minute bins")
    x = responses(bt, b, last, interpolation)
    rows = []
    for cut in CUTS:
        late = (np.arange(len(y)) > cut) & np.isfinite(y)
        if late.sum() < 20:
            continue
        cal = calibrate(bt, b, y[: cut + 1], cut, interpolation)
        if cal is None:
            continue
        params, train, cv, count = cal
        for m in METHODS:
            common = (np.arange(len(y)) > 90) & np.isfinite(y)
            matched_mae = (
                np.mean(abs(predict(params[m], x)[common] - y[common]))
                if common.sum() >= 20
                else np.nan
            )
            rows.append(
                dict(
                    matched_mae=matched_mae,
                    source_readings_at_cut=int((bt <= cut).sum()),
                    session=e["id"],
                    person=e["pid"].split("-")[0],
                    split=e["split"],
                    source=e["source"],
                    cut=cut,
                    method=m,
                    full_breath_return=b[-1] == 0,
                    gain=params[m][0],
                    scale=params[m][1],
                    early_mae=train[m],
                    prefix_cv_mae=cv[m],
                    cv_minutes=count,
                    late_minutes=late.sum(),
                    late_mae=np.mean(abs(predict(params[m], x)[late] - y[late])),
                )
            )
    return rows


def select_adjustment(cv_errors, margin):
    """Apply the trained margin to chronological, within-calibration validation errors."""
    if not all(np.isfinite(cv_errors[m]) for m in METHODS):
        return "shared"
    best = min(METHODS, key=cv_errors.__getitem__)
    return best if cv_errors["shared"] - cv_errors[best] > margin else "shared"


def decide_at_90(breath_minutes, breath, wrist_from_zero, baseline):
    """Return (method, gain multiplier, time-scale multiplier) for the S4 rule.

    Time starts at the last measured zero before rise. Supply a consecutive
    minute grid of wrist values from minute zero, with NaN for gaps, and the
    measured pre-rise median. The frozen training margin is 3 micrograms/L.
    """
    if not np.isfinite(baseline):
        raise ValueError("A measured pre-rise wrist baseline is required")
    wrist = np.asarray(wrist_from_zero, dtype=float)
    if len(wrist) < 91:
        return "shared", 1.0, 1.0
    bt = np.asarray(breath_minutes, dtype=float)
    b = np.asarray(breath, dtype=float)
    if (
        len(bt) != len(b)
        or not len(bt)
        or bt[0] != 0
        or b[0] != 0
        or np.any(np.diff(bt) <= 0)
    ):
        raise ValueError("Expected ordered paired breaths starting at measured zero")
    known = bt <= 90
    if not np.isfinite(b[known]).all() or np.any(np.diff(bt[known]) > 60):
        return "shared", 1.0, 1.0
    calibration = calibrate(bt, b, wrist[:91] - baseline, 90)
    if calibration is None:
        return "shared", 1.0, 1.0
    params, _, cv, _ = calibration
    method = select_adjustment(cv, 3.0)
    return method, *params[method]


def policies(frame):
    # Choose only the evidence threshold on training participants' late losses.
    # Validation, test and manufacturer people receive the same frozen threshold.
    choices = []
    for (cut, session), v in frame.groupby(["cut", "session"]):
        d = v.set_index("method").loc[list(METHODS)]

        def emit(rule, m):
            r = d.loc[m]
            choices.append(
                dict(
                    cut=cut,
                    session=session,
                    person=r.person,
                    source=r.source,
                    split=r.split,
                    policy=rule,
                    choice=m,
                    mae=r.late_mae,
                    delta=r.late_mae - d.loc["shared", "late_mae"],
                    matched_mae=r.matched_mae,
                    matched_delta=r.matched_mae - d.loc["shared", "matched_mae"],
                    regret=r.late_mae - d.late_mae.min(),
                )
            )

        for m in METHODS:
            emit(m, m)
        emit("oracle", d.late_mae.idxmin())
        emit("early_fit", d.early_mae.idxmin())
        for margin in (0, 1, 3, 5, 10, np.inf):
            m = select_adjustment(d.prefix_cv_mae, margin)
            emit(f"cv_{margin}", m)
    df = pd.DataFrame(choices)
    gates = df[df.policy.str.startswith("cv_") & (df.split == "train")]
    selected = []
    for cut, g in gates.groupby("cut"):
        losses = g.groupby(["policy", "person"]).mae.mean().groupby("policy").mean()
        # Favor conservative threshold when multiple gates yield identical scores.
        best = min(losses.index, key=lambda k: (round(losses[k], 10), -float(k[3:])))
        a = df[(df.cut == cut) & (df.policy == best)].copy()
        a["selected_threshold"] = best
        a["policy"] = "trained_gate"
        selected.append(a)
    gated = pd.concat(selected, ignore_index=True)
    # Diagnostic safeguard added after inspecting the first experiment.
    # Defer to shared if early blocked evidence and full-prefix fit disagree.
    keys = ["cut", "session"]
    guarded = gated.merge(
        df[df.policy == "early_fit"][keys + ["choice"]].rename(
            columns={"choice": "fit_choice"}
        ),
        on=keys,
    )
    agree = guarded[guarded.choice == guarded.fit_choice].copy()
    defer = guarded[guarded.choice != guarded.fit_choice][keys].merge(
        df[df.policy == "shared"], on=keys
    )
    guard = pd.concat([agree, defer], ignore_index=True)
    guard["policy"] = "agreement_diagnostic"
    return pd.concat([df, gated, guard], ignore_index=True)


def run(root):
    raw = root / "data/raw/tac_bac_merged.csv"
    splits = json.loads((root / "results/research/data/lab/audit.json").read_text())[
        "split_participants"
    ]
    episodes = starts(raw, splits)
    attach_wrist(raw, episodes)
    for i in (1, 2):
        e = extract(root / "data/external/skyn_validation", i, 0.5)
        e["pid"] = f"chart{i}"
        episodes.append(e)
    df = pd.DataFrame([r for e in episodes for r in evaluate(e)])
    out = root / "results/calibration_choice"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "candidate_errors.csv", index=False)
    decisions = policies(df)
    decisions.to_csv(out / "decisions.csv", index=False)
    margins = (
        decisions.query("policy=='trained_gate'")
        .groupby("cut")
        .selected_threshold.first()
    )
    sensitivity = []
    for interpolation in ("early_change", "late_change"):
        variants = pd.DataFrame(
            [
                r
                for e in episodes
                if e["split"] != "train"
                for r in evaluate(e, interpolation)
            ]
        )
        for (cut, session), group in variants.groupby(["cut", "session"]):
            v = group.set_index("method")
            choice = select_adjustment(v.prefix_cv_mae, float(margins[cut][3:]))
            r = v.loc[choice]
            sensitivity.append(
                dict(
                    interpolation=interpolation,
                    cut=cut,
                    session=session,
                    person=r.person,
                    split=r.split,
                    choice=choice,
                    delta=r.late_mae - v.loc["shared", "late_mae"],
                )
            )
    pd.DataFrame(sensitivity).to_csv(out / "source_timing_sensitivity.csv", index=False)
    grouped = decisions.groupby(["split", "cut", "policy", "person"])[
        ["mae", "delta", "regret"]
    ].mean()
    summary = grouped.groupby(["split", "cut", "policy"]).mean()
    summary["people"] = grouped.groupby(["split", "cut", "policy"]).size()
    summary.to_csv(out / "person_metrics.csv")
    g = decisions.query("policy=='trained_gate' and cut in [60,90]").dropna(
        subset=["matched_mae"]
    )
    pair = g.pivot(
        index=["split", "person", "session"],
        columns="cut",
        values=["matched_delta", "matched_mae"],
    ).dropna()
    pair.columns = [f"{name}_{cut}" for name, cut in pair.columns]
    pair["wait_delta"] = pair.matched_mae_90 - pair.matched_mae_60
    pair.to_csv(out / "matched_decisions.csv")
    diagnostics = []
    for (split, cut), group in decisions.query("policy=='trained_gate'").groupby(
        ["split", "cut"]
    ):
        per = group.groupby("person").delta.mean().to_numpy()
        leave = (per.sum() - per) / (len(per) - 1) if len(per) > 1 else [np.nan]
        diagnostics.append(
            dict(
                split=split,
                cut=cut,
                visits=len(group),
                people=len(per),
                improved=(per < -1e-8).sum(),
                worse=(per > 1e-8).sum(),
                median_delta=np.median(per),
                loo_min=np.min(leave),
                loo_max=np.max(leave),
            )
        )
    pd.DataFrame(diagnostics).to_csv(out / "influence.csv", index=False)


if __name__ == "__main__":
    run(Path.cwd())
