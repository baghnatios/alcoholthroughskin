"""Audit what the 90-minute prefix says about subsequently observed delayed rises."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image
from resolution.phase_study import calibration_choice as rule
from resolution.phase_study.external_skyn import extract as manufacturer
from resolution.phase_study.frozen_replication import extract as wang, verify
from resolution.phase_study.endpoints import landmarks


def sustained(t, y, level=10):
    ok = np.isfinite(y) & (y >= level)
    hits = np.flatnonzero(np.convolve(ok.astype(int), np.ones(3), mode="valid") == 3)
    return t[hits[0]] if len(hits) else np.nan


def delay_profile(early, observed, full, late, w):
    """Explore onset-only delays with free amplitude; never select by later error."""
    rows = []
    et = np.arange(len(early))
    t = np.arange(len(full))
    ok = np.isfinite(observed)
    for delay in range(0, 61, 5):
        shifted = np.interp(et - delay, et, early, left=0)
        # Compare a reproducible grid of rising signal strengths, including zero.
        for gain in np.arange(0.0, 4.001, 0.1):
            loss = np.mean(abs(gain * shifted[ok] - observed[ok]))
            rows.append((delay, gain, loss))
    grid = np.asarray(rows)
    admissible = grid[grid[:, 2] <= grid[:, 2].min() + 1.0]
    losses = []
    for delay, gain, _ in admissible:
        pred = gain * np.interp(t - delay, t, full, left=0)
        losses.append(np.mean(abs(pred[late] - w[late])))
    delay, gain, _ = grid[grid[:, 2].argmin()]
    selected = gain * np.interp(t - delay, t, full, left=0)
    return dict(
        prefix_best_delay=delay,
        prefix_best_gain=gain,
        prefix_best_late_mae=np.mean(abs(selected[late] - w[late])),
        plausible_delay_min=admissible[:, 0].min(),
        plausible_delay_max=admissible[:, 0].max(),
        plausible_gain_min=admissible[:, 1].min(),
        plausible_gain_max=admissible[:, 1].max(),
        plausible_late_mae_min=min(losses),
        plausible_late_mae_max=max(losses),
    )


def analyze(t, y, bt, b):
    pre = y[(t >= -15) & (t <= 0)]
    if np.isfinite(pre).sum() < 10:
        return
    use = bt >= 0
    bt, b = bt[use], b[use]
    zeros = np.flatnonzero((bt > 0) & (b == 0))
    complete = bool(len(zeros))
    if complete:
        bt, b = bt[: zeros[0] + 1], b[: zeros[0] + 1]
    keep = (t >= 0) & (t <= bt[-1])
    t = t[keep]
    w = y[keep] - np.nanmedian(pre)
    late = (t > 90) & np.isfinite(w)
    if late.sum() < 20:
        return
    prefix = rule.calibrate(bt, b, w[:91], 90)
    if prefix is None:
        return
    fits, _, cv, n = prefix
    known = bt <= 90
    last = int(bt[known][-1])
    early = rule.responses(bt[known], b[known], last)[1.0]
    obs = sustained(t[:91], w[:91])
    expected = sustained(t[: last + 1], early)
    # Missing samples could hide the threshold crossing. Record density so
    # continuous failure to cross and censoring can be distinguished.
    now = w[(t >= 80) & (t <= 90)]
    prior = w[(t >= 50) & (t <= 60)]
    rise = (
        np.nanmedian(now) - np.nanmedian(prior)
        if min(np.isfinite(now).sum(), np.isfinite(prior).sum()) >= 6
        else np.nan
    )
    out = dict(
        prefix_tac_cross=obs,
        prefix_shared_cross=expected,
        last_breath=bt[known][-1],
        prefix_clean_fraction=np.isfinite(w[:91]).mean(),
        rise_55_to_85=rise,
        cv_minutes=n,
        cv_gain=cv["gain"],
        cv_timing=cv["timing"],
        cv_shared=cv["shared"],
        choice=rule.select_adjustment(cv, 3.0),
        terminal_zero=complete,
        fitted_gain=fits["gain"][0],
        fitted_scale=fits["timing"][1],
    )
    x = rule.responses(bt, b, len(t) - 1)
    out.update(delay_profile(early, w[: last + 1], x[1.0], late, w))
    sm = (
        pd.Series(w)
        .rolling(5, center=True, min_periods=3)
        .median()
        .where(np.isfinite(w))
        .to_numpy()
    )
    for fraction in (0.10, 0.25, 0.50):
        target = landmarks(t, sm, fraction, 10, 10)["onset"]
        for name in ["shared", "timing"]:
            pred = rule.predict(fits[name], x)
            model = landmarks(t, pred, fraction, 10, 10)["onset"]
            valid = target[2] == model[2] == "observed"
            out[f"{name}_{int(fraction * 100)}_lo"] = (
                target[0] - model[1] if valid else np.nan
            )
            out[f"{name}_{int(fraction * 100)}_hi"] = (
                target[1] - model[0] if valid else np.nan
            )
    for name, par in fits.items():
        out[name + "_late_mae"] = np.mean(abs(w[late] - rule.predict(par, x)[late]))
    return out


def run(root):
    verify(root)
    raw = root / "data/raw/tac_bac_merged.csv"
    splits = json.loads((root / "results/research/data/lab/audit.json").read_text())[
        "split_participants"
    ]
    ep = rule.starts(raw, splits)
    rule.attach_wrist(raw, ep)
    for n in [1, 2]:
        ep.append(manufacturer(root / "data/external/skyn_validation", n, 0.5))
    rows = []
    for e in ep:
        row = analyze(e["time"] / 60, e["y"], e["breath_time"] / 60, e["breath"])
        if row:
            rows.append(dict(session=e["id"], split=e["split"], **row))
    im = np.asarray(
        Image.open(root / "data/external/wang2021/figure2.png").convert("L")
    )
    for i in range(3):
        row = analyze(*wang(im, i))
        if row:
            rows.append(dict(session=f"Wang_{i + 1}", split="new_lab", **row))
    path = root / "results/frozen_90"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path / "slow_rise.csv", index=False)


if __name__ == "__main__":
    run(Path.cwd())
