"""Replay one early measured breath per eligible visit for later retrospective estimates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from alcohol_diffusion.data import load_episodes

from .human_chamber import predictors


def pairs(data):
    rows = []
    for _, g in data.groupby(["context", "session"]):
        g = g.sort_values("seconds")
        a = g.iloc[0]
        # The anchor inversion sees up to 90 future minutes. Require that its
        # entire observation window has already elapsed at the later reference.
        later = g[g.seconds >= a.seconds + 90 * 60].copy()
        if later.empty:
            continue
        later["anchor_seconds"] = a.seconds
        later["anchor_breath"] = a.target
        for model in ["inverse", "shift"]:
            later[model + "_adjust"] = a.target - a[model]
        rows.append(later)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run(cfg, base, human, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    saved = json.loads((Path(human) / "selection.json").read_text())
    valid = [
        e for e in load_episodes(Path(base) / "lab")[0] if e["split"] == "validation"
    ]
    frame = predictors(cfg, valid, saved["role_by_group"], "lab").dropna()
    for model, key in saved["selected"].items():
        pars = saved["candidates"][key]
        frame[model] = np.maximum(0, frame[key] * pars["slope"] + pars["intercept"])
    v = pairs(frame)
    test = pairs(pd.read_csv(Path(human) / "heldout.csv", dtype={"group": str}))
    thresholds = {}
    rows = []
    for model in ["inverse", "shift"]:

        def loss(alpha):
            err = abs(v.target - np.maximum(0, v[model] + alpha * v[model + "_adjust"]))
            return err.groupby(v.group).mean().mean()

        alpha = min([0, 0.25, 0.5, 0.75, 1.0], key=loss)
        thresholds[model] = alpha
        test[model + "_anchored"] = np.maximum(
            0, test[model] + alpha * test[model + "_adjust"]
        )
    (out / "frozen.json").write_text(
        json.dumps(
            dict(
                weights=thresholds,
                validation_groups=v.group.nunique(),
                calibration="first eligible reference per visit, 90-minute minimum interval",
            ),
            indent=2,
        )
    )
    for ctx, g in test.groupby("context"):
        for model in [
            "inverse",
            "shift",
            "inverse_anchored",
            "shift_anchored",
            "anchor_breath",
            "zero",
        ]:
            errs = abs(g.target - g[model]).groupby(g.group).mean()
            base_err = abs(g.target - g["inverse"]).groupby(g.group).mean()
            delta = errs - base_err
            draws = (
                np.random.default_rng(431)
                .choice(delta, (4000, len(delta)))
                .mean(axis=1)
            )
            rows.append(
                dict(
                    context=ctx,
                    model=model,
                    people=len(errs),
                    visits=g.session.nunique(),
                    n=len(g),
                    mae=errs.mean(),
                    delta_vs_inverse=delta.mean(),
                    lower=np.quantile(draws, 0.025),
                    upper=np.quantile(draws, 0.975),
                )
            )
    test.to_csv(out / "heldout.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="protocols/pitch_followup.json")
    for key in ["data", "human", "out"]:
        p.add_argument("--" + key, required=True)
    a = p.parse_args()
    with threadpool_limits(1):
        run(json.loads(Path(a.config).read_text()), a.data, a.human, a.out)
