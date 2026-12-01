"""Within-visit time-shift control for frozen human predictions at measured references."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def run(predictions, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    data = pd.read_csv(predictions, dtype={"group": str})
    rows = []
    for (ctx, group, session), visit in data.groupby(["context", "group", "session"]):
        visit = visit.sort_values("seconds")
        y = visit.target.to_numpy()
        if len(y) < 6 or np.ptp(y) < 0.01:
            continue
        for model in ["inverse", "shift"]:
            pred = visit[model].to_numpy()
            observed = np.mean(abs(y - pred))
            # Rotate predictions within visit; exclude near-neighbor offsets.
            # This preserves the predicted values and visit mean. It disrupts
            # temporal alignment, without pretending the rotations are new people.
            offsets = np.arange(
                int(np.ceil(len(y) / 4)), int(np.floor(3 * len(y) / 4)) + 1
            )
            loss = np.mean([np.mean(abs(y - np.roll(pred, k))) for k in offsets])
            rows.append(
                dict(
                    context=ctx,
                    group=group,
                    session=session,
                    model=model,
                    n=len(y),
                    aligned=observed,
                    rotated=loss,
                    delta=observed - loss,
                )
            )
    visits = pd.DataFrame(rows)
    visits.to_csv(out / "visits.csv", index=False)
    result = []
    for (ctx, model), f in visits.groupby(["context", "model"]):
        delta = f.groupby("group").delta.mean().to_numpy()
        boot = np.random.default_rng(407).choice(delta, (4000, len(delta))).mean(axis=1)
        result.append(
            dict(
                context=ctx,
                model=model,
                n_people=len(delta),
                n_sessions=len(f),
                delta=delta.mean(),
                lower=np.quantile(boot, 0.025),
                upper=np.quantile(boot, 0.975),
            )
        )
    pd.DataFrame(result).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.predictions, a.out)
