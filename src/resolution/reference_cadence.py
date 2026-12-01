"""Replay actual breath sampling times against known continuous simulated histories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alcohol_diffusion.data import load_episodes

from .histories import history, matched, peaks


def run(lab, field, out, seed=90107):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    grid = np.arange(-360.0, 360.25, 0.25)
    rows = []
    for context, folder in [("lab", lab), ("field", field)]:
        episodes, _ = load_episodes(folder)
        for index, episode in enumerate(episodes):
            times = np.unique(episode["breath_time"]) / 60
            rng = np.random.default_rng([seed, index, int(context == "field")])
            for case in range(12):
                # Guarantee one reference at the episode center +/- 30 min. This is
                # a reference-anchored estimand; entirely unobserved episodes are absent.
                anchor = rng.choice(times) + rng.uniform(-30, 30)
                actual = times - anchor
                actual = actual[(actual >= grid[0]) & (actual <= grid[-1])]
                args = (
                    0,
                    rng.uniform(18, 40),
                    rng.uniform(0.04, 0.08),
                    rng.uniform(0.9, 1.5),
                    rng.choice([45, 75, 100, 125]) if case % 2 else 0,
                    rng.uniform(0.55, 1.2),
                    ["gaussian", "lorentz", "absorption"][case % 3],
                )
                truth = peaks(grid, history(grid, *args))[0]
                # Identical observation window, with a matched dense-grid comparator
                # to distinguish truncation from loss due to sparse measurement.
                dense = grid[(grid >= actual.min()) & (grid <= actual.max())]
                for label, sample in [
                    ("measured_schedule", actual),
                    ("dense_in_window", dense),
                ]:
                    simulated = history(sample, *args)
                    found = peaks(sample, simulated)[0]
                    rows.append(
                        dict(
                            context=context,
                            group=episode["pid"].split("-")[0],
                            session=episode["id"],
                            case=case,
                            method=label,
                            n_actual=len(actual),
                            n_true=len(truth),
                            n_found=len(found),
                            recovered=matched(found, truth),
                        )
                    )
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "episodes.csv.gz", index=False)
    groups = scores.groupby(["context", "method", "n_true", "group"]).recovered.mean()
    groups.groupby(["context", "method", "n_true"]).agg(["mean", "size"]).to_csv(
        out / "summary.csv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["lab", "field", "out"]:
        p.add_argument("--" + arg, required=True)
    args = p.parse_args()
    run(args.lab, args.field, args.out)
