"""Evaluate observation horizons on identical training and evaluation references."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from alcohol_diffusion.data import load_episodes

from .human import features

HORIZONS = (0, 30, 60)


def references(episodes):
    rows = []
    designs = {h: [] for h in HORIZONS}
    for episode in episodes:
        for seconds, target in zip(episode["breath_time"], episode["breath"]):
            windows = [features(episode, seconds, h) for h in HORIZONS]
            complete = all(x is not None for x in windows)
            rows.append(
                dict(
                    group=episode["pid"].split("-")[0],
                    episode=episode["id"],
                    seconds=seconds,
                    target=target,
                    eligible=complete,
                )
            )
            if complete:
                for h, values in zip(HORIZONS, windows):
                    designs[h].append(values)
    frame = pd.DataFrame(rows)
    return frame, {h: np.asarray(x) for h, x in designs.items()}


def run(lab, field, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    frames, matrices = {}, {}
    for context, folder in [("lab", lab), ("field", field)]:
        frame, matrices[context] = references(load_episodes(folder)[0])
        frame.to_csv(out / f"{context}_coverage.csv.gz", index=False)
        frames[context] = frame[frame.eligible].reset_index(drop=True)
    train_data = frames["lab"]
    # Every group in either context belongs to exactly one test fold.
    groups = np.unique(np.concatenate([f.group.unique() for f in frames.values()]))
    for fold, (_, held) in enumerate(GroupKFold(5).split(groups, groups=groups)):
        train = ~train_data.group.isin(groups[held])
        weight = 1 / train_data.loc[train, "group"].map(
            train_data.loc[train, "group"].value_counts()
        )
        for h in HORIZONS:
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesRegressor(
                    n_estimators=100, min_samples_leaf=5, random_state=307, n_jobs=2
                ),
            )
            model.fit(
                matrices["lab"][h][train],
                train_data.target[train],
                extratreesregressor__sample_weight=weight,
            )
            for context, frame in frames.items():
                test = frame.group.isin(groups[held])
                if test.any():
                    frame.loc[test, f"prediction_{h}"] = model.predict(
                        matrices[context][h][test]
                    )
                    frame.loc[test, "fold"] = fold
    rows = []
    for context, frame in frames.items():
        frame.to_csv(out / f"{context}_predictions.csv.gz", index=False)
        for label, selected in [
            ("all", frame),
            ("positive", frame[frame.target > 0]),
            ("zero", frame[frame.target == 0]),
        ]:
            if selected.empty:
                continue
            errors = (
                pd.DataFrame(
                    {
                        h: abs(selected[f"prediction_{h}"] - selected.target)
                        for h in HORIZONS
                    }
                )
                .groupby(selected.group)
                .mean()
            )
            draws = np.random.default_rng(307).choice(len(errors), (4000, len(errors)))
            for h in HORIZONS:
                delta = (errors[h] - errors[0]).to_numpy()[draws].mean(axis=1)
                rows.append(
                    dict(
                        context=context,
                        subset=label,
                        horizon=h,
                        observations=len(selected),
                        groups=len(errors),
                        macro_mae=errors[h].mean(),
                        difference_vs_past=(errors[h] - errors[0]).mean(),
                        lower=np.quantile(delta, 0.025),
                        upper=np.quantile(delta, 0.975),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "field", "out"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    run(args.lab, args.field, args.out)
