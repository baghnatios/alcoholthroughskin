"""Learn the incremental value of one breath sample above later passive wrist data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from .histories import history, peaks
from .study import apply_kernel, impulse

OPTIONS = np.arange(162, 271, 12)
CUTOFF = 150


def simulate(n, seed, shift=False):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 482, 2.0)
    fine = np.arange(0, 480.25, 0.25)
    sources = []
    labels = []
    families = []
    for case in range(n):
        shape = rng.choice(["gaussian", "lorentz", "absorption"])
        args = (
            rng.uniform(130, 215),
            rng.uniform(23, 43),
            rng.uniform(0.044, 0.078),
            rng.uniform(0.85, 1.6),
            rng.choice([50, 75, 100, 125, 145]) if case % 2 else 0,
            rng.uniform(0.55, 1.25),
        )
        b = history(t, *args, shape)
        target = history(fine, *args, shape)
        # Unseen family made by mixing two kinetics at the same pulse centers.
        if shift:
            weight = rng.uniform(0.2, 0.8)
            b = weight * b + (1 - weight) * history(t, *args, "absorption")
            target = weight * target + (1 - weight) * history(fine, *args, "absorption")
        sources.append(b)
        labels.append(len(peaks(fine, target)[0]) == 2)
        families.append(shape)
    B = np.array(sources).T
    sigma = 0.03 * 0.08 * impulse(2, len(t), 0, 1).sum()
    # Each independent case gets a random kernel from a fine log-diffusivity grid.
    grid = np.linspace(-1.5, 1.5, 101)
    ids = np.abs(rng.normal(0, 0.32, n)[:, None] - grid).argmin(axis=1)
    signal = np.empty((n, 46))
    for k in np.unique(ids):
        val = apply_kernel(
            impulse(2, len(t), 0, 1, np.exp(grid[k]), cells=32), B[:, ids == k]
        )
        signal[ids == k] = val[:136:3].T / sigma
    signal += rng.normal(size=signal.shape)
    breath = B[OPTIONS // 2].T + rng.normal(0, 0.005, (n, len(OPTIONS)))
    return signal, breath, np.array(labels), families


def probabilities(model, x):
    return model.predict_proba(x)[:, 1]


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    # Independent simulation sets for outcome prediction, acquisition-policy learning,
    # and final comparisons. The policy never sees realized future observations.
    x, b, y, _ = simulate(5000, 17001)
    a, c, v, _ = simulate(3000, 17002)
    prefix = slice(None, CUTOFF // 6 + 1)
    base = ExtraTreesClassifier(
        n_estimators=100, min_samples_leaf=8, n_jobs=2, random_state=710
    )
    base.fit(x, y)
    params = base.get_params()
    models = []
    for j in range(len(OPTIONS)):
        models.append(
            ExtraTreesClassifier(**params).fit(np.column_stack([x, b[:, j]]), y)
        )

    def predictions(x, b):
        return np.column_stack(
            [
                probabilities(base, x),
                *[
                    probabilities(model, np.column_stack([x, b[:, j]]))
                    for j, model in enumerate(models)
                ],
            ]
        )

    loss = (predictions(a, c) - v[:, None]) ** 2
    gain = loss[:, [0]] - loss[:, 1:]
    best_fixed = 1 + np.argmax(gain.mean(axis=0))
    policy = ExtraTreesRegressor(
        n_estimators=180, min_samples_leaf=35, random_state=711, n_jobs=2
    )
    policy.fit(a[:, prefix], gain)
    rows = []
    for split, seed in [("matched", 17003), ("mixed_kinetics", 17004)]:
        z, d, truth, family = simulate(2000, seed, split == "mixed_kinetics")
        gains = policy.predict(z[:, prefix])
        adaptive = 1 + gains.argmax(axis=1)
        selective = np.where(gains.max(axis=1) > 0, adaptive, 0)
        prob = predictions(z, d)
        for method, choice in [
            ("passive", 0),
            ("best_fixed", best_fixed),
            ("adaptive", adaptive),
            ("selective", selective),
        ]:
            choices = np.broadcast_to(choice, len(z))
            p = prob[np.arange(len(z)), choices]
            rows.append(
                pd.DataFrame(
                    dict(
                        split=split,
                        case=np.arange(len(z)),
                        family=family,
                        method=method,
                        truth=truth,
                        probability=p,
                        brier=(p - truth) ** 2,
                        minute=np.where(
                            choices, OPTIONS[np.maximum(choices - 1, 0)], np.nan
                        ),
                    )
                )
            )
    data = pd.concat(rows, ignore_index=True)
    data.to_csv(out / "decisions.csv.gz", index=False)
    comparisons = []
    for split, frame in data.groupby("split"):
        wide = frame.pivot(index="case", columns="method", values="brier")
        for method in wide:
            for control in ["passive", "best_fixed"]:
                delta = (wide[method] - wide[control]).to_numpy()
                rng = np.random.default_rng(471)
                means = np.array(
                    [rng.choice(delta, len(delta)).mean() for _ in range(3000)]
                )
                comparisons.append(
                    dict(
                        split=split,
                        method=method,
                        control=control,
                        brier=wide[method].mean(),
                        difference=delta.mean(),
                        lower=np.quantile(means, 0.025),
                        upper=np.quantile(means, 0.975),
                    )
                )
    pd.DataFrame(comparisons).to_csv(out / "comparisons.csv", index=False)
    (out / "protocol.json").write_text(
        json.dumps(
            dict(
                options=OPTIONS.tolist(),
                prefix_min=CUTOFF,
                final_min=270,
                fixed_min=int(OPTIONS[best_fixed - 1]),
                training_cases=5000,
                policy_cases=3000,
                evaluation_cases_per_split=2000,
                seeds=[17001, 17002, 17003, 17004],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    with threadpool_limits(1):
        run(p.parse_args().out)
