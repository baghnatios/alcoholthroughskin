"""Fresh, disjoint wearer cohorts; common episode generator and labels across hardware.
Models are trained only on simulations. A fixed scenario distribution defines the estimand.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from .histories import history, peaks
from .study import apply_kernel, impulse, noise

DESIGNS = {
    "bare": (0.0,),
    "identical": (0.0, 0.0),
    "complementary": (0.0, 0.6),
    "membrane": (0.6,),
}


def sample(cfg, split, *, peak_detector=peaks):
    t = np.arange(0, 602.0, 2.0)
    u = np.arange(0, 600.1, 0.25)
    obs = np.arange(0, len(t), 3)
    sigma = 0.08 * impulse(2, len(t), 0, 1.0).sum() * 0.025
    records = []
    channels = {name: [] for name in DESIGNS}
    for wearer in range(cfg["wearers"][split]):
        rng = np.random.default_rng(
            [cfg["seed"], ["train", "calibration", "confirmation"].index(split), wearer]
        )
        factor, thickness = np.exp(rng.normal(0, [0.38, 0.18]))
        patch = np.exp(rng.normal(0, 0.13, 2))
        gain = np.exp(rng.normal(0, 0.07, 2))
        B = []
        for i in range(cfg["episodes_per_wearer"]):
            sep = rng.choice([30, 45, 60, 75, 90, 110, 125, 150, 180]) if i % 3 else 0
            shape = rng.choice(["gaussian", "lorentz", "absorption"])
            args = (
                rng.uniform(175, 330),
                rng.uniform(18, 44),
                rng.uniform(0.03, 0.085),
                rng.uniform(0.8, 1.8),
                sep,
                rng.uniform(0.45, 1.35),
                shape,
            )
            b = history(t, *args)
            target = history(u, *args)
            truth = peak_detector(u, target, 0.004)[0]
            B.append(b)
            records.append(
                dict(
                    wearer=wearer,
                    episode=i,
                    shape=shape,
                    spacing=sep,
                    two=len(truth) == 2,
                    t1=truth[0],
                    t2=truth[-1],
                )
            )
        B = np.array(B).T
        E = [noise(rng, (len(obs), len(B.T)), 0.55) for _ in range(3)]
        for name, mem in DESIGNS.items():
            signals = []
            for j, m in enumerate(mem):
                h = impulse(
                    2, len(t), m, 1 / len(mem), factor * patch[j], thickness, cells=30
                )
                a = gain[j] * apply_kernel(h, B)[obs] + sigma * (
                    np.sqrt(0.35) * E[0] + np.sqrt(0.65) * E[j + 1]
                )
                signals.append(a.T / sigma)
            channels[name].append(np.concatenate(signals, axis=1))
    return pd.DataFrame(records), {k: np.vstack(v) for k, v in channels.items()}


def run(protocol, out):
    cfg = json.loads(Path(protocol).read_text())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tr, X = sample(cfg, "train")
    cal, C = sample(cfg, "calibration")
    test, Z = sample(cfg, "confirmation")
    results = []
    details = []
    for name in DESIGNS:
        classifier = ExtraTreesClassifier(
            n_estimators=160, min_samples_leaf=2, random_state=307, n_jobs=3
        )
        classifier.fit(X[name], tr.two)
        timing = ExtraTreesRegressor(
            n_estimators=120, min_samples_leaf=2, random_state=308, n_jobs=3
        )
        both = tr.two.to_numpy()
        timing.fit(X[name][both], tr.loc[both, ["t1", "t2"]].to_numpy())
        # Deterministic tree reduction preserves ties when computing AUROC.
        classifier.set_params(n_jobs=1)
        timing.set_params(n_jobs=1)
        thresholds = classifier.predict_proba(C[name][~cal.two])[:, 1]
        cutoff = np.nextafter(np.quantile(thresholds, 0.95, method="higher"), np.inf)
        prob = classifier.predict_proba(Z[name])[:, 1]
        t_hat = timing.predict(Z[name])
        dt = np.max(abs(t_hat - test[["t1", "t2"]].to_numpy()), axis=1)
        df = test.assign(
            design=name,
            probability=prob,
            found_two=prob >= cutoff,
            timing_max_abs=dt,
            pred_t1=t_hat[:, 0],
            pred_t2=t_hat[:, 1],
            success=(prob >= cutoff) & (dt <= 20) & test.two,
        )
        details.append(df)
        results.append(
            dict(
                design=name,
                cutoff=cutoff,
                n_true_two=int(test.two.sum()),
                recovery=df[df.two].success.mean(),
                false_split=df[~df.two].found_two.mean(),
                auroc=roc_auc_score(test.two, prob),
                brier=brier_score_loss(test.two, prob),
            )
        )
    allrows = pd.concat(details)
    allrows.to_csv(out / "episodes.csv.gz", index=False)
    pd.DataFrame(results).to_csv(out / "summary.csv", index=False)
    primary = (
        allrows[allrows.two]
        .pivot(index=["wearer", "episode"], columns="design", values="success")
        .astype(float)
    )
    d = primary.complementary - primary.identical
    group = d.groupby("wearer").agg(["sum", "count"]).to_numpy()
    rr = np.random.default_rng(101).choice(len(group), (6000, len(group)))
    tot = group[rr].sum(axis=1)
    interval = np.quantile(tot[:, 0] / tot[:, 1], [0.025, 0.975])
    (out / "primary.json").write_text(
        json.dumps(
            dict(
                protocol=cfg,
                paired_difference=d.mean(),
                cluster_interval=interval.tolist(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="protocols/confirmation.json")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with threadpool_limits(1):
        run(a.config, a.out)
