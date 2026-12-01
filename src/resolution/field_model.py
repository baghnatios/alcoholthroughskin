"""Field-only, participant-held-out comparison with zero under matched support."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

from alcohol_diffusion.data import load_episodes

from .transfer import HORIZONS, references


def run(data, predictions, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    all_refs, x = references(load_episodes(data)[0])
    group_data = all_refs[all_refs.eligible].reset_index(drop=True)
    ref = pd.read_csv(predictions, dtype={"group": str})
    keys = ["group", "episode", "seconds"]
    ref = group_data.merge(
        ref[keys + ["fold"]], on=keys, how="left", validate="one_to_one", sort=False
    )
    if ref.fold.isna().any() or not ref[keys].equals(group_data[keys]):
        raise ValueError("Reference or fold mismatch")
    rows = []
    for h in HORIZONS:
        for fold in sorted(ref.fold.unique()):
            tr = ref.fold != fold
            te = ~tr
            weight = 1 / ref.group[tr].map(ref.group[tr].value_counts()).to_numpy()
            imp = SimpleImputer(strategy="median")
            train = imp.fit_transform(x[h][tr])
            test = imp.transform(x[h][te])
            y = ref.target[tr].to_numpy()
            positive = y > 0
            params = dict(
                n_estimators=160, random_state=818, min_samples_leaf=5, n_jobs=2
            )
            detect = ExtraTreesClassifier(**params).fit(
                train, positive, sample_weight=weight
            )
            prob = detect.predict_proba(test)[:, 1]
            level = ExtraTreesRegressor(**params).fit(
                train[positive], y[positive], sample_weight=weight[positive]
            )
            # For a distribution with point mass at zero, the conditional median is
            # exactly zero when positive probability is <= 0.5; above it use the
            # positive mean as a simple magnitude approximation.
            pred = np.where(prob > 0.5, level.predict(test), 0.0)
            direct = ExtraTreesRegressor(**params).fit(train, y, sample_weight=weight)
            frame = ref.loc[te, keys + ["fold", "target"]].copy()
            frame = frame.assign(
                horizon=h,
                prob_positive=prob,
                direct=direct.predict(test),
                hurdle=pred,
                zero=0.0,
            )
            rows.append(frame)
    cases = pd.concat(rows, ignore_index=True)
    cases.to_csv(out / "predictions.csv.gz", index=False)
    metrics = []
    for h, frame in cases.groupby("horizon"):
        auc = roc_auc_score(frame.target > 0, frame.prob_positive)
        for label, g in [
            ("all", frame),
            ("positive", frame[frame.target > 0]),
            ("zero", frame[frame.target == 0]),
        ]:
            for method in ["direct", "hurdle", "zero"]:
                errs = (g[method] - g.target).abs().groupby(g.group).mean()
                diff = errs - g.target.abs().groupby(g.group).mean()
                rng = np.random.default_rng(307)
                boot = rng.choice(diff.to_numpy(), (4000, len(diff))).mean(axis=1)
                metrics.append(
                    dict(
                        horizon=h,
                        subset=label,
                        method=method,
                        n=len(g),
                        participants=len(errs),
                        macro_mae=errs.mean(),
                        difference_vs_zero=diff.mean(),
                        lower=np.quantile(boot, 0.025),
                        upper=np.quantile(boot, 0.975),
                        positive_auroc_all=auc,
                    )
                )
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["data", "predictions", "out"]:
        p.add_argument("--" + arg, required=True)
    args = p.parse_args()
    run(args.data, args.predictions, args.out)
