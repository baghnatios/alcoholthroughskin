"""Validate a run and derive metrics directly from its paired case-level outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def audit(run):
    root = Path(run)
    out = root / "audit"
    out.mkdir(exist_ok=False)
    simulation = pd.read_csv(root / "confirmation/episodes.csv.gz")
    verify(
        not simulation.duplicated(["wearer", "episode", "design"]).any(),
        "Duplicate simulation rows",
    )
    verify(
        (simulation.groupby(["wearer", "episode"]).design.nunique() == 4).all(),
        "Unpaired devices",
    )
    verify(
        np.isfinite(simulation.probability).all()
        and simulation.probability.between(0, 1).all(),
        "Invalid probabilities",
    )
    truth = simulation[simulation.two].copy()
    truth["separation"] = pd.cut(
        truth.t2 - truth.t1, [0, 45, 60, 75, 90, 120, 150, np.inf]
    )
    rows = []
    for (design, interval), group in truth.groupby(
        ["design", "separation"], observed=True
    ):
        clustered = group.groupby("wearer").success.agg(["sum", "count"]).to_numpy()
        draws = np.random.default_rng(712).integers(
            len(clustered), size=(4000, len(clustered))
        )
        totals = clustered[draws].sum(axis=1)
        lo, hi = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])
        if group.success.nunique() == 1:
            # Resampling an all-zero or all-one sample cannot estimate tail uncertainty.
            lo = hi = np.nan
        rows.append(
            dict(
                design=design,
                separation=str(interval),
                episodes=len(group),
                wearers=len(clustered),
                recovered=group.success.mean(),
                lower=lo,
                upper=hi,
            )
        )
    pd.DataFrame(rows).to_csv(out / "actual_spacing.csv", index=False)
    for file in (root / "ambiguity").glob("*.npz"):
        with np.load(file) as z:
            y = z["observed_whitened_units"]
            bound = norm.isf(0.05 / (2 * len(y)))
            for key in ["min_area_source", "max_area_source", "unimodal_witness"]:
                x = z[key]
                if not len(x):
                    continue
                verify(
                    np.max(abs(z["G"] @ x - y)) <= bound + 1e-6,
                    f"Infeasible {file.name} {key}",
                )
                verify(x.min() >= -1e-7 and x.max() <= 0.1800001, "Concentration bound")
                verify(
                    np.max(abs(np.diff(x)) / np.diff(z["knots"])) <= 0.0030001,
                    "Slope bound",
                )
                if key == "unimodal_witness":
                    mode = np.argmax(x)
                    verify(
                        np.all(np.diff(x[: mode + 1]) >= -1e-7)
                        and np.all(np.diff(x[mode:]) <= 1e-7),
                        "Unimodal witness",
                    )
    lab = pd.read_csv(root / "transfer/lab_predictions.csv.gz", dtype={"group": str})
    rows = []
    membership = {}
    for context in ["lab", "field"]:
        f = pd.read_csv(
            root / f"transfer/{context}_predictions.csv.gz", dtype={"group": str}
        )
        for group, frame in f.groupby("group"):
            verify(frame.fold.nunique() == 1, "Participant spans folds")
            fold = int(frame.fold.iloc[0])
            verify(
                membership.setdefault(group, fold) == fold,
                "Participant changes fold across contexts",
            )
        for fold in f.fold.unique():
            # Median for a participant-balanced training distribution minimizes its MAE.
            train = lab[lab.fold != fold].sort_values("target")
            weight = 1 / train.group.map(train.group.value_counts())
            median = train.target.iloc[
                np.searchsorted(weight.cumsum(), weight.sum() / 2)
            ]
            f.loc[f.fold == fold, "training_median"] = median
        f["zero"] = 0.0
        for subset, q in [
            ("all", f),
            ("positive", f[f.target > 0]),
            ("zero", f[f.target == 0]),
        ]:
            for method in [
                "zero",
                "training_median",
                "prediction_0",
                "prediction_30",
                "prediction_60",
            ]:
                rows.append(
                    dict(
                        context=context,
                        subset=subset,
                        method=method,
                        n=len(q),
                        macro_mae=(q[method] - q.target)
                        .abs()
                        .groupby(q.group)
                        .mean()
                        .mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "human_baselines.csv", index=False)
    stress = pd.read_csv(root / "stress/summary.csv")
    verify(
        stress.scenario.nunique() == 13 and len(stress) == 78,
        "Missing stress scenario or method",
    )
    (out / "verified.json").write_text(
        json.dumps(
            dict(
                confirmation_episodes=len(simulation) // 4,
                true_two=len(truth) // 4,
                stress_scenarios=13,
                participant_folds=len(membership),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    audit(p.parse_args().run)
