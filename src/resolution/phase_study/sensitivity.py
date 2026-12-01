"""Independent, higher-precision simulation audit and external endpoint sampling uncertainty."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from alcohol_diffusion.data import load_episodes

from . import constraints


def run(root, out, replicates):
    episodes, _ = load_episodes(root / "results/research/data/lab")
    base = root / "results/phase_study"
    out.mkdir(parents=True, exist_ok=False)
    keys = ["path", "spread", "exchange_range", "bench_nrmse", "quantile_min"]
    tables = []
    for seed in [477169, 112897]:
        dest = out / f"draws_{seed}"
        dest.mkdir()
        constraints.run(root, episodes, dest, seed=seed, rep=replicates)
        t = pd.read_csv(dest / "constraint_counts.csv")
        tables.append(
            t[keys + ["joint", "retained_test_pass"]].assign(
                seed=seed, replicates=replicates
            )
        )
    t = pd.read_csv(base / "constraint_counts.csv")
    tables.append(
        t[keys + ["joint", "retained_test_pass"]].assign(seed=91732, replicates=48)
    )
    pd.concat(tables).to_csv(out / "precision.csv", index=False)
    people = pd.read_csv(base / "external_roles.csv")
    rows = []
    for role, g in people.groupby("role"):
        v = (g.skyn_min - g.breath_min).to_numpy()
        draws = np.random.default_rng(30174).choice(v, (10000, len(v)))
        for q in [0.25, 0.5, 0.75]:
            lo, hi = np.quantile(np.quantile(draws, q, axis=1), [0.025, 0.975])
            rows.append((role, len(v), q, np.quantile(v, q), lo, hi))
    pd.DataFrame(
        rows, columns=["role", "people", "quantile", "lag_min", "lower", "upper"]
    ).to_csv(out / "external_uncertainty.csv", index=False)
    # Diagnose why accepting only well-supported wrist windows removes full-trace landmarks.
    case = pd.read_csv(base / "frozen_endpoint_cases.csv")
    case.groupby(
        ["fraction", "endpoint", "method", "ref_status", "pred_status"]
    ).size().to_csv(out / "frozen_endpoint_failures.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replicates", type=int, default=192)
    a = p.parse_args()
    with threadpool_limits(1):
        run(Path(__file__).resolve().parents[3], a.out, a.replicates)
