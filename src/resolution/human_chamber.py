"""Frozen three-way retrospective chamber versus shift comparison using measured breath only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

from alcohol_diffusion.data import load_episodes

from .physics import skin
from .study import apply_kernel


def designs(cfg, t):
    knots = np.r_[np.arange(0, t[-1], 10.0), t[-1]]
    basis = np.stack([np.interp(t, knots, v) for v in np.eye(len(knots))], axis=1)
    curvature = np.pad(np.diff(np.eye(len(knots)), n=2, axis=0), ((0, 0), (0, 1)))
    kernels = {}
    for f in cfg["human_chamber_factors"]:
        slab = skin(f, chamber=True)
        k = slab.kernel(60, len(t))
        dc = slab.kernel(60, 1441).sum()
        k = k / dc
        # The last design column captures decay from an initial equilibrium.
        # It gives pre-window ethanol somewhere to go besides a fictitious peak.
        kernels[f] = np.column_stack([apply_kernel(k, basis), 1 - np.cumsum(k)])
    return basis, curvature, kernels


def supported(y):
    good = np.isfinite(y)
    obs = np.flatnonzero(good)
    return (
        len(obs) >= 0.8 * len(y)
        and obs[0] <= 5
        and obs[-1] >= len(y) - 6
        and np.diff(obs).max() <= 11
    )


def predictors(cfg, episodes, split, context):
    # Every method receives the same available minute bins, ending no later than +90 min.
    t = np.arange(211.0)
    basis, curvature, kernels = designs(cfg, t)
    rows = []
    for e in episodes:
        # Preserve the original participant group when visits have suffixes.
        group = e["pid"].split("-")[0]
        for bt, target in zip(e["breath_time"], e["breath"]):
            end = np.searchsorted(e["time"] + 30.0, bt + 90 * 60, side="right")
            window = e["y"][max(0, end - len(t)) : end]
            row = dict(
                group=group,
                session=e["id"],
                seconds=bt,
                target=target,
                context=context,
                split=split[group],
            )
            rows.append(row)
            if len(window) != len(t) or not supported(window):
                continue
            at = (bt - e["time"][end - len(t)]) / 60.0
            if not 119 <= at <= 122:
                continue
            # Same availability mask and data horizon for every method.
            # The breath reading scores this time; it is not an input to this inverse.
            good = np.isfinite(window)
            for lag in cfg["human_lags_min"]:
                row[f"shift_{lag}"] = np.interp(
                    min(at + lag, t[-1]), t[good], window[good]
                )
            vec = np.r_[window[good], np.zeros(len(curvature))]
            for factor, k in kernels.items():
                for penalty in cfg["human_penalties"]:
                    a = np.vstack(
                        [
                            k[good],
                            curvature * np.sqrt(penalty * good.sum() / len(curvature)),
                        ]
                    )
                    coef = nnls(a, vec)[0]
                    row[f"inverse_{factor}_{penalty}"] = np.interp(
                        at, t, basis @ coef[:-1]
                    )
    return pd.DataFrame(rows)


def fit_line(x, y, w):
    w = w / w.sum()
    mean = w @ x
    slope = max(
        0.0,
        np.sum(w * (x - mean) * (y - w @ y)) / max(np.sum(w * (x - mean) ** 2), 1e-15),
    )
    return float(slope), float(w @ y - slope * mean)


def run(cfg, data, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    lab, audit = load_episodes(Path(data) / "lab")
    mapping = {}
    for pid, role in audit["split_participants"].items():
        group = pid.split("-")[0]
        if mapping.setdefault(group, role) != role:
            raise ValueError("Group leakage")
    field, _ = load_episodes(Path(data) / "field")
    df = pd.concat(
        [
            predictors(cfg, episodes, mapping, ctx)
            for ctx, episodes in [("lab", lab), ("field", field)]
        ],
        ignore_index=True,
    )
    candidates = [c for c in df if c.startswith(("inverse_", "shift_"))]
    df["eligible"] = df[candidates].notna().all(axis=1)
    df.groupby(["context", "split"]).eligible.agg(["sum", "size", "mean"]).to_csv(
        out / "coverage.csv"
    )
    df = df[df.eligible].copy()
    fit = df[(df.context == "lab") & (df.split == "train")]
    val = df[(df.context == "lab") & (df.split == "validation")].copy()
    w = 1 / fit.group.map(fit.group.value_counts()).to_numpy()
    settings = {}
    for key in candidates:
        slope, intercept = fit_line(fit[key].to_numpy(), fit.target.to_numpy(), w)
        pred = np.maximum(0, val[key] * slope + intercept)
        err = abs(pred - val.target).groupby(val.group).mean().mean()
        settings[key] = dict(slope=slope, intercept=intercept, validation_mae=err)
    frozen = {
        kind: min(
            (k for k in settings if k.startswith(kind)),
            key=lambda k: settings[k]["validation_mae"],
        )
        for kind in ["inverse", "shift"]
    }
    (out / "selection.json").write_text(
        json.dumps(
            dict(candidates=settings, selected=frozen, role_by_group=mapping), indent=2
        )
    )
    test = df[df.split == "test"].copy()
    for kind, key in frozen.items():
        pars = settings[key]
        test[kind] = np.maximum(0, test[key] * pars["slope"] + pars["intercept"])
    test["zero"] = 0.0
    test[
        ["context", "group", "session", "seconds", "target", "inverse", "shift", "zero"]
    ].to_csv(out / "heldout.csv", index=False)
    metrics = []
    for ctx, q in test.groupby("context"):
        for subset, g in [
            ("all", q),
            ("positive", q[q.target > 0]),
            ("zero", q[q.target == 0]),
            ("above_0.06", q[q.target > 0.06]),
        ]:
            if g.empty:
                continue
            for method in ["inverse", "shift", "zero"]:
                err = (g[method] - g.target).abs().groupby(g.group).mean()
                diff = err - (g["shift"] - g.target).abs().groupby(g.group).mean()
                boot = (
                    np.random.default_rng(19)
                    .choice(diff.to_numpy(), (4000, len(err)))
                    .mean(axis=1)
                )
                metrics.append(
                    dict(
                        context=ctx,
                        subset=subset,
                        method=method,
                        n=len(g),
                        people=len(err),
                        mae=err.mean(),
                        delta=diff.mean(),
                        lower=np.quantile(boot, 0.025),
                        upper=np.quantile(boot, 0.975),
                    )
                )
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="protocols/pitch_followup.json")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with threadpool_limits(1):
        run(json.loads(Path(args.config).read_text()), args.data, args.out)
