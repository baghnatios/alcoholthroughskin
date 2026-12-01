"""Conditional feature bounds and explicit competing histories under a simultaneous noise band."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from .histories import history
from .study import apply_kernel, impulse


def extrema(response, y, sigma, times, alpha=0.05, slope=0.003, cap=0.18, modes=None):
    """Union of polytopes, optionally restricted to one maximum at enumerated knots.

    Bonferroni rectangle is conservative for correlated marginal Gaussian errors.
    LP infeasibility certifies exclusion only inside this declared finite basis.
    """
    n = len(times)
    # Linear constraints bound every sensor residual and every source slope.
    # Knot bounds below also cap the concentration and prevent negative BAC.
    der = np.diff(np.eye(n), axis=0)
    limit = norm.isf(alpha / (2 * len(y))) * np.broadcast_to(sigma, len(y))
    A = np.vstack((response, -response, der, -der))
    b = np.r_[y + limit, -y + limit, slope * np.diff(times), slope * np.diff(times)]
    # Integrating each basis once turns exposure into a linear objective.
    # The minimizer and maximizer are explicit competing curves.
    auc = np.trapezoid(np.eye(n), times, axis=0)
    fits = []
    for mode in [None] if modes is None else modes:
        matrix, upper = A, b
        if mode is not None:
            # If requested, test each possible unimodal peak knot by
            # requiring an increase before it and a decrease after it.
            order = np.vstack((-der[:mode], der[mode:]))
            matrix = np.vstack((A, order))
            upper = np.r_[b, np.zeros(n - 1)]
        for name, direction in [("min_area", auc), ("max_area", -auc)]:
            fit = linprog(
                direction, A_ub=matrix, b_ub=upper, bounds=(0.0, cap), method="highs"
            )
            if fit.status not in (0, 2):
                fit = linprog(
                    direction,
                    A_ub=matrix,
                    b_ub=upper,
                    bounds=(0.0, cap),
                    method="highs-ipm",
                    options={"presolve": False},
                )
            if fit.status == 2:
                continue
            if not fit.success:
                raise RuntimeError(fit.message)
            fits.append((name, mode, auc @ fit.x, fit.x))
    return fits


def run(out, seed=30758):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    t = np.arange(0, 601, 2.0)
    knots = t[::5]
    obs = np.arange(0, len(t), 3)
    basis = np.column_stack([np.interp(t, knots, e) for e in np.eye(len(knots))])
    records = []
    for sep in [45, 75, 125]:
        truth = history(t, 250, 30, 0.065, 1.0, sep, 0.7)
        for design, membranes in [
            ("bare", [0]),
            ("identical", [0, 0]),
            ("complementary", [0, 0.6]),
        ]:
            gs = []
            ys = []
            full = impulse(2, len(t), 0, 1)
            sigma = 0.025 * 0.08 * full.sum()
            for m in membranes:
                h = impulse(2, len(t), m, 1 / len(membranes))
                gs.append(apply_kernel(h, basis)[obs] / sigma)
                ys.append(apply_kernel(h, truth[:, None])[obs, 0] / sigma)
            # Shared seed by episode makes the primary channels' noise paired.
            e = np.random.default_rng([seed, sep]).normal(
                size=(len(membranes), len(obs))
            )
            y = np.concatenate(ys) + e.ravel()
            G = np.vstack(gs)
            all_fits = extrema(G, y, 1.0, knots)
            one = extrema(G, y, 1.0, knots, modes=range(len(knots)))
            if not all_fits:
                records.append(
                    dict(spacing=sep, design=design, status="no admissible history")
                )
                continue
            amin = min(all_fits, key=lambda x: x[2])
            amax = max(all_fits, key=lambda x: x[2])
            witness = (
                min(one, key=lambda x: np.linalg.norm(G @ x[3] - y)) if one else None
            )
            records.append(
                dict(
                    spacing=sep,
                    design=design,
                    status="feasible",
                    min_area=amin[2],
                    max_area=amax[2],
                    true_area=np.trapezoid(truth, t),
                    single_peak_feasible=bool(one),
                )
            )
            np.savez_compressed(
                out / f"{design}_{sep}.npz",
                t=t,
                knots=knots,
                truth=truth,
                observed_whitened_units=y,
                G=G,
                min_area_source=amin[3],
                max_area_source=amax[3],
                unimodal_witness=witness[3] if witness else np.array([]),
            )
    pd.DataFrame(records).to_csv(out / "bounds.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    with threadpool_limits(1):
        run(p.parse_args().out)
