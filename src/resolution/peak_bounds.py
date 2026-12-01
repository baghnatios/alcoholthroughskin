"""Conditional bounds for the highest source peak and the possible times of its maximum."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from .study import apply_kernel, impulse


def optimize(c, A, b, bounds):
    for method, options in [("highs", {}), ("highs-ipm", {"presolve": False})]:
        solution = linprog(
            c, A_ub=A, b_ub=b, bounds=bounds, method=method, options=options
        )
        if solution.status == 2:
            return None
        if solution.success:
            if np.max(A @ solution.x - b) > 1e-6:
                raise ArithmeticError("Infeasible LP witness")
            return solution.x
    raise ArithmeticError(solution.message)


def peak_set(G, y, t, sigma=1.0, cap=0.18, slope=0.003):
    n = len(t)
    eye = np.eye(n)
    diff = np.diff(eye, axis=0)
    width = sigma * norm.isf(0.05 / (2 * len(y)))
    A = np.vstack((G, -G, diff, -diff))
    b = np.r_[y + width, -y + width, slope * np.diff(t), slope * np.diff(t)]
    Aext = np.vstack(
        [np.column_stack([A, np.zeros(len(A))]), np.column_stack([eye, -np.ones(n)])]
    )
    minimum = optimize(np.r_[np.zeros(n), 1], Aext, np.r_[b, np.zeros(n)], (0, cap))
    if minimum is None:
        return None
    possible = []
    witnesses = []
    for i in range(n):
        # Ties count as possible maxima. Piecewise-linear histories attain a
        # maximum at a knot; flat segments may also attain it between knots.
        constraints = np.vstack((A, eye - eye[i]))
        x = optimize(-eye[i], constraints, np.r_[b, np.zeros(n)], (0, cap))
        if x is not None:
            possible.append(i)
            witnesses.append(x)
    if not possible:
        raise ArithmeticError("Feasible source must attain a maximum")
    heights = [x[i] for x, i in zip(witnesses, possible)]
    return (
        minimum[:-1],
        witnesses[np.argmax(heights)],
        np.array(possible),
        np.stack(witnesses),
    )


def run(inputs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for file in sorted(Path(inputs).glob("*.npz")):
        design, spacing = file.stem.split("_")
        ms = {"bare": [0], "identical": [0, 0], "complementary": [0, 0.6]}[design]
        with np.load(file) as case:
            t = case["t"]
            knots = case["knots"]
            y = case["observed_whitened_units"]
            basis = np.column_stack(
                [np.interp(t, knots, v) for v in np.eye(len(knots))]
            )
            sigma = 0.025 * 0.08 * impulse(2, len(t), 0, 1).sum()
            for f in [0.65, 1.0, 1.55]:
                G = np.vstack(
                    [
                        apply_kernel(
                            impulse(2, len(t), m, 1 / len(ms), factor=f), basis
                        )[::3]
                        / sigma
                        for m in ms
                    ]
                )
                solution = peak_set(G, y, knots)
                row = dict(
                    design=design,
                    spacing=int(spacing),
                    factor=f,
                    feasible=solution is not None,
                )
                if solution is not None:
                    low, high, ids, witness = solution
                    row.update(
                        min_height=low.max(),
                        max_height=high.max(),
                        earliest=knots[ids[0]],
                        latest=knots[ids[-1]],
                        possible_knots=json.dumps(knots[ids].tolist()),
                    )
                    np.savez_compressed(
                        out / f"{file.stem}_{f}.npz",
                        knots=knots,
                        G=G,
                        y=y,
                        min_source=low,
                        max_source=high,
                        mode_indices=ids,
                        mode_sources=witness,
                    )
                rows.append(row)
    pd.DataFrame(rows).to_csv(out / "bounds.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with threadpool_limits(1):
        run(args.inputs, args.out)
