"""Search for alternative source histories under a discrete set of skin diffusivities."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .ambiguity import extrema
from .study import apply_kernel, impulse


def run(observations, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for design, layers in [
        ("bare", [0]),
        ("identical", [0, 0]),
        ("complementary", [0, 0.6]),
    ]:
        for spacing in [45, 75, 125]:
            with np.load(Path(observations) / f"{design}_{spacing}.npz") as case:
                t, knots, y = case["t"], case["knots"], case["observed_whitened_units"]
                basis = np.column_stack(
                    [np.interp(t, knots, v) for v in np.eye(len(knots))]
                )
                sigma = 0.025 * 0.08 * impulse(2, len(t), 0, 1).sum()
                for factor in [0.65, 1.0, 1.55]:
                    matrix = np.vstack(
                        [
                            apply_kernel(
                                impulse(2, len(t), m, 1 / len(layers), factor), basis
                            )[::3]
                            / sigma
                            for m in layers
                        ]
                    )
                    fits = extrema(matrix, y, 1.0, knots)
                    lower = min((f[2] for f in fits), default=np.nan)
                    upper = max((f[2] for f in fits), default=np.nan)
                    witness = None
                    if fits:
                        # Search likely modes first; all knots must fail to establish exclusion.
                        for mode in np.argsort(abs(knots - 250)):
                            single = extrema(matrix, y, 1.0, knots, modes=[mode])
                            if single:
                                witness = single[0][3]
                                break
                    record = dict(
                        design=design,
                        spacing=spacing,
                        diffusivity_ratio=factor,
                        feasible=bool(fits),
                        single_peak_feasible=witness is not None,
                        min_area=lower,
                        max_area=upper,
                    )
                    rows.append(record)
                    if witness is not None:
                        np.savez_compressed(
                            out / f"{design}_{spacing}_{factor}.npz",
                            knots=knots,
                            source=witness,
                            observed=y,
                            predicted=matrix @ witness,
                        )
    pd.DataFrame(rows).to_csv(out / "bounds.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observations", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with threadpool_limits(1):
        run(args.observations, args.out)
