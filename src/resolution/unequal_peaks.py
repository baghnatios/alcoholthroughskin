"""Paired challenge of the frozen equal-pulse detector at fixed total exposure."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .controlled import separated_peaks, sustained
from .physics import skin
from .study import Inverter, apply_kernel, noise


def run(calibration, out, seed):
    cuts = pd.read_csv(calibration)
    cut = cuts.query(
        "factor == 1 and cadence == 4 and noise == .04 and method == 'inverse'"
    ).prominence.item()
    t = np.arange(0, 542, 2.0)
    fine = np.arange(0, 540.25, 0.25)
    obs = np.arange(0, len(t), 2)
    k = skin(chamber=True).kernel(120, len(t))
    k_true = skin(1.0, cells=40, chamber=True).kernel(120, len(t)) / k.sum()
    sigma = 0.08 * 0.04
    inv = Inverter(t, obs, [k / k.sum()], sigma, 0.5, 0)
    # Pair realizations across order, spacing and amplitude split.
    disturbances = sigma * noise(np.random.default_rng(seed), (len(obs), 320), 0.5)
    records = []
    for part in (0.2, 1 / 3, 0.5, 2 / 3, 0.8):
        for spacing in (0, 20, 40, 50, 55, 60, 65, 70, 75, 80, 90, 100, 120, 140):

            def source(clock):
                return 0.11 * (
                    (1 - part) * np.exp(-(((clock - 240 + spacing / 2) / 28) ** 2))
                    + part * np.exp(-(((clock - 240 - spacing / 2) / 28) ** 2))
                )

            target, _ = separated_peaks(fine, source(fine), 0.004)
            clean = apply_kernel(k_true, source(t)[:, None])[obs]
            est = inv.fit((clean + disturbances)[None, :, :])
            split = timed = joint = 0
            for curve in est.T:
                loc, prom = separated_peaks(t, curve, 0.004)
                loc = loc[prom >= cut]
                split += len(loc) > 1
                if len(loc) == len(target) == 2 and np.max(abs(loc - target)) <= 20:
                    timed += 1
                    joint += (
                        np.max(abs(np.interp(loc, t, curve) - source(target))) <= 0.01
                    )
            records.append(
                dict(
                    second_share=part,
                    spacing_min=spacing,
                    n_true=len(target),
                    repetitions=len(est.T),
                    split=split / len(est.T),
                    timed=timed / len(est.T),
                    joint=joint / len(est.T),
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "curves.csv", index=False)
    limits = []
    for part, g in frame.groupby("second_share"):
        two = g[g.n_true == 2]
        limits.append(
            dict(
                second_share=part,
                timing_limit=sustained(two.spacing_min, two.timed, 0.8),
                joint_limit=sustained(two.spacing_min, two.joint, 0.8),
                largest_false_split=g[g.n_true == 1].split.max(),
            )
        )
    pd.DataFrame(limits).to_csv(out / "limits.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, layout="constrained")
    for ax, metric, title in zip(
        axes,
        ["timed", "joint"],
        ["Both peak times recovered", "Both times and heights recovered"],
    ):
        for part, color in [(0.2, "#007878"), (0.5, "#202c43"), (0.8, "#ad4a12")]:
            g = frame[(frame.second_share == part) & (frame.n_true == 2)]
            ax.plot(
                g.spacing_min,
                100 * g[metric],
                marker="o",
                ms=3,
                color=color,
                label=f"{1 - part:.0%} / {part:.0%}",
            )
        ax.axhline(80, lw=1, color="gray", linestyle="--")
        ax.set(title=title, xlabel="Component spacing (minutes)", ylim=(-3, 103))
    axes[0].set_ylabel("Successful reconstructions (%)")
    axes[1].legend(title="First / second pulse", frameon=False)
    fig.savefig(out / "peak_recovery.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/unequal_peaks"))
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("results/pitch_followup/guarded/calibration.csv"),
    )
    parser.add_argument("--seed", type=int, default=3071130)
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.calibration, args.out, args.seed)
