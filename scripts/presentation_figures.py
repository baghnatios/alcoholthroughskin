"""Additional evidence plots used in the final presentation."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from resolution.controlled import pulses
from resolution.phase_study.calibration_choice import responses
from resolution.phase_study.external_skyn import extract
from resolution.physics import skin
from resolution.study import Inverter, noise


def figures(root, canvas, note, read):
    ink, teal, orange, grey = "#142F44", "#007F79", "#BB4E25", "#637582"

    t = np.arange(0, 542, 2.0)
    blood = pulses(t, 90, 28, 0.055)
    kernel = skin(chamber=True).kernel(120, len(t))
    kernel /= kernel.sum()
    sampled = np.arange(0, len(t), 2)
    sigma = 0.0032
    rng = np.random.default_rng(301)
    wrist = np.convolve(blood, kernel)[: len(t)][sampled]
    wrist += sigma * noise(rng, (len(sampled), 1), 0.5)[:, 0]
    inverse = Inverter(t, sampled, [kernel], sigma, 0.5, 0)
    inferred = inverse.fit(wrist[None, :, None])[:, 0]
    settings = read("pitch_followup/guarded/shift_settings.csv").query(
        "factor == 1 and cadence == 4 and noise == 0.04"
    ).iloc[0]
    smoothed = gaussian_filter1d(wrist, settings.smooth / settings.cadence, mode="nearest")
    shifted = settings.scale * np.interp(t + settings.delay, t[sampled], smoothed, right=np.nan)

    fig, axes = stacked(canvas, "Recovering the blood curve from the same wrist samples")
    top, bottom = axes
    top.scatter(t[sampled] - 240, wrist, color=ink, s=15, label="Simulated wrist samples")
    top.set_ylabel("Wrist output¹")
    top.legend(loc="upper right", fontsize=11)
    for y, color, style, label in [
        (blood, ink, "-", "Known blood input"),
        (inferred, teal, "-", "Diffusion inverse"),
        (shifted, orange, "--", "Tuned shift"),
    ]:
        bottom.plot(t - 240, y, color=color, ls=style, label=label)
    bottom.set(xlim=(-125, 178), xlabel="Minutes from exposure midpoint",
               ylabel="Blood alcohol (g/dL)")
    bottom.legend(loc="upper right", fontsize=10)
    note(fig, "Generated example · four-minute samples · ¹Output divided by nominal steady gain.")
    yield ("16_matched_reconstruction", fig, "Simulated inverse versus tuned shift",
           "resolution.controlled, resolution.study and results/pitch_followup/guarded/shift_settings.csv")

    fitted = read("pitch_followup/human/heldout.csv").query("context == 'lab'")
    eligible = []
    for session, group in fitted.groupby("session"):
        group = group.sort_values("seconds")
        maximum = group.target.to_numpy().argmax()
        if len(group) < 10 or not 2 <= maximum < len(group) - 2:
            continue
        eligible.append(((group.inverse - group.target).abs().mean(), session, group))
    eligible.sort(key=lambda item: (item[0], item[1]))
    _, session, group = eligible[len(eligible) // 2]
    with np.load(root / "results/research/data/lab" / f"{session}.npz") as trace:
        wrist_time, wrist_values = trace["time"], trace["y"]
    start = group.seconds.iloc[0]
    fig, (top, bottom) = stacked(canvas, "A held-out lab visit with measured breath references")
    top.plot((wrist_time - start) / 60, wrist_values, color=ink, label="Measured wrist")
    top.set_ylabel("Wrist ethanol (µg/L)")
    top.legend(loc="upper right", fontsize=11)
    x = (group.seconds - start) / 60
    bottom.scatter(x, group.target, color=ink, s=27, zorder=5, label="Measured breath")
    bottom.plot(x, group.inverse, "o-", color=teal, ms=3, label="Diffusion estimate")
    bottom.plot(x, group["shift"], "o--", color=orange, ms=3, label="Shift estimate")
    bottom.set(xlim=(-8, x.max() + 10), xlabel="Minutes from first scored breath test",
               ylabel="Breath equivalent (g/dL)")
    bottom.legend(loc="best", fontsize=10)
    note(fig, "Dots are measured; lines link estimates at scored breath-test times.")
    yield ("17_human_visit", fig, "Real visit and matched point estimates",
           f"results/pitch_followup/human/heldout.csv and results/research/data/lab/{session}.npz")

    a = extract(root / "data/external/skyn_validation", 2, 0.5)
    times = a["time"] / 60
    bt, b = a["breath_time"] / 60, a["breath"]
    bt, b = bt[bt >= 0], b[bt >= 0]
    end = bt[np.flatnonzero(b[1:] == 0)[0] + 1]
    base = np.nanmedian(a["y"][(times >= -15) & (times <= 0)])
    x = np.arange(int(end) + 1)
    predicted = base + responses(bt, b, int(end))[1.0]
    for filename, title, cutoff in [
        ("18_minute_90_prefix", "What can we tell by minute 90?", 90),
        ("19_minute_90_reveal", "Later readings reveal a larger wrist rise", end),
    ]:
        fig, (ax,) = canvas(title)
        ax.axvspan(90, end, color="#F2F5F6")
        ax.axvline(90, color=orange, ls=":")
        present = (times >= 0) & (times <= cutoff)
        ax.plot(times[present], a["y"][present], color=ink, label="Measured wrist")
        ax.plot(x[x <= cutoff], predicted[x <= cutoff], color=teal, label="Shared prediction")
        ax.set(xlim=(0, end), ylim=(-3, 185), xticks=[0, 90, 180, 270],
               xlabel="Minutes since baseline", ylabel="Wrist ethanol (µg/L)")
        ax.legend(loc="upper left", fontsize=11)
        if cutoff == 90:
            ax.text(225, 100, "Later readings hidden", ha="center", color=grey)
        note(fig, "Measured breath drives the forward model; wrist observations score the prediction.")
        yield (filename, fig, "Matched-axis calibration example",
               "data/external/skyn_validation/session-2.jpg and resolution.phase_study.calibration_choice")

    subset = read("phase_study/mechanism_metrics.csv").query(
        "split == 'test' and initial == 'equilibrium' and cut == 90 and phase == 'all'"
    ).set_index("method")
    fig, (ax,) = canvas("Gain had the best average, with wide uncertainty")
    for row, model in enumerate(["exchange", "offset", "gain"]):
        record = subset.loc[model]
        change = record.delta_vs_population
        ax.errorbar(change, row, xerr=[[change - record.lower], [record.upper - change]],
                    fmt="o", color=teal, capsize=5, linewidth=2)
    ax.axvline(0, color=orange, ls="--", linewidth=1.3)
    ax.set(ylim=(-0.55, 2.55), yticks=range(3),
           yticklabels=["Air exchange", "Baseline", "Gain"],
           xlabel="Change in mean absolute wrist error (µg/L)")
    fig.subplots_adjust(left=0.19)
    note(fig, "Held-out visits · negative favors adjustment · intervals resample participants.")
    yield ("20_mechanism_intervals", fig, "Uncertainty of same-visit model adjustments",
           "results/phase_study/mechanism_metrics.csv")

    table = read("research/reference_cadence/summary.csv").query("n_true == 2")
    means = table.set_index(["context", "method"])["mean"]
    fig, (ax,) = canvas("Even the reference breath schedule can miss two true peaks")
    for i, context in enumerate(["field", "lab"]):
        for j, (method, color, label) in enumerate([
            ("measured_schedule", teal, "Actual breath-test times"),
            ("dense_in_window", orange, "Dense tests in the same window"),
        ]):
            y = i + (j - 0.5) * 0.26
            value = 100 * means.loc[context, method]
            ax.barh(y, value, height=0.22, color=color, label=label if i == 0 else None)
            ax.text(value + 1, y, f"{value:.1f}%", va="center", fontsize=12)
    ax.set(xlim=(0, 60), ylim=(-0.5, 1.6), yticks=[0, 1], yticklabels=["Field", "Lab"],
           xlabel="Generated cases with both peaks detected (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, fontsize=11)
    note(fig, "Known generated histories · human sampling schedules replayed at their actual times.")
    yield ("21_breath_reference_cadence", fig, "Limits of sparse human reference timing",
           "results/research/reference_cadence/summary.csv")

    table = read("pitch_followup/human/metrics.csv")
    cases = [("field", "positive", "Field, positive only"), ("field", "all", "Field"),
             ("lab", "all", "Lab")]
    fig, (ax,) = canvas("The inverse and time shift were close on people")
    for i, (context, sample, _) in enumerate(cases):
        rows = table[(table.context == context) & (table.subset == sample)].set_index("method")
        for j, (method, color, label) in enumerate([
            ("shift", "#A8B8BD", "Time shift"),
            ("inverse", teal, "Diffusion inverse"),
        ]):
            y = i + (j - 0.5) * 0.24
            val = 1000 * rows.loc[method, "mae"]
            ax.barh(y, val, height=0.19, color=color, label=label if i == 0 else None)
            ax.text(val + 0.42, y, f"{val:.1f}", va="center", fontsize=12)
    ax.set(xlim=(0, 31), ylim=(-0.5, 2.5), yticks=range(3),
           yticklabels=[label for _, _, label in cases], xlabel="Mean absolute error (mg/dL)")
    fig.subplots_adjust(left=0.23)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=11)
    note(fig, "Held-out breath readings · methods compared at the same reference times.")
    yield ("22_human_benchmark", fig, "Matched human reconstruction benchmark",
           "results/pitch_followup/human/metrics.csv")

    fig, (ax,) = canvas("Which change made later wrist predictions better?")
    methods = ["exchange", "offset", "gain", "population"]
    values = subset.loc[methods, "mae"].to_numpy()
    ax.barh(range(4), values, color=[grey, grey, teal, grey], height=0.53)
    for i, value in enumerate(values):
        ax.text(value + 0.34, i, f"{value:.1f}", va="center", fontsize=12)
    ax.set(xlim=(0, 27), yticks=range(4),
           yticklabels=["Air exchange", "Baseline", "Gain", "Shared response"],
           xlabel="Mean absolute error of later wrist predictions (µg/L)")
    fig.subplots_adjust(left=0.20)
    note(fig, "Same later measured breath forcing and scored wrist samples on all models.")
    yield ("23_mechanism_comparison", fig, "Later wrist error under parameter changes",
           "results/phase_study/mechanism_metrics.csv")


def stacked(canvas, title):
    """Use two aligned time-series panels beneath the figure title."""
    fig, (first,) = canvas(title)
    first.remove()
    axes = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=0.13, right=0.96, top=0.81, bottom=0.17, hspace=0.22)
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
    return fig, axes
