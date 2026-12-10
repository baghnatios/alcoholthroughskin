"""Render presentation figures from verified project outputs and two forward-model examples."""

from pathlib import Path
import argparse
import zipfile
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, ImageOps, ImageDraw
from scipy.signal import find_peaks

import presentation_figures

from alcohol_diffusion.experiments import triangular
from alcohol_diffusion.transport import bac_to_molar
from resolution.controlled import pulses
from resolution.physics import skin
from resolution.study import Inverter, noise
from resolution.phase_study import frozen_replication as wang
from resolution.phase_study.calibration_choice import responses
from resolution.phase_study.external_skyn import extract

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED = ROOT / "results"
REPORT_FIGURES = (
    "01b_transport_model", "02_depth_time", "10_solver_convergence",
    "16_matched_reconstruction", "04_inverse_vs_shift", "05_unequal_peaks",
    "13_ambiguity",
)
INK = "#142F44"
TEAL = "#007F79"
RUST = "#BB4E25"
BLUE = "#4269A8"
GREY = "#637582"
LIGHT = "#E0E7E9"
COLORS = [INK, TEAL, RUST, BLUE]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 17,
        "axes.titleweight": "bold",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.edgecolor": LIGHT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.8,
        "legend.frameon": False,
        "legend.fontsize": 13,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    }
)


def canvas(title, n=1):
    fig, ax = plt.subplots(1, n, figsize=(12.8, 7.2), squeeze=False)
    fig.subplots_adjust(left=0.105, right=0.96, top=0.77, bottom=0.20, wspace=0.34)
    fig.text(0.055, 0.925, title, fontsize=25, weight="bold", va="top")
    for a in ax.flat:
        a.grid(axis="y", color=LIGHT, linewidth=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=3)
    return fig, ax.ravel()


def note(f, s):
    f.text(0.055, 0.045, s, fontsize=11.3, color=GREY, va="bottom")


def key(f, ax, ncol=3):
    h, l = ax.get_legend_handles_labels()
    f.legend(
        h,
        l,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.862),
        ncol=ncol,
        columnspacing=1.8,
    )


def figures(results=ARCHIVED, *, report_only=False):
    def result(path):
        path = results / path
        if report_only and not path.exists():
            # The full catalog is visited even when only report figures are saved.
            return ARCHIVED / path.relative_to(results)
        return path

    def read(path):
        return pd.read_csv(result(path))

    t = np.arange(0, 542, 2.0)
    k = skin(1.0, cells=40, chamber=True).kernel(120, len(t))
    b = pulses(t, 60, 28, 0.055)
    y = np.convolve(b, k)[: len(t)]
    f, (a,) = canvas("Two blood peaks can produce one wrist peak")
    for v, c, l in [(b, INK, "Blood input"), (y, TEAL, "Wrist chamber")]:
        a.plot(t - 240, v / v.max(), color=c, label=l)
        idx = find_peaks(v)[0]
        a.scatter(t[idx] - 240, v[idx] / v.max(), s=52, color=c, zorder=3)
    a.set(
        xlim=(-115, 230),
        ylim=(-0.02, 1.13),
        xlabel="Time from midpoint of exposure (min)",
        ylabel="Fraction of each signal’s maximum",
    )
    key(f, a)
    note(
        f,
        "Layered diffusion simulation   ·   Equal input pulses, 60 min apart   ·   Dots mark local maxima.",
    )
    yield (
        "01_blood_to_wrist",
        f,
        "Opening example",
        "Numerically simulated nominal chamber response; controlled.pulses and physics.skin.",
    )

    z = np.load(result("forward/forward.npz"))
    if report_only:
        f, (time_axis, depth_axis) = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
        hours = z["time"] / 3600
        depth = z["depth_m"] * 1e6
        concentration = z["concentration"]
        time_axis.plot(hours, bac_to_molar(triangular(z["time"])), "--", label="Blood input")
        time_axis.plot(hours, concentration[:, -1], label="Outer skin cell")
        time_axis.axvline(5.5, color="0.65", lw=1)
        time_axis.set(xlim=(0, 8), xlabel="Hours since exposure began",
                      ylabel="Ethanol (mol/m³)", title="Blood and outer skin over time")
        time_axis.legend(fontsize=8)
        for hour, style in [(1, "-"), (2, "--"), (5.5, "-.")]:
            sample = np.abs(hours - hour).argmin()
            depth_axis.plot(depth, concentration[sample], style, label=f"{hour:g} h")
        depth_axis.axvline(200, color="0.65", ls=":", lw=1)
        depth_axis.set(xlim=(185, 215), xlabel="Depth from blood boundary (µm)",
                       ylabel="Tissue ethanol (mol/m³)", title="Profiles near the skin surface")
        depth_axis.legend(fontsize=8)
        yield "02_depth_time", f, "Transport through skin", "results/forward/forward.npz"
    else:
        f, (a,) = canvas("Ethanol reaches the outer skin later")
        f.subplots_adjust(top=0.82, left=0.13, right=0.92)
        im = a.pcolormesh(
            z["time"] / 3600,
            z["depth_m"] * 1e6,
            z["concentration"].T,
            cmap="magma",
            shading="auto",
            rasterized=True,
        )
        a.axhline(200, color="white", lw=1, ls="--")
        a.set(
            xlabel="Time since exposure began (h)",
            ylabel="Depth from blood boundary (µm)",
            xlim=(0, 10),
            ylim=(0, 215),
            yticks=[0, 50, 100, 150, 200],
        )
        a.text(
            9.8, 207, "Stratum corneum", color="white", fontsize=11, ha="right", va="center"
        )
        a.text(9.8, 175, "Epidermis", color="white", fontsize=13, ha="right")
        cb = f.colorbar(im, ax=a, pad=0.035)
        cb.set_label("Tissue ethanol (mol/m³)")
        note(
            f,
            "Simulated single exposure   ·   The dashed line marks the tissue interface at 200 µm.",
        )
        yield "02_depth_time", f, "Transport through skin", "results/forward/forward.npz"

    f, axes = canvas("Working backward from a noisy wrist trace", 2)
    b = pulses(t, 90, 28, 0.055)
    kn = skin(chamber=True).kernel(120, len(t))
    obs = np.arange(0, len(t), 2)
    clean = np.convolve(b, k / kn.sum())[: len(t)]
    noisy = (
        clean[obs]
        + 0.0032 * noise(np.random.default_rng(301), (len(obs), 1), 0.5)[:, 0]
    )
    inv = Inverter(t, obs, [kn / kn.sum()], 0.0032, 0.5, 0)
    estimated = inv.fit(noisy[None, :, None])[:, 0]
    a, h = axes
    a.plot(t - 240, clean, label="Clean response", color=TEAL)
    a.scatter(
        t[obs] - 240,
        noisy,
        s=14,
        color=GREY,
        label="4-min samples",
        alpha=0.78,
        zorder=3,
    )
    h.plot(t - 240, b, color=INK, label="True blood input")
    h.plot(t - 240, estimated, "--", color=RUST, label="Reconstructed")
    for ax, title, lb in [
        (a, "Wrist measurement", "Chamber output¹ (g/dL equiv.)"),
        (h, "Blood reconstruction", "Blood concentration (g/dL)"),
    ]:
        ax.set(
            title=title, xlim=(-115, 190), xlabel="Time from midpoint (min)", ylabel=lb
        )
        ax.legend(loc="upper right", fontsize=11)
    note(
        f,
        "Example simulation, 90-min spacing   ·   ¹Chamber output divided by the nominal steady-state gain.",
    )
    yield (
        "03_inverse_example",
        f,
        "How reconstruction works",
        "Deterministic example using the guarded experiment settings, noise seed 301.",
    )

    f, (a,) = canvas("The inverse resolves closer peaks than a time shift")
    df = read("pitch_followup/guarded/curves.csv").query(
        "factor==1 and cadence==4 and noise==.04 and n_true==2"
    )
    for m, c, l, ls in [
        ("inverse", TEAL, "Diffusion inverse", "-"),
        ("tuned_shift", RUST, "Tuned shift + smoothing", "--"),
        ("shift_scale", GREY, "Fixed shift", "-."),
    ]:
        g = df[df.method == m]
        a.plot(g.spacing, 100 * g.recovery, ls, color=c, marker="o", ms=5, label=l)
    a.axhline(80, ls=":", color=INK, lw=1.4)
    a.text(138, 82, "80% target", ha="right", fontsize=12)
    a.set(
        xlabel="Input component spacing (min)",
        ylabel="Both peak times recovered (%)",
        ylim=(-3, 104),
        xlim=(40, 143),
    )
    key(f, a)
    note(
        f,
        "320 trials per spacing   ·   Nominal skin, 4-min sampling, higher noise   ·   Both peak times must fall within ±20 min.",
    )
    yield (
        "04_inverse_vs_shift",
        f,
        "Resolution experiment",
        "results/pitch_followup/guarded/curves.csv",
    )

    f, (a,) = canvas("A smaller second peak is harder to size")
    f.subplots_adjust(left=0.205, right=0.86)
    d = read("unequal_peaks/limits.csv").sort_values("second_share", ascending=False)
    d2 = read("unequal_peaks/confirmation/limits.csv").sort_values(
        "second_share", ascending=False
    )
    for j, ((_, row), (_, rep)) in enumerate(zip(d.iterrows(), d2.iterrows())):
        a.plot(
            row.timing_limit,
            j + 0.13,
            "o",
            ms=10,
            color=TEAL,
            label="Times" if j == 0 else "",
        )
        if np.isfinite(row.joint_limit):
            a.plot([row.joint_limit, rep.joint_limit], [j - 0.13] * 2, color=RUST, lw=3)
            a.plot(
                [row.joint_limit, rep.joint_limit],
                [j - 0.13] * 2,
                "D",
                ms=7,
                color=RUST,
                label="Times + heights" if j == 0 else "",
            )
        else:
            a.annotate(
                "Beyond 140",
                xy=(140, j - 0.13),
                xytext=(108, j - 0.13),
                va="center",
                fontsize=12,
                color=RUST,
                arrowprops={"arrowstyle": "->", "color": RUST},
            )
    a.set(
        yticks=range(5),
        yticklabels=["20 / 80", "33 / 67", "50 / 50", "67 / 33", "80 / 20"],
        ylabel="First / second exposure share (%)",
        xlabel="Spacing for sustained 80% recovery (min)",
        xlim=(62, 146),
        ylim=(4.55, -0.55),
        xticks=[70, 80, 90, 100, 110, 120, 130, 140],
    )
    key(f, a)
    note(
        f,
        "Fixed total exposure   ·   Two noise draws of 320 trials   ·   Linked diamonds show where the draws differed. Height tolerance ±0.01 g/dL.",
    )
    yield (
        "05_unequal_peaks",
        f,
        "Unequal exposures and height recovery",
        "results/unequal_peaks/{limits.csv,confirmation/limits.csv}",
    )

    f, (a,) = canvas("Skin transport and noise move the resolution limit")
    f.subplots_adjust(left=0.26, right=0.89, top=0.76)
    d = read("pitch_followup/guarded/limits.csv").query(
        "method=='inverse' and metric=='timed'"
    )
    mat = d.pivot(
        index="factor", columns=["noise", "cadence"], values="limit_min"
    ).sort_index(axis=1)
    im = a.imshow(mat, cmap="Blues", vmin=40, vmax=99, aspect="auto")
    a.grid(False)
    a.set(
        yticks=range(3),
        yticklabels=[f"{v:g}× nominal" for v in mat.index],
        ylabel="Outer-layer diffusivity",
        xticks=range(4),
        xticklabels=["4 min", "12 min", "4 min", "12 min"],
        xlabel="Wrist sampling interval",
    )
    a.text(
        0.25, 1.045, "Lower noise", transform=a.transAxes, ha="center", weight="bold"
    )
    a.text(
        0.75, 1.045, "Higher noise", transform=a.transAxes, ha="center", weight="bold"
    )
    a.axvline(1.5, color="white", lw=4)
    for (r, c), v in np.ndenumerate(mat.to_numpy()):
        a.text(
            c,
            r,
            f"{v:.0f} min",
            ha="center",
            va="center",
            fontsize=19,
            weight="bold",
            color="white" if v >= 75 else INK,
        )
    note(
        f,
        "First tested spacing sustaining 80% timing recovery   ·   Equal pulses   ·   Noise SD was 0.001 or 0.0032 g/dL equivalent.",
    )
    yield (
        "06_resolution_conditions",
        f,
        "Sensitivity of peak resolution",
        "results/pitch_followup/guarded/limits.csv",
    )

    f, (a,) = canvas("The inverse and time shift had similar errors on human data")
    d = read("pitch_followup/human/metrics.csv").query("subset=='all'")
    for j, (m, c, l) in enumerate(
        [
            ("inverse", TEAL, "Diffusion inverse"),
            ("shift", INK, "Time shift"),
            ("zero", GREY, "Always predict zero"),
        ]
    ):
        vals = d[d.method == m].set_index("context").loc[["lab", "field"], "mae"].values
        a.barh(np.arange(2) + (j - 1) * 0.23, vals, height=0.18, color=c, label=l)
        for k, v in enumerate(vals):
            a.text(
                v + 0.00055, k + (j - 1) * 0.23, f"{v:.4f}", va="center", fontsize=12
            )
    a.set(
        yticks=[0, 1],
        yticklabels=["Laboratory\n15 people", "Field\n17 people"],
        ylim=(1.46, -0.48),
        xlim=(0, 0.045),
        xlabel="Mean absolute breath-estimation error (g/dL)",
    )
    f.subplots_adjust(left=0.18)
    key(f, a)
    note(
        f,
        "Held-out Fairbairn participants   ·   238 lab and 285 field readings   ·   240 field readings were zero.",
    )
    yield (
        "07_human_inverse",
        f,
        "Human benchmark",
        "results/pitch_followup/human/metrics.csv",
    )

    f, axes = canvas("The frozen rule kept the shared response in all three people", 3)
    f.subplots_adjust(left=0.085, right=0.975, wspace=0.19)
    image = np.asarray(
        Image.open(ROOT / "data/external/wang2021/figure2.png").convert("L")
    )
    for i, a in enumerate(axes):
        t, w, bt, b = wang.extract(image, i)
        base = np.nanmedian(w[t <= 0])
        m = t >= 0
        ref = responses(bt, b, int(t[-1]))[1.0] + base
        a.axvspan(-15, 90, color="#EFF3F4")
        a.axvline(90, color=GREY, ls=":", lw=1.5)
        a.plot(t[m], ref, color=TEAL, label="Shared prediction")
        a.scatter(t, w, s=9, color=INK, alpha=0.75, label="Digitized wrist")
        a.set(
            title=f"Volunteer {i + 1}",
            xlabel="Time (min)",
            xlim=(-15, 175),
            ylim=(-5, 38),
            xticks=[0, 45, 90, 135],
        )
    axes[0].set_ylabel("Wrist ethanol (µg/L)")
    key(f, axes[0])
    note(
        f,
        "Wang et al. (2021), Fig. 2   ·   Shading marks calibration through minute 90. Later predictions use measured breath as input.",
    )
    yield (
        "08_external_replay",
        f,
        "Independent human replay",
        "Wang et al., doi:10.1016/j.alcohol.2021.01.007, Fig. 2; frozen_replication.extract and calibration_choice.responses.",
    )

    f, (a,) = canvas("Outer-layer thickness and diffusivity shift the wrist peak")
    d = read("sensitivity/sensitivity.csv").query("boundary=='chamber'")
    for m, c, l, ls in [
        ("L_s", RUST, "Layer thickness", "-"),
        ("D_s", TEAL, "Layer diffusivity", "--"),
        ("Q_g", INK, "Chamber flow", "-."),
    ]:
        g = d[d.parameter == m]
        a.plot(g.factor, g.peak_lag_min, ls, color=c, marker="o", label=l)
    a.set(
        xlabel="Parameter multiplier relative to nominal",
        ylabel="Wrist peak lag behind blood (min)",
        xticks=[0.5, 0.75, 1, 1.25, 1.5, 2],
    )
    key(f, a)
    note(
        f,
        "One parameter varied at a time   ·   Same imposed blood profile for all simulations.",
    )
    yield (
        "09_parameter_sensitivity",
        f,
        "Backup · parameter sensitivity",
        "results/sensitivity/sensitivity.csv",
    )

    f, axes = canvas("The numerical solution converges with refinement", 2)
    d = read("verification/convergence.csv")
    for a, g, x, title, xlabel in [
        (
            axes[0],
            d.query("ne==40 and dt==10"),
            "ns",
            "Spatial refinement",
            "Outer-layer cells",
        ),
        (
            axes[1],
            d.query("ne==40 and ns==40"),
            "dt",
            "Time refinement",
            "Time step (s)",
        ),
    ]:
        g = g.drop_duplicates(x).sort_values(x)
        a.plot(g[x], g.relative_l2 * 100, "o-", color=TEAL)
        a.set(yscale="log", xlabel=xlabel, title=title, xticks=g[x])
    axes[0].set_ylabel("Relative waveform error (%)")
    axes[1].set_ylabel("Relative waveform error (%)")
    note(
        f,
        "Reference solution uses 80 cells per layer and 10-s steps   ·   Errors compare chamber waveforms.",
    )
    yield (
        "10_solver_convergence",
        f,
        "Backup · verification",
        "results/verification/convergence.csv",
    )

    f, axes = canvas("An early delay can coexist with a strong later rise", 2)
    for i, a in enumerate(axes, 1):
        e = extract(ROOT / "data/external/skyn_validation", i, 0.5)
        t = e["time"] / 60
        bt = e["breath_time"] / 60
        b = e["breath"]
        keep = bt >= 0
        bt, b = bt[keep], b[keep]
        end = bt[np.where(b[1:] == 0)[0][0] + 1]
        keep = (t >= 0) & (t <= end)
        base = np.nanmedian(e["y"][(t >= -15) & (t <= 0)])
        x = responses(bt, b, int(end))[1.0]
        a.axvspan(0, 90, color="#EFF3F4")
        a.axvline(90, color=GREY, lw=1.5, ls=":")
        a.plot(t[keep], e["y"][keep], color=INK, lw=2, label="Digitized wrist")
        a.plot(t[keep], base + x, color=TEAL, label="Shared prediction")
        a.set(
            title=f"Monitored tester {i}",
            xlabel="Time since baseline (min)",
            xlim=(0, end),
            ylim=(-5, 185),
        )
    axes[0].set_ylabel("Wrist ethanol (µg/L)")
    key(f, axes[0])
    note(
        f,
        "BACtrack manufacturer validation charts   ·   Shading marks the first 90 min. These two cases informed rule development.",
    )
    yield (
        "11_slow_rise",
        f,
        "Backup · calibration",
        "results/external_skyn; BACtrack validation charts, https://skyn.bactrack.com/pages/validation-data",
    )

    f, (a,) = canvas("Waiting until minute 90 changed which adjustments helped")
    df = read("calibration_choice/matched_decisions.csv").query("split=='test'")
    for _, r in df.iterrows():
        a.plot(
            [0, 1],
            [r.matched_delta_60, r.matched_delta_90],
            color=INK,
            lw=1.8,
            alpha=0.72,
        )
        a.scatter(
            [0, 1],
            [r.matched_delta_60, r.matched_delta_90],
            c=[RUST, TEAL],
            zorder=3,
            s=60,
        )
    a.axhline(0, color=GREY, ls="--", lw=1.5)
    a.set(
        xticks=[0, 1],
        xticklabels=["Decide at 60 min", "Decide at 90 min"],
        xlim=(-0.25, 1.25),
        ylabel="Error change vs. shared (µg/L)",
    )
    note(
        f,
        "Five matched held-out visits   ·   Each line is one person, scored on the same minutes after 90. Below zero favors adjustment.",
    )
    yield (
        "12_calibration_time",
        f,
        "Backup · matched decisions",
        "results/calibration_choice/matched_decisions.csv",
    )

    f, axes = canvas("Different blood histories fit the same wrist observations", 2)
    z = np.load(result("research/ambiguity/bare_75.npz"))
    tt = z["t"][::3]
    G = z["G"]
    yy = z["observed_whitened_units"]
    for k, c, l in [
        ("min_area_source", TEAL, "Minimum exposure"),
        ("max_area_source", RUST, "Maximum exposure"),
    ]:
        axes[0].plot(z["knots"], z[k], color=c, label=l)
        axes[1].plot(tt, G @ z[k], color=c)
    axes[1].scatter(tt, yy, color=GREY, s=10, zorder=3, label="Observed")
    axes[1].legend(loc="upper right", fontsize=11)
    axes[0].set(title="Admissible blood histories", ylabel="Blood concentration (g/dL)")
    axes[1].set(title="Predicted wrist measurements", ylabel="Signal / noise SD")
    for a in axes:
        a.set(xlim=(120, 450), xlabel="Time (min)")
    key(f, axes[0])
    note(
        f,
        "Simulated single sensor   ·   Bounds use a finite source grid, slope and amplitude limits, and a simultaneous noise band.",
    )
    yield (
        "13_ambiguity",
        f,
        "Backup · non-uniqueness",
        "results/research/ambiguity/bare_75.npz",
    )

    f, (a,) = canvas("A single breath reading helped more in the field")
    d = read("pitch_followup/anchor/metrics.csv")
    for j, (m, l, c) in enumerate(
        [
            ("inverse", "Wrist inverse", INK),
            ("inverse_anchored", "Inverse + one breath", TEAL),
            ("anchor_breath", "Carry breath forward", RUST),
            ("zero", "Always zero", GREY),
        ]
    ):
        vals = d[d.model == m].set_index("context").loc[["lab", "field"], "mae"]
        a.barh(np.arange(2) + (j - 1.5) * 0.18, vals, height=0.14, color=c, label=l)
    a.set(
        yticks=[0, 1],
        yticklabels=["Laboratory\n11 people", "Field\n15 people"],
        ylim=(1.45, -0.5),
        xlabel="Later breath-estimation error (g/dL)",
    )
    f.subplots_adjust(left=0.18)
    key(f, a, 4)
    note(
        f,
        "First eligible breath reading used for calibration   ·   Later observations scored after the 90-min lookahead.",
    )
    yield (
        "14_extra_breath",
        f,
        "Backup · additional measurement",
        "results/pitch_followup/anchor/metrics.csv",
    )

    f, (a,) = canvas("The benefit of a second sensor depends on reattachment")
    d = (
        read("pitch_followup/reattached/paired_controls.csv")
        .query("control=='identical'")
        .reset_index(drop=True)
    )
    xx = np.arange(len(d))
    v = d.mae_delta.to_numpy() * 1000
    a.errorbar(
        xx,
        v,
        yerr=[v - d.lower.to_numpy() * 1000, d.upper.to_numpy() * 1000 - v],
        fmt="o",
        color=TEAL,
        capsize=5,
        ms=9,
    )
    a.axhline(0, color=GREY, ls="--", lw=1.4)
    a.set(
        xticks=xx,
        xticklabels=[f"{r.site_sd:g} / {r.gain_sd:g}" for r in d.itertuples()],
        xlabel="Site / gain variability (log-scale SD)",
        ylabel="Change in blood-estimation MAE (mg/dL)",
    )
    note(
        f,
        "Simulated complementary pair vs. identical pair after reattachment   ·   Below zero favors complementary sensors. Bars show bootstrap intervals.",
    )
    yield (
        "15_reattachment",
        f,
        "Backup · two-sensor design",
        "results/pitch_followup/reattached/paired_controls.csv",
    )

    from matplotlib.patches import Rectangle

    f, (a,) = canvas("The model carries ethanol from blood to the wrist chamber")
    a.set_axis_off()
    a.set(xlim=(0, 12), ylim=(0, 4))
    f.subplots_adjust(left=0.055, right=0.95, top=0.81, bottom=0.17)
    for x, w, fill, lab, detail in [
        (0, 2.1, "#F9E3D7", "Blood", "Prescribed input"),
        (2.1, 4.1, "#CFEAE4", "Epidermis", "200 µm"),
        (6.2, 2.45, "#98C9BE", "Stratum corneum", "15 µm"),
        (8.65, 3.15, "#DCE6F3", "Sensor chamber", "Accumulation + outflow"),
    ]:
        a.add_patch(Rectangle((x, 1.12), w, 1.9, fc=fill, ec="white", lw=2))
        a.text(x + w / 2, 2.32, lab, ha="center", weight="bold", fontsize=16)
        a.text(x + w / 2, 1.74, detail, ha="center", fontsize=13)
    a.annotate(
        "",
        xy=(8.65, 0.72),
        xytext=(2.1, 0.72),
        arrowprops={"arrowstyle": "->", "lw": 2, "color": INK},
    )
    a.text(5.3, 0.38, "Diffusion along tissue depth", ha="center")
    note(
        f,
        "Nominal geometry, schematic widths   ·   Flux is conserved across tissue interfaces. Chamber concentration gives the modeled wrist signal.",
    )
    yield (
        "01b_transport_model",
        f,
        "Model schematic",
        "Nominal layer thicknesses from alcohol_diffusion.transport.Parameters.",
    )

    f, (a,) = canvas("Unequal peaks need more time between exposures")
    d = read("unequal_peaks/limits.csv").sort_values("second_share")
    d2 = read("unequal_peaks/confirmation/limits.csv").sort_values("second_share")
    np.testing.assert_allclose(d.timing_limit, d2.timing_limit)
    values = d.timing_limit.iloc[[2, 1, 0]].to_numpy()
    np.testing.assert_allclose(values[1:], d.timing_limit.iloc[[3, 4]])
    labels = ["Equal peaks", "2:1 amplitude ratio", "4:1 amplitude ratio"]
    a.barh(range(3), values, height=0.48, color=[INK, TEAL, RUST])
    for j, v in enumerate(values):
        a.text(v + 1.5, j, f"{v:.0f} min", weight="bold", va="center", fontsize=18)
    a.set(
        yticks=range(3),
        yticklabels=labels,
        ylim=(2.55, -0.55),
        xlim=(0, 105),
        xlabel="Minimum tested spacing for sustained 80% timing recovery (min)",
    )
    f.subplots_adjust(left=0.23, top=0.81)
    note(
        f,
        "Same total exposure, nominal skin, 4-min sampling   ·   Both orders tested. Two independent noise draws gave the same limits.",
    )
    yield (
        "04b_spacing_threshold",
        f,
        "Headline resolution limit",
        "results/unequal_peaks/limits.csv and confirmation/limits.csv",
    )

    f, axes = canvas("Breath can return to zero while the wrist is still elevated", 2)
    d = read("external_skyn/digitized_traces.csv").query("panel==2")
    a, h = axes
    g = d.dropna(subset=["breath_marker"])
    zero = g.loc[
        (g.minute > g.loc[g.breath_marker.idxmax(), "minute"]) & (g.breath_marker == 0),
        "minute",
    ].min()
    a.plot(g.minute / 60, g.breath_marker, "o-", color=INK, ms=4)
    h.plot(d.minute / 60, d.tac_curve_ug_L, color=TEAL)
    for ax in axes:
        ax.axvline(zero / 60, color=RUST, ls="--", lw=2)
        ax.set(xlabel="Time since baseline (h)", xlim=(-0.25, 11.4))
    a.set(title="Measured breath", ylabel="Breath alcohol (g/210 L)")
    h.set(title="Digitized wrist trace", ylabel="Wrist ethanol (µg/L)")
    note(
        f,
        "Same monitored tester (BACtrack chart 2)   ·   Dashed line marks the first measured breath zero after the peak.",
    )
    yield (
        "07b_human_washout",
        f,
        "Paired human measurements",
        "results/external_skyn/digitized_traces.csv; BACtrack validation chart 2.",
    )

    yield from presentation_figures.figures(ROOT, canvas, note, read, result)


def render(out, results=ARCHIVED, *, report_only=False):
    if report_only:
        for name in (
            "forward/forward.npz", "verification/convergence.csv",
            "pitch_followup/guarded/curves.csv", "pitch_followup/guarded/shift_settings.csv",
            "unequal_peaks/limits.csv", "unequal_peaks/confirmation/limits.csv",
            "research/ambiguity/bare_75.npz",
        ):
            if not (results / name).is_file():
                raise FileNotFoundError(results / name)
    out.mkdir(exist_ok=True, parents=True)
    # Write every format from one Figure object so axes and labels agree.
    catalog = []
    for name, fig, topic, source in figures(results, report_only=report_only):
        if report_only and name not in REPORT_FIGURES:
            plt.close(fig)
            continue
        for ext in ["png", "svg", "pdf"]:
            folder = out / ext
            folder.mkdir(exist_ok=True)
            fig.savefig(
                folder / f"{name}.{ext}",
                dpi=200 if ext == "png" else 160,
                facecolor="white",
            )
        catalog.append((name, fig, topic, source))
        plt.close(fig)
    catalog.sort(key=lambda item: REPORT_FIGURES.index(item[0]) if report_only else item[0])
    with PdfPages(out / "Figure book.pdf") as book:
        for _, fig, _, _ in catalog:
            book.savefig(fig, dpi=160)
    thumbs = Image.new("RGB", (4 * 384, ((len(catalog) + 3) // 4) * 234), "#DCE3E6")
    for i, (name, _, _, _) in enumerate(catalog):
        with Image.open(out / "png" / f"{name}.png") as im:
            thumbs.paste(
                ImageOps.contain(im.convert("RGB"), (374, 211)),
                (i % 4 * 384 + 5, i // 4 * 234 + 3),
            )
        ImageDraw.Draw(thumbs).text(
            (i % 4 * 384 + 7, i // 4 * 234 + 214), name, fill=INK
        )
    thumbs.save(out / "Overview.png")
    (out / "Figure sources.md").write_text(
        "# Figure sources\n\nPNG files are 2560 × 1440. SVG and PDF versions retain vector text and curves. The depth–time field is rasterized inside the vector exports.\n\n"
        + "\n".join(
            f"- **{name}** — {topic}. {source}" for name, _, topic, source in catalog
        )
        + "\n"
    )
    with zipfile.ZipFile(out / "BME307 Figures.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for ext in ["png", "svg", "pdf"]:
            for name, *_ in catalog:
                path = out / ext / f"{name}.{ext}"
                z.write(path, path.relative_to(out))
        for name in ["Figure book.pdf", "Figure sources.md", "Overview.png"]:
            z.write(out / name, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "figures")
    parser.add_argument("--results", type=Path, default=ARCHIVED)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    render(args.out, args.results, report_only=args.report_only)
