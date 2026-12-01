"""External figure-level check on the two monitored BACtrack Skyn validation sessions."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

from resolution.phase_study.baseline_recovery import assess
from resolution.phase_study.endpoints import landmarks
from resolution.phase_study.mechanisms import EXCHANGES, feature, fit_mechanisms

# First and first terminal zero marker x coordinates, y pixel of TAC zero,
# TAC-axis labelled point (pixel, concentration), right-axis 0.10 pixel.
# Values transcribed from the numeric labels printed immediately above blue markers.
PANELS = {
    1: (
        112.5,
        860.5,
        632.0,
        47.0,
        200.0,
        74.0,
        630,
        [
            0,
            0,
            0.031,
            0.065,
            0.091,
            0.085,
            0.078,
            0.071,
            0.067,
            0.062,
            0.062,
            0.054,
            0.050,
            0.045,
            0.038,
            0.033,
            0.034,
            0.026,
            0.024,
            0.020,
            0.018,
            0.015,
            0.011,
            0.007,
            0.007,
            0,
        ],
        "07170534c9c16896d01e06ff53eea08dfbdbda5eda9142c8a285b2645aa8f527",
    ),
    2: (
        112.5,
        769.0,
        630.0,
        58.0,
        140.0,
        17.0,
        690,
        [
            0,
            0,
            0.023,
            0.067,
            0.087,
            0.087,
            0.078,
            0.073,
            0.066,
            0.065,
            0.063,
            0.053,
            0.051,
            0.046,
            0.043,
            0.037,
            0.032,
            0.027,
            0.023,
            0.020,
            0.014,
            0.011,
            0.008,
            0.005,
            0,
        ],
        "156678231812d08479ff335c2483e62a04f3689ba6c3107d438e4dde5b63aa24",
    ),
}
# The original training-only slope and training-group median 25% onset shift.
SHARED_GAIN = 777.4135768814592
ONSET_SHIFT = 39.625


def extract(folder, panel, quantile):
    x0, xzero, y0, ycal, cal, y10, last, labels, digest = PANELS[panel]
    path = folder / f"session-{panel}.jpg"
    if not path.exists():
        url = f"https://skyn.bactrack.com/cdn/shop/files/validation-dataset-{panel}.jpg"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != digest:
            raise ValueError("Source changed; recalibrate figure coordinates")
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected chart checksum")
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=int)
    red, green, blue = rgb.transpose(2, 0, 1)
    pixels = (red - green > 45) & (red - blue > 45)
    pixels[:65, 1300:] = False  # exclude the legend
    pixels[int(y0) + 1 :] = False
    scale = (xzero - x0) / (15 * (len(labels) - 1))
    minutes = np.arange(last + 1)
    y = []
    for minute in minutes:
        left = int(np.ceil(x0 + (minute - 0.5) * scale))
        right = int(np.ceil(x0 + (minute + 0.5) * scale))
        ys = np.where(pixels[:, left:right])[0]
        y.append(
            (y0 - np.quantile(ys, quantile)) * cal / (y0 - ycal) if len(ys) else np.nan
        )
    # Only regular 15-minute markers. Discard the last off-cadence endpoint.
    b = np.zeros(last // 15 + 1)
    b[: len(labels)] = labels
    blue_line = (blue - red > 35) & (blue - green > 35)
    for i, value in enumerate(b):
        xp = round(x0 + i * 15 * scale)
        yp = round(y0 - value * (y0 - y10) / 0.10)
        if not blue_line[yp - 3 : yp + 4, xp - 3 : xp + 4].any():
            raise ValueError(
                f"Breath marker disagrees with transcription: {panel}, {i}"
            )
    return dict(
        id=f"monitored_{panel}",
        pid=str(panel),
        source="manufacturer_figure",
        split="external",
        gap=15,
        time=(minutes - 15) * 60,
        y=np.array(y),
        breath_time=(np.arange(len(b)) * 15 - 15) * 60,
        breath=b,
    )


def run(root):
    folder = root / "data/external/skyn_validation"
    folder.mkdir(exist_ok=True, parents=True)
    out = root / "results/external_skyn"
    out.mkdir(exist_ok=True, parents=True)
    endpoints = []
    errors = []
    traces = []
    for panel in PANELS:
        for quantile in (0.25, 0.5, 0.75):
            e = extract(folder, panel, quantile)
            # Same origin as S4: last measured zero before rise. The preceding
            # measured zero brackets our baseline interval.
            bt = e["breath_time"][1:]
            b = e["breath"][1:]
            stop = np.flatnonzero(b[1:] == 0)[0] + 1
            terminal = bt[stop] / 60
            core = dict(e, breath_time=bt[: stop + 1], breath=b[: stop + 1])
            for tail in ("120min", "all_observed"):
                keep = (
                    e["time"] <= bt[stop] + 7200
                    if tail == "120min"
                    else np.ones(len(e["time"]), bool)
                )
                row = assess(dict(core, time=e["time"][keep], y=e["y"][keep]))
                endpoints.append(
                    dict(
                        row,
                        trace_quantile=quantile,
                        tail=tail,
                        frozen_lag_interval_error=max(
                            0,
                            row["onset_25_lo"] - ONSET_SHIFT,
                            ONSET_SHIFT - row["onset_25_hi"],
                        ),
                    )
                )
            if quantile == 0.5:
                ref = dict(zip(e["breath_time"] / 60, e["breath"]))
                traces.extend(
                    dict(
                        panel=panel,
                        minute=m,
                        tac_curve_ug_L=v,
                        breath_marker=ref.get(m, np.nan),
                    )
                    for m, v in zip(e["time"] / 60, e["y"])
                )
            for timing in ("linear", "early_change", "late_change"):
                times = bt
                vals = b
                if timing != "linear":
                    times = np.sort(np.r_[bt, (bt[1:] + bt[:-1]) / 2])
                    vals = np.empty(len(times))
                    vals[::2] = b
                    vals[1::2] = b[1:] if timing == "early_change" else b[:-1]
                t, y, X, _, _ = feature(
                    dict(e, breath_time=times, breath=vals),
                    "empty",
                    (1 / 64, 1 / 32, 1 / 16, *EXCHANGES, 16.0, 32.0, 64.0),
                )
                original = {q: X[q] for q in EXCHANGES}
                for cut in (60, 90):
                    early = (t <= cut) & np.isfinite(y)
                    params = fit_mechanisms(
                        original, y, early, SHARED_GAIN, row["baseline"]
                    )
                    wide = fit_mechanisms(X, y, early, SHARED_GAIN, row["baseline"])
                    for phase, mask in [
                        ("to_first_zero", (t > cut) & (t <= terminal)),
                        ("zero_bracketed_tail", t > terminal),
                    ]:
                        mask &= np.isfinite(y)
                        reference = SHARED_GAIN * X[1.0] + row["baseline"]
                        reference_mae = np.mean(abs(reference[mask] - y[mask]))
                        for name, (gain, offset, q) in [
                            ("shared", params["population"]),
                            ("gain", params["gain"]),
                            ("exchange", params["exchange"]),
                            ("exchange_wide", wide["exchange"]),
                        ]:
                            mae = np.mean(abs(gain * X[q][mask] + offset - y[mask]))
                            onset = landmarks(t, gain * X[q], 0.25, 10.0, 10.0)["onset"]
                            observed = landmarks(
                                t,
                                pd.Series(y)
                                .rolling(5, center=True, min_periods=3)
                                .median()
                                .where(np.isfinite(y))
                                .to_numpy(),
                                0.25,
                                10.0,
                                10.0,
                                baseline=offset,
                            )["onset"]
                            separation = (
                                max(0.0, onset[0] - observed[1], observed[0] - onset[1])
                                if onset[2] == observed[2] == "observed"
                                else np.nan
                            )
                            errors.append(
                                dict(
                                    model_onset_interval_error=separation,
                                    panel=panel,
                                    trace_quantile=quantile,
                                    interpolation=timing,
                                    cut=cut,
                                    phase=phase,
                                    method=name,
                                    minutes=mask.sum(),
                                    gain=gain,
                                    exchange=q,
                                    mae=mae,
                                    delta_vs_shared=mae - reference_mae,
                                )
                            )
    pd.DataFrame(traces).to_csv(out / "digitized_traces.csv", index=False)
    pd.DataFrame(endpoints).to_csv(out / "endpoints.csv", index=False)
    pd.DataFrame(errors).to_csv(out / "paired_errors.csv", index=False)


if __name__ == "__main__":
    run(Path.cwd())
