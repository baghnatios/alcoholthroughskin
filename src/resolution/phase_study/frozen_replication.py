"""Frozen 90-minute rule replay on the three Florida volunteers in Wang et al. Figure 2."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from resolution.phase_study.calibration_choice import (
    SCALES,
    impulse,
    responses,
    calibrate,
    decide_at_90,
)
from resolution.phase_study.endpoints import landmarks

# Coordinates local to successive 630-pixel crops of the original PDF image object.
# Left/right axis zero coincide; 10 ug/L equals .01 g/210 L across all panels.
# Clock calibration uses five hours between the 10:30 and 15:30 tick labels.
PANELS = [
    (
        81,
        501,
        209,
        14,
        [
            (98, 209),
            (123, 106),
            (141, 87),
            (163, 99),
            (184, 111),
            (205, 139),
            (226, 158),
            (247, 165),
            (269, 181),
            (290, 209),
            (312, 209),
            (333, 209),
        ],
    ),
    (
        75,
        502,
        209,
        14,
        [
            (92, 209),
            (118, 91),
            (140, 55),
            (157, 63),
            (178, 72),
            (200, 104),
            (221, 122),
            (242, 142),
            (264, 156),
            (285, 168),
            (306, 181),
            (328, 209),
        ],
    ),
    (
        74,
        500,
        208,
        12,
        [
            (91, 208),
            (111, 120),
            (132, 99),
            (153, 90),
            (175, 113),
            (217, 144),
            (239, 161),
            (260, 172),
            (280, 183),
            (302, 208),
            (323, 208),
        ],
    ),
]


def verify(root):
    spec = json.loads((root / "protocols/frozen_90_v1.json").read_text())
    for name, digest in spec["files"].items():
        if hashlib.sha256((root / "src" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen dependency changed: {name}")
    for s in SCALES:
        if (
            hashlib.sha256(
                np.asarray(impulse(s), dtype="<f8").round(12).tobytes()
            ).hexdigest()
            != spec["impulses"][str(s)]
        ):
            raise ValueError("Frozen numerical response changed")


def extract(image, panel, q=0.5, dark=90, shift=0):
    tick1, tick2, yzero, ytop, points = PANELS[panel]
    px = (tick2 - tick1) / 300.0
    yscale = (yzero - ytop) / 50
    x, y = np.array(points).T
    # Sampled black circles denote breath; dotted lines between them are graphical.
    # A single-pixel timing sensitivity moves the origin relative to later points.
    x = x.copy()
    x[0] += shift
    bt = (x - x[0]) / px
    b = np.round((yzero - y) / yscale) / 1000
    mask = image[40:225, panel * 630 : (panel + 1) * 630].copy() < dark
    yy, xx = np.indices(mask.shape)
    yy += 40
    for i, j in points:
        mask &= (xx - i) ** 2 + (yy - j) ** 2 > 7**2
    # Exclude the entire stroke using perpendicular distance, including on the
    # steep early breath rise. Vertical distance alone leaves dotted BrAC pixels.
    for (ax, ay), (bx, by) in zip(points[:-1], points[1:]):
        dx, dy = bx - ax, by - ay
        along = np.clip(((xx - ax) * dx + (yy - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        mask &= (xx - ax - along * dx) ** 2 + (yy - ay - along * dy) ** 2 > 3.2**2
    # Explicit plot limits keep ticks, text and axes out of the reconstructed TAC.
    mask &= (yy <= yzero + 8) & (yy >= yzero - yscale * 35)
    last = np.flatnonzero((b == 0) & (np.arange(len(b)) > 0))[0]
    bt, b = bt[: last + 1], b[: last + 1]
    t = np.arange(-15, int(bt[-1]) + 1)
    tac = []
    for m in t:
        mid = x[0] + m * px
        ids = (
            np.where(mask[:, int(np.ceil(mid - px / 2)) : int(np.ceil(mid + px / 2))])[
                0
            ]
            + 40
        )
        tac.append((yzero - np.quantile(ids, q)) / yscale if len(ids) else np.nan)
    return t, np.array(tac), bt, b


def score(t, y, bt, b):
    pre = y[t <= 0]
    baseline = np.nanmedian(pre) if np.isfinite(pre).sum() >= 10 else np.nan
    w = y[t >= 0]
    finite = np.isfinite(w)
    late = finite & (np.arange(len(w)) > 90)
    row = dict(
        pre_minutes=np.isfinite(pre).sum(), late_minutes=late.sum(), baseline=baseline
    )
    if not np.isfinite(baseline) or late.sum() < 20:
        return row
    meth, g, s = decide_at_90(bt, b, w, baseline)
    result = calibrate(bt, b, w[:91] - baseline, 90)
    x = responses(bt, b, len(w) - 1)
    shared = np.mean(abs(x[1.0][late] + baseline - w[late]))
    actual = np.mean(abs(g * x[s][late] + baseline - w[late]))
    row.update(
        choice=meth,
        gain=g,
        scale=s,
        mae=actual,
        shared_mae=shared,
        delta=actual - shared,
    )
    if result is not None:
        params, _, cv, n = result
        row.update(
            cv_minutes=n,
            cv_gain=cv["gain"],
            cv_shared=cv["shared"],
            cv_timing=cv["timing"],
        )
        for name, (gg, ss) in params.items():
            row[name + "_candidate_delta"] = (
                np.mean(abs(gg * x[ss][late] + baseline - w[late])) - shared
            )
    return row


def run(root):
    verify(root)
    path = root / "data/external/wang2021/figure2.png"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "49d54506c3286f8b15c4d9092ab37aa50b74db69359fabc106a81b13abd4189f"
    ):
        raise ValueError("Recheck Figure 2 coordinates")
    im = np.asarray(Image.open(path).convert("L"))
    out = root / "results/frozen_90"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for panel in range(3):
        for q in (0.25, 0.5, 0.75):
            for dark in (65, 90, 115):
                for shift in (-1, 0, 1):
                    t, y, bt, b = extract(im, panel, q, dark, shift)
                    rows.append(
                        dict(
                            panel=panel + 1,
                            q=q,
                            dark=dark,
                            shift=shift,
                            **score(t, y, bt, b),
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "wang_lab.csv", index=False)


if __name__ == "__main__":
    run(Path.cwd())
