from pathlib import Path

import numpy as np
from PIL import Image

from resolution.phase_study.frozen_replication import extract, score, verify
from resolution.phase_study.slow_rise import delay_profile


def test_locked_replay_and_wang_baseline_support():
    root = Path(__file__).resolve().parents[1]
    verify(root)
    image = np.array(
        Image.open(root / "data/external/wang2021/figure2.png").convert("L")
    )
    for panel in range(3):
        t, y, bt, b = extract(image, panel)
        assert bt[0] == b[0] == b[-1] == 0
        assert np.all(b[1:-1] > 0)
        assert np.sum(np.isfinite(y[t <= 0])) >= 10
        result = score(t, y, bt, b)
        assert result["choice"] == "shared"
        assert result["delta"] == 0


def test_profile_selects_from_prefix_only():
    t = np.arange(160)
    source = 20 * np.exp(-(((t - 55) / 25) ** 2))
    observed = 1.5 * np.interp(t - 15, t, source, left=0)
    late = t > 90
    a = delay_profile(source[:91], observed[:91], source, late, observed)
    b = delay_profile(source[:91], observed[:91], source, late, observed + 99)
    assert (a["prefix_best_delay"], a["prefix_best_gain"]) == (15, 1.5)
    assert a["prefix_best_delay"] == b["prefix_best_delay"]
    assert a["prefix_best_gain"] == b["prefix_best_gain"]
    assert a["prefix_best_late_mae"] < 1e-8 < b["prefix_best_late_mae"]
