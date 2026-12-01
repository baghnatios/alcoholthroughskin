import numpy as np
import pandas as pd

from resolution.phase_study.baseline_recovery import assess, excursions


def test_only_measured_bounded_positive_runs():
    b = [0.04, 0, 0, 0.01, 0.04, 0.02, 0, 0.02, 0.05, 0.02]
    d = pd.DataFrame(dict(bac_unix=np.arange(len(b)) * 600000, bac=b))
    assert list(excursions(d)) == [(2, 6, 10.0)]
    d.loc[5:, "bac_unix"] += 3600000
    assert list(excursions(d)) == []


def test_wrist_must_be_observed_from_baseline_through_return():
    t = np.arange(-15, 151)
    y = np.interp(t, [0, 20, 50, 80, 150], [2, 2, 42, 2, 2])
    e = dict(
        id="demo",
        pid="1",
        split="test",
        source="lab",
        gap=20,
        time=t * 60,
        breath_time=np.arange(5) * 1200,
        breath=np.array([0, 0.02, 0.06, 0.02, 0]),
        y=y,
    )
    assert assess(e)["full_return"]
    gap = y.copy()
    gap[(t >= 57) & (t < 70)] = np.nan
    assert not assess(dict(e, y=gap))["full_return"]
    assert not assess(dict(e, y=np.where(t < 0, np.nan, y)))["full_return"]
