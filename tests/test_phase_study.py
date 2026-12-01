import numpy as np
import pytest

from resolution.phase_study.constraints import compare_draws, filtered
from resolution.phase_study.endpoints import landmarks
from resolution.phase_study.mechanisms import EXCHANGES, fit_mechanisms, kernel


def test_interval_landmarks_do_not_invent_edges():
    t = np.arange(6.0) * 5
    e = landmarks(t, [0, 0, 4, 6, 3, 0], 0.5, 1, 10)
    assert e == dict(
        onset=(5, 10, "observed"),
        peak=(10, 20, "observed"),
        washout=(20, 25, "observed"),
    )
    e = landmarks(t, [4, 4, 6, 4, 4, 4], 0.5, 1, 10)
    assert np.isneginf(e["onset"][0]) and np.isposinf(e["washout"][1])
    assert landmarks(t, [0, 0, 0, 0, 0, 0], 0.25, 1, 5)["peak"][2] == "low_signal"


def test_missing_samples_cannot_pin_a_crossing():
    assert landmarks([0, 5, 25, 30], [0, np.nan, 4, 0], 0.5, 1, 10)["onset"][2] == "gap"
    assert landmarks([0, 5, 10], [0, 2, 3], 0.5, 1, 10)["peak"][2] == "boundary_peak"


def test_chamber_exchange_changes_dc_and_delay():
    a, da = kernel(1.0, 0.5)
    b, db = kernel(1.0, 4.0)
    assert da > db > 0
    assert a.sum() == pytest.approx(da, rel=0.001)
    assert (a @ np.arange(len(a)) / da) > (b @ np.arange(len(b)) / db)


@pytest.mark.parametrize("kind", ["offset", "gain", "exchange"])
def test_single_parameter_recovery_and_no_future_wrist_leak(kind):
    t = np.arange(200)
    x = np.sin(t / 15) + 1
    X = {
        q: np.convolve(x, kernel(1.0, q)[0])[: len(t)] / kernel(1.0, 1.0)[1]
        for q in EXCHANGES
    }
    g, o, q = {"gain": (3, 1, 1.0), "offset": (2, 2, 1.0), "exchange": (2, 1, 4.0)}[
        kind
    ]
    y = g * X[q] + o
    early = t < 80
    params = fit_mechanisms(X, y, early, 2, 1)
    assert params[kind] == pytest.approx((g, o, q))
    y[~early] += 300.0
    assert fit_mechanisms(X, y, early, 2, 1) == params


def test_detector_and_population_controls():
    x = np.r_[np.zeros(9), np.ones(20)]
    assert np.array_equal(filtered(x, 0), x)
    assert np.all(filtered(x, 2)[:9] == 0)
    assert 0 < filtered(x, 2)[9] < 1
    obs = np.arange(12.0)
    assert np.allclose(compare_draws(obs[:, None], obs), 0)


def test_external_peak_condition_applies_after_sampling():
    from resolution.phase_study.constraints import condition_source

    rng = np.random.default_rng(341)
    t = np.arange(-90, 211)
    measured = np.tile([15, 60, 135], 8)
    for shape in ["exponential", "rounded"]:
        b, _ = condition_source(
            t, measured, np.full(24, 150.0), rng.uniform(-7, 7, 24), shape, rng
        )
        grid = (t >= 0) & (t % 15 == 0)
        np.testing.assert_array_equal(t[grid][b[:, grid].argmax(axis=1)], measured)
