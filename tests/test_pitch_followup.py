import numpy as np
import pandas as pd
import pytest

from resolution.controlled import pulses, separated_peaks, sustained
from resolution.forward_band import envelope, grouped_padding, propagate
from resolution.human_chamber import fit_line, supported
from resolution.peak_bounds import peak_set
from resolution.self_calibration import cross_scores, skin_resistance


def test_equal_height_shoulder_requires_a_valley():
    t = np.arange(0, 500, 0.25)
    for spacing, expected in [(-1, 0), (0, 1), (40, 1), (55, 2)]:
        y = pulses(t, spacing, 28, 0.055)
        assert len(separated_peaks(t, y, 0.004)[0]) == expected


def test_threshold_handles_later_failure():
    assert sustained([40, 50, 60, 70], [0.81, 0.7, 0.9, 0.99], 0.8) == 60
    assert np.isnan(sustained([40, 50], [1, 0.79], 0.8))


def test_cones_detect_inconsistent_references_and_bound_interpolant():
    t = np.arange(101.0)
    obs = np.array([0, 50, 100])
    b = np.array([0, 0.05, 0.02])
    assert envelope(t, obs, b, 0.0005, 0) is None
    lo, hi = envelope(t, obs, b, 0.001, 0.003)
    x = np.interp(t, obs, b)
    assert np.all((lo <= x + 1e-14) & (x <= hi + 1e-14))
    k = 0.1 * 0.9 ** np.arange(len(t))
    assert np.all(propagate(lo, k, 0) <= propagate(x, k, 0.01) + 1e-14)
    assert np.all(propagate(x, k, 0.01) <= propagate(hi, k, 0.15) + 1e-14)


def test_sparse_groups_calibration_keeps_worst_visit():
    f = pd.DataFrame(
        dict(
            group=["A", "A", "B", "C"],
            session=["x", "y", "z", "w"],
            y=[1.0, 3.0, 1.0, 1.0],
        )
    )
    assert grouped_padding(f, np.zeros(4), np.zeros(4), coverage=0.75) == 3
    assert np.isinf(grouped_padding(f, np.zeros(4), np.zeros(4), coverage=0.9))


def test_common_support_and_direction_of_calibration():
    ok = np.ones(211)
    assert supported(ok)
    ok[22:34] = np.nan
    assert not supported(ok)
    assert not supported(np.full(211, np.nan))
    assert fit_line(np.arange(4.0), -np.arange(4.0), np.ones(4))[0] == 0


def test_peak_bounds_have_valid_height_and_time_witnesses():
    t = np.arange(5.0)
    y = np.array([0, 0.04, 0, 0.07, 0])
    lo, hi, ids, curves = peak_set(np.eye(5), y, t, sigma=0.0002, slope=0.1)
    assert ids.tolist() == [3]
    assert lo.max() <= y.max() <= hi.max()
    assert curves[0].argmax() == 3


def test_cross_relation_and_steady_ratio():
    assert skin_resistance(1.5, 0, 0.6) == pytest.approx(1.2)
    assert np.isnan(skin_resistance(1.0, 0, 0.6))
    k = np.array(
        [
            [[0, 1, 0.3, 0, 0], [0, 0.2, 0.1, 0.5, 0]],
            [[0, 0.5, 0, 0, 0], [0, 0.1, 0.9, 0, 0]],
        ]
    )
    signal = [1, 0.3, 0, 1, 0]
    y = np.stack([np.convolve(h, signal)[:5] for h in k[0]])
    err = cross_scores(y, k, 0.01, 0.3)
    assert err[0] < 1e-15 and err[1] > 10


def test_guarded_cut_protects_challenging_controls():
    from resolution.controlled import guarded_cut

    groups = np.repeat([0, 1], 400)
    values = np.r_[np.zeros(400), np.linspace(0, 1, 400)]
    assert 0.95 < guarded_cut(values, groups, 0.05) <= 1
    assert np.isinf(guarded_cut(np.array([0.0, 0.0]), np.array([0, 1]), 0.05))


def test_continuum_steady_gain_and_layer_subdivision():
    from alcohol_diffusion.transport import Parameters
    from resolution.frequency import transfer
    from resolution.physics import Layer

    p = Parameters()
    layer = Layer(1, 0.5, 2.0, 16)
    assert transfer([layer], 0, False, p) == pytest.approx(1.0)
    half = Layer(0.5, 0.5, 2.0, 8)
    for chamber in [False, True]:
        assert transfer([half, half], 0.3j, chamber, p) == pytest.approx(
            transfer([layer], 0.3j, chamber, p)
        )


def test_anchor_excludes_early_targets_and_uses_only_first_breath():
    from resolution.anchor import pairs

    frame = pd.DataFrame(
        dict(
            context="lab",
            session="s",
            seconds=[0, 89 * 60, 90 * 60, 120 * 60],
            target=[0.02, 0.03, 0.06, 0.04],
            inverse=[0.01] * 4,
            shift=[0.03] * 4,
        )
    )
    found = pairs(frame)
    assert found.seconds.tolist() == [90 * 60, 120 * 60]
    np.testing.assert_allclose(found.inverse_adjust, 0.01)
