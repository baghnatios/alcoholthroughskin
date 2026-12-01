import numpy as np

from resolution.phase_study.calibration_choice import calibrate, impulse, responses


def test_future_mutations_leave_decision_inputs_unchanged():
    t = np.arange(0, 151, 15)
    b = np.array([0, 0.01, 0.03, 0.05, 0.06, 0.07, 0.05, 0.03, 0.02, 0.01, 0])
    y = responses(t, b, 150)[1.0]
    other_b = b.copy()
    other_b[t > 60] = 0.2
    other_y = y.copy()
    other_y[61:] = -500
    assert calibrate(t, b, y, 60) == calibrate(t, other_b, other_y, 60)


def test_time_change_preserves_gain_and_recovery_on_identifiable_signal():
    assert np.isclose(impulse(0.5).sum(), impulse(3.0).sum())
    bt = np.arange(0, 151, 10)
    b = np.interp(bt, [0, 30, 70, 150], [0, 0.08, 0.06, 0])
    x = responses(bt, b, 150)
    for truth, y in [("gain", 2 * x[1.0]), ("timing", x[2.0])]:
        params, loss, _, _ = calibrate(bt, b, y, 90)
        assert min(loss, key=loss.get) == truth
        assert np.isclose(loss[truth], 0)
        assert params[truth] == ((2.0, 1.0) if truth == "gain" else (1.0, 2.0))


def test_frozen_rule_defers_and_ignores_post_decision_values():
    from resolution.phase_study.calibration_choice import decide_at_90

    bt = np.arange(0, 151, 15)
    b = np.interp(bt, [0, 30, 70, 150], [0, 0.08, 0.06, 0])
    y = 5 + 2 * responses(bt, b, 150)[1.0]
    assert decide_at_90(bt, b, y[:60], 5) == ("shared", 1.0, 1.0)
    original = decide_at_90(bt, b, y, 5)
    assert original[0] == "gain"
    y[91:] = 1e5
    b[bt > 90] = 0.3
    assert decide_at_90(bt, b, y, 5) == original
