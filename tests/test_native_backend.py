"""Check the C++ kernels against the same equations and SciPy objective."""

import numpy as np
import pytest

from resolution import backend
from resolution.controlled import pulses
from resolution.physics import skin
from resolution.study import Inverter


pytestmark = pytest.mark.skipif(backend._native is None, reason="optional C++ extension not built")


def test_threaded_inverse_matches_scipy(monkeypatch):
    t = np.arange(0.0, 542.0, 2.0)
    obs = np.arange(0, len(t), 2)
    h = skin(chamber=True).kernel(120, len(t))
    h /= h.sum()
    rng = np.random.default_rng(2026)
    sources = np.stack([pulses(t, sep, 28, 0.055) for sep in np.linspace(0, 140, 96)])
    y = np.stack([np.convolve(b, h)[:len(t)][obs] for b in sources], axis=1)
    y += rng.normal(0, 0.0032, size=y.shape)
    inverse = Inverter(t, obs, [h], 0.0032, 0.5, 0)
    monkeypatch.setenv("BME307_BACKEND", "scipy")
    expected = inverse.fit(y[None])
    monkeypatch.setenv("BME307_BACKEND", "cpp")
    monkeypatch.setenv("BME307_THREADS", "1")
    serial = inverse.fit(y[None])
    monkeypatch.setenv("BME307_THREADS", "4")
    parallel = inverse.fit(y[None])
    np.testing.assert_allclose(serial, expected, rtol=1e-7, atol=2e-10)
    np.testing.assert_array_equal(parallel, serial)
    assert np.all(parallel >= 0)


@pytest.mark.parametrize("chamber", [False, True])
def test_modal_solver_preserves_both_boundaries_and_initial_state(monkeypatch, chamber):
    slab = skin(chamber=chamber)
    time = np.arange(111.0)
    blood = 0.08 * np.exp(-((time - 42) / 10) ** 2)
    air = np.where(time < 25, 0.04, 0.02)
    initial = np.linspace(0.015, 0.03, len(slab.mass))
    monkeypatch.setenv("BME307_BACKEND", "scipy")
    expected = slab.states(60, blood, air, initial)
    monkeypatch.setenv("BME307_BACKEND", "cpp")
    np.testing.assert_allclose(
        slab.states(60, blood, air, initial), expected, atol=1e-13, rtol=1e-11
    )


def test_rejected_native_column_falls_back(monkeypatch):
    design = np.array([[2.0, 0.4], [0.0, 0.75]])
    rhs = np.array([[2.0, -1.0], [1.0, 1.0]])
    solver = backend.BatchNNLS(design)

    class RejectedKernel:
        @staticmethod
        def batch_nnls(gram, projected, warm, threads):
            return -np.ones_like(warm), np.zeros(len(warm), dtype=np.uint8)

    monkeypatch.setattr(backend, "_native", RejectedKernel())
    monkeypatch.setenv("BME307_BACKEND", "cpp")
    np.testing.assert_array_equal(solver.solve(rhs), solver._reference(rhs))
