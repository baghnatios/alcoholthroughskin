import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.signal import fftconvolve

from alcohol_diffusion.transport import TransportModel
from resolution.ambiguity import extrema
from resolution.histories import history, matched, peaks
from resolution.human import features
from resolution.physics import Layer, Slab, skin


@pytest.mark.parametrize("chamber", [False, True])
def test_bare_regression(chamber):
    model = skin(cells=16, chamber=chamber)
    ref = TransportModel(cells=(16, 16), boundary="chamber" if chamber else "flux")
    assert np.allclose(
        model.kernel(60, 301), ref.kernel(60, 301), rtol=1e-8, atol=1e-17
    )


def test_membrane_series_and_transient_independent_assembly():
    layers = [Layer(1.0, 0.1, 0.5, 4), Layer(0.1, 0.02, 2.0, 3)]
    s = Slab(layers)
    dx = np.array([0.25] * 4 + [0.1 / 3] * 3)
    K = np.array([0.5] * 4 + [2.0] * 3)
    D = np.array([0.1] * 4 + [0.02] * 3)
    ht = dx / (2 * K * D)

    def balance(t, q):
        flows = np.r_[
            (1 - q[0]) / ht[0], (q[:-1] - q[1:]) / (ht[:-1] + ht[1:]), q[-1] / ht[-1]
        ]
        return (flows[:-1] - flows[1:]) / (dx * K)

    t = np.arange(101) * 0.5
    u = s.states(0.5, np.ones(len(t)))
    exact = solve_ivp(
        balance,
        [0, t[-1]],
        np.zeros(7),
        method="Radau",
        rtol=1e-10,
        atol=1e-12,
        t_eval=t,
    )
    assert np.max(abs(u - exact.y.T)) < 1e-8
    expected = 1 / sum(a.thickness / (a.diffusivity * a.partition) for a in layers)
    assert s.kernel(0.5, 1500).sum() == pytest.approx(expected, rel=1e-9)
    assert u.min() >= -1e-12


@pytest.mark.parametrize("chamber", [True, False])
def test_ambient_initial_and_kernel(chamber):
    s = skin(membrane=0.6, cells=12, chamber=chamber)
    b = np.zeros(91)
    a = b.copy()
    a[12:25] = 0.03
    u = s.states(120, b, a)
    pred = fftconvolve(a, s.kernel(120, len(a), ambient=True))[: len(a)]
    expected = s.scale * u[:, -1] if chamber else s.scale * (u[:, -1] - a)
    assert np.allclose(pred, expected, rtol=1e-8, atol=1e-16)
    assert np.allclose(s.states(60, np.ones(6), np.ones(6), np.ones(len(s.mass))), 1)


def test_two_components_one_peak_and_false_split():
    t = np.arange(0, 400, 0.25)
    for spacing, number in [(10, 1), (125, 2)]:
        y = history(t, 200, 30, 0.07, separation=spacing)
        assert len(peaks(t, y)[0]) == number
    assert not matched([100, 110], [105])
    assert not matched([100, 180], [105, 215])


def test_known_ambiguity_and_exclusion():
    t = np.arange(5.0)
    G = np.eye(5)
    b = np.array([0, 0.04, 0, 0.05, 0])
    args = dict(slope=0.1, cap=0.1)
    assert extrema(G, b, 0.0001, t, **args)
    assert not extrema(G, b, 0.0001, t, modes=range(5), **args)
    assert extrema(G, b, 0.03, t, modes=range(5), **args)


def test_causal_features_invariant_to_future():
    t = np.arange(241) * 60.0
    e = dict(time=t, y=np.sin(t / 600), temperature=t.copy(), motion=t.copy())
    before = features(e, 9000, 0)
    for name in ["y", "temperature", "motion"]:
        e[name][t >= 9000] = 123456
    assert np.allclose(features(e, 9000, 0), before)


def test_whitening_matches_irregular_time_covariance():
    from resolution.study import Inverter

    grid = np.arange(41.0)
    observed = np.array([0, 2, 4, 12, 14, 30])
    rho = 0.63
    inv = Inverter(grid, observed, [np.r_[1.0, np.zeros(40)]], 1.0, rho, 0.0)
    covariance = rho ** (np.abs(observed[:, None] - observed) / 2)
    whitening = inv.whiten(np.eye(len(observed))[None, :, :])
    assert np.allclose(whitening @ covariance @ whitening.T, np.eye(len(observed)))


def test_breath_policies_only_select_permitted_sample_times():
    from resolution.policies import posterior, schedule

    sources = np.array([[0, 0], [0.03, 0.03], [0.08, 0.02], [0.3, 0]])
    classes = np.array([False, True])
    weights = posterior(np.array([-10000.0, -10000.0]))
    assert schedule(weights, sources, classes, np.array([1, 2])) == 2
    assert schedule(np.array([1.0, 0.0]), sources, classes, np.array([1, 2])) == 1


def test_matched_references_drop_an_incomplete_future_window():
    from resolution.transfer import references

    t = np.arange(241) * 60.0
    episode = dict(
        time=t,
        y=np.ones(len(t)),
        temperature=t,
        motion=t,
        pid="01-a",
        id="s1",
        breath_time=np.array([9000, 14400]),
        breath=[0.03, 0.02],
    )
    frame, matrices = references([episode])
    assert frame.eligible.tolist() == [True, False]
    assert all(len(x) == 1 for x in matrices.values())


@pytest.mark.parametrize("membrane,chamber", [(0, False), (0.6, True)])
def test_layer_parameters_exact_equivalence(membrane, chamber):
    from resolution.identifiability import response

    y = response(np.zeros(4), membrane, chamber)
    x = response(np.log([1.5, 2.25, 1 / 1.5, 1.0]), membrane, chamber)
    assert np.linalg.norm(x - y) / np.linalg.norm(y) < 1e-9
