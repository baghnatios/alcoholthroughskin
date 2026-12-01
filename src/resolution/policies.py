"""Finite-library inverse with uncertain wearer and prospective breath-sampling policies.
All candidate waveforms are fixed before challenge generation. Posterior probabilities
are conditional on this discrete prior and hypothetical Gaussian noise model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from .histories import history, peaks
from .study import apply_kernel, impulse


def bank(t, n, seed):
    rng = np.random.default_rng(seed)
    b = []
    labels = []
    for i in range(n):
        sep = rng.choice([45, 65, 80, 100, 125, 145]) if i % 2 else 0
        curve = history(
            t,
            rng.uniform(130, 215),
            rng.uniform(23, 43),
            rng.uniform(0.044, 0.078),
            rng.uniform(0.85, 1.6),
            sep,
            rng.uniform(0.55, 1.25),
            ("gaussian", "lorentz")[i % 3 == 0],
        )
        b.append(curve)
        labels.append(len(peaks(t, curve)[0]) == 2)
    return np.array(b).T, np.array(labels)


def posterior(logp):
    return np.exp(logp - logsumexp(logp))


def schedule(weights, B, classes, options):
    """Choose a time from prefix evidence alone. Compare expected within-class noise
    with squared between-class mean differences (Fisher separation criterion).
    """
    probs = [weights[classes == c].sum() for c in [False, True]]
    if min(probs) < 1e-14:
        return options[0]
    means = []
    variances = []
    for c, p in zip([False, True], probs):
        x = B[options][:, classes == c]
        w = weights[classes == c] / p
        mean = x @ w
        means.append(mean)
        variances.append((x - mean[:, None]) ** 2 @ w)
    criterion = (means[1] - means[0]) ** 2 / (
        0.005**2 + probs[0] * variances[0] + probs[1] * variances[1]
    )
    return options[np.argmax(criterion)]


def run(out, n_candidates=1024, n_cases=240, seed=413027, calibration_cases=240):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    t = np.arange(0, 482, 2.0)
    obs = np.arange(0, len(t), 3)
    B, classes = bank(t, n_candidates, 3902)
    factors = [0.65, 1.0, 1.55]
    sigma = 0.03 * 0.08 * impulse(2, len(t), 0, 1).sum()
    sensor = np.concatenate(
        [apply_kernel(impulse(2, len(t), 0, 1, f), B)[obs] for f in factors], axis=1
    )
    B = np.tile(B, len(factors))
    classes = np.tile(classes, len(factors))
    decision = int(np.searchsorted(t[obs], 150))
    final = int(np.searchsorted(t[obs], 270))
    options = obs[decision + 1 : final + 1 : 2]
    temperatures = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0])
    losses = np.zeros(len(temperatures))
    rows = []
    for index in range(calibration_cases + n_cases):
        calibration = index < calibration_cases
        case = index if calibration else index - calibration_cases
        rng = np.random.default_rng([seed, int(calibration), case])
        shape = ["gaussian", "lorentz", "absorption"][case % 3]
        sep = rng.choice([50, 75, 100, 125, 145]) if case % 2 else 0
        b = history(
            t,
            rng.uniform(130, 215),
            rng.uniform(23, 43),
            rng.uniform(0.044, 0.078),
            rng.uniform(0.85, 1.6),
            sep,
            rng.uniform(0.55, 1.25),
            shape,
        )
        truth = len(peaks(t, b)[0]) == 2
        clean = apply_kernel(
            impulse(2, len(t), 0, 1, np.exp(rng.normal(0, 0.32)), cells=36), b[:, None]
        )[obs, 0]
        y = clean + rng.normal(0, sigma, len(obs))
        loglik = -0.5 * ((y[:, None] - sensor) / sigma) ** 2
        prefix = loglik[: decision + 1].sum(axis=0)
        final_ll = loglik[: final + 1].sum(axis=0)
        if calibration:
            for k, temp in enumerate(temperatures):
                losses[k] += np.mean(
                    [
                        (posterior(ll / temp)[classes].sum() - truth) ** 2
                        for ll in (prefix, final_ll)
                    ]
                )
            continue
        temperature = temperatures[np.argmin(losses)]
        prefix /= temperature
        final_ll /= temperature
        w = posterior(prefix)
        adaptive = schedule(w, B, classes, options)
        fixed = options[len(options) // 2]
        eps = rng.normal(0, 0.005, len(t))

        # Hindsight ceiling among available sample times, allowed to inspect truth and
        # all breath errors. Explicitly optimistic and never a deployable policy.
        def breath_update(j):
            return -0.5 * ((b[j] + eps[j] - B[j]) / 0.005) ** 2

        def score(ll):
            weights = posterior(ll)
            return weights[classes].sum()

        best = min(
            options, key=lambda j: (score(final_ll + breath_update(j)) - truth) ** 2
        )
        for method, ll, j in [
            ("prefix", prefix, None),
            ("passive_wait", final_ll, None),
            ("fixed_breath", final_ll + breath_update(fixed), fixed),
            ("adaptive_breath", final_ll + breath_update(adaptive), adaptive),
            ("oracle_breath", final_ll + breath_update(best), best),
        ]:
            prob = score(ll)
            rows.append(
                dict(
                    case=case,
                    family=shape,
                    n_true=1 + int(truth),
                    method=method,
                    sample_min=np.nan if j is None else t[j],
                    probability_two=prob,
                    brier=(prob - truth) ** 2,
                    effective_candidates=1 / (posterior(ll) ** 2).sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "decisions.csv", index=False)
    df.groupby(["family", "method"]).agg(
        brier=("brier", "mean"), effective=("effective_candidates", "median")
    ).to_csv(out / "metrics.csv")
    (out / "protocol.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                candidates=n_candidates,
                cases=n_cases,
                calibration_cases=calibration_cases,
                temperature=float(temperature),
                calibration_brier=dict(
                    zip(map(str, temperatures), losses / calibration_cases)
                ),
                prefix_min=150,
                end_min=270,
                breath_sd_g_dl=0.005,
                assumed_noise="independent Gaussian; scenario only",
                candidate_factors=factors,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    with threadpool_limits(1):
        run(p.parse_args().out)
