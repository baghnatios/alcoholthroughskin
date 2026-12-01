"""Time matched reconstruction batches and forward histories with fixed inputs."""

import argparse
import os
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from resolution.backend import native_backend
from resolution.controlled import pulses
from resolution.physics import skin
from resolution.study import Inverter, apply_kernel, noise


def elapsed(call, repeats):
    """Warm up each path once, then report the median wall time."""
    result = call()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        times.append(perf_counter() - start)
    return result, median(times)


def run(repeats, threads, batch_sizes):
    # Limit BLAS to one thread so nested BLAS pools do not oversubscribe C++ workers.
    with threadpool_limits(1):
        slab = skin(chamber=True, cells=40)
        t = np.arange(0, 542, 2.0)
        obs = np.arange(0, len(t), 2)
        k = slab.kernel(120, len(t))
        k /= k.sum()
        inv = Inverter(t, obs, [k], 0.0032, 0.5, 0)
        rng = np.random.default_rng(307)
        print(f"Median over {repeats} runs. Thread bound: {threads}. One BLAS thread.")
        print(f"{'Batch':>7} {'SciPy (ms)':>13} {'C++ 1 (ms)':>13} {'C++ N (ms)':>13} {'Speedup':>9} {'Max |Δ|':>12}")
        for count in batch_sizes:
            b = np.column_stack([pulses(t, s, 28, 0.055) for s in rng.uniform(0, 140, count)])
            y = apply_kernel(k, b)[obs] + 0.0032 * noise(rng, (len(obs), count), 0.5)
            y = y[None]
            os.environ["BME307_BACKEND"] = "scipy"
            ref, ref_time = elapsed(lambda: inv.fit(y), repeats)
            os.environ["BME307_BACKEND"] = "cpp"
            native_backend()
            os.environ["BME307_THREADS"] = "1"
            serial, serial_time = elapsed(lambda: inv.fit(y), repeats)
            os.environ["BME307_THREADS"] = str(threads)
            actual, actual_time = elapsed(lambda: inv.fit(y), repeats)
            np.testing.assert_allclose(actual, ref, rtol=1e-7, atol=2e-10)
            np.testing.assert_array_equal(actual, serial)
            print(f"{count:7} {ref_time*1000:13.3f} {serial_time*1000:13.3f} "
                  f"{actual_time*1000:13.3f} {ref_time/actual_time:8.2f}× "
                  f"{np.max(np.abs(ref-actual)):12.2e}")

        b = pulses(np.arange(1201, dtype=float), 90, 28, 0.055)
        os.environ["BME307_BACKEND"] = "scipy"
        expected, py_time = elapsed(lambda: slab.states(30, b), repeats)
        os.environ["BME307_BACKEND"] = "cpp"
        actual, cpp_time = elapsed(lambda: slab.states(30, b), repeats)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)
        print(f"Forward state history: {py_time*1000:.3f} ms → {cpp_time*1000:.3f} ms "
              f"({py_time/cpp_time:.2f}×), max |Δ|={np.max(np.abs(expected-actual)):.2e}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 320, 1024])
    args = parser.parse_args()
    if min(args.repeats, args.threads, *args.batches) < 1:
        parser.error("repeats, threads, and batch sizes must be positive")
    run(args.repeats, args.threads, args.batches)
