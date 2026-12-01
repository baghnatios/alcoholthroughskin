"""Dispatch native numerical batches and keep the SciPy reference available."""

import os

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

try:
    from . import _native
except ImportError:
    _native = None


def native_backend():
    """Select a backend without changing the physical model or loss."""
    mode = os.environ.get("BME307_BACKEND", "auto")
    if mode not in {"auto", "scipy", "cpp"}:
        raise ValueError("BME307_BACKEND must be auto, scipy, or cpp")
    if mode == "cpp" and _native is None:
        raise RuntimeError("C++ extension not installed; rebuild with a C++17 compiler")
    return None if mode == "scipy" else _native


class BatchNNLS:
    """Solve a batch of independent nonnegative fits with one triangular design.

    The inverse already reduced the weighted, regularized problem to R @ x ≈ y.
    Native solves share R.T @ R across the batch. Unconstrained signs warm-start
    the free set; each completed native column is checked in the original
    residual coordinates. SciPy handles rejected columns and machines without the extension.
    """

    def __init__(self, design):
        self.design = design
        self.gram = design.T @ design

    def solve(self, rhs):
        if rhs.ndim != 2 or rhs.shape[0] != self.design.shape[0]:
            raise ValueError("Expected one right-hand side per column")
        if not rhs.shape[1]:
            return np.empty((self.design.shape[1], 0), dtype=float)
        native = native_backend()
        if native is None:
            return self._reference(rhs)

        threads = int(os.environ.get("BME307_THREADS", min(8, os.cpu_count() or 1)))
        if threads < 1:
            raise ValueError("BME307_THREADS must be positive")
        projected = rhs.T @ self.design
        warm = solve_triangular(self.design, rhs, check_finite=False).T
        rows, status = native.batch_nnls(self.gram, projected, warm, threads)
        result = rows.T
        # Check KKT conditions without trusting the normal equations alone.
        gradient = self.design.T @ (self.design @ result - rhs)
        scale = 1 + np.max(np.abs(projected), axis=1)
        violation = np.where(result > 1e-11, np.abs(gradient), np.maximum(-gradient, 0))
        retry = (status == 0) | ~np.isfinite(violation).all(axis=0)
        retry |= np.max(violation, axis=0) > 1e-9 * scale
        if retry.any():
            result[:, retry] = self._reference(rhs[:, retry])
        return result

    def _reference(self, rhs):
        return np.column_stack([nnls(self.design, np.ascontiguousarray(v))[0] for v in rhs.T])
