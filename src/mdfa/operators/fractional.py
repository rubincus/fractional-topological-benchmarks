"""Numerical fractional operators used by the MDFA benchmarks.

The implementation intentionally starts with auditable operators: Caputo L1 on a
uniform grid and a sine-basis Riesz/fractional Laplacian on a bounded interval.
These are small enough to test by manufactured solutions and eigenfunctions.
"""

from __future__ import annotations

from math import gamma
from typing import Iterable

import numpy as np


def _as_float_array(values: Iterable[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if len(array) < 2:
        raise ValueError(f"{name} must contain at least two samples")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _uniform_step(grid: np.ndarray) -> float:
    diffs = np.diff(grid)
    step = float(diffs[0])
    if step <= 0:
        raise ValueError("grid must be strictly increasing")
    if not np.allclose(diffs, step, rtol=1e-10, atol=1e-12):
        raise ValueError("Caputo L1 implementation requires a uniform grid")
    return step


def caputo_l1(values: Iterable[float], times: Iterable[float], alpha: float) -> np.ndarray:
    """Approximate the Caputo derivative D_t^alpha u(t_n) with the L1 scheme.

    Parameters
    ----------
    values:
        Samples u(t_n) on a uniform grid.
    times:
        Strictly increasing uniform time grid.
    alpha:
        Fractional order in (0, 1).
    """

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1) for Caputo L1")
    u = _as_float_array(values, "values")
    t = _as_float_array(times, "times")
    if len(u) != len(t):
        raise ValueError("values and times must have identical length")
    dt = _uniform_step(t)
    out = np.zeros_like(u)
    coeff = 1.0 / (gamma(2.0 - alpha) * dt**alpha)
    max_n = len(u) - 1
    weights = (np.arange(1, max_n + 1, dtype=float) ** (1.0 - alpha)) - (
        np.arange(0, max_n, dtype=float) ** (1.0 - alpha)
    )
    for n in range(1, len(u)):
        j = np.arange(n)
        increments = u[n - j] - u[n - j - 1]
        out[n] = coeff * float(np.dot(weights[:n], increments))
    return out


def caputo_power_exact(times: Iterable[float], alpha: float, power: float) -> np.ndarray:
    """Exact Caputo derivative of t**power for power > -1."""

    if power <= -1:
        raise ValueError("power must be greater than -1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    t = _as_float_array(times, "times")
    exact = np.zeros_like(t)
    positive = t > 0
    coeff = gamma(power + 1.0) / gamma(power + 1.0 - alpha)
    exact[positive] = coeff * t[positive] ** (power - alpha)
    return exact


def sine_basis(n: int) -> np.ndarray:
    """Orthonormal discrete sine basis for n interior Dirichlet nodes."""

    if n < 2:
        raise ValueError("n must be at least 2")
    i = np.arange(1, n + 1, dtype=float)[:, None]
    j = np.arange(1, n + 1, dtype=float)[None, :]
    return np.sqrt(2.0 / (n + 1.0)) * np.sin(np.pi * i * j / (n + 1.0))


def riesz_spectral_matrix(n: int, length: float, order: float) -> np.ndarray:
    """Return a Dirichlet spectral fractional Laplacian matrix.

    The eigenpairs are sin(k*pi*x/L) with eigenvalues (k*pi/L)**order. For
    order=2 this recovers the usual positive Laplacian -d^2/dx^2.
    """

    if length <= 0:
        raise ValueError("length must be positive")
    if order <= 0:
        raise ValueError("order must be positive")
    basis = sine_basis(n)
    modes = np.arange(1, n + 1, dtype=float)
    eigvals = (np.pi * modes / length) ** order
    return (basis * eigvals) @ basis.T


def apply_riesz_spectral(values: Iterable[float], length: float, order: float) -> np.ndarray:
    """Apply the Dirichlet spectral fractional Laplacian to interior samples."""

    u = _as_float_array(values, "values")
    return riesz_spectral_matrix(len(u), length, order) @ u
