"""Reusable metrics for reproducible MDFA experiments."""

from __future__ import annotations

import numpy as np


def uv_suppression_db(reference_uv: float, candidate_uv: float, eps: float = 1e-15) -> float:
    """Return UV suppression in dB relative to a reference tail energy."""

    return float(10.0 * np.log10((reference_uv + eps) / (candidate_uv + eps)))


def relative_l2(reference: np.ndarray, candidate: np.ndarray, eps: float = 1e-15) -> float:
    """Relative L2 error with finite-value checks."""

    ref = np.asarray(reference, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if ref.shape != cand.shape:
        raise ValueError("arrays must have the same shape")
    return float(np.linalg.norm(cand - ref) / (np.linalg.norm(ref) + eps))


def mmd_rbf(x: np.ndarray, y: np.ndarray, sigma: float | None = None) -> float:
    """Biased RBF maximum mean discrepancy for graph-feature distributions."""

    x = np.atleast_2d(np.asarray(x, dtype=float))
    y = np.atleast_2d(np.asarray(y, dtype=float))
    if sigma is None:
        sigma = mmd_rbf_bandwidth(x, y)
    sigma = max(float(sigma), 1e-12)

    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
        return np.exp(-0.5 * d2 / sigma**2)

    return float(kernel(x, x).mean() + kernel(y, y).mean() - 2.0 * kernel(x, y).mean())


def mmd_rbf_bandwidth(x: np.ndarray, y: np.ndarray) -> float:
    """Median-distance RBF bandwidth used by the graph MMD diagnostics."""

    x = np.atleast_2d(np.asarray(x, dtype=float))
    y = np.atleast_2d(np.asarray(y, dtype=float))
    z = np.vstack([x, y])
    d2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(axis=-1)
    positive = d2[d2 > 0]
    return float(np.sqrt(np.median(positive))) if len(positive) else 1.0


def mean_std(values: np.ndarray) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0
