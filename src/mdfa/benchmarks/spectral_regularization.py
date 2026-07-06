"""Spectral UV regularization and ablation benchmarks."""

from __future__ import annotations

import pandas as pd
import numpy as np

from mdfa.metrics import relative_l2, uv_suppression_db


def propagator(k: np.ndarray, mass: float = 1.0) -> np.ndarray:
    return 1.0 / (k**2 + mass**2)


def mdfa_filter(k: np.ndarray, alpha: float, ell: float = 0.05, beta0: float = 1.35) -> np.ndarray:
    beta_alpha = beta0 * (1.0 / alpha - 1.0)
    return (1.0 + (ell * k) ** 2) ** (-beta_alpha)


def weak_fractional_filter(k: np.ndarray, alpha: float, ell: float = 0.05) -> np.ndarray:
    beta_alpha = 0.25 * (1.0 / alpha - 1.0)
    return (1.0 + (ell * k) ** 2) ** (-beta_alpha)


def fixed_cutoff_filter(k: np.ndarray, cutoff: float = 160.0, sharpness: float = 8.0) -> np.ndarray:
    return np.exp(-((k / cutoff) ** sharpness))


def spectral_ablation(
    alphas: tuple[float, ...] = (0.55, 0.65, 0.75, 0.90, 1.00),
    k_max: float = 1000.0,
    points: int = 20000,
    uv_threshold: float = 100.0,
) -> pd.DataFrame:
    """Compare MDFA damping against weak-topology and fixed-cutoff baselines."""

    k = np.linspace(1e-3, k_max, points)
    base = propagator(k)
    uv_mask = k >= uv_threshold
    low_mask = k < uv_threshold
    reference_uv = float(np.trapezoid(base[uv_mask], k[uv_mask]))
    rows: list[dict[str, float | str]] = []
    variants = {
        "unregularized": lambda alpha: np.ones_like(k),
        "fractional_only": lambda alpha: weak_fractional_filter(k, alpha),
        "mdfa_topological": lambda alpha: mdfa_filter(k, alpha),
        "fixed_cutoff": lambda alpha: fixed_cutoff_filter(k),
    }
    for alpha in alphas:
        for name, filter_fn in variants.items():
            filt = filter_fn(alpha)
            candidate = base * filt
            uv_energy = float(np.trapezoid(candidate[uv_mask], k[uv_mask]))
            total_energy = float(np.trapezoid(candidate, k))
            low_k_distortion = relative_l2(base[low_mask], candidate[low_mask])
            rows.append(
                {
                    "alpha": alpha,
                    "variant": name,
                    "total_energy": total_energy,
                    "uv_energy": uv_energy,
                    "uv_suppression_db": uv_suppression_db(reference_uv, uv_energy),
                    "low_k_relative_distortion": low_k_distortion,
                }
            )
    return pd.DataFrame(rows)
