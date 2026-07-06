"""Reproducible 1D spectral regularization ablation for MDFA.

The script writes the same CSV as the benchmark suite for users who want only
the lightweight UV-tail experiment.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt

from mdfa.benchmarks import spectral_ablation
from mdfa.benchmarks.spectral_regularization import mdfa_filter, propagator


def spectral_energy(alpha: float, k: np.ndarray, m: float = 1.0, ell_p: float = 0.05, beta0: float = 1.35) -> np.ndarray:
    return propagator(k, mass=m) * mdfa_filter(k, alpha=alpha, ell=ell_p, beta0=beta0)


def run(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table = spectral_ablation()
    table.to_csv(out / "spectral_ablation.csv", index=False)

    k = np.linspace(1e-3, 1_000.0, 10_000)
    alphas = [0.52, 0.60, 0.75, 0.90, 1.00]

    plt.figure(figsize=(7, 4.5))
    for alpha in alphas:
        plt.loglog(k, spectral_energy(alpha, k), label=f"alpha={alpha:.2f}")
    plt.xlabel("wavenumber k")
    plt.ylabel("regularized propagator magnitude")
    plt.title("MDFA fractional-topological UV regularization ablation")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out / "mdfa_1d_spectral_regularization.pdf")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    run(args.out)
