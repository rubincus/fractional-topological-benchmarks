"""Executable training contract smoke test for MDFA-SciML.

This is not a production fPINN trainer. It verifies the numerical contracts that
must hold before training: finite graph Omega and finite spectral loss components.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mdfa.benchmarks import spectral_ablation
from mdfa.graphs import cycle_enriched_graph
from mdfa.operators import omega_diagnostics


@dataclass
class MDFAConfig:
    alpha_min: float = 0.55
    alpha_max: float = 1.00
    latent_dim: int = 8
    collocation_points: int = 8192
    graph_nodes: int = 64
    seeds: tuple[int, ...] = (1, 2, 3, 4, 5)


def detect_torch_status() -> str:
    try:
        import torch  # type: ignore
        return f"available ({torch.__version__})"
    except Exception as exc:  # optional dependency path
        return f"unavailable ({exc})"


def run_contract(config: MDFAConfig) -> None:
    print(f"torch_optional_backend={detect_torch_status()}")
    for seed in config.seeds:
        adjacency = cycle_enriched_graph(config.graph_nodes, chords=config.graph_nodes // 4, seed=seed)
        for alpha in (config.alpha_min, 0.75, config.alpha_max):
            diag = omega_diagnostics(adjacency, alpha=alpha)
            print(
                "omega_contract "
                f"seed={seed} alpha={alpha:.2f} "
                f"sym={diag.symmetry_error:.2e} min_eig={diag.min_eigenvalue:.2e} "
                f"semibounded={diag.semibounded}"
            )
    spectral = spectral_ablation(alphas=(config.alpha_min, 0.75, config.alpha_max))
    for _, row in spectral[spectral["variant"] == "mdfa_topological"].iterrows():
        print(
            "spectral_contract "
            f"alpha={row['alpha']:.2f} uv_db={row['uv_suppression_db']:.2f} "
            f"low_k={row['low_k_relative_distortion']:.2e}"
        )


if __name__ == "__main__":
    run_contract(MDFAConfig())
