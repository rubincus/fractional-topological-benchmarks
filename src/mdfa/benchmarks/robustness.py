"""Robustness controls that strengthen the MDFA benchmark dossier."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from mdfa.benchmarks.spectral_regularization import (
    fixed_cutoff_filter,
    mdfa_filter,
    propagator,
)
from mdfa.graphs import (
    cycle_enriched_graph,
    graph_summary,
    random_geometric_graph,
    watts_strogatz_graph,
)
from mdfa.metrics import mmd_rbf, mmd_rbf_bandwidth, relative_l2, uv_suppression_db


def spectral_parameter_sweep(
    alphas: np.ndarray | None = None,
    beta0_values: np.ndarray | None = None,
    k_max: float = 1000.0,
    points: int = 16000,
    uv_threshold: float = 100.0,
    min_uv_db: float = 12.0,
    max_low_k_distortion: float = 2.0e-2,
) -> pd.DataFrame:
    """Map where the MDFA regulator passes UV and low-frequency criteria."""

    if alphas is None:
        alphas = np.linspace(0.55, 1.0, 10)
    if beta0_values is None:
        beta0_values = np.linspace(0.50, 2.50, 17)
    k = np.linspace(1e-3, k_max, points)
    base = propagator(k)
    uv_mask = k >= uv_threshold
    low_mask = k < uv_threshold
    reference_uv = float(np.trapezoid(base[uv_mask], k[uv_mask]))
    rows: list[dict[str, float | bool]] = []
    for alpha in alphas:
        for beta0 in beta0_values:
            candidate = base * mdfa_filter(k, alpha=float(alpha), beta0=float(beta0))
            uv_energy = float(np.trapezoid(candidate[uv_mask], k[uv_mask]))
            low_distortion = relative_l2(base[low_mask], candidate[low_mask])
            uv_db = uv_suppression_db(reference_uv, uv_energy)
            rows.append(
                {
                    "alpha": float(alpha),
                    "beta0": float(beta0),
                    "uv_suppression_db": uv_db,
                    "low_k_relative_distortion": low_distortion,
                    "admissible": bool(
                        uv_db >= min_uv_db and low_distortion <= max_low_k_distortion
                    ),
                }
            )
    return pd.DataFrame(rows)


def equivalent_cutoff_control(
    alphas: tuple[float, ...] = (0.55, 0.65, 0.75, 0.90),
    k_max: float = 1000.0,
    points: int = 20000,
    uv_threshold: float = 100.0,
    sharpness: float = 8.0,
) -> pd.DataFrame:
    """Calibrate a fixed cutoff to match MDFA UV energy and compare IR distortion."""

    k = np.linspace(1e-3, k_max, points)
    base = propagator(k)
    uv_mask = k >= uv_threshold
    low_mask = k < uv_threshold
    reference_uv = float(np.trapezoid(base[uv_mask], k[uv_mask]))
    rows: list[dict[str, float]] = []
    for alpha in alphas:
        mdfa_candidate = base * mdfa_filter(k, alpha=alpha)
        mdfa_uv = float(np.trapezoid(mdfa_candidate[uv_mask], k[uv_mask]))
        mdfa_low = relative_l2(base[low_mask], mdfa_candidate[low_mask])

        def cutoff_uv_delta(cutoff: float) -> float:
            candidate = base * fixed_cutoff_filter(k, cutoff=cutoff, sharpness=sharpness)
            return float(np.trapezoid(candidate[uv_mask], k[uv_mask]) - mdfa_uv)

        lower, upper = 1.0, k_max * 10.0
        try:
            equivalent_cutoff = brentq(cutoff_uv_delta, lower, upper, maxiter=200)
            cutoff_candidate = base * fixed_cutoff_filter(
                k, cutoff=equivalent_cutoff, sharpness=sharpness
            )
            cutoff_low = relative_l2(base[low_mask], cutoff_candidate[low_mask])
        except ValueError:
            equivalent_cutoff = np.nan
            cutoff_low = np.nan

        rows.append(
            {
                "alpha": alpha,
                "mdfa_uv_suppression_db": uv_suppression_db(reference_uv, mdfa_uv),
                "mdfa_low_k_distortion": mdfa_low,
                "equivalent_cutoff": float(equivalent_cutoff),
                "cutoff_low_k_distortion": float(cutoff_low),
                "cutoff_to_mdfa_low_k_ratio": float(cutoff_low / (mdfa_low + 1e-15)),
            }
        )
    return pd.DataFrame(rows)


def _feature_matrix(rows: pd.DataFrame) -> np.ndarray:
    cols = [
        "betti1",
        "degree_mean",
        "degree_std",
        "algebraic_connectivity",
        "laplacian_radius",
        "triangle_count",
    ]
    return rows[cols].to_numpy(dtype=float)


def graph_ood_diagnostics(
    seeds: tuple[int, ...] = tuple(range(1, 13)),
    nodes: int = 48,
) -> pd.DataFrame:
    """Quantify how far OOD graph priors are from the reference distribution."""

    reference_rows: list[dict[str, float | int | str]] = []
    ood_rows: list[dict[str, float | int | str]] = []
    for seed in seeds:
        reference_cases = [
            ("ref_geometric", random_geometric_graph(nodes, radius=0.24, seed=seed)),
            ("ref_small_world", watts_strogatz_graph(nodes, k=4, beta=0.18, seed=seed)),
            ("ref_cycle_chords", cycle_enriched_graph(nodes, chords=nodes // 4, seed=seed)),
        ]
        for ensemble, adjacency in reference_cases:
            reference_rows.append(graph_summary(adjacency, ensemble=ensemble, seed=seed))

        rng = np.random.default_rng(seed)
        er = nx.to_numpy_array(nx.gnp_random_graph(nodes, 0.06, seed=seed), dtype=float)
        star = nx.to_numpy_array(nx.star_graph(nodes - 1), dtype=float)
        star_perm = rng.permutation(nodes)
        star = star[star_perm][:, star_perm]
        ba = nx.to_numpy_array(nx.barabasi_albert_graph(nodes, 2, seed=seed), dtype=float)
        path = nx.to_numpy_array(nx.path_graph(nodes), dtype=float)
        path_perm = rng.permutation(nodes)
        path = path[path_perm][:, path_perm]
        ood_cases = [
            ("ood_erdos_renyi_sparse", er),
            ("ood_star", star),
            ("ood_barabasi_albert", ba),
            ("ood_path", path),
        ]
        for ensemble, adjacency in ood_cases:
            ood_rows.append(graph_summary(adjacency, ensemble=ensemble, seed=seed))

    ref = pd.DataFrame(reference_rows)
    ood = pd.DataFrame(ood_rows)
    ref_features = _feature_matrix(ref)
    mean = ref_features.mean(axis=0)
    scale = ref_features.std(axis=0) + 1e-12
    ref_scaled = (ref_features - mean) / scale

    rows: list[dict[str, float | int | str]] = []
    for ensemble, group in ood.groupby("ensemble"):
        ood_scaled = (_feature_matrix(group) - mean) / scale
        sigma = mmd_rbf_bandwidth(ref_scaled, ood_scaled)
        rows.append(
            {
                "ood_ensemble": ensemble,
                "mmd_to_reference": mmd_rbf(ref_scaled, ood_scaled, sigma=sigma),
                "mmd_kernel": "RBF",
                "mmd_bandwidth": sigma,
                "bandwidth_rule": "median pairwise distance on pooled z-scored features",
                "reference_graphs": int(len(ref)),
                "ood_graphs": int(len(group)),
                "nodes": int(nodes),
                "seed_range": f"{min(seeds)}--{max(seeds)}",
                "mean_betti1": float(group["betti1"].mean()),
                "mean_degree": float(group["degree_mean"].mean()),
                "mean_connectivity": float(group["algebraic_connectivity"].mean()),
            }
        )
    return pd.DataFrame(rows)


def graph_mmd_seed_sensitivity(
    seed_blocks: tuple[tuple[int, ...], ...] = (
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
    ),
    nodes: int = 48,
) -> pd.DataFrame:
    """MMD sensitivity to independent seed blocks for graph OOD diagnostics."""

    rows: list[dict[str, float | int | str]] = []
    for block_id, seeds in enumerate(seed_blocks, start=1):
        block = graph_ood_diagnostics(seeds=seeds, nodes=nodes)
        for row in block.to_dict(orient="records"):
            row["seed_block"] = block_id
            row["seed_range"] = f"{min(seeds)}--{max(seeds)}"
            rows.append(row)
    return pd.DataFrame(rows)
