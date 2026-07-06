"""Manufactured-solution and finite-graph benchmark routines."""

from __future__ import annotations

import pandas as pd
import numpy as np

from mdfa.graphs import (
    cycle_enriched_graph,
    graph_summary,
    random_geometric_graph,
    watts_strogatz_graph,
)
from mdfa.operators import (
    apply_riesz_spectral,
    caputo_l1,
    caputo_power_exact,
    omega_diagnostics,
)


def caputo_convergence(
    alpha: float = 0.65,
    power: float = 3.0,
    final_time: float = 1.0,
    sizes: tuple[int, ...] = (64, 128, 256, 512),
) -> pd.DataFrame:
    """L2 convergence for D_t^alpha t^p using Caputo L1."""

    rows: list[dict[str, float]] = []
    previous_error: float | None = None
    previous_dt: float | None = None
    for intervals in sizes:
        times = np.linspace(0.0, final_time, intervals + 1)
        values = times**power
        numerical = caputo_l1(values, times, alpha)
        exact = caputo_power_exact(times, alpha, power)
        mask = times > 4.0 / intervals
        error = float(np.sqrt(np.mean((numerical[mask] - exact[mask]) ** 2)))
        dt = final_time / intervals
        order = np.nan
        if previous_error is not None and previous_dt is not None:
            order = float(np.log(previous_error / error) / np.log(previous_dt / dt))
        rows.append(
            {
                "alpha": alpha,
                "power": power,
                "intervals": intervals,
                "dt": dt,
                "l2_error": error,
                "empirical_order": order,
            }
        )
        previous_error = error
        previous_dt = dt
    return pd.DataFrame(rows)


def riesz_eigen_benchmark(
    order: float = 1.4,
    length: float = 1.0,
    interior_nodes: int = 256,
    modes: tuple[int, ...] = (1, 2, 4, 8),
) -> pd.DataFrame:
    """Check the spectral Riesz operator on known sine eigenfunctions."""

    x = np.arange(1, interior_nodes + 1, dtype=float) * length / (interior_nodes + 1)
    rows: list[dict[str, float]] = []
    for mode in modes:
        u = np.sin(mode * np.pi * x / length)
        numerical = apply_riesz_spectral(u, length=length, order=order)
        expected_eigenvalue = (mode * np.pi / length) ** order
        exact = expected_eigenvalue * u
        rel_error = float(np.linalg.norm(numerical - exact) / np.linalg.norm(exact))
        rows.append(
            {
                "order": order,
                "interior_nodes": interior_nodes,
                "mode": mode,
                "expected_eigenvalue": expected_eigenvalue,
                "relative_l2_error": rel_error,
            }
        )
    return pd.DataFrame(rows)


def _graph_cases(seed: int, nodes: int = 48) -> list[tuple[str, np.ndarray]]:
    return [
        ("geometric", random_geometric_graph(nodes, radius=0.24, seed=seed)),
        ("small_world", watts_strogatz_graph(nodes, k=4, beta=0.18, seed=seed)),
        ("cycle_chords", cycle_enriched_graph(nodes, chords=nodes // 4, seed=seed)),
    ]


def graph_reference_protocol(
    seeds: tuple[int, ...] = tuple(range(1, 13)),
    nodes: int = 48,
) -> pd.DataFrame:
    """Return the exact graph-family generation protocol."""

    seed_text = f"{min(seeds)}--{max(seeds)}"
    return pd.DataFrame(
        [
            {
                "family": "geometric",
                "graphs": len(seeds),
                "nodes": nodes,
                "seed_range": seed_text,
                "parameters": "connected random geometric; radius 0.24",
                "normalization": "degree, beta1, connectivity, radius, triangles; z-scored before MMD",
            },
            {
                "family": "small_world",
                "graphs": len(seeds),
                "nodes": nodes,
                "seed_range": seed_text,
                "parameters": "Watts-Strogatz; k=4; beta 0.18",
                "normalization": "same z-scored invariant vector",
            },
            {
                "family": "cycle_chords",
                "graphs": len(seeds),
                "nodes": nodes,
                "seed_range": seed_text,
                "parameters": "cycle plus floor(|V|/4) non-neighbor chords",
                "normalization": "same z-scored invariant vector",
            },
        ]
    )


def graph_reference_summaries(
    seeds: tuple[int, ...] = tuple(range(1, 13)),
    nodes: int = 48,
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for seed in seeds:
        for ensemble, adjacency in _graph_cases(seed, nodes=nodes):
            rows.append(graph_summary(adjacency, ensemble=ensemble, seed=seed))
    return pd.DataFrame(rows)


def graph_omega_sweep(
    alpha_values: tuple[float, ...] = (0.55, 0.70, 0.85, 1.00),
    seeds: tuple[int, ...] = tuple(range(1, 13)),
    nodes: int = 48,
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str | bool]] = []
    for seed in seeds:
        for ensemble, adjacency in _graph_cases(seed, nodes=nodes):
            for alpha in alpha_values:
                diagnostics = omega_diagnostics(adjacency, alpha=alpha)
                rows.append(
                    {
                        "ensemble": ensemble,
                        "seed": seed,
                        "alpha": diagnostics.alpha,
                        "nodes": diagnostics.nodes,
                        "symmetry_error": diagnostics.symmetry_error,
                        "min_eigenvalue": diagnostics.min_eigenvalue,
                        "max_eigenvalue": diagnostics.max_eigenvalue,
                        "condition_proxy": diagnostics.condition_proxy,
                        "semibounded": diagnostics.semibounded,
                    }
                )
    return pd.DataFrame(rows)


def graph_family_summary(
    seeds: tuple[int, ...] = tuple(range(1, 13)),
    nodes: int = 48,
) -> pd.DataFrame:
    """Aggregate graph-family diagnostics with uncertainty."""

    graphs = graph_reference_summaries(seeds=seeds, nodes=nodes)
    rows: list[dict[str, float | int | str]] = []
    for ensemble, group in graphs.groupby("ensemble"):
        rows.append(
            {
                "family": ensemble,
                "graphs": int(len(group)),
                "nodes": int(group["nodes"].iloc[0]),
                "degree_mean": float(group["degree_mean"].mean()),
                "degree_std_between_graphs": float(group["degree_mean"].std(ddof=1)),
                "within_graph_degree_std": float(group["degree_std"].mean()),
                "betti1_mean": float(group["betti1"].mean()),
                "betti1_std": float(group["betti1"].std(ddof=1)),
                "connectivity_mean": float(group["algebraic_connectivity"].mean()),
                "connectivity_std": float(group["algebraic_connectivity"].std(ddof=1)),
                "triangles_mean": float(group["triangle_count"].mean()),
                "triangles_std": float(group["triangle_count"].std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def graph_omega_size_sensitivity(
    node_sizes: tuple[int, ...] = (32, 48, 64, 96, 128),
    seeds: tuple[int, ...] = tuple(range(1, 9)),
    alpha_values: tuple[float, ...] = (0.55, 0.70, 0.85, 1.00),
) -> pd.DataFrame:
    """Sensitivity of Omega stability to graph size and ensemble family."""

    rows: list[dict[str, float | int | str]] = []
    for nodes in node_sizes:
        sweep = graph_omega_sweep(alpha_values=alpha_values, seeds=seeds, nodes=nodes)
        for (ensemble, alpha), group in sweep.groupby(["ensemble", "alpha"]):
            rows.append(
                {
                    "nodes": int(nodes),
                    "family": ensemble,
                    "alpha": float(alpha),
                    "cases": int(len(group)),
                    "min_eigenvalue_worst": float(group["min_eigenvalue"].min()),
                    "min_eigenvalue_mean": float(group["min_eigenvalue"].mean()),
                    "semibounded_rate": float(group["semibounded"].mean()),
                    "condition_proxy_mean": float(group["condition_proxy"].mean()),
                }
            )
    return pd.DataFrame(rows)

