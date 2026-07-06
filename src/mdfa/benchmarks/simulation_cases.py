"""Simulation-oriented benchmark cases for the MDFA manuscript."""

from __future__ import annotations

from math import gamma

import networkx as nx
import numpy as np
import pandas as pd

from mdfa.graphs import cycle_enriched_graph, random_geometric_graph, watts_strogatz_graph
from mdfa.benchmarks.spectral_regularization import (
    fixed_cutoff_filter,
    mdfa_filter,
    propagator,
)
from mdfa.metrics import relative_l2, uv_suppression_db
from mdfa.operators.fractional import caputo_power_exact
from mdfa.operators.topological import graph_laplacian, omega_diagnostics, omega_operator


def _l1_weights(alpha: float, intervals: int) -> np.ndarray:
    j = np.arange(intervals, dtype=float)
    return (j + 1.0) ** (1.0 - alpha) - j ** (1.0 - alpha)


def solve_l1_implicit_scalar(
    forcing: np.ndarray,
    times: np.ndarray,
    alpha: float,
    lambda_value: float,
    initial_value: float = 0.0,
) -> np.ndarray:
    """Solve D_t^alpha a(t) + lambda a(t) = f(t) with an implicit L1 step."""

    if times.ndim != 1 or forcing.ndim != 1 or len(times) != len(forcing):
        raise ValueError("times and forcing must be one-dimensional arrays of equal length")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    dt = np.diff(times)
    if len(dt) == 0 or not np.allclose(dt, dt[0]):
        raise ValueError("times must define a non-empty uniform grid")

    intervals = len(times) - 1
    weights = _l1_weights(alpha, intervals)
    scale = 1.0 / (gamma(2.0 - alpha) * float(dt[0]) ** alpha)
    solution = np.zeros_like(forcing, dtype=float)
    solution[0] = initial_value

    for n in range(1, intervals + 1):
        history = -weights[n - 1] * initial_value
        for m in range(1, n):
            history += (weights[n - m] - weights[n - m - 1]) * solution[m]
        solution[n] = (forcing[n] - scale * history) / (scale * weights[0] + lambda_value)
    return solution


def fractional_diffusion_manufactured(
    alpha: float = 0.65,
    space_order: float = 1.4,
    mode: int = 1,
    power: float = 3.0,
    length: float = 1.0,
    final_time: float = 1.0,
    time_steps: tuple[int, ...] = (64, 128, 256, 512),
    space_nodes: int = 128,
) -> pd.DataFrame:
    """Manufactured 1D+1 test for D_t^alpha u + (-d_xx)^(s/2) u = f."""

    x = np.arange(1, space_nodes + 1, dtype=float) * length / (space_nodes + 1)
    shape = np.sin(mode * np.pi * x / length)
    eigenvalue = (mode * np.pi / length) ** space_order
    rows: list[dict[str, float]] = []
    previous_error: float | None = None
    previous_dt: float | None = None

    for intervals in time_steps:
        times = np.linspace(0.0, final_time, intervals + 1)
        exact_coeff = times**power
        forcing = caputo_power_exact(times, alpha=alpha, power=power) + eigenvalue * exact_coeff
        numerical_coeff = solve_l1_implicit_scalar(
            forcing=forcing,
            times=times,
            alpha=alpha,
            lambda_value=eigenvalue,
            initial_value=0.0,
        )
        exact = exact_coeff[:, None] * shape[None, :]
        numerical = numerical_coeff[:, None] * shape[None, :]
        field_l2 = float(np.sqrt(np.mean((numerical - exact) ** 2)))
        max_abs = float(np.max(np.abs(numerical - exact)))
        dt_value = final_time / intervals
        order = np.nan
        if previous_error is not None and previous_dt is not None:
            order = float(np.log(previous_error / field_l2) / np.log(previous_dt / dt_value))
        rows.append(
            {
                "alpha": alpha,
                "space_order": space_order,
                "mode": mode,
                "intervals": intervals,
                "dt": dt_value,
                "space_nodes": space_nodes,
                "field_l2_error": field_l2,
                "max_abs_error": max_abs,
                "empirical_order": order,
            }
        )
        previous_error = field_l2
        previous_dt = dt_value
    return pd.DataFrame(rows)


def fractional_diffusion_3d_manufactured(
    alpha: float = 0.65,
    space_order: float = 1.4,
    power: float = 3.0,
    length: float = 1.0,
    final_time: float = 1.0,
    time_steps: tuple[int, ...] = (64, 128, 256, 512),
    space_nodes: int = 24,
) -> pd.DataFrame:
    """Separable scalar three-dimensional manufactured case on a cube."""

    grid = np.arange(1, space_nodes + 1, dtype=float) * length / (space_nodes + 1)
    sx = np.sin(np.pi * grid / length)
    shape_norm = float(np.sqrt(np.mean((sx[:, None, None] * sx[None, :, None] * sx[None, None, :]) ** 2)))
    eigenvalue = float((3.0 * np.pi**2 / length**2) ** (space_order / 2.0))
    rows: list[dict[str, float]] = []
    previous_error: float | None = None
    previous_dt: float | None = None

    for intervals in time_steps:
        times = np.linspace(0.0, final_time, intervals + 1)
        exact_coeff = times**power
        forcing = caputo_power_exact(times, alpha=alpha, power=power) + eigenvalue * exact_coeff
        numerical_coeff = solve_l1_implicit_scalar(
            forcing=forcing,
            times=times,
            alpha=alpha,
            lambda_value=eigenvalue,
            initial_value=0.0,
        )
        coeff_error = numerical_coeff - exact_coeff
        field_l2 = float(np.sqrt(np.mean(coeff_error**2)) * shape_norm)
        max_abs = float(np.max(np.abs(coeff_error)))
        dt_value = final_time / intervals
        order = np.nan
        if previous_error is not None and previous_dt is not None:
            order = float(np.log(previous_error / field_l2) / np.log(previous_dt / dt_value))
        rows.append(
            {
                "alpha": alpha,
                "space_order": space_order,
                "intervals": intervals,
                "dt": dt_value,
                "space_nodes_per_axis": space_nodes,
                "field_l2_error": field_l2,
                "max_modal_error": max_abs,
                "empirical_order": order,
            }
        )
        previous_error = field_l2
        previous_dt = dt_value
    return pd.DataFrame(rows)


def graph_refinement_convergence(
    alpha: float = 0.75,
    sizes: tuple[int, ...] = (32, 48, 64, 96, 128, 192),
    modes: tuple[int, ...] = (1, 2, 3),
) -> pd.DataFrame:
    """Refinement test for fractional cycle-graph Laplacian eigenvalues."""

    rows: list[dict[str, float]] = []
    previous_error: float | None = None
    previous_h: float | None = None
    for n in sizes:
        adjacency = nx.to_numpy_array(nx.cycle_graph(n), dtype=float)
        h = 1.0 / n
        laplacian = graph_laplacian(adjacency) / h**2
        eigenvalues = np.linalg.eigvalsh(laplacian)
        eigenvalues.sort()
        mode_errors: list[float] = []
        for mode in modes:
            discrete_pair = eigenvalues[2 * mode - 1 : 2 * mode + 1]
            discrete = float(np.mean(discrete_pair) ** alpha)
            exact = float((2.0 * np.pi * mode) ** (2.0 * alpha))
            mode_errors.append(abs(discrete - exact) / exact)
        max_error = float(max(mode_errors))
        order = np.nan
        if previous_error is not None and previous_h is not None:
            order = float(np.log(previous_error / max_error) / np.log(previous_h / h))
        rows.append(
            {
                "alpha": alpha,
                "nodes": n,
                "h": h,
                "max_relative_eigen_error": max_error,
                "mode1_relative_error": mode_errors[0],
                "mode2_relative_error": mode_errors[1],
                "mode3_relative_error": mode_errors[2],
                "empirical_order": order,
            }
        )
        previous_error = max_error
        previous_h = h
    return pd.DataFrame(rows)


def fractional_diffusion_parameter_sweep(
    alpha_values: tuple[float, ...] = (0.45, 0.65, 0.85),
    space_orders: tuple[float, ...] = (1.2, 1.4, 1.8),
    time_steps: tuple[int, ...] = (128, 256, 512),
    space_nodes: int = 128,
) -> pd.DataFrame:
    """Convergence stress test across fractional memory and spatial orders."""

    rows: list[dict[str, float]] = []
    for alpha in alpha_values:
        for space_order in space_orders:
            run = fractional_diffusion_manufactured(
                alpha=alpha,
                space_order=space_order,
                time_steps=time_steps,
                space_nodes=space_nodes,
            )
            final = run.iloc[-1]
            rows.append(
                {
                    "alpha": float(alpha),
                    "space_order": float(space_order),
                    "expected_l1_order": float(2.0 - alpha),
                    "observed_order": float(final["empirical_order"]),
                    "order_defect": float(abs(final["empirical_order"] - (2.0 - alpha))),
                    "final_l2_error": float(final["field_l2_error"]),
                    "final_max_abs_error": float(final["max_abs_error"]),
                    "finest_time_steps": int(final["intervals"]),
                    "space_nodes": int(space_nodes),
                }
            )
    return pd.DataFrame(rows)


def graph_refinement_alpha_sweep(
    alpha_values: tuple[float, ...] = (0.50, 0.75, 1.00),
    sizes: tuple[int, ...] = (32, 48, 64, 96, 128, 192),
    modes: tuple[int, ...] = (1, 2, 3),
) -> pd.DataFrame:
    """Cycle-graph refinement stress test over several graph fractional orders."""

    rows: list[dict[str, float | int]] = []
    for alpha in alpha_values:
        run = graph_refinement_convergence(alpha=alpha, sizes=sizes, modes=modes)
        final = run.iloc[-1]
        rows.append(
            {
                "alpha_g": float(alpha),
                "observed_order": float(final["empirical_order"]),
                "final_max_relative_error": float(final["max_relative_eigen_error"]),
                "final_nodes": int(final["nodes"]),
                "modes_checked": int(len(modes)),
            }
        )
    return pd.DataFrame(rows)


def _cycle_laplacian_eigenvalues(nodes: int) -> np.ndarray:
    adjacency = nx.to_numpy_array(nx.cycle_graph(nodes), dtype=float)
    h = 1.0 / nodes
    return np.linalg.eigvalsh(graph_laplacian(adjacency) / h**2)


def spectral_dimension_anchors(
    times_count: int = 18,
    cycle_nodes: int = 192,
    torus_side: int = 24,
) -> pd.DataFrame:
    """Estimate spectral dimension for known S1 and T2 graph limits."""

    cases: list[tuple[str, int, np.ndarray, float, float]] = []
    eig_cycle = _cycle_laplacian_eigenvalues(cycle_nodes)
    cases.append(("cycle S1", 1, eig_cycle, 8.0 / cycle_nodes**2, 2.5e-2))

    eig_1d = _cycle_laplacian_eigenvalues(torus_side)
    eig_torus = (eig_1d[:, None] + eig_1d[None, :]).ravel()
    cases.append(("torus T2", 2, eig_torus, 8.0 / torus_side**2, 4.0e-2))

    rows: list[dict[str, float | str | int]] = []
    for name, expected, eigvals, t_min, t_max in cases:
        times = np.geomspace(t_min, t_max, times_count)
        heat_trace = np.array([np.mean(np.exp(-t * eigvals)) for t in times])
        slope, intercept = np.polyfit(np.log(times), np.log(heat_trace), deg=1)
        observed = float(-2.0 * slope)
        rows.append(
            {
                "anchor": name,
                "expected_dimension": expected,
                "observed_dimension": observed,
                "absolute_error": abs(observed - expected),
                "time_min": float(t_min),
                "time_max": float(t_max),
                "fit_intercept": float(intercept),
            }
        )
    return pd.DataFrame(rows)


def _reference_graph_cases(seed: int, nodes: int) -> list[tuple[str, np.ndarray]]:
    return [
        ("geometric", random_geometric_graph(nodes, radius=0.24, seed=seed)),
        ("small_world", watts_strogatz_graph(nodes, k=4, beta=0.18, seed=seed)),
        ("cycle_chords", cycle_enriched_graph(nodes, chords=nodes // 4, seed=seed)),
    ]


def _signed_edge_perturbation(adjacency: np.ndarray, seed: int) -> np.ndarray:
    """Return a symmetric signed edge perturbation with spectral norm one."""

    rng = np.random.default_rng(seed)
    mask = np.triu(np.asarray(adjacency, dtype=bool), k=1)
    perturbation = np.zeros_like(adjacency, dtype=float)
    perturbation[mask] = rng.normal(size=int(mask.sum()))
    perturbation = perturbation + perturbation.T
    eigvals = np.linalg.eigvalsh((perturbation + perturbation.T) / 2.0)
    norm = float(np.max(np.abs(eigvals)))
    if norm == 0.0:
        return perturbation
    return perturbation / norm


def omega_nondiagonal_perturbation_sweep(
    alpha: float = 0.70,
    strengths: tuple[float, ...] = (
        0.0,
        1.0e-6,
        1.0e-5,
        1.0e-4,
        1.0e-3,
        1.0e-2,
        5.0e-2,
        1.0e-1,
        2.5e-1,
        5.0e-1,
    ),
    seeds: tuple[int, ...] = (1, 2, 3, 4, 5),
    nodes: int = 48,
) -> pd.DataFrame:
    """Audit how signed non-diagonal perturbations affect positivity of Omega."""

    rows: list[dict[str, float | int | str | bool]] = []
    for seed in seeds:
        for ensemble, adjacency in _reference_graph_cases(seed, nodes):
            base = omega_operator(adjacency, alpha=alpha)
            base_min = float(np.linalg.eigvalsh(base).min())
            signed = _signed_edge_perturbation(adjacency, seed=10_000 + seed)
            perturb_min = float(np.linalg.eigvalsh(signed).min())
            perturb_norm = float(np.linalg.norm(signed, ord=2))
            for strength in strengths:
                candidate = (base + strength * signed)
                candidate = (candidate + candidate.T) / 2.0
                eigvals = np.linalg.eigvalsh(candidate)
                min_eigen = float(eigvals.min())
                rows.append(
                    {
                        "ensemble": ensemble,
                        "seed": seed,
                        "nodes": nodes,
                        "alpha": alpha,
                        "strength": strength,
                        "base_min_eigenvalue": base_min,
                        "perturbation_min_eigenvalue": perturb_min,
                        "perturbation_spectral_norm": perturb_norm,
                        "min_eigenvalue": min_eigen,
                        "psd": bool(min_eigen >= -1e-10),
                    }
                )
    return pd.DataFrame(rows)


def _heat_filter(k: np.ndarray, tau: float, scale: float) -> np.ndarray:
    return np.exp(-tau * (k / scale) ** 2)


def _rational_filter(k: np.ndarray, cutoff: float, power: float) -> np.ndarray:
    return (1.0 + (k / cutoff) ** 2) ** (-power)


def spectral_pareto_points(
    k_max: float = 1000.0,
    points: int = 12000,
    uv_threshold: float = 100.0,
) -> pd.DataFrame:
    """Generate UV/IR trade-off points for MDFA and stronger spectral baselines."""

    k = np.linspace(1e-3, k_max, points)
    base = propagator(k)
    uv_mask = k >= uv_threshold
    low_mask = k < uv_threshold
    reference_uv = float(np.trapezoid(base[uv_mask], k[uv_mask]))
    rows: list[dict[str, float | str]] = []

    def append_point(family: str, parameter: str, filt: np.ndarray) -> None:
        candidate = base * filt
        uv_energy = float(np.trapezoid(candidate[uv_mask], k[uv_mask]))
        rows.append(
            {
                "family": family,
                "parameter": parameter,
                "uv_suppression_db": uv_suppression_db(reference_uv, uv_energy),
                "low_k_relative_distortion": relative_l2(base[low_mask], candidate[low_mask]),
            }
        )

    for alpha in np.linspace(0.55, 1.0, 10):
        for beta0 in np.linspace(0.5, 3.0, 16):
            append_point(
                "MDFA",
                f"alpha={alpha:.2f}, beta0={beta0:.2f}",
                mdfa_filter(k, alpha=float(alpha), beta0=float(beta0)),
            )
    for cutoff in np.geomspace(30.0, 800.0, 45):
        append_point(
            "fixed cutoff",
            f"kc={cutoff:.1f}",
            fixed_cutoff_filter(k, cutoff=float(cutoff), sharpness=8.0),
        )
    for tau in np.geomspace(1e-4, 1e2, 55):
        append_point("heat kernel", f"tau={tau:.2e}", _heat_filter(k, float(tau), uv_threshold))
    for cutoff in np.geomspace(30.0, 800.0, 24):
        for power in (0.5, 1.0, 2.0, 4.0):
            append_point(
                "rational",
                f"kc={cutoff:.1f}, p={power:.1f}",
                _rational_filter(k, float(cutoff), power),
            )
    return pd.DataFrame(rows)


def spectral_pareto_summary(
    pareto: pd.DataFrame,
    max_low_k_distortion: float = 2.0e-2,
) -> pd.DataFrame:
    """Select the best UV suppression per family under an IR distortion budget."""

    rows: list[dict[str, float | str | int]] = []
    for family, group in pareto.groupby("family"):
        admissible = group[group["low_k_relative_distortion"] <= max_low_k_distortion]
        if admissible.empty:
            best = group.sort_values("low_k_relative_distortion").iloc[0]
            admissible_count = 0
        else:
            best = admissible.sort_values("uv_suppression_db", ascending=False).iloc[0]
            admissible_count = int(len(admissible))
        rows.append(
            {
                "family": family,
                "best_parameter": str(best["parameter"]),
                "best_uv_suppression_db": float(best["uv_suppression_db"]),
                "low_k_relative_distortion": float(best["low_k_relative_distortion"]),
                "admissible_points": admissible_count,
            }
        )
    return pd.DataFrame(rows).sort_values("best_uv_suppression_db", ascending=False)


def spectral_ir_budget_sensitivity(
    pareto: pd.DataFrame | None = None,
    budgets: tuple[float, ...] = (1.0e-2, 2.0e-2, 5.0e-2),
) -> pd.DataFrame:
    """Report Pareto winners under several explicit IR distortion budgets."""

    if pareto is None:
        pareto = spectral_pareto_points()
    rows: list[dict[str, float | str | int]] = []
    for budget in budgets:
        summary = spectral_pareto_summary(pareto, max_low_k_distortion=budget)
        for row in summary.to_dict(orient="records"):
            row["ir_budget"] = float(budget)
            rows.append(row)
    return pd.DataFrame(rows)


def alpha_decoupling_ablation(
    cases: tuple[tuple[str, float, float, float], ...] = (
        ("coupled baseline", 0.65, 0.70, 0.70),
        ("lower memory", 0.55, 0.70, 0.70),
        ("higher memory", 0.85, 0.70, 0.70),
        ("lower spatial order", 0.65, 0.60, 0.70),
        ("higher spatial order", 0.65, 0.90, 0.70),
        ("lower graph order", 0.65, 0.70, 0.55),
        ("higher graph order", 0.65, 0.70, 1.00),
    ),
    solver_time_steps: int = 128,
    solver_space_nodes: int = 64,
    graph_nodes: int = 48,
    graph_seed: int = 3,
) -> pd.DataFrame:
    """Partial ablation of temporal, spatial and graph fractional parameters.

    The spatial column uses alpha_x=s/2, where the scalar PDE uses
    (-Delta)^(s/2). This is a diagnostic decoupling only; it does not fit
    independent parameters to external data.
    """

    adjacency = random_geometric_graph(graph_nodes, radius=0.24, seed=graph_seed)
    rows: list[dict[str, float | int | str | bool]] = []
    for label, alpha_t, alpha_x, alpha_g in cases:
        space_order = 2.0 * alpha_x
        solver = fractional_diffusion_manufactured(
            alpha=alpha_t,
            space_order=space_order,
            time_steps=(solver_time_steps,),
            space_nodes=solver_space_nodes,
        ).iloc[0]
        omega = omega_diagnostics(adjacency, alpha=alpha_g)
        rows.append(
            {
                "case": label,
                "alpha_t": float(alpha_t),
                "alpha_x": float(alpha_x),
                "alpha_g": float(alpha_g),
                "space_order_s": float(space_order),
                "solver_l2_error": float(solver["field_l2_error"]),
                "solver_max_abs_error": float(solver["max_abs_error"]),
                "omega_min_eigenvalue": omega.min_eigenvalue,
                "omega_condition_proxy": omega.condition_proxy,
                "omega_semibounded": omega.semibounded,
                "graph_nodes": int(graph_nodes),
                "graph_seed": int(graph_seed),
            }
        )
    return pd.DataFrame(rows)
