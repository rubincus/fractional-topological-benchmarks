"""Finite-graph operators for the topological MDFA module."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _adjacency(adjacency: np.ndarray) -> np.ndarray:
    array = np.asarray(adjacency, dtype=float)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if not np.all(np.isfinite(array)):
        raise ValueError("adjacency contains non-finite entries")
    if not np.allclose(array, array.T, atol=1e-12):
        raise ValueError("adjacency must be symmetric")
    array = array.copy()
    np.fill_diagonal(array, 0.0)
    return array


def graph_laplacian(adjacency: np.ndarray, normalized: bool = False) -> np.ndarray:
    """Return the combinatorial or symmetric normalized graph Laplacian."""

    adj = _adjacency(adjacency)
    degree = adj.sum(axis=1)
    if not normalized:
        return np.diag(degree) - adj
    inv_sqrt = np.zeros_like(degree)
    positive = degree > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    scale = np.diag(inv_sqrt)
    return np.eye(adj.shape[0]) - scale @ adj @ scale


def fractional_graph_laplacian(
    adjacency: np.ndarray,
    alpha: float,
    normalized: bool = False,
    eigen_tol: float = 1e-12,
) -> np.ndarray:
    """Fractional graph Laplacian L_G^alpha by spectral functional calculus."""

    if alpha <= 0:
        raise ValueError("alpha must be positive")
    lap = graph_laplacian(adjacency, normalized=normalized)
    eigvals, eigvecs = np.linalg.eigh((lap + lap.T) / 2.0)
    eigvals = np.where(eigvals < eigen_tol, 0.0, eigvals)
    powered = eigvals**alpha
    return (eigvecs * powered) @ eigvecs.T


def triangle_counts(adjacency: np.ndarray) -> np.ndarray:
    """Return per-node triangle counts for a simple undirected graph."""

    adj = _adjacency(adjacency)
    return np.diag(adj @ adj @ adj) / 2.0


def omega_operator(
    adjacency: np.ndarray,
    alpha: float,
    eta0: float = 1e-6,
    eta_lap: float = 1.0,
    eta_triangles: float = 0.05,
    eta_degree: float = 0.02,
    normalized_laplacian: bool = False,
) -> np.ndarray:
    """Construct a symmetric semibounded finite-graph Omega^(alpha).

    With non-negative coefficients, Omega is a positive semidefinite graph
    fractional Laplacian plus bounded diagonal topological penalties and a small
    identity floor eta0. This is the finite-dimensional setting required by the
    manuscript before making any continuum-limit claim.
    """

    if min(eta0, eta_lap, eta_triangles, eta_degree) < 0:
        raise ValueError("all eta coefficients must be non-negative")
    adj = _adjacency(adjacency)
    n = adj.shape[0]
    omega = eta0 * np.eye(n)
    omega += eta_lap * fractional_graph_laplacian(
        adj, alpha=alpha, normalized=normalized_laplacian
    )

    triangles = triangle_counts(adj)
    if triangles.max(initial=0.0) > 0:
        triangles = triangles / triangles.max()
    degree = adj.sum(axis=1)
    degree_penalty = (degree - degree.mean()) ** 2
    if degree_penalty.max(initial=0.0) > 0:
        degree_penalty = degree_penalty / degree_penalty.max()

    omega += np.diag(eta_triangles * triangles + eta_degree * degree_penalty)
    return (omega + omega.T) / 2.0


@dataclass(frozen=True)
class OmegaDiagnostics:
    nodes: int
    alpha: float
    symmetry_error: float
    min_eigenvalue: float
    max_eigenvalue: float
    condition_proxy: float
    semibounded: bool


def omega_diagnostics(adjacency: np.ndarray, alpha: float, **kwargs: float) -> OmegaDiagnostics:
    """Compute audit metrics used in unit tests and paper tables."""

    omega = omega_operator(adjacency, alpha=alpha, **kwargs)
    eigvals = np.linalg.eigvalsh(omega)
    symmetry = float(np.linalg.norm(omega - omega.T, ord="fro"))
    positive = eigvals[eigvals > 1e-12]
    condition = float(eigvals.max() / positive.min()) if len(positive) else float("inf")
    return OmegaDiagnostics(
        nodes=int(omega.shape[0]),
        alpha=float(alpha),
        symmetry_error=symmetry,
        min_eigenvalue=float(eigvals.min()),
        max_eigenvalue=float(eigvals.max()),
        condition_proxy=condition,
        semibounded=bool(eigvals.min() >= -1e-10),
    )
