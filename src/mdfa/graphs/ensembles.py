"""Reference graph ensembles for MDFA topological benchmarks."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import networkx as nx
import numpy as np


def _to_adjacency(graph: nx.Graph) -> np.ndarray:
    return nx.to_numpy_array(graph, dtype=float)


def _connect_components_by_index(graph: nx.Graph) -> nx.Graph:
    graph = graph.copy()
    components = [sorted(c) for c in nx.connected_components(graph)]
    if len(components) <= 1:
        return graph
    for left, right in zip(components, components[1:]):
        graph.add_edge(left[0], right[0])
    return graph


def random_geometric_graph(n: int, radius: float, seed: int) -> np.ndarray:
    """Random geometric ensemble with forced connectivity for auditability."""

    graph = nx.random_geometric_graph(n, radius, seed=seed)
    return _to_adjacency(_connect_components_by_index(graph))


def watts_strogatz_graph(n: int, k: int, beta: float, seed: int) -> np.ndarray:
    """Small-world graph ensemble used as a controlled topology prior."""

    if k >= n:
        raise ValueError("k must be smaller than n")
    graph = nx.watts_strogatz_graph(n, k, beta, seed=seed)
    return _to_adjacency(_connect_components_by_index(graph))


def cycle_enriched_graph(n: int, chords: int, seed: int) -> np.ndarray:
    """Cycle graph with random chords for persistent-cycle sensitivity tests."""

    rng = np.random.default_rng(seed)
    graph = nx.cycle_graph(n)
    attempts = 0
    while graph.number_of_edges() < n + chords and attempts < 20 * max(chords, 1):
        i, j = rng.choice(n, size=2, replace=False)
        if abs(int(i) - int(j)) not in (1, n - 1):
            graph.add_edge(int(i), int(j))
        attempts += 1
    return _to_adjacency(graph)


def connected_components_count(adjacency: np.ndarray) -> int:
    adj = np.asarray(adjacency, dtype=float)
    n = adj.shape[0]
    seen = np.zeros(n, dtype=bool)
    count = 0
    for start in range(n):
        if seen[start]:
            continue
        count += 1
        queue: deque[int] = deque([start])
        seen[start] = True
        while queue:
            node = queue.popleft()
            for nbr in np.flatnonzero(adj[node] > 0):
                if not seen[nbr]:
                    seen[nbr] = True
                    queue.append(int(nbr))
    return count


@dataclass(frozen=True)
class GraphSummary:
    ensemble: str
    seed: int
    nodes: int
    edges: int
    components: int
    betti0: int
    betti1: int
    degree_mean: float
    degree_std: float
    algebraic_connectivity: float
    laplacian_radius: float
    triangle_count: int


def graph_summary(adjacency: np.ndarray, ensemble: str, seed: int) -> dict[str, float | int | str]:
    """Return topological and spectral graph diagnostics."""

    adj = np.asarray(adjacency, dtype=float)
    degree = adj.sum(axis=1)
    edges = int(adj.sum() // 2)
    components = connected_components_count(adj)
    lap = np.diag(degree) - adj
    eigvals = np.linalg.eigvalsh((lap + lap.T) / 2.0)
    triangles = int(round(np.trace(adj @ adj @ adj) / 6.0))
    summary = GraphSummary(
        ensemble=ensemble,
        seed=seed,
        nodes=int(adj.shape[0]),
        edges=edges,
        components=components,
        betti0=components,
        betti1=int(edges - adj.shape[0] + components),
        degree_mean=float(degree.mean()),
        degree_std=float(degree.std(ddof=0)),
        algebraic_connectivity=float(eigvals[1]) if len(eigvals) > 1 and components == 1 else 0.0,
        laplacian_radius=float(eigvals.max()),
        triangle_count=triangles,
    )
    return asdict(summary)
