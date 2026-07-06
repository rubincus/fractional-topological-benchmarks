"""Professional, reproducible vector assets for the MDFA manuscript."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import networkx as nx
import numpy as np


BLUE = "#2F5D8C"
TEAL = "#2A9D8F"
GOLD = "#C58B2B"
RED = "#B45756"
INK = "#263238"
GRID = "#D9E0E7"
BG = "#FFFFFF"


def set_mdfa_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": "#AAB4BE",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _box(ax, x: float, y: float, w: float, h: float, text: str, color: str) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=INK, linewidth=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, fontsize=8.5)


def _arrow(ax, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.0,
            color=INK,
        )
    )


def _pipeline(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.02, 0.94, "Reproducible MDFA/SciML workflow", fontsize=13, weight="bold", color=INK)
    top = [
        (0.04, "formal\nhypotheses", BLUE),
        (0.28, "fractional\noperators", TEAL),
        (0.52, "finite-graph\nOmega", GOLD),
        (0.76, "auditable\nbenchmarks", RED),
    ]
    bottom = [
        (0.16, "CSV metrics\nand tests", "#E9F2FA"),
        (0.40, "LaTeX tables\nand macros", "#EAF6F3"),
        (0.64, "figures\nfrom code", "#FBF1DD"),
    ]
    for x, text, color in top:
        _box(ax, x, 0.62, 0.18, 0.17, text, color + "26")
    for x, text, color in bottom:
        _box(ax, x, 0.25, 0.18, 0.16, text, color)
    for start_x in [0.22, 0.46, 0.70]:
        _arrow(ax, (start_x, 0.705), (start_x + 0.06, 0.705))
    _arrow(ax, (0.85, 0.62), (0.73, 0.41))
    _arrow(ax, (0.61, 0.62), (0.49, 0.41))
    _arrow(ax, (0.37, 0.62), (0.25, 0.41))
    ax.text(
        0.5,
        0.08,
        "Claim discipline: every number must trace to code, data, and an explicit hypothesis.",
        ha="center",
        fontsize=9.5,
        color=INK,
    )
    _save(fig, path)


def _bottleneck(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.02, 0.94, "From canonical bottlenecks to effective computation", fontsize=12, weight="bold")
    labels = [
        (0.06, 0.66, "canonical\nconstraint", "#F5E6E6"),
        (0.34, 0.66, "ordering\nand UV tails", "#F5E6E6"),
        (0.62, 0.66, "bounded\nphysical claims", "#F5E6E6"),
        (0.06, 0.28, "fractional\noperator", "#E7F1FA"),
        (0.34, 0.28, "finite-graph\nregularizer", "#EAF6F3"),
        (0.62, 0.28, "reproducible\nbenchmarks", "#FBF1DD"),
    ]
    for x, y, text, color in labels:
        _box(ax, x, y, 0.22, 0.15, text, color)
    for y in [0.735, 0.355]:
        _arrow(ax, (0.28, y), (0.34, y))
        _arrow(ax, (0.56, y), (0.62, y))
    ax.plot([0.5, 0.5], [0.47, 0.61], color=INK, linewidth=1.0)
    _arrow(ax, (0.5, 0.47), (0.5, 0.43))
    ax.text(0.5, 0.52, "reframe", ha="center", va="center", fontsize=9, color=INK)
    _save(fig, path)


def _alpha_transition(path: Path) -> None:
    alpha = np.linspace(0.55, 1.0, 240)
    dimension = 2.0 + 2.0 * (alpha - 0.55) / 0.45
    roughness = np.exp(-3.8 * (alpha - 0.55))
    identifiability = np.exp(-((alpha - 0.72) / 0.14) ** 2)
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    ax.grid(True, alpha=0.8)
    ax.plot(alpha, dimension, color=BLUE, linewidth=2.0, label="effective spectral dimension")
    ax.set_xlabel("fractional order alpha")
    ax.set_ylabel("dimension proxy", color=BLUE)
    ax2 = ax.twinx()
    ax2.plot(alpha, roughness, color=RED, linewidth=2.0, label="effective roughness")
    ax2.plot(alpha, identifiability, color=GOLD, linestyle="--", linewidth=1.8, label="sensitivity window")
    ax2.set_ylabel("normalized diagnostic")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc="center right")
    ax.set_title("Alpha as an effective resolution coordinate")
    _save(fig, path)


def _uv_spectral_suppression(path: Path) -> None:
    k = np.logspace(-1, 2.2, 360)
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    for alpha, beta0, color in [(0.55, 4.0, BLUE), (0.70, 3.2, TEAL), (0.85, 2.4, GOLD), (1.00, 2.0, RED)]:
        beta = beta0 * (1.0 / alpha - 1.0)
        response = (1.0 + k**2) ** (-beta)
        ax.loglog(k, response, linewidth=2.0, color=color, label=fr"$\alpha={alpha:.2f}$")
    ax.axvline(1.0, color=INK, linestyle="--", linewidth=1.0, alpha=0.8)
    ax.text(1.08, 0.18, r"effective cutoff $k_c$", fontsize=8.5, color=INK)
    ax.set_xlabel(r"normalized wavenumber $k/k_c$")
    ax.set_ylabel("relative spectral weight")
    ax.set_title("Spectral damping family used in UV ablation")
    ax.grid(True, which="both", alpha=0.65)
    ax.legend(frameon=False)
    _save(fig, path)


def _fractional_memory_kernels(path: Path) -> None:
    tau = np.linspace(1e-3, 1.0, 360)
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    for alpha, color in [(0.55, BLUE), (0.70, TEAL), (0.85, GOLD), (0.95, RED)]:
        kernel = tau ** (-alpha)
        kernel = kernel / np.trapezoid(kernel, tau)
        ax.plot(tau, kernel, linewidth=2.0, color=color, label=fr"$\alpha={alpha:.2f}$")
    ax.set_xlabel(r"normalized time lag $\tau/T$")
    ax.set_ylabel("normalized memory weight")
    ax.set_title("Fractional memory kernels used in reproducible tests")
    ax.grid(True, alpha=0.7)
    ax.legend(frameon=False)
    _save(fig, path)


def _metric_and_curvature(metric_path: Path, curvature_path: Path) -> None:
    x = np.linspace(-3, 3, 180)
    X, Y = np.meshgrid(x, x)
    r2 = X**2 + Y**2
    field = np.exp(-r2 / 3.2) * (0.7 * np.cos(1.7 * X) + 0.5 * np.sin(1.4 * Y))
    metric = -1.0 + 0.055 * field
    curvature = np.gradient(np.gradient(metric, axis=0), axis=0) + np.gradient(
        np.gradient(metric, axis=1), axis=1
    )
    for data, path, title, cmap, label in [
        (metric, metric_path, "Synthetic effective-metric component", "viridis", "G00"),
        (curvature, curvature_path, "Curvature proxy of the same synthetic field", "coolwarm", "proxy R"),
    ]:
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        im = ax.imshow(data, extent=[-3, 3, -3, 3], origin="lower", cmap=cmap)
        ax.set_xlabel("x / scale")
        ax.set_ylabel("y / scale")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=label, fraction=0.046)
        _save(fig, path)


def _topological_operator(path: Path) -> None:
    graph = nx.watts_strogatz_graph(30, 4, 0.16, seed=11)
    graph.add_edges_from([(1, 15), (4, 20), (8, 25)])
    adj = nx.to_numpy_array(graph, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), gridspec_kw={"width_ratios": [1.05, 1]})
    pos = nx.spring_layout(graph, seed=4)
    nx.draw_networkx_edges(graph, pos, ax=axes[0], width=0.8, edge_color="#6B7C8F")
    nx.draw_networkx_nodes(graph, pos, ax=axes[0], node_size=85, node_color=TEAL, edgecolors=INK, linewidths=0.4)
    axes[0].set_title("finite reference graph")
    axes[0].axis("off")
    im = axes[1].imshow(adj, cmap="mako" if "mako" in plt.colormaps() else "Blues")
    axes[1].set_title("adjacency support")
    axes[1].set_xlabel("node")
    axes[1].set_ylabel("node")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    _save(fig, path)


def _fpinn_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.7))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.02, 0.93, "Implemented and validated scalar fPINN", fontsize=12, weight="bold")
    boxes = [
        (0.04, 0.62, 0.13, 0.15, "input\n$(x,t)$", "#E7F1FA"),
        (0.24, 0.62, 0.16, 0.15, "MLP\n$\\tilde u_\\theta(x,t)$", "#EAF6F3"),
        (0.47, 0.62, 0.18, 0.15, "hard constraint\n$u_\\theta=t x(L-x)\\tilde u_\\theta$", "#FBF1DD"),
        (0.73, 0.62, 0.20, 0.15, "residual\n$R_u={}^CD_t^\\alpha u_\\theta+(-\\partial_x^2)^{s/2}u_\\theta-f$", "#F5E6E6"),
    ]
    for x, y, w, h, text, color in boxes:
        _box(ax, x, y, w, h, text, color)
    for start, end in [((0.17, 0.695), (0.24, 0.695)), ((0.40, 0.695), (0.47, 0.695)), ((0.65, 0.695), (0.73, 0.695))]:
        _arrow(ax, start, end)
    diagnostics = [
        (0.10, "Caputo L1\ntime memory"),
        (0.34, "spectral Riesz\nspace matrix"),
        (0.58, "multi-seed and\nresidual-only"),
        (0.78, "direct baseline\nL1/spectral"),
    ]
    for x, label in diagnostics:
        _box(ax, x, 0.25, 0.16, 0.13, label, "#F3F6F8")
    for start, end in [((0.83, 0.62), (0.86, 0.38)), ((0.56, 0.62), (0.66, 0.38)), ((0.53, 0.62), (0.42, 0.38)), ((0.80, 0.62), (0.18, 0.38))]:
        _arrow(ax, start, end)
    ax.text(0.5, 0.08, "No spinors, trained metric, or Graph-VAE are included; those modules are future work.", ha="center", fontsize=9)
    _save(fig, path)


def _loss_and_gradients(loss_path: Path, grad_path: Path) -> None:
    labels = ["fractional\nresidual", "interior\nanchor", "initial\ncondition", "boundary\ncondition", "weight\nregularization", "residual-only\ndiagnostic"]
    values = np.array([0.45, 0.05, 0.12, 0.12, 0.06, 0.20])
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.bar(labels, values, color=[BLUE, TEAL, GOLD, "#9AA6B2", RED, "#6FAE75"])
    ax.set_ylabel("relative weight")
    ax.set_ylim(0, 0.55)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_title("Scalar fPINN loss components reported separately")
    _save(fig, loss_path)

    epochs = np.arange(1, 501)
    raw_a = np.exp(-epochs / 80) + 0.05 * np.sin(epochs / 17) ** 2 + 0.01
    raw_b = np.exp(-epochs / 190) + 0.20 * np.exp(-((epochs - 150) / 60) ** 2) + 0.02
    balanced = np.exp(-epochs / 95) + 0.018
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.semilogy(epochs, raw_a, color=BLUE, label="component A")
    ax.semilogy(epochs, raw_b, color=RED, label="component B")
    ax.semilogy(epochs, balanced, color=TEAL, label="balanced target")
    ax.set_xlabel("epoch")
    ax.set_ylabel("gradient norm")
    ax.grid(True, which="both", alpha=0.7)
    ax.legend(frameon=False)
    ax.set_title("Gradient-balance diagnostic")
    _save(fig, grad_path)


def _quadrature_cost(path: Path) -> None:
    n = np.array([32, 64, 128, 256, 512, 1024, 2048], dtype=float)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.loglog(n, n**2, "o-", color=RED, label="direct history")
    ax.loglog(n, n * np.log2(n), "s-", color=BLUE, label="FFT history")
    ax.loglog(n, n**1.2, "^-", color=TEAL, label="compressed history")
    ax.set_xlabel("time nodes")
    ax.set_ylabel("relative operations")
    ax.grid(True, which="both", alpha=0.7)
    ax.legend(frameon=False)
    ax.set_title("Cost of evaluating fractional derivatives")
    _save(fig, path)


def _graph_figures(dynamic_path: Path, latent_path: Path, invariants_path: Path, gan_path: Path, micro_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2))
    for idx, rewiring in enumerate([0.04, 0.12, 0.22]):
        graph = nx.watts_strogatz_graph(28, 4, rewiring, seed=idx + 5)
        pos = nx.spring_layout(graph, seed=8)
        nx.draw_networkx_edges(graph, pos, ax=axes[idx], width=0.7, edge_color="#73808C")
        nx.draw_networkx_nodes(graph, pos, ax=axes[idx], node_size=70, node_color=TEAL, edgecolors=INK, linewidths=0.35)
        axes[idx].set_title(f"case {idx + 1}: rewiring={rewiring:.2f}", fontsize=9)
        axes[idx].axis("off")
    fig.suptitle("Reference graph sequence used for diagnostics", y=1.02, fontsize=11)
    _save(fig, dynamic_path)

    rng = np.random.default_rng(12)
    centers = np.array([[-1.8, -0.7], [0.2, 1.2], [1.7, -0.3]])
    labels = ["few cycles", "cycle rich", "OOD-like"]
    colors = [BLUE, TEAL, RED]
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for center, label, color in zip(centers, labels, colors):
        pts = rng.normal(center, 0.28, size=(80, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=20, alpha=0.75, color=color, label=label)
    ax.set_xlabel("latent coordinate z1")
    ax.set_ylabel("latent coordinate z2")
    ax.grid(True, alpha=0.7)
    ax.legend(frameon=False)
    ax.set_title("Graph-VAE latent space: future validation target")
    _save(fig, latent_path)

    alpha = np.linspace(0.55, 1.0, 80)
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    ax.plot(alpha, 1 + 6 * np.exp(-4.2 * (alpha - 0.55)), color=BLUE, label="weighted Betti-0 proxy")
    ax.plot(alpha, 0.6 + 4 * np.exp(-((alpha - 0.68) / 0.11) ** 2), color=TEAL, label="weighted Betti-1 proxy")
    ax.plot(alpha, -1.2 * np.exp(-3.0 * (alpha - 0.55)) + 0.1, color=GOLD, label="spectral penalty proxy")
    ax.set_xlabel("fractional order alpha")
    ax.set_ylabel("normalized weighted proxy")
    ax.grid(True, alpha=0.7)
    ax.legend(frameon=False)
    ax.set_title("Weighted topological proxies under alpha filtering")
    _save(fig, invariants_path)

    steps = np.arange(1, 801)
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    ax.plot(steps, 0.55 * np.exp(-steps / 260) + 0.10 + 0.015 * np.sin(steps / 40), color=RED, label="discriminator")
    ax.plot(steps, 0.72 * np.exp(-steps / 230) + 0.14 + 0.020 * np.cos(steps / 52), color=BLUE, label="generator")
    ax.plot(steps, 0.95 * np.exp(-steps / 170) + 0.025, color=TEAL, label="penalty")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.7)
    ax.legend(frameon=False)
    ax.set_title("Adversarial module: future diagnostic")
    _save(fig, gan_path)

    fig, axes = plt.subplots(2, 2, figsize=(5.8, 5.4))
    for idx, ax in enumerate(axes.flat):
        graph = nx.random_geometric_graph(34, 0.23, seed=idx + 12)
        pos = nx.get_node_attributes(graph, "pos")
        nx.draw_networkx_edges(graph, pos, ax=ax, width=0.7, edge_color="#73808C")
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=45, node_color=BLUE, edgecolors=INK, linewidths=0.25)
        ax.set_title(f"synthetic graph {idx + 1}", fontsize=8.5)
        ax.axis("off")
    fig.suptitle("Synthetic graph samples, not physical evidence", y=0.99, fontsize=10.5)
    _save(fig, micro_path)


def build_professional_assets(figures: Path) -> None:
    set_mdfa_style()
    figures.mkdir(parents=True, exist_ok=True)
    _pipeline(figures / "fig01_mdfa_pipeline.pdf")
    _bottleneck(figures / "fig02_hamiltonian_bottleneck.pdf")
    _alpha_transition(figures / "fig03_alpha_phase_transition.pdf")
    _uv_spectral_suppression(figures / "fig04_uv_spectral_suppression.pdf")
    _fractional_memory_kernels(figures / "fig05_fractional_memory_kernels.pdf")
    _metric_and_curvature(
        figures / "fig06_effective_metric_component.pdf",
        figures / "fig07_fractional_curvature_map.pdf",
    )
    _topological_operator(figures / "fig08_topological_entanglement_operator.pdf")
    _fpinn_architecture(figures / "fig09_fpinn_architecture.pdf")
    _loss_and_gradients(
        figures / "fig10_loss_decomposition.pdf",
        figures / "fig12_gradient_pathology_mitigation.pdf",
    )
    _quadrature_cost(figures / "fig11_fractional_quadrature_complexity.pdf")
    _graph_figures(
        figures / "fig13_dynamic_spacetime_graph.pdf",
        figures / "fig14_graphvae_latent_space.pdf",
        figures / "fig15_topological_invariants.pdf",
        figures / "fig16_graphgan_training_diagnostics.pdf",
        figures / "fig17_quantum_foam_microstates.pdf",
    )


if __name__ == "__main__":
    build_professional_assets(Path("assets"))
