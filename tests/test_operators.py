from __future__ import annotations

import numpy as np

from mdfa.benchmarks import (
    caputo_convergence,
    equivalent_cutoff_control,
    fpinn_ablation_benchmark,
    fpinn_architecture_benchmark,
    fpinn_multiseed_benchmark,
    fpinn_sensitivity_benchmark,
    fractional_diffusion_3d_manufactured,
    fractional_diffusion_manufactured,
    graph_family_summary,
    graph_refinement_convergence,
    graph_ood_diagnostics,
    graph_omega_size_sensitivity,
    graph_reference_protocol,
    riesz_eigen_benchmark,
    omega_nondiagonal_perturbation_sweep,
    spectral_dimension_anchors,
    spectral_ablation,
    spectral_parameter_sweep,
    spectral_pareto_points,
    spectral_pareto_summary,
)
from mdfa.graphs import cycle_enriched_graph
from mdfa.operators import omega_diagnostics, omega_operator


def test_caputo_l1_converges_on_power_law() -> None:
    table = caputo_convergence(alpha=0.65, power=3.0, sizes=(64, 128, 256))
    assert table["l2_error"].iloc[-1] < table["l2_error"].iloc[0]
    order = float(table["empirical_order"].dropna().iloc[-1])
    assert 1.25 <= order <= 1.45


def test_riesz_spectral_eigenfunctions() -> None:
    table = riesz_eigen_benchmark(order=1.4, interior_nodes=128, modes=(1, 2, 4))
    assert float(table["relative_l2_error"].max()) < 5e-11


def test_omega_is_symmetric_and_semibounded() -> None:
    adjacency = cycle_enriched_graph(n=32, chords=8, seed=7)
    omega = omega_operator(adjacency, alpha=0.7)
    diagnostics = omega_diagnostics(adjacency, alpha=0.7)
    assert np.linalg.norm(omega - omega.T) < 1e-12
    assert diagnostics.semibounded
    assert diagnostics.min_eigenvalue >= -1e-10


def test_spectral_ablation_has_finite_metrics() -> None:
    table = spectral_ablation(alphas=(0.55, 1.0), points=2048)
    numeric = table.select_dtypes(include=[float, int]).to_numpy()
    assert np.isfinite(numeric).all()
    mdfa = table[(table["alpha"] == 0.55) & (table["variant"] == "mdfa_topological")]
    base = table[(table["alpha"] == 0.55) & (table["variant"] == "unregularized")]
    assert float(mdfa["uv_suppression_db"].iloc[0]) > float(base["uv_suppression_db"].iloc[0])


def test_robustness_controls_are_finite() -> None:
    sweep = spectral_parameter_sweep(
        alphas=np.array([0.55, 1.0]), beta0_values=np.array([1.0]), points=2048
    )
    cutoff = equivalent_cutoff_control(alphas=(0.55,), points=2048)
    ood = graph_ood_diagnostics(seeds=(1, 2), nodes=24)
    assert np.isfinite(sweep.select_dtypes(include=[float, int]).to_numpy()).all()
    assert np.isfinite(cutoff.select_dtypes(include=[float, int]).to_numpy()).all()
    assert np.isfinite(ood.select_dtypes(include=[float, int]).to_numpy()).all()
    alpha_one = sweep[sweep["alpha"] == 1.0].iloc[0]
    assert abs(float(alpha_one["uv_suppression_db"])) < 1e-10


def test_fractional_diffusion_manufactured_converges() -> None:
    table = fractional_diffusion_manufactured()
    assert table["field_l2_error"].iloc[-1] < table["field_l2_error"].iloc[0]
    assert table["empirical_order"].dropna().iloc[-1] > 1.25
    assert table["field_l2_error"].iloc[-1] < 5e-5

    table_3d = fractional_diffusion_3d_manufactured()
    assert table_3d["field_l2_error"].iloc[-1] < table_3d["field_l2_error"].iloc[0]
    assert table_3d["empirical_order"].dropna().iloc[-1] > 1.25
    assert table_3d["field_l2_error"].iloc[-1] < 2e-5


def test_graph_refinement_convergence_and_pareto_are_finite() -> None:
    refinement = graph_refinement_convergence(sizes=(32, 48, 64), modes=(1, 2, 3))
    assert refinement["max_relative_eigen_error"].iloc[-1] < refinement["max_relative_eigen_error"].iloc[0]
    assert refinement["empirical_order"].dropna().iloc[-1] > 1.5

    pareto = spectral_pareto_points(points=2048)
    summary = spectral_pareto_summary(pareto)
    assert np.isfinite(pareto.select_dtypes(include=[float, int]).to_numpy()).all()
    assert np.isfinite(summary.select_dtypes(include=[float, int]).to_numpy()).all()
    assert set(summary["family"]) >= {"MDFA", "fixed cutoff", "heat kernel", "rational"}


def test_omega_nondiagonal_perturbation_exposes_psd_loss() -> None:
    table = omega_nondiagonal_perturbation_sweep(
        strengths=(0.0, 1e-6, 5e-1),
        seeds=(1,),
        nodes=24,
    )
    assert np.isfinite(table.select_dtypes(include=[float, int]).to_numpy()).all()
    assert bool(table[table["strength"] == 0.0]["psd"].all())
    assert not bool(table[table["strength"] == 5e-1]["psd"].all())


def test_external_anchors_and_fpinn_smoke_are_finite() -> None:
    anchors = spectral_dimension_anchors()
    assert float(anchors["absolute_error"].max()) < 0.02

    fpinn = fpinn_multiseed_benchmark(seeds=(3,), epochs=5, time_steps=8, space_nodes=8)
    assert np.isfinite(fpinn.select_dtypes(include=[float, int]).to_numpy()).all()
    assert set(fpinn["device"]) == {"cpu"}

    ablation = fpinn_ablation_benchmark(seeds=(3,), epochs=2, time_steps=6, space_nodes=6)
    assert set(ablation["variant"]) == {
        "weak_interior_anchor",
        "residual_only",
        "soft_standard_fpinn",
        "ic_bc_only_no_residual",
        "finite_difference_l1",
    }
    common_numeric = ablation[
        ["seed", "alpha", "space_order", "relative_l2_error", "max_abs_error", "seconds"]
    ]
    assert np.isfinite(common_numeric.to_numpy()).all()
    neural = ablation[ablation["variant"] != "finite_difference_l1"]
    neural_numeric = neural[["final_loss", "residual_mse", "loss_drop_decades", "final_grad_norm"]]
    assert np.isfinite(neural_numeric.to_numpy()).all()

    sensitivity = fpinn_sensitivity_benchmark(
        seeds=(3,), alphas=(0.65,), space_orders=(1.4,), epochs=2, time_steps=6, space_nodes=6
    )
    architecture = fpinn_architecture_benchmark(
        seeds=(3,), architectures=((2, 8),), epochs=2, time_steps=6, space_nodes=6
    )
    assert np.isfinite(sensitivity.select_dtypes(include=[float, int]).to_numpy()).all()
    assert np.isfinite(architecture.select_dtypes(include=[float, int]).to_numpy()).all()


def test_graph_protocol_and_size_sensitivity_are_finite() -> None:
    protocol = graph_reference_protocol(seeds=(1, 2), nodes=24)
    family = graph_family_summary(seeds=(1, 2), nodes=24)
    sensitivity = graph_omega_size_sensitivity(node_sizes=(24,), seeds=(1, 2), alpha_values=(0.65,))
    assert len(protocol) == 3
    assert set(family["family"]) == {"geometric", "small_world", "cycle_chords"}
    assert np.isfinite(family.select_dtypes(include=[float, int]).to_numpy()).all()
    assert np.isfinite(sensitivity.select_dtypes(include=[float, int]).to_numpy()).all()
