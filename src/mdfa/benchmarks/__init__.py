"""Benchmark suites for MDFA reproducibility."""

from .manufactured import (
    caputo_convergence,
    graph_family_summary,
    graph_omega_sweep,
    graph_omega_size_sensitivity,
    graph_reference_protocol,
    graph_reference_summaries,
    riesz_eigen_benchmark,
)
from .fpinn_training import (
    finite_difference_1d_baseline,
    fpinn_ablation_benchmark,
    fpinn_architecture_benchmark,
    fpinn_multiseed_benchmark,
    fpinn_grid_benchmark,
    fpinn_sensitivity_benchmark,
    train_fpinn_1d_seed,
)
from .robustness import (
    equivalent_cutoff_control,
    graph_ood_diagnostics,
    graph_mmd_seed_sensitivity,
    spectral_parameter_sweep,
)
from .simulation_cases import (
    fractional_diffusion_manufactured,
    fractional_diffusion_3d_manufactured,
    fractional_diffusion_parameter_sweep,
    graph_refinement_alpha_sweep,
    graph_refinement_convergence,
    omega_nondiagonal_perturbation_sweep,
    spectral_dimension_anchors,
    spectral_pareto_points,
    spectral_pareto_summary,
    spectral_ir_budget_sensitivity,
    alpha_decoupling_ablation,
)
from .spectral_regularization import spectral_ablation

__all__ = [
    "caputo_convergence",
    "equivalent_cutoff_control",
    "finite_difference_1d_baseline",
    "fpinn_ablation_benchmark",
    "fpinn_architecture_benchmark",
    "fpinn_multiseed_benchmark",
    "fpinn_grid_benchmark",
    "fpinn_sensitivity_benchmark",
    "fractional_diffusion_3d_manufactured",
    "fractional_diffusion_manufactured",
    "fractional_diffusion_parameter_sweep",
    "graph_refinement_alpha_sweep",
    "graph_refinement_convergence",
    "graph_ood_diagnostics",
    "graph_mmd_seed_sensitivity",
    "graph_omega_sweep",
    "graph_family_summary",
    "graph_omega_size_sensitivity",
    "graph_reference_protocol",
    "graph_reference_summaries",
    "omega_nondiagonal_perturbation_sweep",
    "riesz_eigen_benchmark",
    "spectral_dimension_anchors",
    "spectral_ablation",
    "spectral_parameter_sweep",
    "spectral_pareto_points",
    "spectral_pareto_summary",
    "spectral_ir_budget_sensitivity",
    "alpha_decoupling_ablation",
    "train_fpinn_1d_seed",
]
