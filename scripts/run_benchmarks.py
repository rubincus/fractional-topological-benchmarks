"""Run the reproducible MDFA/SciML benchmark suite.

This script is the main regeneration entry point for the manuscript tables and
figures. It intentionally runs on CPU; the fPINN benchmark uses a small
PyTorch/CPU training loop with fixed seeds.
"""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from mdfa.benchmarks import (
    caputo_convergence,
    equivalent_cutoff_control,
    fpinn_ablation_benchmark,
    fpinn_architecture_benchmark,
    fpinn_grid_benchmark,
    fpinn_multiseed_benchmark,
    fpinn_sensitivity_benchmark,
    fractional_diffusion_3d_manufactured,
    fractional_diffusion_manufactured,
    fractional_diffusion_parameter_sweep,
    graph_family_summary,
    graph_refinement_alpha_sweep,
    graph_refinement_convergence,
    graph_mmd_seed_sensitivity,
    graph_ood_diagnostics,
    graph_omega_sweep,
    graph_omega_size_sensitivity,
    graph_reference_protocol,
    graph_reference_summaries,
    omega_nondiagonal_perturbation_sweep,
    riesz_eigen_benchmark,
    spectral_dimension_anchors,
    spectral_ablation,
    spectral_parameter_sweep,
    spectral_pareto_points,
    spectral_pareto_summary,
    spectral_ir_budget_sensitivity,
    alpha_decoupling_ablation,
)
from professional_assets import build_professional_assets, set_mdfa_style


def _sem(series: pd.Series) -> float:
    values = series.dropna().to_numpy(dtype=float)
    if len(values) <= 1:
        return 0.0
    return float(values.std(ddof=1) / np.sqrt(len(values)))


def _ci95_halfwidth(series: pd.Series) -> float:
    values = series.dropna().to_numpy(dtype=float)
    if len(values) <= 1:
        return 0.0
    return float(scipy_stats.t.ppf(0.975, len(values) - 1) * _sem(series))


def _format_seconds(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "--"
    if seconds < 1.0e-3:
        return f"{seconds:.2e}"
    if seconds < 0.1:
        return f"{seconds:.4f}"
    return f"{seconds:.2f}"


def _package_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "not installed"


def _blas_lapack_summary() -> str:
    try:
        config = getattr(np.__config__, "CONFIG", {})
        if isinstance(config, dict):
            blas = config.get("Build Dependencies", {}).get("blas", {})
            lapack = config.get("Build Dependencies", {}).get("lapack", {})
            blas_name = blas.get("name") or blas.get("found") or "unknown"
            lapack_name = lapack.get("name") or lapack.get("found") or "unknown"
            return f"BLAS={blas_name}; LAPACK={lapack_name}"
    except Exception:
        pass
    return "reported by NumPy runtime; see local np.__config__"


def environment_report() -> pd.DataFrame:
    """Return hardware and software metadata for reproducibility."""

    cpu = platform.processor() or platform.machine() or "unknown"
    rows = [
        ("operating system", platform.platform()),
        ("machine", platform.machine()),
        ("CPU", cpu),
        ("Python", sys.version.split()[0]),
        ("NumPy", np.__version__),
        ("SciPy", _package_version("scipy")),
        ("Pandas", pd.__version__),
        ("Matplotlib", matplotlib.__version__),
        ("PyTorch", _package_version("torch")),
        ("PyTorch device", "cpu"),
        ("default fPINN precision", "float64"),
        ("BLAS/LAPACK", _blas_lapack_summary()),
    ]
    return pd.DataFrame(rows, columns=["item", "value"])


def _write_summary_macros(
    caputo: pd.DataFrame,
    riesz: pd.DataFrame,
    omega: pd.DataFrame,
    spectral: pd.DataFrame,
    graphs: pd.DataFrame,
    sweep: pd.DataFrame,
    cutoff: pd.DataFrame,
    ood: pd.DataFrame,
    diffusion: pd.DataFrame,
    diffusion3d: pd.DataFrame,
    solver_parameter_sweep: pd.DataFrame,
    refinement: pd.DataFrame,
    graph_refinement_alpha: pd.DataFrame,
    omega_perturb: pd.DataFrame,
    spectral_dim: pd.DataFrame,
    pareto_summary: pd.DataFrame,
    fpinn: pd.DataFrame,
    fpinn_ablation: pd.DataFrame,
    fpinn_sensitivity: pd.DataFrame,
    fpinn_architecture: pd.DataFrame,
    graph_family: pd.DataFrame,
    graph_size_sensitivity: pd.DataFrame,
    runtime: pd.DataFrame,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def sci_math(value: float, digits: int = 1) -> str:
        if not np.isfinite(value):
            return r"\mathrm{n/a}"
        mantissa, exponent = f"{value:.{digits}e}".split("e")
        return rf"\ensuremath{{{mantissa}\times10^{{{int(exponent)}}}}}"

    final_order = float(caputo["empirical_order"].dropna().iloc[-1])
    final_caputo_error = float(caputo["l2_error"].iloc[-1])
    max_riesz_error = float(riesz["relative_l2_error"].max())
    max_symmetry = float(omega["symmetry_error"].max())
    min_omega = float(omega["min_eigenvalue"].min())
    semibounded_rate = float(omega["semibounded"].mean())
    mdfa_055 = spectral[
        (spectral["variant"] == "mdfa_topological") & (np.isclose(spectral["alpha"], 0.55))
    ].iloc[0]
    fixed_055 = spectral[
        (spectral["variant"] == "fixed_cutoff") & (np.isclose(spectral["alpha"], 0.55))
    ].iloc[0]
    mean_betti = float(graphs["betti1"].mean())
    std_betti = float(graphs["betti1"].std(ddof=1))
    admissible_rate = float(sweep["admissible"].mean())
    cutoff_055 = cutoff[np.isclose(cutoff["alpha"], 0.55)].iloc[0]
    ood_max = float(ood["mmd_to_reference"].max())
    diffusion_order = float(diffusion["empirical_order"].dropna().iloc[-1])
    diffusion_error = float(diffusion["field_l2_error"].iloc[-1])
    diffusion3d_order = float(diffusion3d["empirical_order"].dropna().iloc[-1])
    diffusion3d_error = float(diffusion3d["field_l2_error"].iloc[-1])
    solver_sweep_min_order = float(solver_parameter_sweep["observed_order"].min())
    solver_sweep_max_defect = float(solver_parameter_sweep["order_defect"].max())
    solver_sweep_max_error = float(solver_parameter_sweep["final_l2_error"].max())
    refinement_order = float(refinement["empirical_order"].dropna().iloc[-1])
    refinement_error = float(refinement["max_relative_eigen_error"].iloc[-1])
    graph_alpha_min_order = float(graph_refinement_alpha["observed_order"].min())
    graph_alpha_max_error = float(graph_refinement_alpha["final_max_relative_error"].max())
    omega_failed = omega_perturb[~omega_perturb["psd"]]
    first_omega_loss = float(omega_failed["strength"].min()) if not omega_failed.empty else float("nan")
    omega_psd_1e2 = float(
        omega_perturb[np.isclose(omega_perturb["strength"], 1.0e-2)]["psd"].mean()
    )
    omega_perturb_worst = float(omega_perturb["min_eigenvalue"].min())
    spectral_dim_max_error = float(spectral_dim["absolute_error"].max())
    pareto_best = pareto_summary.iloc[0]
    pareto_mdfa = pareto_summary[pareto_summary["family"] == "MDFA"].iloc[0]
    fpinn_mean = float(fpinn["relative_l2_error"].mean())
    fpinn_std = float(fpinn["relative_l2_error"].std(ddof=1))
    fpinn_ci95 = _ci95_halfwidth(fpinn["relative_l2_error"])
    fpinn_max = float(fpinn["relative_l2_error"].max())
    fpinn_residual = float(fpinn["residual_mse"].mean())
    residual_only = fpinn_ablation[fpinn_ablation["variant"] == "residual_only"]
    soft_standard = fpinn_ablation[fpinn_ablation["variant"] == "soft_standard_fpinn"]
    ic_bc_only = fpinn_ablation[fpinn_ablation["variant"] == "ic_bc_only_no_residual"]
    fd_baseline = fpinn_ablation[fpinn_ablation["variant"] == "finite_difference_l1"].iloc[0]
    fpinn_residual_only_mean = float(residual_only["relative_l2_error"].mean())
    fpinn_soft_standard_mean = float(soft_standard["relative_l2_error"].mean())
    fpinn_ic_bc_only_mean = float(ic_bc_only["relative_l2_error"].mean())
    fd_baseline_rel = float(fd_baseline["relative_l2_error"])
    sensitivity_summary = (
        fpinn_sensitivity.groupby(["alpha", "space_order"])["relative_l2_error"]
        .mean()
        .reset_index()
    )
    sensitivity_worst = sensitivity_summary.sort_values("relative_l2_error", ascending=False).iloc[0]
    architecture_summary = (
        fpinn_architecture.groupby(["hidden_layers", "hidden_width"])
        .agg(mean_error=("relative_l2_error", "mean"), mean_seconds=("seconds", "mean"))
        .reset_index()
    )
    architecture_best = architecture_summary.sort_values("mean_error").iloc[0]
    graph_count = int(graph_family["graphs"].sum())
    graph_size_worst = float(graph_size_sensitivity["min_eigenvalue_worst"].min())
    runtime_total = float(runtime["seconds"].sum())
    text = "\n".join(
        [
            "% Auto-generated by scripts/run_benchmarks.py",
            rf"\newcommand{{\MDFACaputoOrder}}{{{final_order:.2f}}}",
            rf"\newcommand{{\MDFACaputoError}}{{{final_caputo_error:.2e}}}",
            rf"\newcommand{{\MDFARieszMaxError}}{{{max_riesz_error:.2e}}}",
            rf"\newcommand{{\MDFAOmegaSymmetry}}{{{max_symmetry:.2e}}}",
            rf"\newcommand{{\MDFAOmegaMinEigen}}{{{min_omega:.2e}}}",
            rf"\newcommand{{\MDFAOmegaSemiboundedRate}}{{{100.0 * semibounded_rate:.0f}\%}}",
            rf"\newcommand{{\MDFAUvSuppression}}{{{float(mdfa_055['uv_suppression_db']):.2f}}}",
            rf"\newcommand{{\MDFALowKDistortion}}{{{float(mdfa_055['low_k_relative_distortion']):.2e}}}",
            rf"\newcommand{{\MDFAFixedCutoffLowK}}{{{float(fixed_055['low_k_relative_distortion']):.2e}}}",
            rf"\newcommand{{\MDFAMeanBettiOne}}{{{mean_betti:.1f} $\pm$ {std_betti:.1f}}}",
            rf"\newcommand{{\MDFAAdmissibleSweepRate}}{{{100.0 * admissible_rate:.1f}\%}}",
            rf"\newcommand{{\MDFAEquivalentCutoff}}{{{float(cutoff_055['equivalent_cutoff']):.1f}}}",
            rf"\newcommand{{\MDFAEquivalentCutoffLowK}}{{{float(cutoff_055['cutoff_low_k_distortion']):.2e}}}",
            rf"\newcommand{{\MDFAEquivalentCutoffRatio}}{{{float(cutoff_055['cutoff_to_mdfa_low_k_ratio']):.2f}}}",
            rf"\newcommand{{\MDFAOODMaxMMD}}{{{ood_max:.2f}}}",
            rf"\newcommand{{\MDFADiffusionOrder}}{{{diffusion_order:.2f}}}",
            rf"\newcommand{{\MDFADiffusionError}}{{{diffusion_error:.2e}}}",
            rf"\newcommand{{\MDFAThreeDOrder}}{{{diffusion3d_order:.2f}}}",
            rf"\newcommand{{\MDFAThreeDError}}{{{diffusion3d_error:.2e}}}",
            rf"\newcommand{{\MDFASolverSweepMinOrder}}{{{solver_sweep_min_order:.2f}}}",
            rf"\newcommand{{\MDFASolverSweepMaxDefect}}{{{solver_sweep_max_defect:.2f}}}",
            rf"\newcommand{{\MDFASolverSweepMaxError}}{{{solver_sweep_max_error:.2e}}}",
            rf"\newcommand{{\MDFAGraphRefinementOrder}}{{{refinement_order:.2f}}}",
            rf"\newcommand{{\MDFAGraphRefinementError}}{{{refinement_error:.2e}}}",
            rf"\newcommand{{\MDFAGraphAlphaMinOrder}}{{{graph_alpha_min_order:.2f}}}",
            rf"\newcommand{{\MDFAGraphAlphaMaxError}}{{{graph_alpha_max_error:.2e}}}",
            rf"\newcommand{{\MDFAOmegaPerturbFirstLoss}}{{{sci_math(first_omega_loss)}}}",
            rf"\newcommand{{\MDFAOmegaPerturbPSDRateAtOneEMinusTwo}}{{{100.0 * omega_psd_1e2:.0f}\%}}",
            rf"\newcommand{{\MDFAOmegaPerturbWorstMin}}{{{omega_perturb_worst:.2e}}}",
            rf"\newcommand{{\MDFASpectralDimMaxError}}{{{spectral_dim_max_error:.2e}}}",
            rf"\newcommand{{\MDFAParetoBestFamily}}{{{pareto_best['family']}}}",
            rf"\newcommand{{\MDFAParetoBestUV}}{{{float(pareto_best['best_uv_suppression_db']):.2f}}}",
            rf"\newcommand{{\MDFAParetoMDFABestUV}}{{{float(pareto_mdfa['best_uv_suppression_db']):.2f}}}",
            rf"\newcommand{{\MDFAFPINNSeeds}}{{{len(fpinn)}}}",
            rf"\newcommand{{\MDFAFPINNRelMean}}{{{fpinn_mean:.2e}}}",
            rf"\newcommand{{\MDFAFPINNRelStd}}{{{fpinn_std:.2e}}}",
            rf"\newcommand{{\MDFAFPINNRelCI}}{{{fpinn_ci95:.2e}}}",
            rf"\newcommand{{\MDFAFPINNRelMax}}{{{fpinn_max:.2e}}}",
            rf"\newcommand{{\MDFAFPINNResidual}}{{{fpinn_residual:.2e}}}",
            rf"\newcommand{{\MDFAFPINNResidualOnlyRelMean}}{{{fpinn_residual_only_mean:.2e}}}",
            rf"\newcommand{{\MDFAFPINNSoftStandardRelMean}}{{{fpinn_soft_standard_mean:.2e}}}",
            rf"\newcommand{{\MDFAFPINNICBCOnlyRelMean}}{{{fpinn_ic_bc_only_mean:.2e}}}",
            rf"\newcommand{{\MDFAFPINNSoftICBCRelMean}}{{{fpinn_ic_bc_only_mean:.2e}}}",
            rf"\newcommand{{\MDFAFDBaselineRel}}{{{fd_baseline_rel:.2e}}}",
            rf"\newcommand{{\MDFAFPINNSensitivityWorst}}{{{float(sensitivity_worst['relative_l2_error']):.2e}}}",
            rf"\newcommand{{\MDFAFPINNSensitivityWorstAlpha}}{{{float(sensitivity_worst['alpha']):.2f}}}",
            rf"\newcommand{{\MDFAFPINNSensitivityWorstS}}{{{float(sensitivity_worst['space_order']):.2f}}}",
            rf"\newcommand{{\MDFAFPINNBestArchitecture}}{{{int(architecture_best['hidden_layers'])}x{int(architecture_best['hidden_width'])}}}",
            rf"\newcommand{{\MDFAFPINNBestArchError}}{{{float(architecture_best['mean_error']):.2e}}}",
            rf"\newcommand{{\MDFAGraphReferenceGraphs}}{{{graph_count}}}",
            rf"\newcommand{{\MDFAGraphSizeWorstMinEigen}}{{{graph_size_worst:.2e}}}",
            rf"\newcommand{{\MDFARuntimeTotal}}{{{runtime_total:.1f}}}",
            "",
        ]
    )
    path.write_text(text, encoding="utf-8")


def _write_latex_tables(
    caputo: pd.DataFrame,
    spectral: pd.DataFrame,
    omega: pd.DataFrame,
    cutoff: pd.DataFrame,
    ood: pd.DataFrame,
    sweep: pd.DataFrame,
    diffusion: pd.DataFrame,
    diffusion3d: pd.DataFrame,
    refinement: pd.DataFrame,
    omega_perturb: pd.DataFrame,
    spectral_dim: pd.DataFrame,
    pareto_summary: pd.DataFrame,
    fpinn: pd.DataFrame,
    fpinn_ablation: pd.DataFrame,
    fpinn_sensitivity: pd.DataFrame,
    fpinn_architecture: pd.DataFrame,
    graph_protocol: pd.DataFrame,
    graph_family: pd.DataFrame,
    graph_size_sensitivity: pd.DataFrame,
    environment: pd.DataFrame,
    runtime: pd.DataFrame,
    out: Path,
) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def force_here(path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        text = text.replace("\\begin{table}\n", "\\begin{table}[H]\n")
        path.write_text(text, encoding="utf-8")

    caputo_tail = caputo.copy()
    caputo_tail["empirical_order"] = caputo_tail["empirical_order"].map(
        lambda x: "--" if pd.isna(x) else f"{x:.2f}"
    )
    caputo_tail["dt"] = caputo_tail["dt"].map(lambda x: f"{x:.4f}")
    caputo_tail["l2_error"] = caputo_tail["l2_error"].map(lambda x: f"{x:.2e}")
    caputo_tail = caputo_tail[["intervals", "dt", "l2_error", "empirical_order"]].rename(
        columns={
            "intervals": "$N_t$",
            "dt": "$\\Delta t$",
            "l2_error": "$L_2$ error",
            "empirical_order": "order",
        }
    )
    caputo_path = out / "tab_caputo_convergence.tex"
    caputo_tail.to_latex(
        caputo_path,
        index=False,
        escape=False,
        caption="Manufactured Caputo L1 convergence for $D_t^\\alpha t^p$.",
        label="tab:caputo-convergence",
    )
    force_here(caputo_path)

    spec = spectral[spectral["alpha"].isin([0.55, 0.75, 1.0])].copy()
    spec["variant"] = spec["variant"].map(
        {
            "unregularized": "unregularized",
            "fractional_only": "fractional only",
            "mdfa_topological": "MDFA topological",
            "fixed_cutoff": "fixed cutoff",
        }
    )
    spec["total_energy"] = spec["total_energy"].map(lambda x: f"{x:.3e}")
    spec["uv_energy"] = spec["uv_energy"].map(lambda x: f"{x:.3e}")
    spec["uv_suppression_db"] = spec["uv_suppression_db"].map(lambda x: f"{x:.2f}")
    spec["low_k_relative_distortion"] = spec["low_k_relative_distortion"].map(lambda x: f"{x:.2e}")
    spec["alpha"] = spec["alpha"].map(lambda x: f"{x:.2f}")
    spec = spec.rename(
        columns={
            "alpha": "$\\alpha$",
            "variant": "variant",
            "total_energy": "total energy",
            "uv_energy": "UV energy",
            "uv_suppression_db": "$S_{\\mathrm{UV}}$ dB",
            "low_k_relative_distortion": "low-$k$ distortion",
        }
    )
    spec_path = out / "tab_spectral_ablation.tex"
    spec.to_latex(
        spec_path,
        index=False,
        escape=False,
        caption="UV spectral ablation: MDFA against baselines.",
        label="tab:spectral-ablation",
    )
    force_here(spec_path)

    omega_summary = (
        omega.groupby(["ensemble", "alpha"])
        .agg(
            min_eigenvalue=("min_eigenvalue", "min"),
            symmetry_error=("symmetry_error", "max"),
            semibounded=("semibounded", "mean"),
        )
        .reset_index()
    )
    omega_summary["ensemble"] = omega_summary["ensemble"].map(
        {
            "geometric": "geometric",
            "small_world": "small-world",
            "cycle_chords": "cycle+chords",
        }
    )
    omega_summary["min_eigenvalue"] = omega_summary["min_eigenvalue"].map(lambda x: f"{x:.2e}")
    omega_summary["symmetry_error"] = omega_summary["symmetry_error"].map(lambda x: f"{x:.2e}")
    omega_summary["semibounded"] = omega_summary["semibounded"].map(lambda x: f"{100*x:.0f}\\%")
    omega_summary["alpha"] = omega_summary["alpha"].map(lambda x: f"{x:.2f}")
    omega_summary = omega_summary.rename(
        columns={
            "ensemble": "ensemble",
            "alpha": "$\\alpha$",
            "min_eigenvalue": "$\\lambda_{\\min}$",
            "symmetry_error": "symmetry error",
            "semibounded": "semibounded",
        }
    )
    omega_path = out / "tab_omega_diagnostics.tex"
    omega_summary.to_latex(
        omega_path,
        index=False,
        escape=False,
        caption="Finite diagnostics of $\\widehat{\\Omega}^{(\\alpha)}$ on reference graphs.",
        label="tab:omega-diagnostics",
    )
    force_here(omega_path)

    cutoff_table = cutoff.copy()
    for col in [
        "mdfa_uv_suppression_db",
        "mdfa_low_k_distortion",
        "equivalent_cutoff",
        "cutoff_low_k_distortion",
        "cutoff_to_mdfa_low_k_ratio",
    ]:
        cutoff_table[col] = cutoff_table[col].map(
            lambda x: f"{x:.2e}" if abs(float(x)) < 1e-2 else f"{x:.2f}"
        )
    cutoff_table["alpha"] = cutoff_table["alpha"].map(lambda x: f"{x:.2f}")
    cutoff_table = cutoff_table.rename(
        columns={
            "alpha": "$\\alpha$",
            "mdfa_uv_suppression_db": "MDFA $S_{\\mathrm{UV}}$ dB",
            "mdfa_low_k_distortion": "MDFA low-$k$",
            "equivalent_cutoff": "equiv. cutoff",
            "cutoff_low_k_distortion": "cutoff low-$k$",
            "cutoff_to_mdfa_low_k_ratio": "low-$k$ ratio",
        }
    )
    cutoff_path = out / "tab_equivalent_cutoff.tex"
    cutoff_table.to_latex(
        cutoff_path,
        index=False,
        escape=False,
        caption="Equivalent fixed-cutoff control calibrated by UV energy.",
        label="tab:equivalent-cutoff",
    )
    force_here(cutoff_path)

    ood_labels = {
        "ood_erdos_renyi_sparse": "sparse Erdos-Renyi",
        "ood_star": "star graph",
        "ood_barabasi_albert": "Barabasi-Albert",
        "ood_path": "path graph",
    }
    ood_table = ood[[
        "ood_ensemble",
        "mmd_to_reference",
        "mean_betti1",
        "mean_degree",
        "mean_connectivity",
    ]].copy()
    ood_table["ood_ensemble"] = ood_table["ood_ensemble"].map(ood_labels)
    for col in ["mmd_to_reference", "mean_betti1", "mean_degree", "mean_connectivity"]:
        ood_table[col] = ood_table[col].map(lambda x: f"{x:.2f}")
    ood_table = ood_table.rename(
        columns={
            "ood_ensemble": "OOD ensemble",
            "mmd_to_reference": "MMD to reference",
            "mean_betti1": "mean $\\beta_1$",
            "mean_degree": "mean degree",
            "mean_connectivity": "mean $\\lambda_2$",
        }
    )
    ood_path = out / "tab_graph_ood.tex"
    ood_table.to_latex(
        ood_path,
        index=False,
        escape=False,
        caption="OOD graph diagnostic against the reference distribution.",
        label="tab:graph-ood",
    )
    force_here(ood_path)

    sweep_summary = (
        sweep.groupby("alpha")
        .agg(
            admissible_rate=("admissible", "mean"),
            max_uv_suppression_db=("uv_suppression_db", "max"),
            min_low_k_distortion=("low_k_relative_distortion", "min"),
        )
        .reset_index()
    )
    sweep_summary["alpha"] = sweep_summary["alpha"].map(lambda x: f"{x:.2f}")
    sweep_summary["admissible_rate"] = sweep_summary["admissible_rate"].map(lambda x: f"{100*x:.0f}\\%")
    sweep_summary["max_uv_suppression_db"] = sweep_summary["max_uv_suppression_db"].map(lambda x: f"{x:.2f}")
    sweep_summary["min_low_k_distortion"] = sweep_summary["min_low_k_distortion"].map(lambda x: f"{x:.2e}")
    sweep_summary = sweep_summary.rename(
        columns={
            "alpha": "$\\alpha$",
            "admissible_rate": "admissible $\\beta_0$",
            "max_uv_suppression_db": "max $S_{\\mathrm{UV}}$ dB",
            "min_low_k_distortion": "min low-$k$",
        }
    )
    sweep_path = out / "tab_parameter_sweep.tex"
    sweep_summary.to_latex(
        sweep_path,
        index=False,
        escape=False,
        caption="Summary of the $(\\alpha,\\beta_0)$ parameter sweep.",
        label="tab:parameter-sweep",
    )
    force_here(sweep_path)

    diffusion_table = diffusion.copy()
    diffusion_table["dt"] = diffusion_table["dt"].map(lambda x: f"{x:.4f}")
    diffusion_table["field_l2_error"] = diffusion_table["field_l2_error"].map(lambda x: f"{x:.2e}")
    diffusion_table["max_abs_error"] = diffusion_table["max_abs_error"].map(lambda x: f"{x:.2e}")
    diffusion_table["empirical_order"] = diffusion_table["empirical_order"].map(
        lambda x: "--" if pd.isna(x) else f"{x:.2f}"
    )
    diffusion_table = diffusion_table[["intervals", "dt", "field_l2_error", "max_abs_error", "empirical_order"]].rename(
        columns={
            "intervals": "$N_t$",
            "dt": "$\\Delta t$",
            "field_l2_error": "$L_2$ field",
            "max_abs_error": "$L_\\infty$",
            "empirical_order": "order",
        }
    )
    diffusion_path = out / "tab_fractional_diffusion.tex"
    diffusion_table.to_latex(
        diffusion_path,
        index=False,
        escape=False,
        caption="Manufactured 1D+1 fractional-diffusion simulation.",
        label="tab:fractional-diffusion",
    )
    force_here(diffusion_path)

    diffusion3d_table = diffusion3d.copy()
    diffusion3d_table["dt"] = diffusion3d_table["dt"].map(lambda x: f"{x:.4f}")
    diffusion3d_table["field_l2_error"] = diffusion3d_table["field_l2_error"].map(lambda x: f"{x:.2e}")
    diffusion3d_table["max_modal_error"] = diffusion3d_table["max_modal_error"].map(lambda x: f"{x:.2e}")
    diffusion3d_table["empirical_order"] = diffusion3d_table["empirical_order"].map(
        lambda x: "--" if pd.isna(x) else f"{x:.2f}"
    )
    diffusion3d_table = diffusion3d_table[
        ["intervals", "dt", "field_l2_error", "max_modal_error", "empirical_order"]
    ].rename(
        columns={
            "intervals": "$N_t$",
            "dt": "$\\Delta t$",
            "field_l2_error": "$L_2$ field",
            "max_modal_error": "$L_\\infty$ modal",
            "empirical_order": "order",
        }
    )
    diffusion3d_path = out / "tab_fractional_diffusion_3d.tex"
    diffusion3d_table.to_latex(
        diffusion3d_path,
        index=False,
        escape=False,
        caption="Manufactured separable scalar three-dimensional case with a Dirichlet mode.",
        label="tab:fractional-diffusion-3d",
    )
    force_here(diffusion3d_path)

    refinement_table = refinement.copy()
    refinement_table["h"] = refinement_table["h"].map(lambda x: f"{x:.4f}")
    refinement_table["max_relative_eigen_error"] = refinement_table["max_relative_eigen_error"].map(lambda x: f"{x:.2e}")
    refinement_table["empirical_order"] = refinement_table["empirical_order"].map(
        lambda x: "--" if pd.isna(x) else f"{x:.2f}"
    )
    refinement_table = refinement_table[["nodes", "h", "max_relative_eigen_error", "empirical_order"]].rename(
        columns={
            "nodes": "$|V|$",
            "h": "$h$",
            "max_relative_eigen_error": "max spectral error",
            "empirical_order": "order",
        }
    )
    refinement_path = out / "tab_graph_refinement.tex"
    refinement_table.to_latex(
        refinement_path,
        index=False,
        escape=False,
        caption="Spectral convergence under cycle-graph refinement.",
        label="tab:graph-refinement",
    )
    force_here(refinement_path)

    perturb_summary = (
        omega_perturb.groupby("strength")
        .agg(
            mean_min_eigen=("min_eigenvalue", "mean"),
            worst_min_eigen=("min_eigenvalue", "min"),
            psd_rate=("psd", "mean"),
        )
        .reset_index()
    )
    perturb_summary["strength"] = perturb_summary["strength"].map(lambda x: f"{x:.1e}")
    perturb_summary["mean_min_eigen"] = perturb_summary["mean_min_eigen"].map(lambda x: f"{x:.2e}")
    perturb_summary["worst_min_eigen"] = perturb_summary["worst_min_eigen"].map(lambda x: f"{x:.2e}")
    perturb_summary["psd_rate"] = perturb_summary["psd_rate"].map(lambda x: f"{100*x:.0f}\\%")
    perturb_summary = perturb_summary.rename(
        columns={
            "strength": "$\\epsilon$",
            "mean_min_eigen": "mean $\\lambda_{\\min}$",
            "worst_min_eigen": "worst $\\lambda_{\\min}$",
            "psd_rate": "PSD rate",
        }
    )
    perturb_path = out / "tab_omega_nondiagonal.tex"
    perturb_summary.to_latex(
        perturb_path,
        index=False,
        escape=False,
        caption="Sensitivity of $\\widehat{\\Omega}^{(\\alpha)}$ to a normalized symmetric non-diagonal perturbation.",
        label="tab:omega-nondiagonal",
    )
    force_here(perturb_path)

    spectral_dim_table = spectral_dim.copy()
    for col in ["observed_dimension", "absolute_error"]:
        spectral_dim_table[col] = spectral_dim_table[col].map(lambda x: f"{x:.3f}" if col == "observed_dimension" else f"{x:.2e}")
    spectral_dim_table = spectral_dim_table[["anchor", "expected_dimension", "observed_dimension", "absolute_error"]].rename(
        columns={
            "anchor": "anchor",
            "expected_dimension": "expected $d_s$",
            "observed_dimension": "observed $d_s$",
            "absolute_error": "abs. error",
        }
    )
    spectral_dim_path = out / "tab_spectral_dimension.tex"
    spectral_dim_table.to_latex(
        spectral_dim_path,
        index=False,
        escape=False,
        caption="External spectral-dimension anchors in known limits.",
        label="tab:spectral-dimension",
    )
    force_here(spectral_dim_path)

    graph_protocol_path = out / "tab_graph_protocol.tex"
    protocol_lines = [
        "\\begin{table}[H]",
        "\\caption{Reference graph generation protocol used for invariants, MMD, and $\\widehat{\\Omega}^{(\\alpha)}$ diagnostics.}",
        "\\label{tab:graph-protocol}",
        "\\centering",
        "\\small",
        "\\begin{tabular}{p{0.13\\textwidth}rrp{0.31\\textwidth}p{0.24\\textwidth}}",
        "\\toprule",
        "family & graphs & $|V|$ & parameters & invariant normalization\\\\",
        "\\midrule",
    ]
    family_labels = {
        "geometric": "geometric",
        "small_world": "small-world",
        "cycle_chords": "cycle+chords",
    }
    latex_escape = lambda value: str(value).replace("_", "\\_")
    latex_family = lambda value: family_labels.get(str(value), latex_escape(value))
    for _, row in graph_protocol.iterrows():
        protocol_lines.append(
            f"{latex_family(row['family'])} & {int(row['graphs'])} & {int(row['nodes'])} & "
            f"{latex_escape(row['parameters'])} & {latex_escape(row['normalization'])}\\\\"
        )
    protocol_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    graph_protocol_path.write_text("\n".join(protocol_lines), encoding="utf-8")

    graph_family_table = graph_family.copy()
    graph_family_table["family"] = graph_family_table["family"].map(latex_family)
    for col in [
        "degree_mean",
        "degree_std_between_graphs",
        "within_graph_degree_std",
        "betti1_mean",
        "betti1_std",
        "connectivity_mean",
        "connectivity_std",
    ]:
        graph_family_table[col] = graph_family_table[col].map(lambda x: f"{x:.2f}")
    graph_family_table = graph_family_table[
        [
            "family",
            "graphs",
            "nodes",
            "degree_mean",
            "within_graph_degree_std",
            "betti1_mean",
            "connectivity_mean",
        ]
    ].rename(
        columns={
            "family": "family",
            "graphs": "graphs",
            "nodes": "$|V|$",
            "degree_mean": "mean degree",
            "within_graph_degree_std": "within-graph degree SD",
            "betti1_mean": "mean $\\beta_1$",
            "connectivity_mean": "mean $\\lambda_2$",
        }
    )
    graph_family_path = out / "tab_graph_family_summary.tex"
    graph_family_table.to_latex(
        graph_family_path,
        index=False,
        escape=False,
        caption="Reference graph-family summary. Values are means over fixed seeds.",
        label="tab:graph-family-summary",
    )
    force_here(graph_family_path)

    graph_size_table = (
        graph_size_sensitivity.groupby(["nodes", "family"])
        .agg(
            worst_min_eigen=("min_eigenvalue_worst", "min"),
            min_psd_rate=("semibounded_rate", "min"),
            mean_condition=("condition_proxy_mean", "mean"),
        )
        .reset_index()
    )
    graph_size_table["worst_min_eigen"] = graph_size_table["worst_min_eigen"].map(lambda x: f"{x:.2e}")
    graph_size_table["min_psd_rate"] = graph_size_table["min_psd_rate"].map(lambda x: f"{100*x:.0f}\\%")
    graph_size_table["mean_condition"] = graph_size_table["mean_condition"].map(lambda x: f"{x:.2e}")
    graph_size_table["family"] = graph_size_table["family"].map(latex_family)
    graph_size_table = graph_size_table.rename(
        columns={
            "nodes": "$|V|$",
            "family": "family",
            "worst_min_eigen": "worst $\\lambda_{\\min}$",
            "min_psd_rate": "min PSD rate",
            "mean_condition": "mean condition proxy",
        }
    )
    graph_size_path = out / "tab_graph_size_sensitivity.tex"
    graph_size_table.to_latex(
        graph_size_path,
        index=False,
        escape=False,
        caption="Sensitivity of $\\widehat{\\Omega}^{(\\alpha)}$ stability to graph size and family.",
        label="tab:graph-size-sensitivity",
    )
    force_here(graph_size_path)

    pareto_path = out / "tab_pareto_baselines.tex"
    lines = [
        "\\begin{table}[H]",
        "\\caption{Best UV suppression by family under IR budget $\\delta_{\\mathrm{IR}}\\le 2\\times10^{-2}$.}",
        "\\label{tab:pareto-baselines}",
        "\\centering",
        "\\begin{tabular}{p{0.18\\textwidth}p{0.28\\textwidth}rrr}",
        "\\toprule",
        "family & parameter & UV dB & low-$k$ & points\\\\",
        "\\midrule",
    ]
    for _, row in pareto_summary.iterrows():
        lines.append(
            f"{row['family']} & {row['best_parameter']} & "
            f"{float(row['best_uv_suppression_db']):.2f} & "
            f"{float(row['low_k_relative_distortion']):.2e} & "
            f"{int(row['admissible_points'])}\\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    pareto_path.write_text("\n".join(lines), encoding="utf-8")

    hyper_rows = [
        {
            "quantity": "architecture",
            "value": f"{int(fpinn['hidden_layers'].iloc[0])} hidden layers, {int(fpinn['hidden_width'].iloc[0])} neurons per layer",
        },
        {"quantity": "activation", "value": str(fpinn["activation"].iloc[0])},
        {"quantity": "precision", "value": str(fpinn["dtype"].iloc[0])},
        {"quantity": "optimizer", "value": "Adam"},
        {"quantity": "learning rate", "value": f"{float(fpinn['learning_rate'].iloc[0]):.1e}"},
        {"quantity": "collocation grid", "value": f"{int(fpinn['time_steps'].iloc[0]) + 1} time nodes x {int(fpinn['space_nodes'].iloc[0])} interior nodes"},
        {"quantity": "epochs", "value": str(int(fpinn["epochs"].iloc[0]))},
        {"quantity": "weights", "value": "$w_R=1$, $w_A=5\\times10^{-2}$, hard IC/BC for the main run"},
        {"quantity": "stopping rule", "value": "fixed epoch budget; no early stopping"},
    ]
    hyper_path = out / "tab_fpinn_hyperparameters.tex"
    pd.DataFrame(hyper_rows).to_latex(
        hyper_path,
        index=False,
        escape=False,
        caption="Scalar fPINN hyperparameters for the main multi-seed run.",
        label="tab:fpinn-hyperparameters",
    )
    force_here(hyper_path)

    fpinn_table = fpinn.copy()
    for col in [
        "final_loss",
        "residual_mse",
        "relative_l2_error",
        "max_abs_error",
        "loss_drop_decades",
        "final_grad_norm",
    ]:
        fpinn_table[col] = fpinn_table[col].map(lambda x: f"{x:.2e}")
    fpinn_table["seconds"] = fpinn_table["seconds"].map(_format_seconds)
    fpinn_table = fpinn_table[
        [
            "seed",
            "epochs",
            "relative_l2_error",
            "residual_mse",
            "loss_drop_decades",
            "final_grad_norm",
            "seconds",
        ]
    ].rename(
        columns={
            "seed": "seed",
            "epochs": "epochs",
            "relative_l2_error": "$L_2$ rel.",
            "residual_mse": "MSE residual",
            "loss_drop_decades": "loss drop",
            "final_grad_norm": "grad norm",
            "seconds": "s CPU",
        }
    )
    fpinn_path = out / "tab_fpinn_multiseed.tex"
    fpinn_table.to_latex(
        fpinn_path,
        index=False,
        escape=False,
        caption="CPU fPINN 1D+1 training with multiple seeds.",
        label="tab:fpinn-multiseed",
    )
    force_here(fpinn_path)

    ablation_rows = []
    variant_order = [
        "weak_interior_anchor",
        "residual_only",
        "soft_standard_fpinn",
        "ic_bc_only_no_residual",
        "finite_difference_l1",
    ]
    variant_labels = {
        "weak_interior_anchor": "weak interior anchor",
        "residual_only": "residual only",
        "soft_standard_fpinn": "soft standard fPINN",
        "ic_bc_only_no_residual": "IC/BC only, no residual",
        "finite_difference_l1": "finite differences L1",
    }
    for variant in variant_order:
        group = fpinn_ablation[fpinn_ablation["variant"] == variant]
        rel = group["relative_l2_error"]
        residual = group["residual_mse"].dropna()
        seconds = group["seconds"].dropna()
        ablation_rows.append(
            {
                "variant": variant_labels[variant],
                "runs": len(group),
                "mean rel. $L_2$": f"{float(rel.mean()):.2e}",
                "$L_2$ rel. max": f"{float(rel.max()):.2e}",
                "MSE residual": "--" if residual.empty else f"{float(residual.mean()):.2e}",
                "mean CPU s": "--" if seconds.empty else _format_seconds(float(seconds.mean())),
            }
        )
    ablation_path = out / "tab_fpinn_ablation.tex"
    pd.DataFrame(ablation_rows).to_latex(
        ablation_path,
        index=False,
        escape=False,
        caption="fPINN ablation: weak anchor, residual-only hard constraints, standard soft fPINN, no-residual IC/BC-only, and direct baseline.",
        label="tab:fpinn-ablation",
    )
    force_here(ablation_path)

    sensitivity_summary = (
        fpinn_sensitivity.groupby(["alpha", "space_order"])
        .agg(
            runs=("relative_l2_error", "count"),
            mean_rel_l2=("relative_l2_error", "mean"),
            sem_rel_l2=("relative_l2_error", _sem),
            mean_loss_drop=("loss_drop_decades", "mean"),
        )
        .reset_index()
    )
    sensitivity_summary["alpha"] = sensitivity_summary["alpha"].map(lambda x: f"{x:.2f}")
    sensitivity_summary["space_order"] = sensitivity_summary["space_order"].map(lambda x: f"{x:.2f}")
    sensitivity_summary["mean_rel_l2"] = sensitivity_summary["mean_rel_l2"].map(lambda x: f"{x:.2e}")
    sensitivity_summary["sem_rel_l2"] = sensitivity_summary["sem_rel_l2"].map(lambda x: f"{x:.2e}")
    sensitivity_summary["mean_loss_drop"] = sensitivity_summary["mean_loss_drop"].map(lambda x: f"{x:.2f}")
    sensitivity_summary = sensitivity_summary.rename(
        columns={
            "alpha": "$\\alpha$",
            "space_order": "$s$",
            "runs": "runs",
            "mean_rel_l2": "mean rel. $L_2$",
            "sem_rel_l2": "SEM",
            "mean_loss_drop": "loss drop",
        }
    )
    sensitivity_path = out / "tab_fpinn_sensitivity.tex"
    sensitivity_summary.to_latex(
        sensitivity_path,
        index=False,
        escape=False,
        caption="fPINN robustness check over fractional memory order $\\alpha$ and spatial order $s$.",
        label="tab:fpinn-sensitivity",
    )
    force_here(sensitivity_path)

    architecture_summary = (
        fpinn_architecture.groupby(["hidden_layers", "hidden_width"])
        .agg(
            runs=("relative_l2_error", "count"),
            parameters=("parameter_count", "mean"),
            mean_rel_l2=("relative_l2_error", "mean"),
            sem_rel_l2=("relative_l2_error", _sem),
            mean_seconds=("seconds", "mean"),
        )
        .reset_index()
    )
    architecture_summary["architecture"] = architecture_summary.apply(
        lambda row: f"{int(row['hidden_layers'])}x{int(row['hidden_width'])}", axis=1
    )
    architecture_summary["parameters"] = architecture_summary["parameters"].map(lambda x: f"{int(round(x))}")
    architecture_summary["mean_rel_l2"] = architecture_summary["mean_rel_l2"].map(lambda x: f"{x:.2e}")
    architecture_summary["sem_rel_l2"] = architecture_summary["sem_rel_l2"].map(lambda x: f"{x:.2e}")
    architecture_summary["mean_seconds"] = architecture_summary["mean_seconds"].map(_format_seconds)
    architecture_summary = architecture_summary[
        ["architecture", "runs", "parameters", "mean_rel_l2", "sem_rel_l2", "mean_seconds"]
    ].rename(
        columns={
            "architecture": "MLP",
            "runs": "runs",
            "parameters": "parameters",
            "mean_rel_l2": "mean rel. $L_2$",
            "sem_rel_l2": "SEM",
            "mean_seconds": "mean CPU s",
        }
    )
    architecture_path = out / "tab_fpinn_architecture.tex"
    architecture_summary.to_latex(
        architecture_path,
        index=False,
        escape=False,
        caption="fPINN architecture robustness check for the scalar manufactured benchmark.",
        label="tab:fpinn-architecture",
    )
    force_here(architecture_path)

    failure_path = out / "tab_failure_modes.tex"
    failure_path.write_text(
        "\n".join(
            [
                "\\begin{table}[H]",
                "\\caption{Internal failure modes that must be reported before submission.}",
                "\\label{tab:failure-modes}",
                "\\centering",
                "\\begin{tabular}{p{0.25\\textwidth}p{0.28\\textwidth}p{0.34\\textwidth}}",
                "\\toprule",
                "\\textbf{Case} & \\textbf{Diagnostic} & \\textbf{Editorial action}\\\\",
                "\\midrule",
                "Non-smooth Caputo data & Loss of expected order & Report regularity and separate smooth manufactured tests.\\\\",
                "$\\widehat{\\Omega}^{(\\alpha)}$ with negative coefficients & Loss of semiboundedness & Restrict coefficients or report the failure as a rejection condition.\\\\",
                "Equivalent cutoff dominates & MDFA is not distinctive as a pure UV filter & Adjust the claim and require additional topological observables.\\\\",
                "High OOD MMD & The latent prior does not generalize & Separate reference and out-of-distribution results.\\\\",
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    runtime_table = runtime.copy()
    runtime_table["seconds"] = runtime_table["seconds"].map(_format_seconds)
    runtime_table = runtime_table.rename(columns={"block": "benchmark block", "seconds": "wall time s"})
    runtime_path = out / "tab_runtime_summary.tex"
    runtime_table.to_latex(
        runtime_path,
        index=False,
        escape=False,
        caption="Measured CPU wall time for benchmark blocks during table and figure regeneration.",
        label="tab:runtime-summary",
    )
    force_here(runtime_path)

    environment_path = out / "tab_environment.tex"
    env_lines = [
        "\\begin{table}[H]",
        "\\caption{Hardware and software environment used for the regenerated results.}",
        "\\label{tab:environment}",
        "\\centering",
        "\\small",
        "\\begin{tabular}{p{0.30\\textwidth}p{0.58\\textwidth}}",
        "\\toprule",
        "item & value\\\\",
        "\\midrule",
    ]
    for _, row in environment.iterrows():
        value = str(row["value"]).replace("_", "\\_")
        env_lines.append(f"{row['item']} & {value}\\\\")
    env_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    environment_path.write_text("\n".join(env_lines), encoding="utf-8")


def _write_additional_latex_tables(
    uv_budget: pd.DataFrame,
    graph_mmd_seed: pd.DataFrame,
    alpha_decoupling: pd.DataFrame,
    solver_parameter_sweep: pd.DataFrame,
    graph_refinement_alpha: pd.DataFrame,
    fpinn_grid: pd.DataFrame,
    ood: pd.DataFrame,
    out: Path,
) -> None:
    def force_here(path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        text = text.replace("\\begin{table}\n", "\\begin{table}[H]\n")
        path.write_text(text, encoding="utf-8")

    budget = uv_budget.copy()
    budget = budget[[
        "ir_budget",
        "family",
        "best_parameter",
        "best_uv_suppression_db",
        "low_k_relative_distortion",
        "admissible_points",
    ]]
    budget["ir_budget"] = budget["ir_budget"].map(lambda x: f"{x:.0e}")
    budget["best_uv_suppression_db"] = budget["best_uv_suppression_db"].map(lambda x: f"{x:.2f}")
    budget["low_k_relative_distortion"] = budget["low_k_relative_distortion"].map(lambda x: f"{x:.2e}")
    budget = budget.rename(
        columns={
            "ir_budget": "$\\delta_{\\mathrm{IR}}$",
            "family": "family",
            "best_parameter": "best parameter",
            "best_uv_suppression_db": "best UV dB",
            "low_k_relative_distortion": "low-$k$",
            "admissible_points": "points",
        }
    )
    table_path = out / "tab_uv_ir_budget_sensitivity.tex"
    budget.to_latex(
        table_path,
        index=False,
        escape=False,
        caption="UV/IR Pareto sensitivity under multiple IR-distortion budgets.",
        label="tab:uv-ir-budget-sensitivity",
    )
    force_here(table_path)

    labels = {
        "ood_erdos_renyi_sparse": "sparse Erdos-Renyi",
        "ood_star": "star graph",
        "ood_barabasi_albert": "Barabasi-Albert",
        "ood_path": "path graph",
    }
    protocol = ood[[
        "ood_ensemble",
        "mmd_kernel",
        "mmd_bandwidth",
        "reference_graphs",
        "ood_graphs",
        "nodes",
        "seed_range",
    ]].copy()
    protocol["ood_ensemble"] = protocol["ood_ensemble"].map(labels)
    protocol["mmd_bandwidth"] = protocol["mmd_bandwidth"].map(lambda x: f"{x:.2f}")
    protocol = protocol.rename(
        columns={
            "ood_ensemble": "OOD ensemble",
            "mmd_kernel": "kernel",
            "mmd_bandwidth": "$\\sigma$",
            "reference_graphs": "reference graphs",
            "ood_graphs": "OOD graphs",
            "nodes": "nodes",
            "seed_range": "seeds",
        }
    )
    table_path = out / "tab_graph_mmd_protocol.tex"
    protocol.to_latex(
        table_path,
        index=False,
        escape=False,
        caption="MMD protocol for OOD graph diagnostics. Bandwidth uses the median pairwise distance on pooled z-scored invariant vectors.",
        label="tab:graph-mmd-protocol",
    )
    force_here(table_path)

    seed_summary = (
        graph_mmd_seed.groupby("ood_ensemble")
        .agg(
            blocks=("seed_block", "nunique"),
            mean_mmd=("mmd_to_reference", "mean"),
            std_mmd=("mmd_to_reference", "std"),
            max_mmd=("mmd_to_reference", "max"),
        )
        .reset_index()
    )
    seed_summary["ood_ensemble"] = seed_summary["ood_ensemble"].map(labels)
    for col in ["mean_mmd", "std_mmd", "max_mmd"]:
        seed_summary[col] = seed_summary[col].map(lambda x: f"{x:.2f}")
    seed_summary = seed_summary.rename(
        columns={
            "ood_ensemble": "OOD ensemble",
            "blocks": "seed blocks",
            "mean_mmd": "mean MMD",
            "std_mmd": "std MMD",
            "max_mmd": "max MMD",
        }
    )
    table_path = out / "tab_graph_mmd_seed_sensitivity.tex"
    seed_summary.to_latex(
        table_path,
        index=False,
        escape=False,
        caption="Sensitivity of OOD graph MMD to independent seed blocks.",
        label="tab:graph-mmd-seed-sensitivity",
    )
    force_here(table_path)

    solver_sweep = solver_parameter_sweep.copy()
    for col in ["alpha", "space_order", "expected_l1_order", "observed_order", "order_defect"]:
        solver_sweep[col] = solver_sweep[col].map(lambda x: f"{x:.2f}")
    for col in ["final_l2_error", "final_max_abs_error"]:
        solver_sweep[col] = solver_sweep[col].map(lambda x: f"{x:.2e}")
    solver_sweep = solver_sweep[[
        "alpha",
        "space_order",
        "expected_l1_order",
        "observed_order",
        "order_defect",
        "final_l2_error",
        "finest_time_steps",
    ]].rename(
        columns={
            "alpha": "$\\alpha_t$",
            "space_order": "$s$",
            "expected_l1_order": "expected order",
            "observed_order": "observed order",
            "order_defect": "defect",
            "final_l2_error": "final $L_2$",
            "finest_time_steps": "$N_t$",
        }
    )
    table_path = out / "tab_solver_parameter_sweep.tex"
    solver_sweep.to_latex(
        table_path,
        index=False,
        escape=False,
        caption="Direct L1/spectral solver stress test across memory and spatial orders.",
        label="tab:solver-parameter-sweep",
    )
    force_here(table_path)

    graph_alpha = graph_refinement_alpha.copy()
    graph_alpha["alpha_g"] = graph_alpha["alpha_g"].map(lambda x: f"{x:.2f}")
    graph_alpha["observed_order"] = graph_alpha["observed_order"].map(lambda x: f"{x:.2f}")
    graph_alpha["final_max_relative_error"] = graph_alpha["final_max_relative_error"].map(lambda x: f"{x:.2e}")
    graph_alpha = graph_alpha.rename(
        columns={
            "alpha_g": "$\\alpha_G$",
            "observed_order": "observed order",
            "final_max_relative_error": "final max rel. error",
            "final_nodes": "finest $|V|$",
            "modes_checked": "modes",
        }
    )
    table_path = out / "tab_graph_refinement_alpha_sweep.tex"
    graph_alpha.to_latex(
        table_path,
        index=False,
        escape=False,
        caption="Cycle-graph refinement stress test across graph fractional orders.",
        label="tab:graph-refinement-alpha-sweep",
    )
    force_here(table_path)

    alpha_table = alpha_decoupling.copy()
    for col in ["alpha_t", "alpha_x", "alpha_g", "space_order_s"]:
        alpha_table[col] = alpha_table[col].map(lambda x: f"{x:.2f}")
    for col in ["solver_l2_error", "solver_max_abs_error", "omega_min_eigenvalue"]:
        alpha_table[col] = alpha_table[col].map(lambda x: f"{x:.2e}")
    alpha_table["omega_condition_proxy"] = alpha_table["omega_condition_proxy"].map(lambda x: f"{x:.2e}")
    alpha_table["omega_semibounded"] = alpha_table["omega_semibounded"].map(lambda x: "yes" if bool(x) else "no")
    alpha_table = alpha_table[[
        "case",
        "alpha_t",
        "alpha_x",
        "alpha_g",
        "space_order_s",
        "solver_l2_error",
        "omega_min_eigenvalue",
        "omega_semibounded",
    ]].rename(
        columns={
            "case": "case",
            "alpha_t": "$\\alpha_t$",
            "alpha_x": "$\\alpha_x=s/2$",
            "alpha_g": "$\\alpha_G$",
            "space_order_s": "$s$",
            "solver_l2_error": "solver $L_2$",
            "omega_min_eigenvalue": "$\\lambda_{\\min}(\\Omega)$",
            "omega_semibounded": "PSD",
        }
    )
    table_path = out / "tab_alpha_decoupling.tex"
    alpha_table.to_latex(
        table_path,
        index=False,
        escape=False,
        caption="Partial decoupling diagnostic for temporal memory, spatial order, and graph order.",
        label="tab:alpha-decoupling",
    )
    force_here(table_path)

    grid = (
        fpinn_grid.groupby(["time_steps", "space_nodes"])
        .agg(
            seeds=("seed", "nunique"),
            mean_error=("relative_l2_error", "mean"),
            std_error=("relative_l2_error", "std"),
            mean_seconds=("seconds", "mean"),
            mean_residual=("residual_mse", "mean"),
        )
        .reset_index()
    )
    for col in ["mean_error", "std_error", "mean_residual"]:
        grid[col] = grid[col].map(lambda x: f"{x:.2e}")
    grid["mean_seconds"] = grid["mean_seconds"].map(lambda x: _format_seconds(float(x)))
    grid = grid.rename(
        columns={
            "time_steps": "$N_t$",
            "space_nodes": "$N_x$",
            "seeds": "seeds",
            "mean_error": "mean rel. $L_2$",
            "std_error": "std",
            "mean_seconds": "mean seconds",
            "mean_residual": "mean residual MSE",
        }
    )
    table_path = out / "tab_fpinn_grid_sensitivity.tex"
    grid.to_latex(
        table_path,
        index=False,
        escape=False,
        caption="Scalar fPINN grid robustness check under a modest resolution increase.",
        label="tab:fpinn-grid-sensitivity",
    )
    force_here(table_path)

    scope_lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{fPINN validation scope after this revision.}",
        "\\label{tab:fpinn-validation-scope}",
        "\\begin{tabular}{p{0.30\\textwidth}p{0.28\\textwidth}p{0.30\\textwidth}}",
        "\\toprule",
        "item & status & interpretation\\\\",
        "\\midrule",
        "main manufactured 1D+1 case & implemented with five seeds & training infrastructure validated on one scalar benchmark\\\\",
        "$\\alpha/s$ and architecture sweeps & implemented with three seeds per setting & robustness check, not hyperparameter optimization\\\\",
        "modest grid increase & implemented on 24x24 and 32x32 grids & checks basic grid sensitivity only\\\\",
        "DeepXDE or independent fPINN implementation & not included in local evidence & required before a strong fPINN validation claim\\\\",
        "multiple boundary-condition families & not included in local evidence & required before journal submission if fPINN performance is central\\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    (out / "tab_fpinn_validation_scope.tex").write_text("\n".join(scope_lines), encoding="utf-8")


def _plot_caputo(caputo: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(caputo["dt"], caputo["l2_error"], "o-", label="Caputo L1")
    order = float(caputo["empirical_order"].dropna().iloc[-1])
    ref = caputo["l2_error"].iloc[-1] * (caputo["dt"] / caputo["dt"].iloc[-1]) ** order
    ax.loglog(caputo["dt"], ref, "--", label=f"slope {order:.2f}")
    ax.invert_xaxis()
    ax.set_xlabel("time step dt")
    ax.set_ylabel("L2 error")
    ax.set_title("Manufactured Caputo L1 convergence")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_spectral(spectral: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for variant, group in spectral.groupby("variant"):
        label = {
            "unregularized": "unregularized",
            "fractional_only": "fractional only",
            "mdfa_topological": "MDFA topological",
            "fixed_cutoff": "fixed cutoff",
        }.get(variant, variant)
        ax.plot(group["alpha"], group["uv_suppression_db"], marker="o", label=label)
    ax.set_xlabel("fractional order alpha")
    ax.set_ylabel("UV suppression (dB)")
    ax.set_title("UV ablation against spectral baselines")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_omega(omega: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    grouped = omega.groupby(["ensemble", "alpha"])["min_eigenvalue"].min().reset_index()
    for ensemble, group in grouped.groupby("ensemble"):
        label = {
            "geometric": "geometric",
            "small_world": "small-world",
            "cycle_chords": "cycle+chords",
        }.get(ensemble, ensemble)
        ax.plot(group["alpha"], group["min_eigenvalue"], marker="o", label=label)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("fractional order alpha")
    ax.set_ylabel(r"minimum eigenvalue of $\widehat{\Omega}^{(\alpha)}$")
    ax.set_title("Finite-graph semiboundedness diagnostic")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_graphs(graphs: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0))
    display = graphs.copy()
    display["ensemble_label"] = display["ensemble"].map(
        {"geometric": "geometric", "small_world": "small-world", "cycle_chords": "cycle+chords"}
    )
    display.boxplot(column="betti1", by="ensemble_label", ax=axes[0], grid=False)
    display.boxplot(column="algebraic_connectivity", by="ensemble_label", ax=axes[1], grid=False)
    axes[0].set_title("Betti-1 cycle rank")
    axes[1].set_title("Algebraic connectivity")
    for ax in axes:
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Reference graph ensemble diagnostics")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_scaling(path: Path) -> None:
    n = np.array([32, 64, 128, 256, 512, 1024, 2048], dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.loglog(n, n**2, "o-", label="direct history O(N^2)")
    ax.loglog(n, n * np.log2(n), "s-", label="FFT history O(N log N)")
    ax.loglog(n, n**1.2, "^-", label="compressed history O(N^1.2)")
    ax.set_xlabel("time nodes")
    ax.set_ylabel("relative operations")
    ax.set_title("Fractional-memory computational scaling")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_parameter_region(sweep: pd.DataFrame, path: Path) -> None:
    pivot = sweep.pivot(index="beta0", columns="alpha", values="uv_suppression_db").sort_index()
    admissible = sweep.pivot(index="beta0", columns="alpha", values="admissible").sort_index()
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    im = ax.imshow(
        pivot.to_numpy(),
        origin="lower",
        aspect="auto",
        extent=[
            float(pivot.columns.min()),
            float(pivot.columns.max()),
            float(pivot.index.min()),
            float(pivot.index.max()),
        ],
        cmap="viridis",
    )
    ax.contour(
        pivot.columns.to_numpy(dtype=float),
        pivot.index.to_numpy(dtype=float),
        admissible.to_numpy(dtype=float),
        levels=[0.5],
        colors="white",
        linewidths=1.5,
    )
    ax.set_xlabel("fractional order alpha")
    ax.set_ylabel("beta0")
    ax.set_title("Admissible UV/IR parameter region")
    fig.colorbar(im, ax=ax, label="UV suppression (dB)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_equivalent_cutoff(cutoff: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(cutoff["alpha"], cutoff["mdfa_low_k_distortion"], "o-", label="MDFA", color="#2A9D8F")
    ax.plot(
        cutoff["alpha"],
        cutoff["cutoff_low_k_distortion"],
        "s-",
        label="UV-matched fixed cutoff",
        color="#B45756",
    )
    ax.set_yscale("log")
    ax.set_xlabel("fractional order alpha")
    ax.set_ylabel("low-k relative distortion")
    ax.set_title("Fair-control baseline: UV-matched cutoff")
    ax.grid(True, which="both", alpha=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_graph_ood(ood: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    label_map = {
        "ood_erdos_renyi_sparse": "sparse ER",
        "ood_star": "star",
        "ood_barabasi_albert": "BA",
        "ood_path": "path",
    }
    labels = [label_map.get(x, x.replace("ood_", "").replace("_", " ")) for x in ood["ood_ensemble"]]
    colors = ["#2F5D8C", "#B45756", "#2A9D8F", "#D89C2B"]
    ax.bar(labels, ood["mmd_to_reference"], color=colors[: len(labels)])
    ax.set_ylabel("MMD to reference")
    ax.set_title("OOD graph-prior diagnostic")
    ax.grid(True, axis="y", alpha=0.7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_fractional_diffusion(diffusion: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(diffusion["dt"], diffusion["field_l2_error"], "o-", label="implicit L1")
    order = float(diffusion["empirical_order"].dropna().iloc[-1])
    ref = diffusion["field_l2_error"].iloc[-1] * (
        diffusion["dt"] / diffusion["dt"].iloc[-1]
    ) ** order
    ax.loglog(diffusion["dt"], ref, "--", label=f"slope {order:.2f}")
    ax.invert_xaxis()
    ax.set_xlabel("time step dt")
    ax.set_ylabel("space-time L2 error")
    ax.set_title("Manufactured 1D+1 fractional diffusion")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_graph_refinement(refinement: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(refinement["h"], refinement["max_relative_eigen_error"], "o-", label="cycle graph")
    order = float(refinement["empirical_order"].dropna().iloc[-1])
    ref = refinement["max_relative_eigen_error"].iloc[-1] * (
        refinement["h"] / refinement["h"].iloc[-1]
    ) ** order
    ax.loglog(refinement["h"], ref, "--", label=f"slope {order:.2f}")
    ax.invert_xaxis()
    ax.set_xlabel("graph spacing h")
    ax.set_ylabel("max relative eigenvalue error")
    ax.set_title("Fractional graph-Laplacian refinement")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_pareto_baselines(pareto: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    colors = {
        "MDFA": "#2A9D8F",
        "fixed cutoff": "#B45756",
        "heat kernel": "#2F5D8C",
        "rational": "#D89C2B",
    }
    for family, group in pareto.groupby("family"):
        ax.scatter(
            group["low_k_relative_distortion"],
            group["uv_suppression_db"],
            s=18,
            alpha=0.72,
            label={
                "MDFA": "MDFA",
                "fixed cutoff": "fixed cutoff",
                "heat kernel": "heat kernel",
                "rational": "rational",
            }.get(family, family),
            color=colors.get(family, None),
        )
    ax.axvline(2.0e-2, color="black", linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("low-k relative distortion")
    ax.set_ylabel("UV suppression (dB)")
    ax.set_title("UV/IR Pareto comparison against spectral baselines")
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_fractional_diffusion_3d(diffusion3d: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(diffusion3d["dt"], diffusion3d["field_l2_error"], "o-", label="separable 3D scalar")
    order = float(diffusion3d["empirical_order"].dropna().iloc[-1])
    ref = diffusion3d["field_l2_error"].iloc[-1] * (
        diffusion3d["dt"] / diffusion3d["dt"].iloc[-1]
    ) ** order
    ax.loglog(diffusion3d["dt"], ref, "--", label=f"slope {order:.2f}")
    ax.invert_xaxis()
    ax.set_xlabel("time step dt")
    ax.set_ylabel("space-time L2 error")
    ax.set_title("Manufactured separable scalar three-dimensional diffusion")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_spectral_dimension(spectral_dim: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    x = np.arange(len(spectral_dim))
    width = 0.35
    ax.bar(x - width / 2, spectral_dim["expected_dimension"], width, label="expected", color="#D9E2EC")
    ax.bar(x + width / 2, spectral_dim["observed_dimension"], width, label="observed", color="#2A9D8F")
    ax.set_xticks(x, spectral_dim["anchor"])
    ax.set_ylabel("spectral dimension")
    ax.set_title("External anchors: known spectral dimensions")
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_fpinn_multiseed(fpinn: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    labels = [str(seed) for seed in fpinn["seed"]]
    ax.bar(labels, fpinn["relative_l2_error"], color="#2F5D8C")
    ax.axhline(fpinn["relative_l2_error"].mean(), color="#B45756", linestyle="--", linewidth=1.2)
    ax.set_xlabel("seed")
    ax.set_ylabel("relative L2 error")
    ax.set_title("CPU fPINN 1D+1 multiseed error")
    ax.grid(True, axis="y", alpha=0.55)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_omega_perturbation(omega_perturb: pd.DataFrame, path: Path) -> None:
    summary = (
        omega_perturb.groupby("strength")
        .agg(mean_min=("min_eigenvalue", "mean"), worst_min=("min_eigenvalue", "min"))
        .reset_index()
        .sort_values("strength")
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    x = np.arange(len(summary))
    labels = [f"{value:.0e}" if value > 0 else "0" for value in summary["strength"]]
    ax.plot(x, summary["mean_min"], "o-", label="mean minimum eigenvalue")
    ax.plot(x, summary["worst_min"], "s--", label="worst minimum eigenvalue")
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_xlabel("non-diagonal strength epsilon")
    ax.set_ylabel("minimum eigenvalue")
    ax.set_title(r"Sensitivity of $\widehat{\Omega}^{(\alpha)}$ to non-diagonal terms")
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_fpinn_ablation(fpinn_ablation: pd.DataFrame, path: Path) -> None:
    labels = {
        "weak_interior_anchor": "weak anchor",
        "residual_only": "residual only",
        "soft_standard_fpinn": "soft fPINN",
        "ic_bc_only_no_residual": "IC/BC only",
        "finite_difference_l1": "FD L1",
    }
    order = list(labels)
    grouped = fpinn_ablation.groupby("variant")["relative_l2_error"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    ax.bar([labels[v] for v in grouped.index], grouped.to_numpy(), color="#2F5D8C")
    ax.set_yscale("log")
    ax.set_ylabel("mean relative L2 error")
    ax.set_title("fPINN ablation against direct finite differences")
    ax.grid(True, axis="y", which="both", alpha=0.55)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(out: Path, figures: Path, tables: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    set_mdfa_style()

    runtime_rows: list[dict[str, float | str]] = []

    def timed(block: str, func):
        start = time.perf_counter()
        value = func()
        runtime_rows.append({"block": block, "seconds": time.perf_counter() - start})
        return value

    timed("professional assets", lambda: build_professional_assets(figures))

    caputo = timed("Caputo manufactured derivative", caputo_convergence)
    riesz = timed("Riesz eigenfunction benchmark", riesz_eigen_benchmark)
    omega = timed("Omega graph sweep", graph_omega_sweep)
    graphs = timed("graph reference metrics", graph_reference_summaries)
    graph_protocol = timed("graph protocol table", graph_reference_protocol)
    graph_family = timed("graph family summary", graph_family_summary)
    graph_size_sensitivity = timed("graph size sensitivity", graph_omega_size_sensitivity)
    spectral = timed("spectral ablation", spectral_ablation)
    sweep = timed("spectral parameter sweep", spectral_parameter_sweep)
    cutoff = timed("equivalent cutoff control", equivalent_cutoff_control)
    ood = timed("graph OOD diagnostics", graph_ood_diagnostics)
    graph_mmd_seed = timed("graph MMD seed sensitivity", graph_mmd_seed_sensitivity)
    diffusion = timed("1D+1 manufactured solver", fractional_diffusion_manufactured)
    diffusion3d = timed("separable scalar three-dimensional solver", fractional_diffusion_3d_manufactured)
    solver_parameter_sweep = timed("direct solver alpha/s stress test", fractional_diffusion_parameter_sweep)
    refinement = timed("graph refinement", graph_refinement_convergence)
    graph_refinement_alpha = timed("graph refinement alpha sweep", graph_refinement_alpha_sweep)
    omega_perturb = timed("Omega non-diagonal perturbation", omega_nondiagonal_perturbation_sweep)
    spectral_dim = timed("spectral dimension anchors", spectral_dimension_anchors)
    pareto = timed("spectral Pareto points", spectral_pareto_points)
    pareto_summary = timed("spectral Pareto summary", lambda: spectral_pareto_summary(pareto))
    uv_budget_sensitivity = timed("UV/IR budget sensitivity", lambda: spectral_ir_budget_sensitivity(pareto))
    alpha_decoupling = timed("alpha decoupling ablation", alpha_decoupling_ablation)
    fpinn_ablation = timed("fPINN ablation", fpinn_ablation_benchmark)
    fpinn_sensitivity = timed("fPINN alpha/s sensitivity", fpinn_sensitivity_benchmark)
    fpinn_architecture = timed("fPINN architecture sweep", fpinn_architecture_benchmark)
    fpinn_grid = timed("fPINN grid sensitivity", fpinn_grid_benchmark)
    environment = environment_report()
    runtime = pd.DataFrame(runtime_rows)
    fpinn = fpinn_ablation[fpinn_ablation["variant"] == "weak_interior_anchor"].copy()

    caputo.to_csv(out / "caputo_convergence.csv", index=False)
    riesz.to_csv(out / "riesz_eigen_benchmark.csv", index=False)
    omega.to_csv(out / "omega_diagnostics.csv", index=False)
    graphs.to_csv(out / "graph_ensemble_metrics.csv", index=False)
    graph_protocol.to_csv(out / "graph_reference_protocol.csv", index=False)
    graph_family.to_csv(out / "graph_family_summary.csv", index=False)
    graph_size_sensitivity.to_csv(out / "graph_size_sensitivity.csv", index=False)
    spectral.to_csv(out / "spectral_ablation.csv", index=False)
    sweep.to_csv(out / "spectral_parameter_sweep.csv", index=False)
    cutoff.to_csv(out / "equivalent_cutoff_control.csv", index=False)
    ood.to_csv(out / "graph_ood_diagnostics.csv", index=False)
    graph_mmd_seed.to_csv(out / "graph_mmd_seed_sensitivity.csv", index=False)
    diffusion.to_csv(out / "fractional_diffusion_manufactured.csv", index=False)
    diffusion3d.to_csv(out / "fractional_diffusion_3d_manufactured.csv", index=False)
    solver_parameter_sweep.to_csv(out / "solver_parameter_sweep.csv", index=False)
    refinement.to_csv(out / "graph_refinement_convergence.csv", index=False)
    graph_refinement_alpha.to_csv(out / "graph_refinement_alpha_sweep.csv", index=False)
    omega_perturb.to_csv(out / "omega_nondiagonal_perturbation.csv", index=False)
    spectral_dim.to_csv(out / "spectral_dimension_anchors.csv", index=False)
    pareto.to_csv(out / "spectral_pareto_points.csv", index=False)
    pareto_summary.to_csv(out / "spectral_pareto_summary.csv", index=False)
    uv_budget_sensitivity.to_csv(out / "uv_ir_budget_sensitivity.csv", index=False)
    alpha_decoupling.to_csv(out / "alpha_decoupling_ablation.csv", index=False)
    fpinn.to_csv(out / "fpinn_multiseed.csv", index=False)
    fpinn_ablation.to_csv(out / "fpinn_ablation.csv", index=False)
    fpinn_sensitivity.to_csv(out / "fpinn_sensitivity.csv", index=False)
    fpinn_architecture.to_csv(out / "fpinn_architecture.csv", index=False)
    fpinn_grid.to_csv(out / "fpinn_grid_sensitivity.csv", index=False)
    environment.to_csv(out / "environment.csv", index=False)
    runtime.to_csv(out / "runtime_summary.csv", index=False)

    _write_summary_macros(
        caputo,
        riesz,
        omega,
        spectral,
        graphs,
        sweep,
        cutoff,
        ood,
        diffusion,
        diffusion3d,
        solver_parameter_sweep,
        refinement,
        graph_refinement_alpha,
        omega_perturb,
        spectral_dim,
        pareto_summary,
        fpinn,
        fpinn_ablation,
        fpinn_sensitivity,
        fpinn_architecture,
        graph_family,
        graph_size_sensitivity,
        runtime,
        tables / "benchmark_macros.tex",
    )
    _write_latex_tables(
        caputo,
        spectral,
        omega,
        cutoff,
        ood,
        sweep,
        diffusion,
        diffusion3d,
        refinement,
        omega_perturb,
        spectral_dim,
        pareto_summary,
        fpinn,
        fpinn_ablation,
        fpinn_sensitivity,
        fpinn_architecture,
        graph_protocol,
        graph_family,
        graph_size_sensitivity,
        environment,
        runtime,
        tables,
    )
    _write_additional_latex_tables(
        uv_budget_sensitivity,
        graph_mmd_seed,
        alpha_decoupling,
        solver_parameter_sweep,
        graph_refinement_alpha,
        fpinn_grid,
        ood,
        tables,
    )

    _plot_caputo(caputo, figures / "fig02_caputo_convergence.pdf")
    _plot_spectral(spectral, figures / "fig03_spectral_ablation.pdf")
    _plot_omega(omega, figures / "fig04_omega_spectrum.pdf")
    _plot_graphs(graphs, figures / "fig05_graph_ensemble_diagnostics.pdf")
    _plot_scaling(figures / "fig06_fractional_scaling.pdf")
    _plot_parameter_region(sweep, figures / "fig18_parameter_region.pdf")
    _plot_equivalent_cutoff(cutoff, figures / "fig19_equivalent_cutoff.pdf")
    _plot_graph_ood(ood, figures / "fig20_graph_ood.pdf")
    _plot_fractional_diffusion(diffusion, figures / "fig21_fractional_diffusion.pdf")
    _plot_graph_refinement(refinement, figures / "fig22_graph_refinement.pdf")
    _plot_pareto_baselines(pareto, figures / "fig23_pareto_baselines.pdf")
    _plot_fractional_diffusion_3d(diffusion3d, figures / "fig24_fractional_diffusion_3d.pdf")
    _plot_spectral_dimension(spectral_dim, figures / "fig25_spectral_dimension_anchors.pdf")
    _plot_fpinn_multiseed(fpinn, figures / "fig26_fpinn_multiseed.pdf")
    _plot_omega_perturbation(omega_perturb, figures / "fig27_omega_nondiagonal.pdf")
    _plot_fpinn_ablation(fpinn_ablation, figures / "fig28_fpinn_ablation.pdf")

    print(f"wrote benchmark CSVs to {out}")
    print(f"wrote benchmark figures to {figures}")
    print(f"wrote LaTeX tables/macros to {tables}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "benchmarks")
    parser.add_argument("--figures", type=Path, default=ROOT / "assets")
    parser.add_argument("--tables", type=Path, default=ROOT / "paper_tables")
    args = parser.parse_args()
    run(args.out, args.figures, args.tables)


if __name__ == "__main__":
    main()
