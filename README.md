# Fractional Topological Benchmarks

This repository contains a reproducible fractional-topological SciML benchmark suite for the MDFA manuscript. The paper is positioned as a computational simulation framework for
fractional-topological falsification tests, not as a solved theory of
quantum gravity or microscopic spacetime. The benchmark suite is designed for auditability: all numerical
claims in the manuscript are regenerated from CSV-producing scripts.

## Quick start

```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_benchmarks.py
```

For exact local versions, see `requirements-lock.txt` and `REPRODUCIBILITY.md`.

Outputs:

- `results/benchmarks/*.csv`: versioned numerical tables.
- `paper_tables/*.tex`: LaTeX tables and benchmark macros.
- `assets/*.pdf`: regenerated manuscript figures with a consistent vector style.

## What is implemented

- Caputo L1 derivative with manufactured-solution convergence tests.
- Dirichlet spectral Riesz/fractional-Laplacian operator with eigenfunction tests.
- Manufactured 1D+1 fractional-diffusion simulation with an implicit L1 step.
- Manufactured separable scalar three-dimensional fractional-diffusion check.
- CPU PyTorch fPINN benchmark on the 1D+1 manufactured problem with multiple seeds.
- fPINN ablation: weak interior anchor, residual-only, standard soft-constraint fPINN, IC/BC-only without residual, and direct finite-difference baseline.
- fPINN sensitivity sweeps over selected `alpha`, spatial order, depth and width values.
- Finite-graph `Omega^(alpha)` operator with symmetry and semiboundedness diagnostics.
- Non-diagonal symmetric perturbation audit for `Omega^(alpha)`.
- Explicit graph-family protocol, family summaries and size-sensitivity checks.
- Cycle-graph refinement test against the continuum fractional-Laplacian spectrum.
- Spectral-dimension anchors on known `S1` and `T2` graph limits.
- Reference graph ensembles with Betti, degree and Laplacian-spectrum summaries.
- UV-tail ablation against unregularized, weak-fractional and fixed-cutoff baselines.
- Equivalent-cutoff, parameter-sweep, Pareto-baseline and OOD graph-prior controls.
- PyTorch fPINN utilities in `src/mdfa/models/fpinn_torch.py`.

## Submission support

The `submission/` directory contains concise Elsevier-style highlights, a
positioning note and a data/code availability statement. A public or anonymous
review repository, frozen commit hash and Zenodo/OSF DOI must be created before
journal submission; the local package is not a substitute for that external
archive.

The package includes `REPRODUCIBILITY.md`, `requirements-lock.txt`, MIT code
license, CC-BY-4.0 document license note and a GitHub Actions CI template.

## Compute note

The audited suite runs on CPU. The fPINN benchmark is deliberately small and
uses fixed seeds so paper tables can be regenerated without specialized
hardware.
