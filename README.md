# Fractional Topological Benchmarks

[![CI](https://github.com/rubincus/fractional-topological-benchmarks/actions/workflows/ci.yml/badge.svg)](https://github.com/rubincus/fractional-topological-benchmarks/actions/workflows/ci.yml)

This repository contains a fractional-topological SciML benchmark suite for the
MDFA manuscript. The paper is positioned as a computational simulation
framework for nonlocal operator stress tests, not as a solved theory of quantum
gravity or microscopic spacetime. The benchmark suite is designed for
auditability: all numerical claims in the manuscript are regenerated from
CSV-producing scripts.

Repository URL: <https://github.com/rubincus/fractional-topological-benchmarks>

## Quick start

```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_benchmarks.py
.\.venv\Scripts\python.exe scripts\write_manifest.py
```

On Windows, the same workflow is wrapped by `.\reproduce.ps1`. On Linux/macOS,
use `./reproduce.sh`.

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
- fPINN robustness checks over selected `alpha`, spatial order, depth and width values.
- Finite-graph `Omega^(alpha)` operator with symmetry and semiboundedness diagnostics.
- Non-diagonal symmetric perturbation audit for `Omega^(alpha)`.
- Explicit graph-family protocol, family summaries and size-sensitivity checks.
- Cycle-graph refinement test against the continuum fractional-Laplacian spectrum.
- Spectral-dimension anchors on known `S1` and `T2` graph limits.
- Reference graph ensembles with Betti, degree and Laplacian-spectrum summaries.
- UV-tail ablation against unregularized, weak-fractional and fixed-cutoff baselines.
- Equivalent-cutoff, parameter-sweep, Pareto-baseline and OOD graph-prior controls.
- Direct solver stress tests across multiple temporal memory and spatial orders.
- Cycle-graph refinement stress tests across graph fractional orders.
- PyTorch fPINN utilities in `src/mdfa/models/fpinn_torch.py`.

## Submission support

The `submission/` directory contains concise Elsevier-style highlights, a
positioning note, checksum manifests and a data/code availability statement.
The public repository is available at
<https://github.com/rubincus/fractional-topological-benchmarks>. A frozen
release tag, exact commit hash and Zenodo/OSF DOI must be recorded before
journal submission; the GitHub repository alone is not a substitute for that
archival DOI.

The package includes `REPRODUCIBILITY.md`, `requirements-lock.txt`, MIT code
license, CC-BY-4.0 document license note, reproduction scripts and a GitHub
Actions CI template.

## Compute note

The audited suite runs on CPU. The fPINN benchmark is deliberately small and
uses fixed seeds so paper tables can be regenerated without specialized
hardware.
