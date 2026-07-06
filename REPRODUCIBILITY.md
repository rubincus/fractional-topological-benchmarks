# Reproducibility metadata

Snapshot date: 2026-07-06

## Tested platform

- OS: Windows 11 10.0.26200
- Python: 3.12.10
- NumPy: 2.5.1
- SciPy: 1.18.0
- pandas: 3.0.3
- matplotlib: 3.11.0
- NetworkX: 3.6.1
- PyTorch: 2.12.1+cpu
- pytest: 9.1.1

## Commands

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_benchmarks.py
.\.venv\Scripts\python.exe scripts\write_manifest.py
```

Linux/macOS:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
python scripts/run_benchmarks.py
python scripts/write_manifest.py
```

## Test tolerances

- Caputo L1 manufactured convergence with alpha=0.65: final empirical order must lie in `[1.25, 1.45]`.
- Riesz spectral eigenfunction benchmark: maximum relative error below `5e-11`.
- 1D+1 manufactured solver: final empirical order above `1.25` and final error below `5e-5`.
- Separable scalar three-dimensional manufactured solver: final empirical order above `1.25` and final error below `2e-5`.
- Cycle-graph refinement: final empirical order must exceed 1.5.
- Spectral-dimension anchors: maximum absolute error below `0.02`.
- Omega non-diagonal audit: PSD at zero perturbation and observed PSD loss at strong signed perturbation.
- Graph-family protocol: graph counts, node counts, generation parameters, seeds and invariant normalization must be exported.
- fPINN benchmark: mean relative error below `1.5e-2`, standard deviation and confidence interval reported, and direct L1 comparison required.
- fPINN robustness checks: at least one sweep over `alpha`, spatial order, depth or width must be exported with finite metrics.

## External archive requirements

- Repository URL: https://github.com/rubincus/fractional-topological-benchmarks
- A frozen commit hash must be reported in the manuscript and cover the submitted source tree.
- A Zenodo/OSF DOI, or the journal's accepted equivalent, must be minted for the submitted release.
- Checksum manifests must be generated with `python scripts/write_manifest.py`.
- License: code under MIT; manuscript and figures under CC-BY-4.0 unless journal policy supersedes it.
- CI: `.github/workflows/ci.yml` included for Ubuntu CPU reproduction.

If the exact commit hash, DOI and checksums are absent, the package is a
pre-submission snapshot and should not be described as journal-ready.

## Expected runtime

The full benchmark suite includes CPU fPINN ablations and is expected to take a few minutes on a laptop-class CPU. The exact latest runtime is printed by the shell when `scripts/run_benchmarks.py` is executed.
