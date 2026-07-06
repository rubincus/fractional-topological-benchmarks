# Data provenance

This directory stores lightweight, versioned numerical outputs used by the
manuscript. The preferred regenerated outputs are written by:

```bash
python scripts/run_benchmarks.py
```

The legacy `mdfa_1d_spectral_metrics.csv` is retained for compatibility with
the original ZIP. New paper tables and figures should use
`results/benchmarks/*.csv` and `paper_tables/*.tex`.
