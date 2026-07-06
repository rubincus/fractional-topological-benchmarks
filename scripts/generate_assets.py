"""Regenerate numerical manuscript assets.

The original asset script produced conceptual figures from hard-coded arrays and
an absolute Linux path. The current entry point delegates to the benchmark suite
so figures and tables are tied to versioned CSV outputs.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_benchmarks import run


if __name__ == "__main__":
    run(
        out=ROOT / "results" / "benchmarks",
        figures=ROOT / "assets",
        tables=ROOT / "paper_tables",
    )
