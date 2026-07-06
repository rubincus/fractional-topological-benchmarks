#!/usr/bin/env bash
set -euo pipefail

SKIP_INSTALL=0
SKIP_PDF=0

for arg in "$@"; do
  case "$arg" in
    --skip-install) SKIP_INSTALL=1 ;;
    --skip-pdf) SKIP_PDF=1 ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

if [ "$SKIP_INSTALL" -eq 0 ]; then
  python -m venv .venv
  . .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
else
  . .venv/bin/activate
fi

python -m pytest
python scripts/run_benchmarks.py
python scripts/write_manifest.py

if [ "$SKIP_PDF" -eq 0 ]; then
  pdflatex -interaction=nonstopmode main.tex
  pdflatex -interaction=nonstopmode main.tex
fi
