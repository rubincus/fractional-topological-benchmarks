param(
    [switch]$SkipInstall,
    [switch]$SkipPdf
)

$ErrorActionPreference = "Stop"

if (-not $SkipInstall) {
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}

.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_benchmarks.py
.\.venv\Scripts\python.exe scripts\write_manifest.py

if (-not $SkipPdf) {
    pdflatex -interaction=nonstopmode main.tex
    pdflatex -interaction=nonstopmode main.tex
}
