"""Write release checksums and expected-output metadata.

This script is intentionally small and dependency-free. It is run after the
benchmark regeneration step so that the submitted package can report exact CSV
checksums and a compact table of expected generated artifacts.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
TABLES = ROOT / "paper_tables"

RELEASE_ROOTS = [
    ROOT / "src",
    ROOT / "scripts",
    ROOT / "tests",
    ROOT / "configs",
    ROOT / "sections",
    ROOT / "paper_tables",
    ROOT / "assets",
    ROOT / "results" / "benchmarks",
    ROOT / "submission",
]

RELEASE_FILES = [
    ROOT / "main.tex",
    ROOT / "main.pdf",
    ROOT / "references.bib",
    ROOT / "README.md",
    ROOT / "REPRODUCIBILITY.md",
    ROOT / "requirements.txt",
    ROOT / "requirements-lock.txt",
    ROOT / "environment.yml",
    ROOT / "pyproject.toml",
    ROOT / "LICENSE",
    ROOT / "LICENSE-DOCS.md",
    ROOT / "reproduce.ps1",
    ROOT / "reproduce.sh",
    ROOT / ".github" / "workflows" / "ci.yml",
]

MANIFEST_OUTPUTS = {
    ROOT / "submission" / "release_manifest_sha256.txt",
    ROOT / "submission" / "csv_checksums_sha256.txt",
}


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _iter_release_files() -> list[Path]:
    paths: set[Path] = set()
    for root in RELEASE_ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path not in MANIFEST_OUTPUTS:
                paths.add(path)
    for path in RELEASE_FILES:
        if path.exists() and path.is_file():
            paths.add(path)
    return sorted(paths, key=_relative)


def _write_checksum_file(paths: list[Path], output: Path) -> None:
    lines = [f"{_hash_file(path)}  {_relative(path)}" for path in paths]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_expected_outputs_table() -> None:
    groups = [
        (
            "Benchmark CSV files",
            "results/benchmarks/*.csv",
            len(list((ROOT / "results" / "benchmarks").glob("*.csv"))),
            "Numerical source for reported tables and figures.",
        ),
        (
            "LaTeX tables and macros",
            "paper_tables/*.tex",
            len(list((ROOT / "paper_tables").glob("*.tex"))),
            "Manuscript tables and numerical macros regenerated from CSV outputs.",
        ),
        (
            "Vector figures",
            "assets/*.pdf",
            len(list((ROOT / "assets").glob("*.pdf"))),
            "Publication figures produced by the benchmark and asset scripts.",
        ),
        (
            "CSV checksum manifest",
            "submission/csv_checksums_sha256.txt",
            int((ROOT / "submission" / "csv_checksums_sha256.txt").exists()),
            "SHA-256 checksums for regenerated tabular data.",
        ),
        (
            "Release checksum manifest",
            "submission/release_manifest_sha256.txt",
            int((ROOT / "submission" / "release_manifest_sha256.txt").exists()),
            "SHA-256 checksums for the source, manuscript, figures, data, and metadata.",
        ),
    ]

    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Expected generated outputs after running the reproduction scripts.}",
        "\\label{tab:expected-outputs}",
        "\\small",
        "\\begin{tabular}{p{0.25\\textwidth}p{0.25\\textwidth}p{0.10\\textwidth}p{0.28\\textwidth}}",
        "\\toprule",
        "\\textbf{Output group} & \\textbf{Path pattern} & \\textbf{Count} & \\textbf{Use} \\\\",
        "\\midrule",
    ]
    for name, pattern, count, use in groups:
        lines.append(f"{name} & \\path{{{pattern}}} & {count} & {use}\\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (TABLES / "tab_expected_outputs.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    SUBMISSION.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    csv_paths = sorted((ROOT / "results" / "benchmarks").glob("*.csv"), key=_relative)
    _write_checksum_file(csv_paths, SUBMISSION / "csv_checksums_sha256.txt")

    _write_expected_outputs_table()
    _write_checksum_file(_iter_release_files(), SUBMISSION / "release_manifest_sha256.txt")

    print("wrote submission/csv_checksums_sha256.txt")
    print("wrote submission/release_manifest_sha256.txt")
    print("wrote paper_tables/tab_expected_outputs.tex")


if __name__ == "__main__":
    main()
