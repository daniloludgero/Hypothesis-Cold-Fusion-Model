"""Compile paper/main.tex -> paper/main.pdf and fail on LaTeX errors or undefined refs/cites."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=PAPER_DIR, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:], file=sys.stderr)
        sys.exit(proc.returncode)


def main() -> None:
    tex = PAPER_DIR / "main.tex"
    if not tex.exists():
        print(f"Missing {tex}", file=sys.stderr)
        sys.exit(1)

    _run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"])
    _run(["bibtex", "main"])
    _run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"])
    _run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"])

    log_text = (PAPER_DIR / "main.log").read_text(encoding="utf-8", errors="replace")
    undef_refs = re.findall(r"LaTeX Warning: Reference `[^']+' .* undefined", log_text)
    undef_cites = re.findall(r"LaTeX Warning: Citation `[^']+' .* undefined", log_text)
    latex_errs = re.findall(r"^! .*", log_text, flags=re.MULTILINE)

    if latex_errs or undef_refs or undef_cites:
        print("Build audit FAILED:", file=sys.stderr)
        for line in latex_errs + undef_refs + undef_cites:
            print("  ", line, file=sys.stderr)
        sys.exit(1)

    pdf = PAPER_DIR / "main.pdf"
    if not pdf.exists() or pdf.stat().st_size == 0:
        print("main.pdf missing or empty!", file=sys.stderr)
        sys.exit(1)

    print(f"SUCCESS: {pdf} ({pdf.stat().st_size / 1024:.1f} KiB), 0 errors, 0 undefined refs/cites.")


if __name__ == "__main__":
    main()
